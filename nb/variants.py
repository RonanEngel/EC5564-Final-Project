"""
variants.py - build and compare four versions of the price model.

                          gaussian noise     community-area noise
  all trips               all_gauss          all_area
  city only, no airports  city_gauss         city_area

Every variant uses the same held-out days. Each model is scored twice:
  own_test   its own test trips (not comparable between "all" and "city": airport trips
             are long and expensive, so the trip mix differs)
  common     the test trips every variant contains (city-only, non-airport), so all
             four models are compared on exactly the same trips

Usage
    from noise import load_boundaries
    from variants import make_variants, run_variants, summarize

    areas = load_boundaries("community_areas.geojson", id_col="area_numbe")
    variants = make_variants(df, areas, sigma_m=300)
    results, models, baselines, test_dates = run_variants(variants, k=50)
    print(summarize(results))
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from noise import _norm_id, add_location_noise, polygon_noise
from price_gmm import LogLinearBaseline, MODEL_COLS, _fit_k, evaluate, split_by_date

AIRPORT_TRACTS = {"17031980000", "17031980100"}   # O'Hare, Midway
AIRPORT_AREAS = {"76"}                             # O'Hare community area (almost all airport)

KEEP_COLS = MODEL_COLS + ["pickup_census_tract", "dropoff_census_tract",
                          "pickup_community_area", "dropoff_community_area",
                          "trip_miles", "trip_seconds"]


# ------------------------------------------------------------------------ trip filters

def _truthy(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "1.0", "t", "yes"])


def clean(df, exclude_shared=True, years=None):
    """Keep paid trips, optionally drop shared/pooled rides and restrict to some years."""
    out = df[df["fare"] > 0]
    if exclude_shared:
        shared = pd.Series(False, index=out.index)
        if "shared_trip_authorized" in out:
            shared |= _truthy(out["shared_trip_authorized"])
        if "trips_pooled" in out:
            shared |= out["trips_pooled"].fillna(1) > 1
        out = out[~shared]
    if years is not None:
        out = out[pd.to_datetime(out["date"]).dt.year.isin(list(years))]
    return out[[c for c in KEEP_COLS if c in out.columns]].copy()


def is_airport_trip(df):
    tracts = [_norm_id(df[f"{s}_census_tract"]) for s in ("pickup", "dropoff")]
    areas = [_norm_id(df[f"{s}_community_area"]) for s in ("pickup", "dropoff")]
    return (tracts[0].isin(AIRPORT_TRACTS) | tracts[1].isin(AIRPORT_TRACTS)
            | areas[0].isin(AIRPORT_AREAS) | areas[1].isin(AIRPORT_AREAS))


def city_only(df):
    """Both ends inside Chicago (the city leaves outside locations blank), no airports."""
    inside = df["pickup_community_area"].notna() & df["dropoff_community_area"].notna()
    return df[inside & ~is_airport_trip(df)]


# ------------------------------------------------------------------------ build variants

def make_variants(df, areas, tracts=None, sigma_m=300, exclude_shared=True, years=None,
                  enforce_trip_miles=True, max_rounds=20, seed=0):
    """
    areas    {community area id: polygon} from load_boundaries(..., id_col="area_numbe")
    tracts   optional {tract id: polygon}; if given, the polygon variants sample inside the
             tract (community area as fallback) and are named *_tract instead of *_area
    sigma_m  Gaussian noise standard deviation in meters
    enforce_trip_miles, max_rounds
             passed to polygon_noise; lower max_rounds (or disable) to speed up the
             community-area variants, where large polygons cause many redraws
    """
    base = clean(df, exclude_shared, years)
    subsets = {"all": base, "city": city_only(base)}
    print(f"{len(base):,} trips after cleaning; {len(subsets['city']):,} city-only, no airports")

    variants = {}
    for name, sub in subsets.items():
        variants[f"{name}_gauss"] = add_location_noise(sub, sigma=sigma_m, units="meters", seed=seed)
        poly = "tract" if tracts else "area"
        print(f"{name}_{poly}:")
        variants[f"{name}_{poly}"] = polygon_noise(sub, tracts or {}, areas, seed=seed,
                                                  enforce_trip_miles=enforce_trip_miles,
                                                  max_rounds=max_rounds)
    return variants


# ------------------------------------------------------------------------ fit & evaluate

def run_variants(variants, test_frac=0.25, k=50, sample_size=100_000, max_iter=100,
                 n_jobs=-1, seed=0, **model_kw):
    """Fit a PriceGMM and a baseline per variant on the same training days, then score."""
    ref = variants.get("all_gauss", next(iter(variants.values())))
    _, ref_test = split_by_date(ref, test_frac, seed)
    test_dates = pd.to_datetime(ref_test["date"]).unique()

    names = list(variants)
    splits = {}
    for n in names:
        is_test = pd.to_datetime(variants[n]["date"]).isin(test_dates)
        splits[n] = (variants[n][~is_test], variants[n][is_test])

    kw = dict(sample_size=sample_size, max_iter=max_iter, **model_kw)
    cols = [c for c in MODEL_COLS if c in ref.columns]
    try:
        from joblib import parallel_config as _pcfg
    except ImportError:
        from joblib import parallel_backend as _pcfg
    with _pcfg(backend="loky", inner_max_num_threads=1):
        fitted = Parallel(n_jobs=n_jobs)(delayed(_fit_k)(k, splits[n][0][cols], seed, kw) for n in names)
    models = dict(zip(names, fitted))
    baselines = {n: LogLinearBaseline().fit(splits[n][0]) for n in names}

    # test trips present, with both locations, in every variant
    common = None
    for n in names:
        te = splits[n][1]
        idx = te.index[te[["pickup_centroid_latitude", "dropoff_centroid_latitude"]].notna().all(1)]
        common = idx if common is None else common.intersection(idx)

    rows = []
    for n in names:
        te = splits[n][1]
        trips, noise = n.split("_", 1)
        for label, m in (("PriceGMM", models[n]), ("baseline", baselines[n])):
            for eval_set, data in (("own_test", te), ("common", te.loc[common])):
                r = evaluate(m, data, seed=seed)
                rows.append({"variant": n, "trips": trips, "noise": noise, "model": label,
                             "eval_set": eval_set,
                             **{c: r[c] for c in ("n", "loglik", "mae", "median_ape", "coverage_80")},
                             "fit_min": getattr(m, "fit_seconds_", np.nan) / 60})
    return pd.DataFrame(rows), models, baselines, test_dates


def summarize(results, eval_set="common", metrics=("loglik", "mae", "median_ape", "coverage_80")):
    """One row per variant, GMM and baseline side by side, for one evaluation set."""
    r = results[results["eval_set"] == eval_set]
    return r.pivot_table(index=["trips", "noise"], columns="model", values=list(metrics)).round(3)

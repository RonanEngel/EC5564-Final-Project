"""
noise.py - location noise for Chicago trip centroids.

add_location_noise   isotropic Gaussian noise around each centroid (degrees or meters)
polygon_noise        uniform sampling inside each trip's tract polygon, falling back to its
                     community area polygon (pass tract_geoms={} for community-area-only)
load_boundaries      read a GeoJSON/shapefile into {id: polygon}
"""

import numpy as np
import pandas as pd
import shapely   # needs shapely >= 2.0

SIDES = ("pickup", "dropoff")


def _norm_id(s):
    """17031081500.0 / '17031081500' / 8.0 -> '17031081500' / '8'; missing stays NaN."""
    out = pd.to_numeric(s, errors="coerce").astype("Int64").astype(str)
    return out.where(out != "<NA>", np.nan)


def _rebuild_location(out, side):
    loc_col = f"{side}_centroid_location"
    if loc_col in out.columns:
        lat, lon = out[f"{side}_centroid_latitude"], out[f"{side}_centroid_longitude"]
        out[loc_col] = np.where(lat.notna() & lon.notna(),
                                "POINT (" + lon.astype(str) + " " + lat.astype(str) + ")", None)


# ------------------------------------------------------------------------ gaussian noise

def add_location_noise(df, sigma, units="degrees", sides=SIDES, seed=None):
    """Return a copy of df with N(0, sigma^2 I) noise added to each (lat, lon) point."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    for side in sides:
        lat_col, lon_col = f"{side}_centroid_latitude", f"{side}_centroid_longitude"
        lat, lon = out[lat_col].astype(float), out[lon_col].astype(float)
        if units == "meters":
            sig_lat = sigma / 111_320
            sig_lon = sigma / (111_320 * np.cos(np.radians(lat)))
        elif units == "degrees":
            sig_lat = sig_lon = sigma
        else:
            raise ValueError("units must be 'degrees' or 'meters'")
        out[lat_col] = lat + rng.normal(0, 1, len(out)) * sig_lat
        out[lon_col] = lon + rng.normal(0, 1, len(out)) * sig_lon
        _rebuild_location(out, side)
    return out


# ------------------------------------------------------------------------ boundaries

def load_boundaries(path, id_col, dissolve=False):
    """Read boundaries into {id: prepared polygon}. dissolve=True merges sub-units
    (e.g. census blocks) that share an id into one polygon per id."""
    import geopandas as gpd
    gdf = gpd.read_file(path)
    gdf = gdf.set_crs(epsg=4326) if gdf.crs is None else gdf.to_crs(epsg=4326)
    gdf[id_col] = _norm_id(gdf[id_col])
    gdf = gdf.dropna(subset=[id_col])
    if dissolve:
        gdf["geometry"] = gdf.geometry.make_valid()
        gdf = gdf[[id_col, "geometry"]].dissolve(by=id_col).reset_index()
    geoms = {}
    for i, g in zip(gdf[id_col], gdf.geometry):
        if g is not None and not g.is_empty:
            shapely.prepare(g)
            geoms[i] = g
    return geoms


# ------------------------------------------------------------------------ polygon noise

def _sample_in(poly, n, rng):
    """Uniform rejection sampling inside a polygon; returns (lat, lon) arrays."""
    minx, miny, maxx, maxy = poly.bounds
    fill = max(poly.area / ((maxx - minx) * (maxy - miny)), 0.05)
    xs, ys, got = [], [], 0
    while got < n:
        m = int((n - got) / fill * 1.2) + 10
        x = rng.uniform(minx, maxx, m)
        y = rng.uniform(miny, maxy, m)
        keep = shapely.contains_xy(poly, x, y)
        xs.append(x[keep]); ys.append(y[keep]); got += keep.sum()
    return np.concatenate(ys)[:n], np.concatenate(xs)[:n]


def _haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def _fill(out, orig, rows, side, tract_geoms, area_geoms, rng, fallback, sigma):
    lat_c, lon_c = f"{side}_centroid_latitude", f"{side}_centroid_longitude"
    tract = _norm_id(out.loc[rows, f"{side}_census_tract"])
    area = _norm_id(out.loc[rows, f"{side}_community_area"])

    has_tract = tract.isin(tract_geoms.keys())
    has_area = ~has_tract & area.isin(area_geoms.keys())

    for keys, geoms in ((tract[has_tract], tract_geoms), (area[has_area], area_geoms)):
        for key, idx in keys.groupby(keys).groups.items():
            lat, lon = _sample_in(geoms[key], len(idx), rng)
            out.loc[idx, lat_c] = lat
            out.loc[idx, lon_c] = lon

    rest = tract.index[~(has_tract | has_area).to_numpy()]
    if len(rest) and fallback == "gaussian":
        base = orig[side].loc[rest]
        out.loc[rest, lat_c] = base[lat_c] + rng.normal(0, sigma, len(rest))
        out.loc[rest, lon_c] = base[lon_c] + rng.normal(0, sigma, len(rest))
    elif len(rest) and fallback == "nan":
        out.loc[rest, [lat_c, lon_c]] = np.nan
    return has_tract.mean(), has_area.mean()


def polygon_noise(df, tract_geoms, area_geoms=None, sides=SIDES, fallback="gaussian",
                  sigma=0.002, enforce_trip_miles=True, max_rounds=20, seed=None, verbose=True):
    """
    Place each pickup/dropoff uniformly inside its tract polygon, or its community area
    polygon when the tract is unknown. Pass tract_geoms={} to sample every point within
    its community area. Optionally re-draws trips whose straight-line distance would
    exceed trip_miles.
    """
    rng = np.random.default_rng(seed)
    area_geoms = area_geoms or {}
    out = df.copy()
    orig = {s: df[[f"{s}_centroid_latitude", f"{s}_centroid_longitude"]].copy() for s in sides}

    for s in sides:
        t, a = _fill(out, orig, out.index, s, tract_geoms, area_geoms, rng, fallback, sigma)
        if verbose:
            print(f"  {s}: {t:.1%} in tract, {a:.1%} in community area, {1 - t - a:.1%} fallback")

    if enforce_trip_miles and set(sides) == {"pickup", "dropoff"} and "trip_miles" in out:
        bad, r = out.index[:0], -1
        for r in range(max_rounds):
            d = _haversine_miles(out["pickup_centroid_latitude"], out["pickup_centroid_longitude"],
                                 out["dropoff_centroid_latitude"], out["dropoff_centroid_longitude"])
            bad = out.index[((out["trip_miles"] > 0) & (d > out["trip_miles"])).fillna(False)]
            if len(bad) == 0:
                break
            for s in sides:
                _fill(out, orig, bad, s, tract_geoms, area_geoms, rng, fallback, sigma)
        if verbose:
            print(f"  distance check: {len(bad):,} trips still exceed trip_miles after {r + 1} rounds")

    for s in sides:
        _rebuild_location(out, s)
    return out

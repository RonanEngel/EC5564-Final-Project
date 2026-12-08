"""
price_gmm.py - conditional GMM price model for Chicago rideshare trips.

Model
    P(log price | pickup lat/lon, dropoff lat/lon, distance, time of day [, weekend])

    One joint Gaussian mixture is fit over [features, log price]. Conditioning each
    full-covariance component on the features gives, in closed form, a mixture of
    Gaussians over log price (a mixture of lognormals over price) for any trip.

Typical use
    from price_gmm import *

    train, test = split_by_date(noisy)                    # noisy = polygon-noised trips
    results, models = select_k(train, ks=(25, 50, 100, 200))
    model = models[results.loc[0, "k"]]

    baseline = LogLinearBaseline().fit(train)
    print(pd.DataFrame([evaluate(model, test), evaluate(baseline, test)]))

    out = best_pickup(model, pickup=(41.8789, -87.6359), dropoff=(41.9742, -87.9073),
                      when="2023-06-02 17:10", radius_m=500, window_min=30)
    print(out["summary"])
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, ndtr
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

EARTH_R_MI = 3958.8
M_PER_DEG_LAT = 111_320.0
FEATURES = ["pu_lat", "pu_lon", "do_lat", "do_lon", "log_dist", "hour_sin", "hour_cos"]


# ----------------------------------------------------------------------------- features

def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return EARTH_R_MI * 2 * np.arcsin(np.sqrt(a))


def make_features(pu_lat, pu_lon, do_lat, do_lon, timestamps):
    """Return the (n, 7) feature matrix (columns = FEATURES) and an (n,) weekend flag."""
    pu_lat, pu_lon, do_lat, do_lon = (np.asarray(a, float) for a in (pu_lat, pu_lon, do_lat, do_lon))
    ts = pd.DatetimeIndex(timestamps)
    hour = ts.hour.to_numpy(float) + ts.minute.to_numpy(float) / 60.0
    ang = 2 * np.pi * hour / 24.0
    dist = haversine_miles(pu_lat, pu_lon, do_lat, do_lon)
    X = np.column_stack([pu_lat, pu_lon, do_lat, do_lon,
                         np.log(dist + 0.1), np.sin(ang), np.cos(ang)])
    weekend = ts.dayofweek.to_numpy() >= 5
    return X, weekend


def features_from_df(df, timestamps=None):
    return make_features(df["pickup_centroid_latitude"], df["pickup_centroid_longitude"],
                         df["dropoff_centroid_latitude"], df["dropoff_centroid_longitude"],
                         df["trip_start_timestamp"] if timestamps is None else timestamps)


def trip_price(df, include_charges=False):
    """What the rider pays before tip: fare, optionally plus additional charges."""
    p = df["fare"].astype(float)
    if include_charges:
        p = p + df["additional_charges"].astype(float).fillna(0)
    return p.to_numpy()


# ------------------------------------------------------------------ gaussian conditioning

def _condition(gmm, d):
    """Precompute, per component, everything needed for p(x) and p(y | x)."""
    mu, S = gmm.means_, gmm.covariances_
    mu_x, mu_y = mu[:, :d], mu[:, d]
    Sxx, Sxy, Syy = S[:, :d, :d], S[:, :d, d], S[:, d, d]
    A = np.linalg.solve(Sxx, Sxy[..., None])[..., 0]          # Sxx^-1 Sxy, shape (K, d)
    var = Syy - np.einsum("kd,kd->k", A, Sxy)                  # conditional variance of y
    L = np.linalg.cholesky(Sxx)
    return {
        "d": d,
        "log_w": np.log(gmm.weights_),
        "mu_x": mu_x,
        "A": A,
        "b": mu_y - np.einsum("kd,kd->k", mu_x, A),            # cond. mean = b + x @ A
        "sd": np.sqrt(np.maximum(var, 1e-12)),
        "L": L,
        "logdet": 2 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1),
    }


def _component_logw(part, Zx):
    """log pi_k + log N(x; mu_x_k, Sxx_k) for every row and component, shape (n, K)."""
    n, d = Zx.shape
    K = len(part["log_w"])
    out = np.empty((n, K))
    const = d * np.log(2 * np.pi)
    for k in range(K):
        sol = solve_triangular(part["L"][k], (Zx - part["mu_x"][k]).T, lower=True)
        out[:, k] = part["log_w"][k] - 0.5 * (const + part["logdet"][k] + (sol ** 2).sum(0))
    return out


# ----------------------------------------------------------------------------- the model

class PriceGMM:
    """
    Conditional GMM for P(log price | features).

    by_weekend      fit separate mixtures for weekdays and weekends
    include_charges price = fare + additional_charges (airport fees etc.) instead of fare
    price_jitter    uniform dequantization of rounded fares (+/- this many dollars) during
                    fitting; half the dataset's rounding step, 0 if fares aren't rounded
    time_jitter_min uniform dequantization of 15-minute rounded timestamps (+/- minutes)
    """

    def __init__(self, n_components=100, by_weekend=True, include_charges=False,
                 price_jitter=1.25, time_jitter_min=7.5, sample_size=300_000,
                 max_iter=200, tol=1e-3, reg_covar=1e-4, seed=0):
        self.n_components = n_components
        self.by_weekend = by_weekend
        self.include_charges = include_charges
        self.price_jitter = price_jitter
        self.time_jitter_min = time_jitter_min
        self.sample_size = sample_size
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.seed = seed

    # ---- fitting
    def fit(self, df):
        rng = np.random.default_rng(self.seed)

        ts = pd.DatetimeIndex(df["trip_start_timestamp"])
        if self.time_jitter_min:
            j = self.time_jitter_min
            ts = ts + pd.to_timedelta(rng.uniform(-j, j, len(ts)), unit="min")
        X, weekend = features_from_df(df, timestamps=ts)

        raw = trip_price(df, self.include_charges)
        ok = np.isfinite(X).all(1) & np.isfinite(raw) & (raw > 0)
        price = raw + (rng.uniform(-self.price_jitter, self.price_jitter, len(raw))
                       if self.price_jitter else 0.0)
        y = np.log(np.clip(price, 0.5, None))
        X, y, weekend = X[ok], y[ok], weekend[ok]

        self.x_mu_, self.x_sd_ = X.mean(0), X.std(0)
        self.y_mu_, self.y_sd_ = y.mean(), y.std()

        groups = [False, True] if self.by_weekend else [None]
        self.parts_ = {}
        for g in groups:
            m = np.ones(len(X), bool) if g is None else (weekend == g)
            if m.sum() < 20 * self.n_components:
                label = {None: "", False: "weekday ", True: "weekend "}[g]
                raise ValueError(f"only {m.sum():,} {label}trips to fit {self.n_components} "
                                 f"components; lower n_components or set by_weekend=False")
            self.parts_[g] = self._fit_part(X[m], y[m], rng)
        return self

    def _fit_part(self, X, y, rng):
        Zx = (X - self.x_mu_) / self.x_sd_
        zy = (y - self.y_mu_) / self.y_sd_
        Z = np.column_stack([Zx, zy])
        if self.sample_size and len(Z) > self.sample_size:
            Z = Z[rng.choice(len(Z), self.sample_size, replace=False)]

        gmm = GaussianMixture(self.n_components, covariance_type="full",
                              reg_covar=self.reg_covar, max_iter=self.max_iter, tol=self.tol,
                              init_params="k-means++", random_state=self.seed).fit(Z)
        part = _condition(gmm, d=Zx.shape[1])
        part["gmm"] = gmm
        # 1st percentile of training log p(x): below this a query is outside the data
        part["logpx_floor"] = np.quantile(logsumexp(_component_logw(part, Z[:, :-1]), axis=1), 0.01)
        return part

    # ---- conditional mixture per row
    def _mix(self, X, weekend):
        """Per-row mixture over log price: log weights, means, sds (n, K), log p(x), floor."""
        n, K = len(X), self.n_components
        logW, M, S = np.empty((n, K)), np.empty((n, K)), np.empty((n, K))
        lpx, floor = np.empty(n), np.empty(n)
        Zx = (X - self.x_mu_) / self.x_sd_
        for g, part in self.parts_.items():
            m = np.ones(n, bool) if g is None else (weekend == g)
            if not m.any():
                continue
            lw = _component_logw(part, Zx[m])
            lp = logsumexp(lw, axis=1)
            logW[m] = lw - lp[:, None]
            M[m] = (part["b"] + Zx[m] @ part["A"].T) * self.y_sd_ + self.y_mu_
            S[m] = part["sd"] * self.y_sd_
            lpx[m], floor[m] = lp, part["logpx_floor"]
        return logW, M, S, lpx, floor

    def _chunked(self, fn, X, weekend, *extra, chunk=20_000):
        outs = [fn(*self._mix(X[i:i + chunk], weekend[i:i + chunk]), *(e[i:i + chunk] for e in extra))
                for i in range(0, len(X), chunk)]
        return np.concatenate(outs) if outs else np.empty(0)

    # ---- public prediction API (same signatures as LogLinearBaseline)
    def cond_loglik(self, X, weekend, log_price):
        """log p(log price | x) per row."""
        def f(logW, M, S, lpx, fl, ly):
            return logsumexp(logW + norm.logpdf(ly[:, None], M, S), axis=1)
        return self._chunked(f, X, weekend, np.asarray(log_price, float))

    def mean(self, X, weekend):
        """E[price | x] (mixture of lognormals)."""
        def f(logW, M, S, lpx, fl):
            return np.exp(logsumexp(logW + M + S ** 2 / 2, axis=1))
        return self._chunked(f, X, weekend)

    def quantiles(self, X, weekend, qs=(0.5,), iters=40):
        """Price quantiles, shape (n, len(qs)), by bisection on the mixture CDF."""
        def f(logW, M, S, lpx, fl):
            W = np.exp(logW)
            out = []
            for q in qs:
                lo, hi = (M - 8 * S).min(1), (M + 8 * S).max(1)
                for _ in range(iters):
                    mid = (lo + hi) / 2
                    below = (W * ndtr((mid[:, None] - M) / S)).sum(1) < q
                    lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
                out.append(np.exp((lo + hi) / 2))
            return np.column_stack(out)
        return self._chunked(f, X, weekend)

    def in_support(self, X, weekend):
        """True where the inputs look like real training trips (not the lake, not O'Hare->nowhere)."""
        return self._chunked(lambda logW, M, S, lpx, fl: lpx >= fl, X, weekend)

    def predict(self, df, qs=(0.1, 0.5, 0.9)):
        """DataFrame of predicted mean price, quantiles and support flag for each trip in df."""
        X, wk = features_from_df(df)
        ok = np.isfinite(X).all(1)
        qcols = [f"q{int(round(q * 100))}" for q in qs]
        out = pd.DataFrame(np.nan, index=df.index, columns=["mean"] + qcols)
        out["in_support"] = False
        if ok.any():
            out.loc[ok, "mean"] = self.mean(X[ok], wk[ok])
            out.loc[ok, qcols] = self.quantiles(X[ok], wk[ok], qs)
            out.loc[ok, "in_support"] = self.in_support(X[ok], wk[ok])
        return out


# ----------------------------------------------------------------------------- baseline

class LogLinearBaseline:
    """log price ~ log distance (+ squared) + hour of day, with weekend shifts. Least squares."""

    def __init__(self, include_charges=False):
        self.include_charges = include_charges

    @staticmethod
    def _design(X, weekend):
        wk, ld = weekend.astype(float), X[:, 4]
        return np.column_stack([np.ones(len(X)), ld, ld ** 2, X[:, 5], X[:, 6],
                                wk, wk * X[:, 5], wk * X[:, 6]])

    def fit(self, df):
        X, wk = features_from_df(df)
        p = trip_price(df, self.include_charges)
        ok = np.isfinite(X).all(1) & np.isfinite(p) & (p > 0)
        D, y = self._design(X[ok], wk[ok]), np.log(p[ok])
        self.beta_, *_ = np.linalg.lstsq(D, y, rcond=None)
        self.sd_ = (y - D @ self.beta_).std()
        return self

    def _mu(self, X, weekend):
        return self._design(X, weekend) @ self.beta_

    def cond_loglik(self, X, weekend, log_price):
        return norm.logpdf(log_price, self._mu(X, weekend), self.sd_)

    def mean(self, X, weekend):
        return np.exp(self._mu(X, weekend) + self.sd_ ** 2 / 2)

    def quantiles(self, X, weekend, qs=(0.5,)):
        return np.exp(self._mu(X, weekend)[:, None] + self.sd_ * norm.ppf(np.asarray(qs)))


# ----------------------------------------------------------------------- split & evaluate

def split_by_date(df, test_frac=0.25, seed=0, date_col="date"):
    """Hold out whole days, drawing weekday and weekend test days separately."""
    rng = np.random.default_rng(seed)
    dates = pd.Series(pd.to_datetime(df[date_col].unique()))
    test = []
    for _, grp in dates.groupby(dates.dt.dayofweek >= 5):
        if len(grp) < 2:
            continue                                   # keep a lone day for training
        n = min(max(1, int(round(len(grp) * test_frac))), len(grp) - 1)
        test += list(rng.choice(grp.to_numpy(), n, replace=False))
    is_test = pd.to_datetime(df[date_col]).isin(test)
    print("test dates:", sorted(pd.to_datetime(test).strftime("%Y-%m-%d")))
    return df[~is_test], df[is_test]


def evaluate(model, df, price_jitter=1.25, max_rows=200_000, seed=0):
    """
    loglik       mean log p(log price | x) on dequantized test prices (higher is better)
    mae          mean absolute error of the predicted median price, dollars
    median_ape   median absolute percentage error of the predicted median
    coverage_80  share of trips inside the predicted 10-90% interval (ideal: 0.80)
    """
    rng = np.random.default_rng(seed)
    if len(df) > max_rows:
        df = df.iloc[rng.choice(len(df), max_rows, replace=False)]
    X, wk = features_from_df(df)
    price = trip_price(df, model.include_charges)
    ok = np.isfinite(X).all(1) & np.isfinite(price) & (price > 0)
    X, wk, price = X[ok], wk[ok], price[ok]

    pj = price + (rng.uniform(-price_jitter, price_jitter, len(price)) if price_jitter else 0.0)
    ll = model.cond_loglik(X, wk, np.log(np.clip(pj, 0.5, None))).mean()
    q = model.quantiles(X, wk, (0.1, 0.5, 0.9))
    err = np.abs(q[:, 1] - price)
    return {
        "model": type(model).__name__ + (f"(k={model.n_components})" if hasattr(model, "n_components") else ""),
        "n": len(price),
        "loglik": ll,
        "mae": err.mean(),
        "median_ape": np.median(err / price),
        "coverage_80": ((price >= q[:, 0]) & (price <= q[:, 2])).mean(),
    }


MODEL_COLS = ["pickup_centroid_latitude", "pickup_centroid_longitude",
              "dropoff_centroid_latitude", "dropoff_centroid_longitude",
              "trip_start_timestamp", "date", "fare", "additional_charges"]


def _fit_k(k, df, seed, kw):
    import time
    t = time.perf_counter()
    m = PriceGMM(n_components=k, seed=seed, **kw).fit(df)
    m.fit_seconds_ = time.perf_counter() - t
    return m


def select_k(df_train, ks=(25, 50, 100, 200), val_frac=0.2, n_jobs=-1, val_rows=50_000,
             seed=0, **model_kw):
    """
    Pick the number of components by conditional log-likelihood of price on a validation
    split. (Joint BIC would mostly reward modeling where trips happen, not what they cost.)
    Returns (results sorted best-first, {k: fitted model}).
    """
    df_train = df_train[[c for c in MODEL_COLS if c in df_train.columns]]   # small copies per worker
    rng = np.random.default_rng(seed)
    is_val = rng.random(len(df_train)) < val_frac
    fit_df, val_df = df_train[~is_val], df_train[is_val]

    try:
        from joblib import parallel_config as _pcfg
    except ImportError:                                  # joblib < 1.3
        from joblib import parallel_backend as _pcfg
    with _pcfg(backend="loky", inner_max_num_threads=1):  # one BLAS thread per worker
        models = Parallel(n_jobs=n_jobs)(delayed(_fit_k)(k, fit_df, seed, model_kw) for k in ks)

    rows = []
    for k, m in zip(ks, models):
        gmms = [p["gmm"] for p in m.parts_.values()]
        rows.append({"k": k, **evaluate(m, val_df, max_rows=val_rows),
                     "fit_min": m.fit_seconds_ / 60,
                     "n_iter": max(g.n_iter_ for g in gmms),
                     "converged": all(g.converged_ for g in gmms)})
    results = pd.DataFrame(rows).sort_values("loglik", ascending=False).reset_index(drop=True)
    return results, dict(zip(ks, models))


# ----------------------------------------------------------------------- pickup optimizer

def best_pickup(model, pickup, dropoff, when, radius_m=400, window_min=30, step_m=50,
                step_min=15, objective="median", walk_cost_per_km=0.0, wait_cost_per_min=0.0,
                valid_area=None, require_support=True):
    """
    Search pickup points within radius_m of `pickup` and start times within window_min of
    `when` for the lowest predicted price to `dropoff`.

    pickup, dropoff     (lat, lon)
    objective           "median", "mean", or a quantile in (0, 1), e.g. 0.75 for a
                        cautious "price you'd rarely exceed"
    walk_cost_per_km,   optional penalties added to the price, in dollars, so the search
    wait_cost_per_min   doesn't trade a long walk or wait for a few cents
    valid_area          optional shapely geometry (e.g. union of tract polygons) that
                        candidates must fall inside, to keep them out of the lake
    require_support     drop candidates unlike any training trip (model would be guessing)
    """
    lat0, lon0 = pickup
    half = np.arange(0, radius_m + 1e-9, step_m)
    offs = np.concatenate([-half[:0:-1], half])                 # symmetric, includes 0
    dx, dy = (a.ravel() for a in np.meshgrid(offs, offs))
    keep = dx ** 2 + dy ** 2 <= radius_m ** 2 + 1e-9
    dx, dy = dx[keep], dy[keep]
    lat = lat0 + dy / M_PER_DEG_LAT
    lon = lon0 + dx / (M_PER_DEG_LAT * np.cos(np.radians(lat0)))
    walk = np.hypot(dx, dy)

    if valid_area is not None:
        import shapely
        inside = shapely.contains_xy(valid_area, lon, lat) | (walk == 0)
        lat, lon, walk = lat[inside], lon[inside], walk[inside]

    waits = np.arange(0, window_min + 1e-9, step_min)
    times = pd.Timestamp(when) + pd.to_timedelta(waits, unit="min")
    P, T = len(lat), len(times)
    cand = pd.DataFrame({
        "lat": np.repeat(lat, T),
        "lon": np.repeat(lon, T),
        "walk_m": np.repeat(walk, T),
        "time": np.tile(times.to_numpy(), P),
        "wait_min": np.tile(waits, P),
    })

    X, wk = make_features(cand["lat"], cand["lon"], np.full(len(cand), dropoff[0]),
                          np.full(len(cand), dropoff[1]), cand["time"])
    if objective == "mean":
        cand["price"] = model.mean(X, wk)
    else:
        q = 0.5 if objective == "median" else float(objective)
        cand["price"] = model.quantiles(X, wk, (q,))[:, 0]
    cand["cost"] = (cand["price"] + walk_cost_per_km * cand["walk_m"] / 1000
                    + wait_cost_per_min * cand["wait_min"])

    is_req = (cand["walk_m"] == 0) & (cand["wait_min"] == 0)
    if require_support and hasattr(model, "in_support"):
        cand = cand[model.in_support(X, wk) | is_req]

    cand = cand.sort_values("cost").reset_index(drop=True)
    requested = cand[(cand["walk_m"] == 0) & (cand["wait_min"] == 0)].iloc[0]
    best = cand.iloc[0]
    cols = ["lat", "lon", "time", "walk_m", "wait_min", "price", "cost"]
    summary = pd.DataFrame([requested[cols], best[cols]], index=["requested", "best"])
    return {
        "best": best,
        "requested": requested,
        "savings": requested["price"] - best["price"],
        "summary": summary,
        "candidates": cand,
    }

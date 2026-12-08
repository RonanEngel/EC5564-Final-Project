"""
ml_models.py - random forest and MLP price models, drop-in alternatives to PriceGMM.

Both are classifiers over price bins. Chicago fares are rounded to $2.50, so each fare
level is a natural class ($2.50, $5.00, ...); the rare very high fares share a few wider
bins. The predicted class probabilities are a full distribution P(price | trip), so these
models work with the same evaluate() and best_pickup() as PriceGMM, and their scores are
directly comparable.

Features are the same as PriceGMM's (pickup/dropoff lat/lon, log straight-line distance,
hour of day as sin/cos) plus a weekend flag, so the comparison is about the model, not
the inputs.

Usage, after run_variants() from variants.py:
    from ml_models import fit_ml_models
    ml_results, ml_models = fit_ml_models(variants, test_dates)
    all_results = pd.concat([results, ml_results], ignore_index=True)
    print(summarize(all_results, "common"))

    # location-encoded MLP only:
    ml_results, ml_models = fit_ml_models(variants, test_dates, model_types=("locmlp",),
                                          locmlp_kw={"areas": areas})
"""

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from price_gmm import evaluate, features_from_df, trip_price


# ----------------------------------------------------------------------------- price bins

def price_bin_edges(price, step=2.5, fine_quantile=0.98, n_coarse=6):
    """
    Bin edges in dollars: one bin per fare level (centered on multiples of `step`) up to
    the fine_quantile of prices, then n_coarse geometric bins up to the maximum price.
    """
    top = np.quantile(price, fine_quantile)
    fine = np.arange(step / 2, top + step, step)               # 1.25, 3.75, 6.25, ...
    hi = max(price.max(), fine[-1]) * 1.01
    coarse = np.geomspace(fine[-1], hi, n_coarse + 1)[1:]
    return np.concatenate([[0.5], fine, coarse])


class BinnedPriceModel:
    """Shared logic: bins, training, and the PriceGMM-style prediction interface."""

    def __init__(self, include_charges=False, sample_size=200_000, step=2.5,
                 min_class_count=10, smoothing=1e-3, seed=0):
        self.include_charges = include_charges
        self.sample_size = sample_size
        self.step = step
        self.min_class_count = min_class_count
        self.smoothing = smoothing          # mix in the class prior so no bin gets probability 0
        self.seed = seed

    # ---- to be provided by subclasses
    def _make_estimator(self):
        raise NotImplementedError

    # ---- helpers
    @staticmethod
    def _inputs(X, weekend):
        return np.column_stack([X, np.asarray(weekend, float)])

    def _bin(self, price):
        b = np.searchsorted(self.edges_, price, side="right") - 1
        return np.clip(b, 0, len(self.mids_) - 1)

    # ---- fitting
    def fit(self, df):
        t = time.perf_counter()
        X, wk = features_from_df(df)
        price = trip_price(df, self.include_charges)
        ok = np.isfinite(X).all(1) & np.isfinite(price) & (price > 0)
        X, wk, price = X[ok], wk[ok], np.clip(price[ok], 0.5, None)

        rng = np.random.default_rng(self.seed)
        if self.sample_size and len(X) > self.sample_size:
            idx = rng.choice(len(X), self.sample_size, replace=False)
            X, wk, price = X[idx], wk[idx], price[idx]

        self.edges_ = price_bin_edges(price, self.step)
        lo, hi = self.edges_[:-1], self.edges_[1:]
        self.mids_ = np.where(hi - lo <= self.step + 1e-9, (lo + hi) / 2, np.sqrt(lo * hi))
        self.log_widths_ = np.log(hi) - np.log(lo)
        B = len(self.mids_)

        y = self._bin(price)
        counts = np.bincount(y, minlength=B)
        self.prior_ = (counts + 1) / (counts.sum() + B)

        # classes with very few trips are trained as their nearest well-populated bin
        good = np.flatnonzero(counts >= self.min_class_count)
        nearest = good[np.abs(good[None, :] - np.arange(B)[:, None]).argmin(1)]
        self.est_ = self._make_estimator().fit(self._inputs(X, wk), nearest[y])
        self.fit_seconds_ = time.perf_counter() - t
        return self

    # ---- prediction interface (matches PriceGMM / LogLinearBaseline)
    def proba(self, X, weekend, chunk=50_000):
        """P(price bin | trip), shape (n, n_bins)."""
        F = self._inputs(X, weekend)
        out = np.zeros((len(F), len(self.mids_)))
        cls = self.est_.classes_
        for i in range(0, len(F), chunk):
            out[i:i + chunk][:, cls] = self.est_.predict_proba(F[i:i + chunk])
        return (1 - self.smoothing) * out + self.smoothing * self.prior_

    def cond_loglik(self, X, weekend, log_price):
        """log density of log price, treating each bin as uniform in log space."""
        P = self.proba(X, weekend)
        b = self._bin(np.exp(np.asarray(log_price, float)))
        return np.log(P[np.arange(len(P)), b]) - np.log(self.log_widths_[b])

    def mean(self, X, weekend):
        return self.proba(X, weekend) @ self.mids_

    def quantiles(self, X, weekend, qs=(0.5,)):
        """Price quantiles, interpolating linearly inside the bin where the CDF crosses q."""
        P = self.proba(X, weekend)
        cdf = np.cumsum(P, axis=1)
        rows = np.arange(len(P))
        out = []
        for q in qs:
            b = np.minimum((cdf < q).sum(1), P.shape[1] - 1)
            prev = np.where(b > 0, cdf[rows, np.maximum(b - 1, 0)], 0.0)
            frac = np.clip((q - prev) / P[rows, b], 0, 1)
            out.append(self.edges_[b] + frac * (self.edges_[b + 1] - self.edges_[b]))
        return np.column_stack(out)


# ----------------------------------------------------------------------------- models

class RFPriceModel(BinnedPriceModel):
    """
    Random forest over price bins.
    min_samples_leaf keeps leaves large enough for stable class probabilities (and keeps
    memory down: every leaf stores a probability for every bin).
    """

    def __init__(self, n_estimators=100, min_samples_leaf=100, max_features=0.5,
                 max_samples=0.5, n_jobs=-1, **kw):
        super().__init__(**kw)
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_samples = max_samples
        self.n_jobs = n_jobs

    def _make_estimator(self):
        return RandomForestClassifier(n_estimators=self.n_estimators,
                                      min_samples_leaf=self.min_samples_leaf,
                                      max_features=self.max_features,
                                      max_samples=self.max_samples,
                                      n_jobs=self.n_jobs, random_state=self.seed)


class MLPPriceModel(BinnedPriceModel):
    """
    Multilayer perceptron with a softmax over price bins (standardized inputs).
    Architecture: 8 inputs -> hidden layers -> one output per price bin.
    Early stopping holds out 10% of the training sample and stops when it stops improving.
    """

    def __init__(self, hidden=(128, 128, 64), alpha=1e-4, batch_size=1024, lr=1e-3,
                 max_iter=60, **kw):
        super().__init__(**kw)
        self.hidden = hidden
        self.alpha = alpha
        self.batch_size = batch_size
        self.lr = lr
        self.max_iter = max_iter

    def _make_estimator(self):
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                          batch_size=self.batch_size, learning_rate_init=self.lr,
                          max_iter=self.max_iter, early_stopping=True,
                          validation_fraction=0.1, n_iter_no_change=5,
                          random_state=self.seed))


CHICAGO_BOX = (np.array([41.64, -87.94]), np.array([42.03, -87.52]))   # (lat, lon) lo, hi


class LocationMLP(MLPPriceModel):
    """
    MLP with an explicit location encoding, so it can learn sharp spatial price patterns
    that a plain MLP on raw lat/lon smooths over.

    Inputs (all computed from coordinates, so they respect whatever noise was applied):
      - the 8 base features (coordinates, log distance, hour sin/cos, weekend)
      - Fourier features of pickup and dropoff lat/lon at n_freqs scales
        (periods from the whole city down to ~1 km)
      - optional one-hot pickup and dropoff community area, looked up from the
        coordinates in the `areas` polygons
    """

    def __init__(self, n_freqs=6, areas=None, hidden=(256, 128, 64), **kw):
        super().__init__(hidden=hidden, **kw)
        self.n_freqs = n_freqs
        self.areas = areas

    def _area_onehot(self, lat, lon):
        import shapely
        keys = sorted(self.areas)
        out = np.zeros((len(lat), len(keys)), dtype=np.float32)
        ok = np.isfinite(lat) & np.isfinite(lon)
        for j, k in enumerate(keys):
            out[ok, j] = shapely.contains_xy(self.areas[k], lon[ok], lat[ok])
        return out

    def _inputs(self, X, weekend):
        parts = [BinnedPriceModel._inputs(X, weekend)]
        lo, hi = CHICAGO_BOX
        lat_u = ((X[:, [0, 2]] - lo[0]) / (hi[0] - lo[0])) * 2 - 1
        lon_u = ((X[:, [1, 3]] - lo[1]) / (hi[1] - lo[1])) * 2 - 1
        u = np.column_stack([lat_u, lon_u])                      # (n, 4) in about [-1, 1]
        ang = np.pi * u[:, :, None] * (2.0 ** np.arange(self.n_freqs))[None, None, :]
        parts += [np.sin(ang).reshape(len(X), -1), np.cos(ang).reshape(len(X), -1)]
        if self.areas:
            parts += [self._area_onehot(X[:, 0], X[:, 1]), self._area_onehot(X[:, 2], X[:, 3])]
        return np.column_stack(parts)


# ----------------------------------------------------------------------------- run on variants

def fit_ml_models(variants, test_dates, names=None, model_types=("rf", "mlp"),
                  rf_kw=None, mlp_kw=None, locmlp_kw=None, seed=0):
    """
    Fit a random forest and an MLP on each variant's training days and score them the
    same way run_variants() scores the GMM, so the result rows can be concatenated.
    """
    names = list(names or variants)
    test_dates = pd.to_datetime(pd.Index(test_dates))
    splits = {}
    for n in names:
        is_test = pd.to_datetime(variants[n]["date"]).isin(test_dates)
        splits[n] = (variants[n][~is_test], variants[n][is_test])

    common = None                    # same definition as run_variants (over all variants)
    for n in variants:
        v = variants[n]
        te = v[pd.to_datetime(v["date"]).isin(test_dates)]
        idx = te.index[te[["pickup_centroid_latitude", "dropoff_centroid_latitude"]].notna().all(1)]
        common = idx if common is None else common.intersection(idx)

    makers = {
        "rf": ("RandomForest", lambda: RFPriceModel(seed=seed, **(rf_kw or {}))),
        "mlp": ("MLP", lambda: MLPPriceModel(seed=seed, **(mlp_kw or {}))),
        "locmlp": ("LocationMLP", lambda: LocationMLP(seed=seed, **(locmlp_kw or {}))),
    }
    rows, models = [], {}
    for n in names:
        train, test = splits[n]
        trips, noise = n.split("_", 1)
        for mt in model_types:
            label, make = makers[mt]
            print(f"fitting {label} on {n} ...", end=" ", flush=True)
            m = make().fit(train)
            print(f"{m.fit_seconds_ / 60:.1f} min")
            models[(n, mt)] = m
            for eval_set, data in (("own_test", test), ("common", test.loc[common])):
                r = evaluate(m, data, seed=seed)
                rows.append({"variant": n, "trips": trips, "noise": noise, "model": label,
                             "eval_set": eval_set,
                             **{c: r[c] for c in ("n", "loglik", "mae", "median_ape", "coverage_80")},
                             "fit_min": m.fit_seconds_ / 60})
    return pd.DataFrame(rows), models


# ----------------------------------------------------------------------------- PyTorch (GPU) MLP

class TorchMLPClassifier:
    """
    Small scikit-learn-style MLP classifier in PyTorch (fit / predict_proba / classes_).
    Trains on the GPU when one is available, standardizes inputs itself, and keeps the
    weights from the epoch with the lowest validation loss.
    """

    def __init__(self, hidden=(512, 256, 128), dropout=0.1, weight_decay=1e-4, lr=2e-3,
                 batch_size=4096, max_epochs=40, patience=4, val_fraction=0.05,
                 device=None, seed=0, verbose=True):
        self.hidden = hidden
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.device = device
        self.seed = seed
        self.verbose = verbose

    def _build(self, n_in, n_out):
        import torch.nn as nn
        layers, d = [], n_in
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(self.dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        return nn.Sequential(*layers)

    def _score(self, Xv, yv, batch=65536):
        import torch
        import torch.nn.functional as Fnn
        self.net_.eval()
        loss, correct = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(Xv), batch):
                logits = self.net_(Xv[i:i + batch])
                loss += Fnn.cross_entropy(logits, yv[i:i + batch], reduction="sum").item()
                correct += (logits.argmax(1) == yv[i:i + batch]).sum().item()
        return loss / len(Xv), correct / len(Xv)

    def fit(self, X, y):
        import torch
        import torch.nn.functional as Fnn

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        dev = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.device_ = str(dev)
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        X = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y).astype(np.int64)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0) + 1e-6
        Xs = ((X - self.mu_) / self.sd_).astype(np.float32)
        del X

        perm = rng.permutation(len(Xs))
        n_val = max(1, int(len(Xs) * self.val_fraction))
        Xt = torch.from_numpy(Xs).to(dev)                      # whole training set on the GPU
        yt = torch.from_numpy(yi).to(dev)
        va = torch.from_numpy(perm[:n_val]).to(dev)
        tr = torch.from_numpy(perm[n_val:]).to(dev)
        Xv, yv = Xt[va], yt[va]

        self.net_ = self._build(Xs.shape[1], len(self.classes_)).to(dev)
        self.n_params_ = sum(p.numel() for p in self.net_.parameters())
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = int(np.ceil(len(tr) / self.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr,
                                                    total_steps=steps * self.max_epochs)
        if self.verbose:
            print(f"device {self.device_}: {Xs.shape[1]} inputs -> {self.hidden} -> "
                  f"{len(self.classes_)} classes, {self.n_params_:,} weights, "
                  f"{len(tr):,} train / {n_val:,} val trips")

        best, best_state, bad = np.inf, None, 0
        self.history_ = []
        t0 = time.perf_counter()
        for epoch in range(self.max_epochs):
            self.net_.train()
            order = tr[torch.randperm(len(tr), device=dev)]
            total = torch.zeros((), device=dev)
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                if len(b) < 2:                                 # BatchNorm needs 2+ rows
                    continue
                loss = Fnn.cross_entropy(self.net_(Xt[b]), yt[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                total += loss.detach() * len(b)

            train_loss = (total / len(tr)).item()
            val_loss, val_acc = self._score(Xv, yv)
            self.history_.append({"epoch": epoch + 1, "train_loss": train_loss,
                                  "val_loss": val_loss, "val_acc": val_acc})
            if self.verbose:
                print(f"epoch {epoch + 1:3d}   train {train_loss:.4f}   val {val_loss:.4f}   "
                      f"acc {val_acc:.3f}   ({time.perf_counter() - t0:.0f}s)")
            if val_loss < best - 1e-4:
                best, bad = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break

        self.net_.load_state_dict(best_state)
        self.net_.eval()
        self.n_epochs_ = len(self.history_)
        return self

    def predict_proba(self, X, batch=65536):
        import torch
        dev = torch.device(self.device_)
        Xs = ((np.asarray(X, dtype=np.float32) - self.mu_) / self.sd_).astype(np.float32)
        out = []
        self.net_.eval()
        with torch.no_grad():
            for i in range(0, len(Xs), batch):
                xb = torch.from_numpy(np.ascontiguousarray(Xs[i:i + batch])).to(dev)
                out.append(torch.softmax(self.net_(xb), dim=1).float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)


class TorchLocationMLP(LocationMLP):
    """
    Same inputs and price bins as LocationMLP (coordinates, distance, time, Fourier
    features, community areas), with a PyTorch network trained on the GPU.
    By default it trains on every training trip (sample_size=None).
    """

    def __init__(self, hidden=(512, 256, 128), dropout=0.1, weight_decay=1e-4, lr=2e-3,
                 batch_size=4096, max_epochs=40, patience=4, device=None, verbose=True,
                 sample_size=None, **kw):
        super().__init__(hidden=hidden, batch_size=batch_size, lr=lr,
                         sample_size=sample_size, **kw)
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.device = device
        self.verbose = verbose

    def _inputs(self, X, weekend):
        return super()._inputs(X, weekend).astype(np.float32)   # halves memory for millions of rows

    def _make_estimator(self):
        return TorchMLPClassifier(hidden=self.hidden, dropout=self.dropout,
                                  weight_decay=self.weight_decay, lr=self.lr,
                                  batch_size=self.batch_size, max_epochs=self.max_epochs,
                                  patience=self.patience, device=self.device,
                                  seed=self.seed, verbose=self.verbose)

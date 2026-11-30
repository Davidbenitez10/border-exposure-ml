"""
Stage 3b - MACHINE LEARNING: the two final models.

Both models are the same algorithm: a Random Forest and a Gradient Boosting regressor trained on the same
inputs, and the forecast is the AVERAGE of the two (the forest is stable, boosting is precise; their errors
partly cancel). Two more Gradient Boosting models give the 10th and 90th percentile -> an 80 % range.

  SENSOR MODEL           1 h ahead, 21 inputs (local data only: works even if the internet feeds fail).
                         Runs every hour and drives the sensor's sampling controller.
  EARLY-WARNING MODEL    3, 6, 12 and 24 h ahead, one model per horizon, 21 inputs + upwind monitors +
                         air-quality forecast + weather forecast. For health and planning warnings.

Each saved bundle holds: rf, gb, q10, q90 (range), calibrator (probability + alert cutoffs), the input list,
the event level, the training period, and for the sensor model a backup model (PM2.5 history only).
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit

from .config import EARLY_WARNING_HORIZONS, EVENT_LEVEL, MODELS, OUT, SEED, ensure
from .features import PM, wtb_table
from .probability import ARLogistic, Calibrator

GB_PARAMS = dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0)
RF_LEAF_GRID = [5, 10, 20]


def make_rf(leaf, seed=SEED):
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=leaf, max_features=0.5, n_jobs=-1, random_state=seed)


def make_gb(seed=SEED, **kw):
    return HistGradientBoostingRegressor(**GB_PARAMS, random_state=seed, **kw)


def choose_leaf(X, y, index, seed=SEED):
    """Random Forest leaf size with the lowest error on the last 30 days of the training period."""
    cal = index >= index.max() - np.timedelta64(30, "D")
    core = index < index.max() - np.timedelta64(30 * 24 + 1, "h")
    return min(RF_LEAF_GRID, key=lambda L: np.sqrt(np.mean(
        (make_rf(L, seed).fit(X[core], y[core]).predict(X[cal]) - y[cal]) ** 2)))


class Ensemble:
    """Random Forest + Gradient Boosting, averaged."""

    def __init__(self, leaf, seed=SEED):
        self.leaf, self.seed = leaf, seed
        self.rf, self.gb = make_rf(leaf, seed), make_gb(seed)

    def fit(self, X, y):
        self.rf.fit(X, y); self.gb.fit(X, y)
        return self

    def predict(self, X):
        return (self.rf.predict(X) + self.gb.predict(X)) / 2

    def honest_training_forecasts(self, X, y, n_inner=3):
        """Out-of-sample forecasts for the training period (inner time-ordered CV, 24 h gap); used to
        fit the probability calibration without peeking at the test data."""
        oof = np.full(len(X), np.nan)
        for a, b in TimeSeriesSplit(n_splits=n_inner, gap=24).split(X):
            oof[b] = (clone(self.rf).fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b]) +
                      clone(self.gb).fit(X.iloc[a], y.iloc[a]).predict(X.iloc[b])) / 2
        return oof


def train_bundle(F, feats, horizon, level=EVENT_LEVEL, backup=False, seed=SEED):
    """Train one forecasting bundle on every eligible row of F."""
    tr = F[F.eligible]
    X, y = tr[feats], tr.target_pm25
    leaf = choose_leaf(X, y, tr.index, seed)
    ens = Ensemble(leaf, seed)
    oof = ens.honest_training_forecasts(X, y)
    cal = Calibrator(level).fit(oof, tr.target_event.values, tr.pm25_now.values)
    ens.fit(X, y)
    q10 = make_gb(seed, loss="quantile", quantile=0.1).fit(X, y)
    q90 = make_gb(seed, loss="quantile", quantile=0.9).fit(X, y)
    b = dict(model=ens, q10=q10, q90=q90, calibrator=cal, features=list(feats), horizon_h=horizon,
             event_level=level, rf_leaf=leaf, training_hours=int(len(tr)),
             trained_on=f"{tr.timestamp_local.iloc[0]} .. {tr.timestamp_local.iloc[-1]}")
    if backup:
        b["backup"] = ARLogistic(PM, level, seed).fit(tr, tr.target_event.values, tr.pm25_now.values)
    return b


def train_sensor_model(years=(2024, 2025), out=None):
    """The 1-hour sensor model with its backup. Saved to models/sensor_model_1h.joblib."""
    F, feats = wtb_table(horizon=1, years=years)
    b = train_bundle(F, feats, 1, backup=True)
    b["name"] = "sensor_model_1h"
    out = out or os.path.join(ensure(MODELS), "sensor_model_1h.joblib")
    joblib.dump(b, out, compress=("xz", 6))   # xz: about a third smaller files
    return b, out


def train_early_warning_models(years=(2024, 2025), horizons=EARLY_WARNING_HORIZONS, upwind=True, out=None, name=None):
    """One bundle per horizon, saved together in models/early_warning_model.joblib.
    upwind=False trains the variant that runs on 2026 data (EPA has not published 2026 upwind data yet)."""
    bundles = {}
    for h in horizons:
        F, feats = wtb_table(horizon=h, years=years, early_warning=True, upwind=upwind)
        bundles[h] = train_bundle(F, feats, h)
        print(f"  early-warning {h:>2} h: {len(feats)} inputs, leaf {bundles[h]['rf_leaf']}", flush=True)
    name = name or ("early_warning_model" if upwind else "early_warning_model_no_upwind")
    out = out or os.path.join(ensure(MODELS), f"{name}.joblib")
    joblib.dump(dict(name=name, horizons=bundles), out, compress=("xz", 6))   # xz: about a third smaller files
    return bundles, out


def forecast(bundle, X):
    """Forecast, 80 % range, probability and alert for the rows of X (X must hold bundle['features'] + pm25_now)."""
    Z = X[bundle["features"]]
    yhat = bundle["model"].predict(Z)
    p = bundle["calibrator"].prob(yhat)
    return pd.DataFrame({"forecast": yhat, "low_10": np.clip(bundle["q10"].predict(Z), 0, None),
                         "high_90": np.clip(bundle["q90"].predict(Z), 0, None), "probability": p,
                         "alert": bundle["calibrator"].alert(p, X["pm25_now"].values)}, index=X.index)


def load_bundle(name="sensor_model_1h"):
    """Load a saved model. If it was saved by another scikit-learn version (or cannot be read), retrain all three
    models with the version installed here (a few minutes) and load the new file, so every notebook still runs."""
    import warnings
    path = os.path.join(MODELS, f"{name}.joblib")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            b = joblib.load(path)
        if not any(type(w.message).__name__ == "InconsistentVersionWarning" for w in caught):
            return b
        print(f"{name}: saved with another scikit-learn version, retraining with the installed one ...", flush=True)
    except Exception as e:                                  # missing or unreadable file
        print(f"{name}: could not load ({type(e).__name__}), retraining ...", flush=True)
    train_all()
    return joblib.load(path)


def model_card(bundle):
    """Short text description of a trained bundle."""
    c = bundle["calibrator"].describe()
    return dict(name=bundle.get("name", f"early_warning_{bundle['horizon_h']}h"), horizon_h=bundle["horizon_h"],
                inputs=len(bundle["features"]), input_list=bundle["features"], rf_leaf=bundle["rf_leaf"],
                training_hours=bundle["training_hours"], trained_on=bundle["trained_on"],
                event_level_ugm3=bundle["event_level"], **c)


def train_all(save_cards=True):
    """Train every final model and write the model cards."""
    t0 = time.time()
    s, s_path = train_sensor_model()
    print(f"sensor model saved: {s_path}", flush=True)
    ew, ew_path = train_early_warning_models()
    print(f"early-warning model saved: {ew_path}", flush=True)
    ew2, ew2_path = train_early_warning_models(upwind=False)
    print(f"early-warning model (no upwind, for 2026 live data) saved: {ew2_path}", flush=True)
    cards = {"sensor_model_1h": model_card(s), **{f"early_warning_{h}h": model_card(b) for h, b in ew.items()},
             **{f"early_warning_no_upwind_{h}h": model_card(b) for h, b in ew2.items()}}
    if save_cards:
        d = ensure(OUT["training"])
        json.dump(cards, open(os.path.join(d, "model_cards.json"), "w"), indent=2, default=str)
    print(f"training done in {time.time() - t0:.0f} s")
    return cards

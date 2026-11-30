"""
Stage 5b - EXTRA ANALYSES added for the final presentation (Nov 2026). Each function writes its tables to
results/05_research_questions/<test name>/ and is run by notebooks/09_extra_analyses.py (or run_pipeline.py --extra).

  model_benchmark_methods()      8 machine-learning methods on the sensor model's 21 inputs, 1 h ahead
                                 (why Random Forest + Gradient Boosting)                      -> technique slide, Q&A
  input_importance_by_horizon()  which input groups drive the 50-input model at 1, 3, 6, 12, 24 h
                                 (grouped permutation importance)                             -> "What drives the forecast"
  early_warning_model_1h()       the 50-input early-warning model scored 1 h ahead, so all three models
                                 (21 / 50 / 56 inputs) can be compared at every horizon       -> 3-models-vs-persistence slide
  black_carbon_peace_bridge()    does a diesel marker (black carbon) make trucks useful for forecasting?
                                 Peace Bridge, Aug-Dec 2014                                   -> Q&A, future work

Same rules as the rest of the project: train only on hours before the test hours (gap = 24 h + horizon), never tune on
test data, compare everything with persistence ("next hour = this hour").
quick=True runs a small version to check that the code works.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import data_acquisition as A
from .config import DATA, OUT, SEED, TZ, ensure
from .evaluation import all_scores, block_bootstrap
from .evaluation import cross_validate as ev_cv
from .features import CAL, PM, SENSOR_FEATURES, TRUCKS, WX, build_features, wtb_table
from .models import choose_leaf, make_gb, make_rf

LEVEL = 20.0


def _dir(name, quick):
    return os.path.join(OUT["research"], "_quick_check", name) if quick else os.path.join(OUT["research"], name)


def _rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


# ============================================================================= 1. benchmark of methods
def _methods():
    """Every method gets the same 21 inputs. Methods that cannot handle missing values get a median imputer;
    distance- and gradient-based methods also get standard scaling."""
    imp = lambda: SimpleImputer(strategy="median")  # noqa: E731
    m = {
        "Neural net (MLP)": lambda: make_pipeline(imp(), StandardScaler(), MLPRegressor(hidden_layer_sizes=
            (64, 32), alpha=1e-3, learning_rate_init=1e-3, max_iter=300, early_stopping=True, random_state=SEED)),
        "Ridge": lambda: make_pipeline(imp(), StandardScaler(), Ridge(alpha=1.0)),
        "SVR (RBF)": lambda: make_pipeline(imp(), StandardScaler(), SVR(C=10.0, epsilon=0.5, cache_size=2000)),
        "KNN (k=20)": lambda: make_pipeline(imp(), StandardScaler(), KNeighborsRegressor(n_neighbors=20, weights="distance")),
    }
    try:
        from lightgbm import LGBMRegressor
        m["LightGBM"] = lambda: LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                              random_state=SEED, verbose=-1)
    except ImportError:
        print("    lightgbm not installed: skipped (pip install lightgbm)")
    try:
        from xgboost import XGBRegressor
        m["XGBoost"] = lambda: XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=6, min_child_weight=5,
                                            subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=-1)
    except ImportError:
        print("    xgboost not installed: skipped (pip install xgboost)")
    return m


def model_benchmark_methods(test_years=(2025,), quick=False, out=None):
    """8 methods, 1 h ahead, sensor model's 21 inputs, 5 time-ordered test blocks.
    test_years=(2025,)       train on 2024 + earlier 2025 hours  (the main test)
    test_years=(2024, 2025)  the first block trains on only ~4 months: a stress test for small training sets."""
    out = ensure(out or _dir("model_benchmark_methods", quick))
    n_folds = 2 if quick else 5
    F, _ = wtb_table(1)
    cols = SENSOR_FEATURES
    year = F.index.tz_convert(TZ).year
    T = F[pd.Index(year.isin(test_years)) & F.eligible.values]
    gap = 25
    methods = _methods()
    preds, secs = [], {k: 0.0 for k in ["RF+GB (ours)", *methods]}
    for k, (_, pos) in enumerate(TimeSeriesSplit(n_folds, gap=gap).split(np.arange(len(T))), 1):
        te = T.iloc[pos]
        tr = F[(F.index < te.index.min() - pd.Timedelta(hours=gap)) & F.eligible]
        o = pd.DataFrame({"fold": k, "y": te.target_pm25.values, "Persistence": te.pm25_now.values}, index=te.index)
        t0 = time.time()
        leaf = choose_leaf(tr[cols], tr.target_pm25, tr.index, SEED)
        rf = make_rf(leaf).fit(tr[cols], tr.target_pm25).predict(te[cols])
        gb = make_gb().fit(tr[cols], tr.target_pm25).predict(te[cols])
        o["RF+GB (ours)"] = (rf + gb) / 2
        secs["RF+GB (ours)"] += time.time() - t0
        for name, mk in methods.items():
            t0 = time.time()
            o[name] = mk().fit(tr[cols], tr.target_pm25).predict(te[cols])
            secs[name] += time.time() - t0
        if "LightGBM" in o:
            o["RF+LightGBM"] = (rf + o["LightGBM"]) / 2
            secs["RF+LightGBM"] = np.nan          # combination of two models already timed
        preds.append(o)
        print(f"    benchmark {'+'.join(map(str, test_years))} fold {k}/{n_folds}", flush=True)
    P = pd.concat(preds)
    ev = P.y >= LEVEL
    pers = _rmse(P.y, P.Persistence)
    rows = []
    for m in [c for c in P.columns if c not in ("fold", "y")]:
        rows.append(dict(model=m, rmse=_rmse(P.y, P[m]), vs_persistence_pct=100 * (1 - _rmse(P.y, P[m]) / pers),
                         rmse_polluted_hours=_rmse(P.y[ev], P[m][ev]),
                         ap20=average_precision_score(ev, P[m]), train_s=secs.get(m, 0.0)))
    R = pd.DataFrame(rows).sort_values("rmse")
    tag = "_".join(map(str, test_years))
    R.round(3).to_csv(os.path.join(out, f"benchmark_21_inputs_test_{tag}.csv"), index=False)
    return R


# ============================================================================= 2. importance by horizon
def _groups(feats):
    up = [c for c in feats if c.split("_")[0] in ("valley", "coast", "eaglepass", "sanantonio")]
    g = {"PM2.5 now and recent": PM, "Clock": CAL, "Current weather": WX, "Trucks": TRUCKS, "Upwind monitors": up,
         "Copernicus forecast": [c for c in feats if c.startswith("cams_")],
         "Day-ahead weather": [c for c in feats if c.startswith("wfc_")]}
    assert sum(len(v) for v in g.values()) == len(feats), "every input must be in exactly one group"
    return g


def input_importance_by_horizon(horizons=(1, 3, 6, 12, 24), split="2025-05-01", repeats=3, quick=False, out=None):
    """Grouped permutation importance of the 50-input early-warning model.
    Train on every hour before `split` (minus the gap), test on `split`-Dec 2025. For each input group, shuffle all of
    its columns together in the test set (same random row order for the whole group, so the group stays internally
    consistent but loses its link to the target) and measure how much the error grows. share_pct = that group's
    error increase / the sum over groups (negative increases count as 0)."""
    out = ensure(out or _dir("input_importance_by_horizon", quick))
    rng = np.random.default_rng(SEED)
    rows = []
    for h in (horizons[:1] if quick else horizons):
        F, feats = wtb_table(h, early_warning=True)
        gap = 24 + h
        cut = pd.Timestamp(split, tz="UTC")
        te = F[(F.index >= cut) & (F.index < pd.Timestamp("2026-01-01", tz="UTC")) & F.eligible]
        tr = F[(F.index < cut - pd.Timedelta(hours=gap)) & F.eligible]
        leaf = choose_leaf(tr[feats], tr.target_pm25, tr.index, SEED)
        rf, gb = make_rf(leaf).fit(tr[feats], tr.target_pm25), make_gb().fit(tr[feats], tr.target_pm25)
        pred = lambda X: (rf.predict(X) + gb.predict(X)) / 2  # noqa: E731
        y = te.target_pm25.values
        base = _rmse(y, pred(te[feats]))
        pers = _rmse(y, te.pm25_now.values)
        G = _groups(feats)
        inc = {}
        for name, cols in G.items():
            r = []
            for _ in range(1 if quick else repeats):
                X = te[feats].copy()
                order = rng.permutation(len(X))
                X[cols] = X[cols].values[order]
                r.append(100 * (_rmse(y, pred(X)) / base - 1))
            inc[name] = float(np.mean(r))
        tot = sum(max(v, 0) for v in inc.values())
        for name, cols in G.items():
            rows.append(dict(horizon_h=h, group=name, n_inputs=len(cols), rmse_increase_pct=inc[name], base_rmse=base,
                             persistence_rmse=pers, share_pct=100 * max(inc[name], 0) / tot if tot else np.nan))
        print(f"    importance h={h}: model {base:.3f} vs persistence {pers:.3f}", flush=True)
        pd.DataFrame(rows).round(3).to_csv(os.path.join(out, "group_importance_by_horizon.csv"), index=False)
    return pd.DataFrame(rows)


# ============================================================================= 3. 50-input model at 1 h
def early_warning_model_1h(quick=False, out=None):
    """The 50-input early-warning model is normally used 3-24 h ahead. Scoring it 1 h ahead, with the same folds and
    confusion-matrix rules as the main evaluation, completes the 21 / 50 / 56-input comparison at every horizon."""
    out = ensure(out or _dir("early_warning_model_1h", quick))
    F, feats = wtb_table(1, early_warning=True)
    P = ev_cv(F, feats, 1, name="early_warning_model", n_folds=2 if quick else 5)
    rows = []
    for m in ("early_warning_model", "persistence"):
        s = all_scores(P, m)
        onset = P.onset.astype(bool)
        al = P[m + "_alert"].astype(bool) if m + "_alert" in P else None
        rows.append(dict(horizon_h=1, model=m, inputs=len(feats) if m != "persistence" else 1, RMSE=s["RMSE"], R2=s["R2"],
                         TP=s["TP"], FN=s["FN"], FP=s["FP"], TN=s["TN"], recall=s["recall_TPR"], precision=s["precision"],
                         false_alarm_rate=s["false_alarm_rate_FPR"], F1=s["F1"],
                         early_warnings=int((al & onset).sum()) if al is not None else 0, spike_starts=int(onset.sum())))
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(out, "early_warning_model_1h.csv"), index=False)
    print(f"    50-input model 1 h: RMSE {R.RMSE[0]:.3f}, TP {R.TP[0]}, FP {R.FP[0]}", flush=True)
    return R


# ============================================================================= 4. black carbon at the Peace Bridge
BC_FILE = os.path.join(DATA, "peace_bridge", "black_carbon_busti_hourly.csv")


def _peace_bridge_bc_table():
    bc = pd.read_csv(BC_FILE, parse_dates=["timestamp_utc"]).set_index("timestamp_utc")
    bc.index = bc.index.tz_localize("UTC") if bc.index.tz is None else bc.index.tz_convert("UTC")
    wx = pd.read_csv(os.path.join(DATA, "peace_bridge", "hourly_2014.csv"))
    wx.index = pd.to_datetime(wx.timestamp_utc, utc=True)
    tr = pd.read_csv(os.path.join(DATA, "peace_bridge", "truck_counts_hourly.csv"))
    tr.index = pd.to_datetime(tr.timestamp_utc, utc=True)
    L = wx[["pm25", "temperature_c", "relative_humidity", "wind_speed_ms", "wind_direction_deg"]].join(
        bc[["bc_busti"]], how="inner").join(tr[["trucks_to_us", "trucks_all"]], how="left")
    L = L[(L.index >= bc.index.min()) & (L.index <= bc.index.max())].asfreq("h")
    return L


def black_carbon_peace_bridge(quick=False, out=None):
    """Peace Bridge, Aug-Dec 2014: forecast black carbon (a diesel marker) and PM2.5 one hour ahead, with and without
    the hourly truck counts. Same model and rules as the main project. Also: how strongly each pollutant follows the
    trucks (correlation), and how much of the truck counts the clock alone explains."""
    out = ensure(out or _dir("black_carbon_peace_bridge", quick))
    L = _peace_bridge_bc_table()
    loc = L.index.tz_convert("America/New_York")
    L["hour_sin"], L["hour_cos"] = np.sin(2 * np.pi * loc.hour / 24), np.cos(2 * np.pi * loc.hour / 24)
    L["dow"], L["is_weekend"] = loc.dayofweek, (loc.dayofweek >= 5).astype(int)
    L["wind_sin"], L["wind_cos"] = np.sin(np.deg2rad(L.wind_direction_deg)), np.cos(np.deg2rad(L.wind_direction_deg))
    clock = L.groupby([loc.dayofweek, loc.hour]).trucks_all.transform("mean")
    ok = L.trucks_all.notna()
    clock_r2 = 1 - ((L.trucks_all - clock)[ok] ** 2).sum() / ((L.trucks_all - L.trucks_all.mean())[ok] ** 2).sum()
    L["truck_surprise"] = L.trucks_all - clock
    L["trucks_change"] = L.trucks_all.diff()
    truck_cols = ["trucks_all", "trucks_to_us", "trucks_change", "truck_surprise"]
    rows, corr = [], []
    for target in ("bc_busti", "pm25"):
        D = pd.DataFrame(index=L.index)
        D["now"] = L[target]
        for k in (1, 2, 3):
            D[f"lag{k}"] = L[target].shift(k)
        D["change_1h"] = L[target].diff()
        for c in ["hour_sin", "hour_cos", "dow", "is_weekend", "wind_speed_ms", "wind_sin", "wind_cos", "temperature_c",
                  "relative_humidity"]:
            D[c] = L[c]
        D = D.join(L[truck_cols])
        D["target"] = L[target].shift(-1)
        D = D.dropna()
        base = [c for c in D.columns if c not in truck_cols + ["target"]]
        sets = {"model": base, "model + trucks": base + truck_cols}
        P = []
        n_folds = 2 if quick else 5
        for k, (_, pos) in enumerate(TimeSeriesSplit(n_folds, gap=25).split(np.arange(len(D))), 1):
            te = D.iloc[pos]
            tr = D[D.index < te.index.min() - pd.Timedelta(hours=25)]
            o = pd.DataFrame({"y": te.target.values, "persistence": te.now.values}, index=te.index)
            for name, cols in sets.items():
                rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED).fit(tr[cols], tr.target)
                gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED).fit(tr[cols], tr.target)
                o[name] = (rf.predict(te[cols]) + gb.predict(te[cols])) / 2
            P.append(o)
        P = pd.concat(P).reset_index(drop=True)
        r = {m: _rmse(P.y, P[m]) for m in ("persistence", "model", "model + trucks")}
        d = [_rmse(P.y[ix], P["model + trucks"][ix]) - _rmse(P.y[ix], P.model[ix])
             for ix in block_bootstrap(len(P), 168, 50 if quick else 1000)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(pollutant="black carbon" if target == "bc_busti" else "PM2.5", test_hours=len(P),
                         mean_level=float(P.y.mean()), rmse_persistence=r["persistence"], rmse_model=r["model"],
                         rmse_model_with_trucks=r["model + trucks"],
                         trucks_change_pct=100 * (r["model + trucks"] / r["model"] - 1),
                         trucks_ci95_low=lo, trucks_ci95_high=hi, trucks_significant=bool(hi < 0 or lo > 0)))
        corr.append(dict(pollutant=rows[-1]["pollutant"],
                         r_trucks_vs_level=float(D.trucks_all.corr(D.now)),
                         r2_trucks_vs_level=float(D.trucks_all.corr(D.now) ** 2),
                         r_truck_surprise_vs_next_hour_change=float(D.truck_surprise.corr(D.target - D.now))))
        print(f"    {rows[-1]['pollutant']}: model {r['model']:.3f}, + trucks {r['model + trucks']:.3f}, "
              f"persistence {r['persistence']:.3f}", flush=True)
    R, C = pd.DataFrame(rows), pd.DataFrame(corr).assign(clock_explains_truck_counts_r2=float(clock_r2))
    R.round(4).to_csv(os.path.join(out, "forecast_with_without_trucks.csv"), index=False)
    C.round(4).to_csv(os.path.join(out, "trucks_vs_pollutant.csv"), index=False)
    return R, C


ALL_EXTRA = [early_warning_model_1h, input_importance_by_horizon, black_carbon_peace_bridge]


def run_all(quick=False):
    for f in ALL_EXTRA:
        t0 = time.time()
        print(f"--- {f.__name__}", flush=True)
        f(quick=quick)
        print(f"    done in {time.time() - t0:.0f} s", flush=True)
    for years in ((2025,), (2024, 2025)):
        t0 = time.time()
        print(f"--- model_benchmark_methods {years}", flush=True)
        model_benchmark_methods(test_years=years, quick=quick)
        print(f"    done in {time.time() - t0:.0f} s", flush=True)

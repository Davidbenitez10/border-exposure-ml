"""
The whole pipeline as eight stages. Each Databricks notebook in notebooks/ calls ONE of these functions, and
run_pipeline.py calls them in order. Every stage reads what the earlier stages wrote, so they can also be run
one at a time.

  stage_1_data_acquisition    data audit (duplicates, missing hours, value ranges) + monthly PM2.5 profile
  stage_2_embedded_processing on-node processing demo + co-location calibration example
  stage_3_training            trains the sensor model (1 h) and the early-warning model (3, 6, 12, 24 h)
  stage_4_evaluation          confusion matrices (TP/TN/FP/FN) with variance: both models at the World Trade
                              Bridge, the Peace Bridge and Pacific Highway, and the 2026 forward test
  stage_5_research_questions  RQ1 traffic tests (incl. idling-truck physics), forecast range, weather and data-source tests, SVM comparison
  stage_6_decision_making     probability reliability, controller behaviour, energy (RQ2)
  stage_7_digital_twin        3 virtual nodes + gateway through fall 2026
  stage_8_dashboard           live World Trade Bridge dashboard (HTML)
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from . import data_acquisition as A
from . import embedded_processing as EP
from . import evaluation as EV
from . import experiments as X
from .config import EARLY_WARNING_HORIZONS, MODELS, OUT, SITES, TZ, ensure
from .features import BASE, SENSOR_FEATURES, TRUCK_COUNTS, WAIT_MEASURED, build_features, wtb_table


def _t(msg, t0):
    print(f"{msg} ({time.time() - t0:.0f} s)", flush=True)


# ============================================================================= 1
def stage_1_data_acquisition():
    out = ensure(OUT["acquisition"])
    C = A.data_audit()
    C.to_csv(os.path.join(out, "data_audit.csv"), index=False)
    D = A.load_wtb()
    loc = D.index.tz_convert(TZ)
    pm = D.pm25.clip(lower=0)
    M = pd.DataFrame({"month": loc.month, "pm25": pm}).dropna().groupby("month").pm25.agg(
        hours="size", mean_pm25="mean", pct_hours_ge20=lambda s: 100 * (s >= 20).mean())
    M.round(2).to_csv(os.path.join(out, "wtb_monthly_pm25_2024_2025.csv"))
    return C, M


# ============================================================================= 2
def stage_2_embedded_processing():
    """Embedded demo + a realistic co-location example on May 2025 CAMS 313 data (3 weeks)."""
    out = ensure(OUT["embedded"])
    d = EP.demo()
    json.dump(d, open(os.path.join(out, "embedded_processing_demo.json"), "w"), indent=2, default=str)
    rng = np.random.default_rng(3)
    D = A.load_hourly("world_trade_bridge", (2025,)).loc["2025-05-01":"2025-05-21"].dropna(subset=["pm25", "relative_humidity"])
    ref, rh = D.pm25.clip(lower=0).values, D.relative_humidity.values
    f = np.clip(rh, 0, 95) / 100
    raw = 1.05 * ref * (1 + 0.25 * f / (1 - f)) + 0.8 + rng.normal(0, 1 + 0.05 * ref)
    coef, stats = EP.fit_calibration(raw, rh, ref)
    cal = EP.calibrate(raw, rh, coef)
    pd.DataFrame({"timestamp_utc": D.index.strftime("%Y-%m-%dT%H:%MZ"), "pm25_reference": ref, "pm25_node_raw": raw, "rh": rh,
                  "pm25_node_calibrated": cal}).round(3).to_csv(os.path.join(out, "colocation_example_may2025.csv"), index=False)
    json.dump({k: float(v) for k, v in stats.items()}, open(os.path.join(out, "colocation_calibration_fit.json"), "w"), indent=2)
    return d, stats


# ============================================================================= 3
def stage_3_training():
    from .models import train_all
    return train_all()


# ============================================================================= 4
def _summary_rows(S, label, site, models):
    rows = []
    for m in models:
        g = S[S.model == m].set_index("metric")
        r = dict(site=site, test=label, model=m)
        for met in ["TP", "FN", "FP", "TN", "recall_TPR", "specificity_TNR", "precision", "false_alarm_rate_FPR", "F1",
                    "RMSE", "R2", "AP", "early_warnings_caught"]:
            r[met] = g.at[met, "pooled"]
            if met in ("TP", "FN", "FP", "TN", "recall_TPR", "F1", "RMSE"):
                r[met + "_fold_sd"] = g.at[met, "fold_sd"]
                r[met + "_fold_variance"] = g.at[met, "fold_variance"]
        rows.append(r)
    return rows


def evaluate_sensor_model(quick=False):
    out = os.path.join(OUT["evaluation"], "world_trade_bridge_sensor_model_1h")
    F, feats = wtb_table(1)
    P = EV.cross_validate(F, SENSOR_FEATURES, 1, name="sensor_model", extra={"sensor_model_no_trucks": BASE},
                          n_folds=2 if quick else 5)
    models = ["sensor_model", "sensor_model_no_trucks", "persistence"]
    S, Fo, Dd = EV.save_evaluation(P, models, out, pairs=[("sensor_model", "persistence"), ("sensor_model", "sensor_model_no_trucks")],
                                   reps=50 if quick else 500)
    return _summary_rows(S, "1 h ahead, 2025", SITES["world_trade_bridge"]["name"], models)


def evaluate_early_warning_model(quick=False):
    rows = []
    for h in (EARLY_WARNING_HORIZONS[:1] if quick else EARLY_WARNING_HORIZONS):
        out = os.path.join(OUT["evaluation"], "world_trade_bridge_early_warning_model", f"{h}h_ahead")
        F, feats = wtb_table(h, early_warning=True)
        # (the same-horizon comparison with the sensor model's 21 inputs is in results/05: rq1_traffic_with_without_trucks)
        P = EV.cross_validate(F, feats, h, name="early_warning_model", n_folds=2 if quick else 5)
        models = ["early_warning_model", "persistence"]
        S, _, _ = EV.save_evaluation(P, models, out, pairs=[("early_warning_model", "persistence")],
                                     reps=50 if quick else 500)
        rows += _summary_rows(S, f"{h} h ahead, 2025", SITES["world_trade_bridge"]["name"], models)
        print(f"  early-warning {h} h evaluated", flush=True)
    return rows


def evaluate_other_bridges(quick=False):
    rows = []
    for site in ("peace_bridge", "pacific_highway"):
        s = SITES[site]
        D = A.load_site(site)
        F = build_features(D, horizon=1, th=s["event_level"], tz=s["tz"])
        trucks = TRUCK_COUNTS + (WAIT_MEASURED if site == "pacific_highway" else [])
        P = EV.cross_validate(F, BASE, 1, level=s["event_level"], test_year=s["test_year"], tz=s["tz"],
                              name="model_no_trucks", extra={"model_with_trucks": BASE + trucks}, n_folds=2 if quick else 5)
        models = ["model_with_trucks", "model_no_trucks", "persistence"]
        S, _, _ = EV.save_evaluation(P, models, os.path.join(OUT["evaluation"], f"{site}_1h"),
                                     pairs=[("model_with_trucks", "model_no_trucks"), ("model_no_trucks", "persistence")],
                                     reps=50 if quick else 500)
        rows += _summary_rows(S, f"1 h ahead, {s['test_year']} (event >= {s['event_level']:.0f})", s["name"], models)
        print(f"  {s['name']} evaluated", flush=True)
    return rows


def forward_test_2026():
    """The FROZEN final models (trained on 2024-2025) on fall 2026 data they never saw."""
    out = ensure(os.path.join(OUT["evaluation"], "world_trade_bridge_forward_test_2026"))
    D = A.load_hourly("world_trade_bridge", (2026,))
    D = D.join(A.cbp_average_wait(D.index))
    from .models import forecast
    sensor = joblib.load(os.path.join(MODELS, "sensor_model_1h.joblib"))
    ew = joblib.load(os.path.join(MODELS, "early_warning_model_no_upwind.joblib"))["horizons"]
    rows, allP = [], {}
    for h, b in [(1, sensor), *sorted(ew.items())]:
        F = build_features(D, horizon=h)
        if h > 1:
            from .features import add_early_warning_inputs
            add_early_warning_inputs(F, h, upwind=False)
        T = F[F.eligible & F[b["features"]].notna().any(axis=1)]
        r = forecast(b, T)
        name = "sensor_model" if h == 1 else "early_warning_model"
        P = pd.DataFrame({"fold": 1, "y": T.target_pm25, "y_event": T.target_event.astype(int), "pm25_now": T.pm25_now,
                          "onset": T.onset, f"{name}_forecast": r.forecast, f"{name}_p": r.probability, f"{name}_alert": r.alert,
                          f"{name}_low_10": r.low_10, f"{name}_high_90": r.high_90,
                          "persistence_forecast": T.pm25_now, "persistence_p": T.pm25_now,
                          "persistence_alert": (T.pm25_now >= 20).astype(int)}, index=T.index)
        # 4 weekly-ish blocks for the fold variance, 72-h bootstrap blocks (the window is only ~9 weeks)
        P["fold"] = pd.qcut(np.arange(len(P)), 4, labels=False) + 1
        d = ensure(os.path.join(out, f"{h}h_ahead"))
        S, _, _ = EV.save_evaluation(P, [name, "persistence"], d, pairs=[(name, "persistence")], block=72)
        rows += _summary_rows(S, f"{h} h ahead, fall 2026 (frozen model)", SITES["world_trade_bridge"]["name"], [name, "persistence"])
        allP[h] = P
    return rows, allP


def stage_4_evaluation(quick=False):
    t0 = time.time()
    rows = evaluate_sensor_model(quick); _t("sensor model evaluated", t0)
    rows += evaluate_early_warning_model(quick); _t("early-warning model evaluated", t0)
    rows += evaluate_other_bridges(quick); _t("other bridges evaluated", t0)
    r26, _ = forward_test_2026(); rows += r26; _t("2026 forward test done", t0)
    H = pd.DataFrame(rows)
    H.round(4).to_csv(os.path.join(ensure(OUT["evaluation"]), "headline_confusion_matrices.csv"), index=False)
    return H


# ============================================================================= 5
def stage_5_research_questions(full=False):
    """full=False: re-runs only the fast tests and a quick check of the others (stored full results are kept).
    full=True: re-runs every test completely (about 2.5 hours on 2 CPU cores)."""
    if full:
        return X.run_all(quick=False)
    X.trucks_follow_the_clock()
    X.trucks_local_layer()
    X.model_comparison_svm()
    return X.run_all(quick=True)


# ============================================================================= 6
def stage_6_decision_making():
    from . import energy as E
    from .controller import sampling_interval
    out = ensure(OUT["decision"])
    P = pd.read_csv(os.path.join(OUT["evaluation"], "world_trade_bridge_sensor_model_1h", "test_predictions.csv"),
                    index_col=0, parse_dates=True)
    # probability reliability: predicted probability vs how often the hour was really high
    bins = pd.cut(P.sensor_model_p, [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0], include_lowest=True)
    R = P.groupby(bins, observed=True).agg(hours=("y_event", "size"), mean_predicted=("sensor_model_p", "mean"),
                                           observed_share_high=("y_event", "mean"))
    R.round(4).to_csv(os.path.join(out, "probability_reliability.csv"))
    # the controller's decision surface
    S = [dict(probability=p, battery_pct=b, sun=s, interval_min=sampling_interval(p, b, s))
         for p in np.linspace(0, 1, 21) for b in (10, 20, 30, 40, 50, 70, 90) for s in (0, 1)]
    pd.DataFrame(S).round(3).to_csv(os.path.join(out, "controller_decision_surface.csv"), index=False)
    # energy (RQ2): 2025 test period with real out-of-sample probabilities
    Eg, T = E.compare_policies(P, A.clouds("world_trade_bridge", (2025,)), "sensor_model",
                               out=os.path.join(out, "energy_2025_test_period"))
    # and fall 2026 with the frozen model
    P26 = pd.read_csv(os.path.join(OUT["evaluation"], "world_trade_bridge_forward_test_2026", "1h_ahead", "test_predictions.csv"),
                      index_col=0, parse_dates=True)
    E26, _ = E.compare_policies(P26, A.clouds("world_trade_bridge", (2026,)), "sensor_model",
                                out=os.path.join(out, "energy_fall_2026"))
    return Eg, E26


# ============================================================================= 7, 8
def stage_7_digital_twin():
    from .digital_twin import run
    return run()


def stage_8_dashboard():
    from .dashboard import build
    return build()

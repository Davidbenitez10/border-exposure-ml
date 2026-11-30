"""
All figures, made from the result tables (results/figures/NN_name.png). Each function skips quietly if its
input table does not exist yet, so make_all() can run after any stage.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import FIGURES, OUT, ensure  # noqa: E402

NAVY, BLUE, ORANGE, GOLD, RED, GREEN, GREY = "#13233A", "#2F6DB5", "#D9822B", "#C8902A", "#C0392B", "#2E8B57", "#8C96A3"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.grid": True, "grid.color": "#ECE7DC",
                     "axes.axisbelow": True, "legend.frameon": False})
EV, RQ = OUT["evaluation"], OUT["research"]


def _read(*p, **kw):
    f = os.path.join(*p)
    return pd.read_csv(f, **kw) if os.path.exists(f) else None


def _save(fig, name):
    p = os.path.join(ensure(FIGURES), name)
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def _cm_axes(ax, S, model, title):
    g = S[S.model == model].set_index("metric")
    # rows: alert / no alert; columns: the hour was high / was not high
    M = np.array([[g.at["TP", "pooled"], g.at["FP", "pooled"]], [g.at["FN", "pooled"], g.at["TN", "pooled"]]])
    sd = np.array([[g.at["TP", "fold_sd"], g.at["FP", "fold_sd"]], [g.at["FN", "fold_sd"], g.at["TN", "fold_sd"]]])
    colors = np.array([[GREEN, ORANGE], [RED, BLUE]])
    lab = np.array([["TP caught", "FP false alarm"], ["FN missed", "TN quiet"]])
    for i in range(2):
        for j in range(2):
            ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=colors[i, j], alpha=0.18))
            ax.text(j + .5, 1.62 - i, f"{int(M[i, j]):,}", ha="center", va="center", fontsize=15, fontweight="bold", color=NAVY)
            ax.text(j + .5, 1.38 - i, f"{lab[i, j]}\nfold SD ±{sd[i, j]:.0f}", ha="center", va="center", fontsize=8, color=NAVY)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.grid(False)
    ax.set_xticks([.5, 1.5], ["hour was high", "hour was not high"]); ax.set_yticks([1.5, .5], ["alert", "no alert"])
    for s in ax.spines.values():
        s.set_visible(False)
    r = lambda m: g.at[m, "pooled"]  # noqa: E731
    ax.set_title(f"{title}\nrecall {r('recall_TPR'):.0%} · precision {r('precision'):.0%} · false alarms {r('false_alarm_rate_FPR'):.1%} · F1 {r('F1'):.2f}", fontsize=9.5)


# ----------------------------------------------------------------------------- data
def f01_monthly():
    M = _read(OUT["acquisition"], "wtb_monthly_pm25_2024_2025.csv")
    if M is None:
        return
    fig, ax = plt.subplots(figsize=(8, 3.6))
    c = [ORANGE if m == M.pct_hours_ge20.idxmax() else BLUE for m in M.index]
    ax.bar(M.month, M.pct_hours_ge20, color=c)
    for x, v in zip(M.month, M.pct_hours_ge20):
        ax.text(x, v + 0.8, f"{v:.0f}%" if v >= 1 else "<1%", ha="center", fontsize=8)
    ax.set_xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("% of hours ≥ 20 µg/m³"); ax.set_title("World Trade Bridge: high-PM2.5 hours by month (2024-2025)")
    return _save(fig, "01_wtb_high_pm25_hours_by_month.png")


def f02_colocation():
    C = _read(OUT["embedded"], "colocation_example_may2025.csv")
    if C is None:
        return
    st = json.load(open(os.path.join(OUT["embedded"], "colocation_calibration_fit.json")))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    t = pd.to_datetime(C.timestamp_utc)
    ax[0].plot(t, C.pm25_reference, color=NAVY, lw=1.6, label="state monitor (reference)")
    ax[0].plot(t, C.pm25_node_raw, color=ORANGE, lw=.9, alpha=.8, label="node, raw")
    ax[0].plot(t, C.pm25_node_calibrated, color=BLUE, lw=1, ls="--", label="node, calibrated")
    ax[0].set_ylabel("PM2.5 (µg/m³)"); ax[0].legend(fontsize=8); ax[0].set_title("Co-location beside CAMS 313 (May 2025, simulated node)")
    ax[0].tick_params(axis="x", rotation=30)
    m = max(C.pm25_node_raw.max(), C.pm25_reference.max())
    ax[1].scatter(C.pm25_reference, C.pm25_node_raw, s=6, color=ORANGE, alpha=.5, label=f"raw: error {st['rmse_raw']:.1f}")
    ax[1].scatter(C.pm25_reference, C.pm25_node_calibrated, s=6, color=BLUE, alpha=.6, label=f"calibrated: error {st['rmse_calibrated']:.1f}")
    ax[1].plot([0, m], [0, m], color=GREY, lw=1); ax[1].set_xlabel("reference"); ax[1].set_ylabel("node")
    ax[1].legend(fontsize=8); ax[1].set_title(f"Calibration cuts the error {st['rmse_raw'] / st['rmse_calibrated']:.0f}x")
    return _save(fig, "02_embedded_colocation_calibration.png")


# ----------------------------------------------------------------------------- evaluation
def f03_sensor_confusion():
    S = _read(EV, "world_trade_bridge_sensor_model_1h", "confusion_matrix_with_variance.csv")
    if S is None:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    _cm_axes(ax[0], S, "sensor_model", "Sensor model (21 inputs, with trucks)")
    _cm_axes(ax[1], S, "sensor_model_no_trucks", "Same model without trucks (19 inputs)")
    _cm_axes(ax[2], S, "persistence", '"Same as now" baseline')
    fig.suptitle("World Trade Bridge, next hour ≥ 20 µg/m³, all 2025 test hours (5 time-ordered folds)", fontweight="bold")
    return _save(fig, "03_confusion_matrix_sensor_model_1h.png")


def f04_sensor_by_fold():
    F = _read(EV, "world_trade_bridge_sensor_model_1h", "scores_by_fold.csv")
    if F is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    g = F[F.model == "sensor_model"]
    x = np.arange(len(g)); w = .2
    for k, (m, c) in enumerate(zip(["TP", "FN", "FP"], [GREEN, RED, ORANGE])):
        ax[0].bar(x + (k - 1) * w, g[m], w, color=c, label=m)
    ax[0].set_xticks(x, [f"fold {f}\n{s[5:]}→{e[5:]}" for f, s, e in zip(g.fold, g.start, g.end)], fontsize=8)
    ax[0].set_title("Sensor model: TP / FN / FP in each test block"); ax[0].legend()
    for m, c in [("sensor_model", BLUE), ("persistence", GREY)]:
        h = F[F.model == m]
        ax[1].plot(h.fold, h.recall_TPR, "-o", color=c, label=f"{m.replace('_', ' ')}: recall")
        ax[1].plot(h.fold, h.false_alarm_rate_FPR, "--s", color=c, label=f"{m.replace('_', ' ')}: false-alarm rate")
    ax[1].set_xticks(F.fold.unique()); ax[1].set_xlabel("fold"); ax[1].set_ylim(0, 1); ax[1].legend(fontsize=8)
    ax[1].set_title("Variance across the year: recall and false-alarm rate by fold")
    return _save(fig, "04_sensor_model_confusion_by_fold_variance.png")


def f05_rates_with_variance():
    rows = []
    S1 = _read(EV, "world_trade_bridge_sensor_model_1h", "confusion_matrix_with_variance.csv")
    if S1 is not None:
        rows.append(("1 h\nsensor", S1[S1.model == "sensor_model"]))
    for h in (3, 6, 12, 24):
        S = _read(EV, "world_trade_bridge_early_warning_model", f"{h}h_ahead", "confusion_matrix_with_variance.csv")
        if S is not None:
            rows.append((f"{h} h\nearly-warn.", S[S.model == "early_warning_model"]))
    if not rows:
        return
    mets = [("recall_TPR", "recall", GREEN), ("precision", "precision", BLUE), ("F1", "F1", NAVY), ("false_alarm_rate_FPR", "false-alarm rate", ORANGE)]
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(rows)); w = .2
    for k, (m, lab, c) in enumerate(mets):
        v = [r[1].set_index("metric").at[m, "pooled"] for r in rows]
        lo = [r[1].set_index("metric").at[m, "ci95_low"] for r in rows]
        hi = [r[1].set_index("metric").at[m, "ci95_high"] for r in rows]
        sd = [r[1].set_index("metric").at[m, "fold_sd"] for r in rows]
        ax.bar(x + (k - 1.5) * w, v, w, color=c, label=lab, yerr=[np.subtract(v, lo), np.subtract(hi, v)], capsize=3, ecolor="#555")
        for xi, vi, s in zip(x + (k - 1.5) * w, v, sd):
            ax.text(xi, vi + .06, f"±{s:.2f}", ha="center", fontsize=6.5, color="#444")
    ax.set_xticks(x, [r[0] for r in rows]); ax.set_ylim(0, 1.1); ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.set_title("Both models: alert quality by forecast horizon (bars = pooled, whiskers = 95 % bootstrap, ± = fold SD)")
    return _save(fig, "05_alert_quality_both_models_with_variance.png")


def f06_early_warning_confusion():
    Ss = [(h, _read(EV, "world_trade_bridge_early_warning_model", f"{h}h_ahead", "confusion_matrix_with_variance.csv")) for h in (3, 6, 12, 24)]
    Ss = [(h, S) for h, S in Ss if S is not None]
    if not Ss:
        return
    fig, ax = plt.subplots(1, len(Ss), figsize=(4.3 * len(Ss), 4))
    for a, (h, S) in zip(np.atleast_1d(ax), Ss):
        _cm_axes(a, S, "early_warning_model", f"Early-warning model, {h} h ahead")
    return _save(fig, "06_confusion_matrix_early_warning_model.png")


def f07_three_bridges():
    H = _read(EV, "headline_confusion_matrices.csv")
    if H is None:
        return
    H = H[H.test.str.startswith("1 h ahead") & ~H.test.str.contains("2026")]
    sites = H.site.unique()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    x = np.arange(len(sites)); w = .26
    groups = [("with trucks", ["sensor_model", "model_with_trucks"], BLUE), ("without trucks", ["sensor_model_no_trucks", "model_no_trucks"], GOLD),
              ('"same as now"', ["persistence"], GREY)]
    for k, (lab, ms, c) in enumerate(groups):
        v = [H[(H.site == s) & H.model.isin(ms)].RMSE.iloc[0] for s in sites]
        sd = [H[(H.site == s) & H.model.isin(ms)].RMSE_fold_sd.iloc[0] for s in sites]
        ax[0].bar(x + (k - 1) * w, v, w, color=c, label=lab, yerr=sd, capsize=3)
        r = [H[(H.site == s) & H.model.isin(ms)].recall_TPR.iloc[0] for s in sites]
        fa = [H[(H.site == s) & H.model.isin(ms)].false_alarm_rate_FPR.iloc[0] for s in sites]
        ax[1].bar(x + (k - 1) * w, r, w, color=c, label=f"{lab}: recall")
        ax[1].scatter(x + (k - 1) * w, fa, color=RED, marker="_", s=200, zorder=3)
    ax[0].set_xticks(x, [s.split(" (")[0] for s in sites]); ax[0].set_ylabel("forecast error RMSE (µg/m³)")
    ax[0].set_title("Next-hour forecast error at three crossings (± fold SD)"); ax[0].legend(fontsize=8)
    ax[1].set_xticks(x, [s.split(" (")[0] for s in sites]); ax[1].set_ylim(0, 1)
    ax[1].set_title("Recall (bars) and false-alarm rate (red marks)"); ax[1].legend(fontsize=8)
    return _save(fig, "07_three_bridges_with_without_trucks.png")


def f16_forward_2026():
    P = _read(EV, "world_trade_bridge_forward_test_2026", "1h_ahead", "test_predictions.csv", index_col=0, parse_dates=True)
    if P is None:
        return
    P = P.sort_index()
    t = P.index + pd.Timedelta(hours=1)
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.fill_between(t, P.sensor_model_low_10, P.sensor_model_high_90, color=BLUE, alpha=.15, lw=0, label="80 % range")
    ax.plot(t, P.y, color=NAVY, lw=1.1, label="measured (CAMS 313)")
    ax.plot(t, P.sensor_model_forecast, color=BLUE, lw=.9, ls="--", label="1-h forecast")
    ax.axhline(20, color=RED, ls=":", lw=1)
    a = P[P.sensor_model_alert == 1]
    ax.scatter(a.index + pd.Timedelta(hours=1), np.full(len(a), P.y.max() * 1.05), marker="v", s=12, color=ORANGE, label="alert")
    ax.set_ylabel("PM2.5 (µg/m³)"); ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Forward test: frozen sensor model on fall 2026 (never seen in training) · ▼ = alert issued")
    return _save(fig, "16_forward_test_2026_timeline.png")


# ----------------------------------------------------------------------------- research questions
def f08_horizons():
    H = _read(RQ, "forecast_horizons_three_bridges", "horizon_results.csv")
    if H is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.9))
    for (s, g), c in zip(H.groupby("site", sort=False), [BLUE, ORANGE, GREEN]):
        ax[0].plot(g.horizon_h, g.R2_model, "-o", color=c, label=s.split(" (")[0])
        ax[1].plot(g.horizon_h, g.better_than_persistence_pct, "-o", color=c, label=s.split(" (")[0])
    ax[0].axhspan(.5, 1, color=GREEN, alpha=.06); ax[0].text(24, .52, "accurate (R² ≥ 0.5)", ha="right", fontsize=8, color=GREEN)
    ax[0].set_ylim(0, 1); ax[0].set_xlabel("hours ahead"); ax[0].set_ylabel("R² (share of ups and downs explained)")
    ax[0].set_title("How far ahead the forecast works"); ax[0].legend()
    ax[1].set_xlabel("hours ahead"); ax[1].set_ylabel("% smaller error than \"same as now\""); ax[1].set_title("Gain over \"same as now\"")
    return _save(fig, "08_forecast_horizons_three_bridges.png")


def f09_traffic():
    T = _read(RQ, "rq1_traffic_with_without_trucks", "with_without_trucks.csv")
    if T is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4))
    for j, ((name, g), c) in enumerate(zip(T.groupby("inputs", sort=False), [GREY, BLUE, GOLD, ORANGE, NAVY])):
        lo = [float(s.strip("[]").split(",")[0]) for s in g.truck_effect_ci95]
        hi = [float(s.strip("[]").split(",")[1]) for s in g.truck_effect_ci95]
        ax[0].errorbar(g.horizon_h + (j - 2) * .25, g.truck_effect, yerr=[g.truck_effect - lo, np.subtract(hi, g.truck_effect)],
                       fmt="o", color=c, capsize=2, label=name.split(" (")[0])
        ax[1].plot(g.horizon_h, g.R2_without_trucks, "-o", color=c, label=name.split(" (")[0])
    ax[0].axhline(0, color="k", lw=.8); ax[0].set_xlabel("hours ahead"); ax[0].set_ylabel("error with trucks − without (µg/m³)")
    ax[0].set_title("RQ1: what the truck inputs change (95 % intervals)"); ax[0].set_ylim(-0.2, 0.08)
    ax[0].text(0.5, 0.06, "below 0 = trucks help · every effect < 0.05 µg/m³ (< 1 %)", fontsize=8, color=NAVY)
    ax[1].set_xlabel("hours ahead"); ax[1].set_ylabel("R²"); ax[1].set_title("What the other data add (R², without trucks)")
    ax[1].legend(fontsize=7.5); ax[0].legend(fontsize=7, loc="lower left")
    return _save(fig, "09_rq1_traffic_with_without_trucks.png")


def f10_data_sources():
    U = _read(RQ, "upwind_monitors_and_air_quality_forecast", "upwind_and_air_quality.csv")
    X = _read(RQ, "extra_data_sources", "extra_data_sources.csv")
    if U is None or X is None:
        return
    G = pd.concat([X, U])
    G = G[~G.model.str.contains("today's map|everything|San Antonio|Eagle Pass|Corpus|all 4")]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    names = list(dict.fromkeys(G.model))
    x = np.arange(len(names)); w = .27
    for k, (h, c) in enumerate(zip((1, 6, 12), [GREY, BLUE, NAVY])):
        v = [-G[(G.model == n) & (G.horizon_h == h)].change_pct.iloc[0] if len(G[(G.model == n) & (G.horizon_h == h)]) else np.nan for n in names]
        ax.bar(x + (k - 1) * w, v, w, color=c, label=f"{h} h ahead")
    ax.axhline(0, color="k", lw=.8)
    import textwrap
    ax.set_xticks(x, [textwrap.fill(n[2:] if n.startswith("+ ") else n, 18) for n in names], fontsize=8)
    ax.set_ylabel("% smaller error"); ax.legend(); ax.set_title("Which extra data improve the forecast (vs 19 environmental inputs)")
    return _save(fig, "10_extra_data_sources_gain.png")


def f11_wind():
    W = _read(RQ, "weather_inputs", "pm25_by_weather_condition.csv")
    if W is None:
        return
    g = W[W.condition == "wind direction"].set_index("value").reindex(["N", "NE", "E", "SE", "S", "SW", "W", "NW", "calm"]).dropna()
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(g.index, g.pct_hours_ge20, color=[ORANGE if v in ("E", "SE", "S") else BLUE for v in g.index])
    for k, (v, n) in enumerate(zip(g.pct_hours_ge20, g.hours)):
        ax.text(k, v + .3, f"{v:.0f}%\n{int(n):,} h", ha="center", fontsize=7.5)
    ax.set_ylabel("% of hours ≥ 20 µg/m³"); ax.set_xlabel("wind coming from")
    ax.set_title("South-east winds bring 3x more high-PM2.5 hours than north winds (2024-2025)")
    return _save(fig, "11_high_pm25_by_wind_direction.png")


def f17_svm():
    S = _read(RQ, "model_comparison_svm", "svm_vs_rf_gb.csv")
    if S is None:
        return
    base = S.RMSE.iloc[0] - S.change_vs_reference.iloc[0]
    names = ["RF + GB (our model)"] + list(S.model)
    vals = [base] + list(S.RMSE)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(names[::-1], vals[::-1], color=[GREY, ORANGE, ORANGE, BLUE][-len(names):])
    for k, v in enumerate(vals[::-1]):
        ax.text(v + .02, k, f"{v:.2f}", va="center")
    ax.set_xlabel("forecast error RMSE (µg/m³), 1 h ahead, 2025"); ax.set_xlim(3, max(vals) + .3)
    ax.set_title("Model choice: tree ensemble vs Support Vector Machine")
    return _save(fig, "17_model_comparison_svm.png")


def f18_trucks_clock():
    P = _read(RQ, "rq1_trucks_follow_the_clock", "weekly_truck_profile.csv")
    R = _read(RQ, "rq1_trucks_follow_the_clock", "clock_explains_trucks.csv")
    if P is None:
        return
    fig, ax = plt.subplots(figsize=(11, 3.4))
    for (s, g), c in zip(P.groupby("site"), [BLUE, ORANGE]):
        r2 = R[R.site == s].R2_clock_explains_trucks.iloc[0]
        ax.plot(np.arange(len(g)), g.mean_trucks_per_hour, color=c, label=f"{s.split(' (')[0]} (clock explains {r2:.0%})")
    ax.set_xticks(np.arange(0, 168, 24) + 12, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_ylabel("trucks per hour (average)"); ax.legend()
    ax.set_title("Trucks follow the clock: the weekly pattern repeats, so the time inputs already carry it")
    return _save(fig, "18_trucks_follow_the_clock.png")


def f19_local_layer():
    P = _read(RQ, "rq1_trucks_local_layer_peace_bridge", "local_layer_daily_profile.csv")
    T = _read(RQ, "rq1_trucks_local_layer_peace_bridge", "local_layer_tests.csv")
    if P is None:
        return
    fig, ax = plt.subplots(figsize=(10, 3.8))
    a2 = ax.twinx(); a2.grid(False)
    for (day, g), c in zip(P.groupby("day"), [BLUE, ORANGE]):
        ax.plot(g.hour, g.local, "-o", ms=3, color=c, label=f"{day}: local PM2.5 layer")
        a2.plot(g.hour, g.trucks, ":", color=c, alpha=.8, label=f"{day}: trucks / hour")
    ax.axhline(0, color="k", lw=.6); ax.set_xlabel("hour of day"); ax.set_ylabel("near-road − background PM2.5 (µg/m³)")
    a2.set_ylabel("trucks per hour")
    t = T.set_index("test")
    ax.set_title(f"Peace Bridge: trucks add a local layer (+{t.at['weekday_minus_weekend', 'value']:.2f} µg/m³ on weekdays, "
                 f"+{t.at['per_100_trucks', 'value']:.2f} per 100 trucks/h)")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, ncol=2, loc="upper left")
    return _save(fig, "19_rq1_trucks_local_layer_peace_bridge.png")


# ----------------------------------------------------------------------------- decision making, twin
def f12_reliability():
    R = _read(OUT["decision"], "probability_reliability.csv")
    if R is None:
        return
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, label="perfect")
    ax.plot(R.mean_predicted, R.observed_share_high, "-o", color=BLUE, label="sensor model (2025 test)")
    for x, y, n in zip(R.mean_predicted, R.observed_share_high, R.hours):
        ax.text(x + .01, y - .04, f"{n}", fontsize=7, color=GREY)
    ax.set_xlabel("predicted chance of a high hour"); ax.set_ylabel("share that was really high"); ax.legend()
    ax.set_title("Is the probability honest? (numbers = hours)")
    return _save(fig, "12_probability_reliability.png")


def f13_controller():
    S = _read(OUT["decision"], "controller_decision_surface.csv")
    if S is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, sun, t in zip(ax, (1, 0), ("day (panel charging)", "night")):
        for b, c in zip((20, 40, 70, 90), [RED, ORANGE, BLUE, NAVY]):
            g = S[(S.sun == sun) & (S.battery_pct == b)]
            a.plot(g.probability, g.interval_min, color=c, label=f"battery {b} %")
        a.set_xlabel("chance of a high hour"); a.set_title(f"Fuzzy controller, {t}")
    ax[0].set_ylabel("minutes between samples"); ax[0].legend()
    return _save(fig, "13_controller_decision_surface.png")


def f14_energy():
    E = _read(OUT["decision"], "energy_2025_test_period", "energy_by_policy.csv")
    if E is None:
        return
    g = E[(E.firmware == "careful_firmware") & (E.solar == "realistic")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    label = {"fixed 1 min": "always every 1 min", "fixed 2 min": "every 2 min", "fixed 5 min": "every 5 / 10 / 15 min",
             "adaptive": "fuzzy controller only", "adaptive+alert": "fuzzy + alert", "final": "FINAL: fuzzy + supervisor"}
    for r in g.itertuples():
        fixed = r.policy.startswith("fixed")
        ablation = r.policy.startswith("final") and r.policy != "final"
        ax.scatter(r.energy_Wh_per_day, r.pct_high_hours_sampled_fast, s=80 if r.policy == "final" else (18 if ablation else 40),
                   color=GREY if fixed else (RED if r.policy == "final" else ("#9DB8DD" if ablation else BLUE)), zorder=3)
        if r.policy in label:
            ax.annotate(label[r.policy], (r.energy_Wh_per_day, r.pct_high_hours_sampled_fast),
                        xytext=(-8, 8) if r.policy == "final" else (6, 4), textcoords="offset points", fontsize=8,
                        ha="right" if r.policy == "final" else "left", fontweight="bold" if r.policy == "final" else None)
    ax.text(0.99, 0.02, "light blue = supervisor with one rule changed (ablation)", transform=ax.transAxes, ha="right", fontsize=7.5, color=GREY)
    f = g[g.policy == "final"].iloc[0]
    ax.set_xlabel("energy used (Wh per day)"); ax.set_ylabel("% of high hours sampled every ≤ 2 min")
    ax.set_title(f"RQ2: adaptive sampling saves {f.energy_saved_vs_1min_pct:.0f} % vs always-on and samples {f.pct_high_hours_sampled_fast:.0f} % of high hours fast")
    return _save(fig, "14_rq2_energy_by_sampling_policy.png")


def f15_twin():
    L = _read(OUT["twin"], "twin_log.csv", parse_dates=["time_utc"])
    if L is None:
        return
    fig, ax = plt.subplots(2, 1, figsize=(13, 5.6), sharex=True)
    for (n, g), c in zip(L.groupby("node"), [BLUE, ORANGE, GREY]):
        ax[0].plot(g.time_utc, g.battery_pct, color=c, lw=1, label=f"node {n}")
    ax[0].set_ylabel("battery %"); ax[0].legend(ncol=3, fontsize=8); ax[0].set_title("Digital twin (fall 2026): battery of the 3 solar nodes")
    g = L[L.node == 1]
    ax[1].plot(g.time_utc, g.pm25_reference, color=NAVY, lw=1, label="state monitor")
    ax[1].plot(g.time_utc, g.pm25_node, color=BLUE, lw=.8, alpha=.8, label="node 1 (calibrated)")
    a2 = ax[1].twinx(); a2.step(g.time_utc, g.next_interval_min, color=ORANGE, lw=.7, alpha=.7, where="post"); a2.set_ylabel("interval (min)", color=ORANGE)
    a2.grid(False); ax[1].set_ylabel("PM2.5 (µg/m³)"); ax[1].legend(fontsize=8, loc="upper left")
    ax[1].set_title("Node 1: measured PM2.5 and the sampling interval chosen by the controller")
    return _save(fig, "15_digital_twin_nodes.png")


def f20_idling_physics():
    D = _read(RQ, "rq1_trucks_idling_physics", "dose_response.csv")
    S = _read(RQ, "rq1_trucks_idling_physics", "idling_slope.csv")
    C = _read(RQ, "rq1_trucks_idling_physics", "idling_contribution.csv")
    if D is None:
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    lab = ["wind away\n/ no trucks", "very low", "low", "medium", "high", "very high"]
    ax[0].bar(lab[:len(D)], D.local_layer_mean, color=[GREY] + [BLUE] * (len(D) - 1))
    for i, v in enumerate(D.local_layer_mean):
        ax[0].text(i, v + .04, f"{v:.2f}", ha="center", fontsize=8)
    ax[0].set_ylabel("local layer: near-road − background (µg/m³)")
    ax[0].set_xlabel("idling load = trucks to U.S. ÷ wind speed × wind-from-plaza (quintiles)")
    s = S.iloc[0]
    ax[0].set_title(f"Peace Bridge: more idling load, more local PM2.5 (slope {s.value:.2f} [{s.ci95_low:.2f}–{s.ci95_high:.2f}])")
    ax[1].barh(C.condition.str.replace(" (8 am - 6 pm)", "").str.replace("busy weekday hours", "weekday 8 am-6 pm").str.replace(", ", "\n", n=1)[::-1],
               C.idling_share_pct[::-1], color=BLUE)
    for i, (v, c) in enumerate(zip(C.idling_share_pct[::-1], C.idling_contribution[::-1])):
        ax[1].text(v + .2, i, f"{v:.1f} %  ({c:.2f} µg/m³)", va="center", fontsize=8)
    ax[1].set_xlabel("share of near-road PM2.5 from idling trucks (%)"); ax[1].set_xlim(0, max(C.idling_share_pct) * 1.6)
    ax[1].set_title("How much of the near-road PM2.5 idling trucks add")
    return _save(fig, "20_rq1_idling_trucks_physics_peace_bridge.png")


ALL = [f01_monthly, f02_colocation, f03_sensor_confusion, f04_sensor_by_fold, f05_rates_with_variance, f06_early_warning_confusion,
       f07_three_bridges, f08_horizons, f09_traffic, f10_data_sources, f11_wind, f12_reliability, f13_controller, f14_energy,
       f15_twin, f16_forward_2026, f17_svm, f18_trucks_clock, f19_local_layer, f20_idling_physics]


def make_all():
    made = []
    for f in ALL:
        try:
            p = f()
            if p:
                made.append(os.path.basename(p))
        except Exception as e:  # noqa: BLE001
            print(f"  figure {f.__name__} skipped: {e}")
    print(f"{len(made)} figures in {FIGURES}")
    return made

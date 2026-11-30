"""
Writes RESULTS_SUMMARY.md from the result tables, so every number in it comes straight from results/.

    python -c "from pm25.report import write; write()"
"""
import os

import pandas as pd

from .config import OUT, ROOT

EV, RQ, DEC = OUT["evaluation"], OUT["research"], OUT["decision"]


def _r(*p, **kw):
    f = os.path.join(*p)
    return pd.read_csv(f, **kw) if os.path.exists(f) else None


def _cm_table(S, models, labels):
    rows = ["| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    get = lambda m, met, c="pooled": S[(S.model == m) & (S.metric == met)][c].iloc[0]  # noqa: E731
    spec = [("TP (high hours caught)", "TP", "{:.0f}"), ("FN (high hours missed)", "FN", "{:.0f}"),
            ("FP (false alarms)", "FP", "{:.0f}"), ("TN (quiet hours, no alert)", "TN", "{:.0f}"),
            ("Recall (TPR)", "recall_TPR", "{:.1%}"), ("Precision", "precision", "{:.1%}"),
            ("False-alarm rate (FPR)", "false_alarm_rate_FPR", "{:.1%}"), ("F1", "F1", "{:.3f}"),
            ("Early warnings caught (clean now, high next)", "early_warnings_caught", "{:.0%}"),
            ("Forecast error RMSE (µg/m³)", "RMSE", "{:.2f}"), ("R²", "R2", "{:.2f}")]
    for lab, met, fmt in spec:
        cells = []
        for m in models:
            v, sd, var = get(m, met), get(m, met, "fold_sd"), get(m, met, "fold_variance")
            lo, hi = get(m, met, "ci95_low"), get(m, met, "ci95_high")
            s = fmt.format(v)
            if met in ("TP", "FN", "FP", "TN"):
                s += f" (fold SD {sd:.0f}, var {var:,.0f})"
            elif met not in ("early_warnings_caught",):
                s += f" [{fmt.format(lo)}–{fmt.format(hi)}]"
            cells.append(s)
        rows.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def write():
    L = ["# Results summary", "",
         "Every number below is read from `results/` by `pm25/report.py`. Event = PM2.5 ≥ 20 µg/m³ at the World Trade Bridge "
         "(research level, not a health standard). Test protocol: 5 time-ordered test blocks, training only on earlier hours. "
         "Counts are summed over the test blocks; *fold SD / var* = standard deviation / variance across the 5 blocks; "
         "[a–b] = 95 % block-bootstrap interval.", ""]

    S = _r(EV, "world_trade_bridge_sensor_model_1h", "confusion_matrix_with_variance.csv")
    D = _r(EV, "world_trade_bridge_sensor_model_1h", "paired_differences.csv")
    if S is not None:
        L += ["## 1. Sensor model (1 hour ahead), World Trade Bridge, 2025 test hours", "",
              _cm_table(S, ["sensor_model", "sensor_model_no_trucks", "persistence"],
                        ["Sensor model (21 inputs, with trucks)", "Without trucks (19 inputs)", '"Same as now"']), "",
              "![](results/figures/03_confusion_matrix_sensor_model_1h.png)", "![](results/figures/04_sensor_model_confusion_by_fold_variance.png)", ""]
        if D is not None:
            L += ["Paired differences (95 % bootstrap):", "", D.round(4).to_markdown(index=False), ""]

    rows = []
    for h in (3, 6, 12, 24):
        E = _r(EV, "world_trade_bridge_early_warning_model", f"{h}h_ahead", "confusion_matrix_with_variance.csv")
        if E is None:
            continue
        g = lambda m, met, c="pooled": E[(E.model == m) & (E.metric == met)][c].iloc[0]  # noqa: E731
        rows.append(f"| {h} h | {g('early_warning_model', 'TP'):.0f} | {g('early_warning_model', 'FN'):.0f} | {g('early_warning_model', 'FP'):.0f} | "
                    f"{g('early_warning_model', 'TN'):.0f} | {g('early_warning_model', 'recall_TPR'):.1%} ± {g('early_warning_model', 'recall_TPR', 'fold_sd'):.1%} | "
                    f"{g('early_warning_model', 'precision'):.1%} | {g('early_warning_model', 'false_alarm_rate_FPR'):.1%} | {g('early_warning_model', 'F1'):.3f} | "
                    f"{g('early_warning_model', 'RMSE'):.2f} / {g('persistence', 'RMSE'):.2f} | "
                    f"{g('early_warning_model', 'R2'):.2f} / {g('persistence', 'R2'):.2f} |")
    if rows:
        L += ["## 2. Early-warning model (3-24 hours ahead), World Trade Bridge, 2025 test hours", "",
              "| Ahead | TP | FN | FP | TN | Recall ± fold SD | Precision | False-alarm rate | F1 | RMSE: early-warning / same as now | R²: early-warning / same as now |",
              "|---|---|---|---|---|---|---|---|---|---|---|", *rows, "",
              "![](results/figures/06_confusion_matrix_early_warning_model.png)", "![](results/figures/05_alert_quality_both_models_with_variance.png)", ""]

    H = _r(EV, "headline_confusion_matrices.csv")
    if H is not None:
        X = H[H.test.str.startswith("1 h ahead") & ~H.test.str.contains("2026")]
        L += ["## 3. Three border crossings (1 hour ahead), with and without trucks", "",
              "| Crossing | Model | TP | FN | FP | TN | Recall | False-alarm rate | F1 | RMSE (fold SD) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in X.itertuples():
            L.append(f"| {r.site} | {r.model.replace('_', ' ')} | {r.TP:.0f} | {r.FN:.0f} | {r.FP:.0f} | {r.TN:.0f} | {r.recall_TPR:.1%} | "
                     f"{r.false_alarm_rate_FPR:.1%} | {r.F1:.3f} | {r.RMSE:.2f} ({r.RMSE_fold_sd:.2f}) |")
        L += ["", "Event levels: World Trade Bridge 20, Peace Bridge 15, Pacific Highway 10 µg/m³ (each site's high hours). "
              "Trucks: CBP average wait (WTB), real hourly truck counts (Peace Bridge, Pacific Highway + measured wait).", "",
              "![](results/figures/07_three_bridges_with_without_trucks.png)", ""]
        Y = H[H.test.str.contains("2026")]
        if len(Y):
            L += ["## 4. Forward test on fall 2026 (frozen models, data never seen)", "",
                  "| Ahead | Model | TP | FN | FP | TN | Recall | Precision | False-alarm rate | RMSE |", "|---|---|---|---|---|---|---|---|---|---|"]
            for r in Y.itertuples():
                L.append(f"| {r.test.split(',')[0]} | {r.model.replace('_', ' ')} | {r.TP:.0f} | {r.FN:.0f} | {r.FP:.0f} | {r.TN:.0f} | "
                         f"{r.recall_TPR:.1%} | {r.precision:.1%} | {r.false_alarm_rate_FPR:.1%} | {r.RMSE:.2f} |")
            L += ["", "![](results/figures/16_forward_test_2026_timeline.png)", ""]

    T = _r(RQ, "rq1_traffic_with_without_trucks", "with_without_trucks.csv")
    C = _r(RQ, "rq1_trucks_follow_the_clock", "clock_explains_trucks.csv")
    if T is not None:
        L += ["## 5. RQ1: does traffic improve the forecast?", "",
              f"Across {len(T)} comparisons (5 input sets × 5 horizons) the truck inputs changed the forecast error by at most "
              f"{T.truck_effect.abs().max():.3f} µg/m³ ({100 * (T.truck_effect.abs() / T.RMSE_without_trucks).max():.1f} %); "
              f"{int(T.trucks_help.sum())} small gains were statistically detectable and {int(T.trucks_hurt.sum())} made it worse.", ""]
        if C is not None:
            L += ["The clock alone explains " + " and ".join(f"{r.R2_clock_explains_trucks:.0%} at {r.site}" for r in C.itertuples()) +
                  " of the hourly truck counts, so the time inputs already carry the truck schedule.", ""]
        LL = _r(RQ, "rq1_trucks_local_layer_peace_bridge", "local_layer_tests.csv")
        if LL is not None:
            t = LL.set_index("test")
            f = lambda k: f"{t.at[k, 'value']:+.2f} [{t.at[k, 'ci95_low']:.2f}–{t.at[k, 'ci95_high']:.2f}]"  # noqa: E731
            L += ["But trucks DO raise the bridge's own pollution. At the Peace Bridge, the local layer (near-road monitor minus "
                  f"background monitor, {int(t.at['weekday_minus_weekend', 'hours']):,} hours) is {f('weekday_minus_weekend')} µg/m³ higher on "
                  f"weekdays, rises {f('per_100_trucks')} µg/m³ per 100 trucks/hour (hour-of-day controlled), and is "
                  f"{f('from_plaza_minus_other')} µg/m³ higher when the wind blows from the customs plaza. The effect is real but small "
                  "next to the regional swings, which is why a regional monitor's forecast does not need it - and why sensors "
                  "upwind and downwind of the truck queue are the right next test.", ""]
        IS = _r(RQ, "rq1_trucks_idling_physics", "idling_slope.csv")
        IC = _r(RQ, "rq1_trucks_idling_physics", "idling_contribution.csv")
        IF = _r(RQ, "rq1_trucks_idling_physics", "forecast_with_idling_physics.csv")
        if IS is not None and IC is not None:
            s0, s1 = IS.iloc[0], IS.iloc[1]
            c = IC.set_index("condition")
            L += ["**How many µg/m³ do idling trucks add?** Physics input: idling trucks = arrival rate × wait (Little's law), "
                  "divided by wind speed (dilution) and weighted by how directly the wind blows from the customs plaza. At the "
                  f"Peace Bridge each unit of this idling load adds {s0.value:.2f} [{s0.ci95_low:.2f}–{s0.ci95_high:.2f}] µg/m³ to the "
                  f"local layer (clock-controlled); e.g. 250 trucks/h with a 3 m/s wind straight from the plaza ≈ {s1.value:.1f} µg/m³. "
                  f"Idling trucks are {c.at['all hours', 'idling_share_pct']:.1f} % of the near-road PM2.5 on average, "
                  f"{c.at['busy weekday hours, wind from the plaza', 'idling_share_pct']:.1f} % on busy weekday hours with wind from the plaza "
                  f"and {c.at['busy weekday hours, wind from the plaza, wind < 3 m/s', 'idling_share_pct']:.0f} % when that wind is also light.", ""]
            if IF is not None:
                L += ["As a forecast input it still adds no detectable skill at either crossing (largest change "
                      f"{IF.change_pct.abs().max():.2f} %, none significant), even at Pacific Highway where measured waits give the real "
                      "number of idling trucks: it explains how much trucks add, not when the regional air will change.", ""]
        L += ["![](results/figures/09_rq1_traffic_with_without_trucks.png)", "![](results/figures/18_trucks_follow_the_clock.png)",
              "![](results/figures/19_rq1_trucks_local_layer_peace_bridge.png)",
              "![](results/figures/20_rq1_idling_trucks_physics_peace_bridge.png)", ""]

    Hz = _r(RQ, "forecast_horizons_three_bridges", "horizon_results.csv")
    if Hz is not None:
        L += ["## 6. How far ahead can it forecast?", "",
              Hz.pivot(index="horizon_h", columns="site", values="R2_model").round(2).rename_axis("hours ahead (R²)").to_markdown(), "",
              "![](results/figures/08_forecast_horizons_three_bridges.png)", ""]
    AI = _r(RQ, "all_inputs_every_horizon", "all_inputs_by_horizon.csv")
    if AI is not None:
        t = AI.assign(**{"TP/FN/FP/TN": AI.TP.astype(str) + " / " + AI.FN.astype(str) + " / " + AI.FP.astype(str) + " / " + AI.TN.astype(str)})
        t = t[["horizon_h", "model", "inputs", "RMSE", "R2", "TP/FN/FP/TN", "recall", "precision", "false_alarm_rate", "recall_fold_sd"]]
        L += ["### Every input in one model (World Trade Bridge, 2025)", "",
              "One model with all 56 realistic inputs (sensor inputs + upwind monitors + CAMS + day-ahead weather forecast + "
              "rain, pressure, mixing height, smoke map) next to the 21-input sensor model and persistence, same folds.", "",
              t.round(3).to_markdown(index=False), ""]

    for title, f, fig in [("## 7. Which extra data improve the forecast", ("extra_data_sources", "extra_data_sources.csv"), "10_extra_data_sources_gain.png"),
                          ("### Upwind monitors and air-quality forecast", ("upwind_monitors_and_air_quality_forecast", "upwind_and_air_quality.csv"), None),
                          ("### Perfect weather forecast (upper bound)", ("perfect_weather_forecast", "perfect_forecast_upper_bound.csv"), None)]:
        G = _r(RQ, *f)
        if G is not None:
            G = G.assign(change_pct=G.change_pct.round(2))
            P = G.pivot_table(index="model", columns="horizon_h", values="change_pct").round(2)
            L += [title, "", "% change in forecast error (negative = better):", "", P.to_markdown(), ""]
            if fig:
                L += [f"![](results/figures/{fig})", ""]

    W = _r(RQ, "weather_inputs", "pm25_by_weather_condition.csv")
    if W is not None:
        g = W[W.condition == "wind direction"].set_index("value")
        L += ["### Which weather brings high PM2.5", "",
              f"Wind from the south-east: {g.at['SE', 'pct_hours_ge20']:.0f} % of hours ≥ 20 µg/m³; from the north: "
              f"{g.at['N', 'pct_hours_ge20']:.0f} % (farm-burning smoke from Mexico and Central America arrives on south-east winds in spring).",
              "", "![](results/figures/11_high_pm25_by_wind_direction.png)", ""]

    SV = _r(RQ, "model_comparison_svm", "svm_vs_rf_gb.csv")
    if SV is not None:
        L += ["## 8. Model choice", "", SV[["model", "RMSE", "R2", "change_pct", "ci95_low", "ci95_high", "significant"]].round(3).to_markdown(index=False),
              "", "(change vs Random Forest + Gradient Boosting; positive = worse)", ""]

    E = _r(DEC, "energy_2025_test_period", "energy_by_policy.csv")
    E26 = _r(DEC, "energy_fall_2026", "energy_by_policy.csv")
    if E is not None:
        cols = ["policy", "energy_Wh_per_day", "energy_saved_vs_1min_pct", "pct_high_hours_sampled_fast", "pct_onset_hours_sampled_fast", "battery_min_pct", "dead_hours"]
        sel = lambda X: X[(X.firmware == "careful_firmware") & (X.solar == "realistic")][cols].round(2)  # noqa: E731
        L += ["## 9. RQ2: does adaptive sampling save energy? (decision making)", "",
              "2025 test period, careful firmware, realistic solar:", "", sel(E).to_markdown(index=False), ""]
        if E26 is not None:
            L += ["Fall 2026 (frozen model):", "", sel(E26).to_markdown(index=False), ""]
        L += ["![](results/figures/14_rq2_energy_by_sampling_policy.png)", "![](results/figures/12_probability_reliability.png)",
              "![](results/figures/13_controller_decision_surface.png)", ""]

    TW = _r(OUT["twin"], "twin_summary.csv")
    if TW is not None:
        L += ["## 10. Digital twin (3 nodes + gateway, fall 2026)", "", TW.round(2).to_markdown(index=False), "",
              "![](results/figures/15_digital_twin_nodes.png)", ""]
    open(os.path.join(ROOT, "RESULTS_SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("wrote RESULTS_SUMMARY.md")

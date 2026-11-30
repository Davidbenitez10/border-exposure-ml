"""
Stage 6c - ENERGY (research question 2): does adaptive sampling save energy and still catch high-PM2.5 hours?

Replays the test period hour by hour for each sampling policy:
  fixed 1, 2, 5, 10, 15 min    always the same interval
  adaptive                     fuzzy controller only
  adaptive+alert               fuzzy controller, 1 min whenever the model alerts
  final                        fuzzy controller + supervisor (alert, escalation, hysteresis)  <- deployed
  final+fallback / -no-escalation / -no-hysteresis    the supervisor with one rule changed (ablation)
using the model's OUT-OF-SAMPLE probabilities and alerts (stage 4), solar charging from PVWatts monthly sun hours
shaped by the sun's elevation and airport cloud reports, and node energy from datasheets (Heltec V4, SPS30,
MiniBoost, Samsung 35E cells). Replace the datasheet numbers with INA219 measurements when the nodes are built.
"""
import os

import numpy as np
import pandas as pd

from .config import TZ
from .controller import Supervisor, sampling_interval, sun_factor



# ---------------- PVWatts, World Trade Bridge (27.61 N, 99.54 W), tilt 27, azimuth 180 ----------
PSH = {1: 5.04, 2: 5.42, 3: 5.76, 4: 6.18, 5: 6.08, 6: 6.46, 7: 6.54, 8: 6.93, 9: 6.10, 10: 5.73,
       11: 4.98, 12: 4.51}                      # kWh/m2/day on the panel = peak sun hours

# ---------------- hardware (datasheets) ----------------
V_BAT = 3.7                                     # battery voltage under load
BATTERY_WH = 2 * 3.5 * 3.6                      # 2 x Samsung INR18650-35E in parallel = 25.2 Wh
PANEL_W = 5.0                                   # Heltec solar kit panel
SPS30_W = 5.0 * 0.055 / 0.88                    # 55 mA @ 5 V through MiniBoost (88 %) = 0.3125 W
T_ON = 60                                       # s: 30 s stabilise + 30 s average (Sensirion app note)
LORA_J = V_BAT * 0.290 * 0.2                    # 14 dBm TX 290 mA, ~0.2 s airtime
WAKE_J = V_BAT * 0.032 * 2                      # ~2 s of boot / read / pack at 32 mA

SCENARIOS = {
    # ESP32 light-sleeps while the SPS30 runs (0.75 mA); sensors powered off in sleep (~0.5 mA total)
    "careful_firmware": dict(esp_wait_A=0.00075, sleep_W=V_BAT * 0.0005),
    # ESP32 stays awake at 240 MHz while the SPS30 runs (32 mA); sensors left powered in sleep
    "simple_firmware": dict(esp_wait_A=0.032, sleep_W=0.015),
}
SOLAR_EFF = {"realistic": 0.60, "pessimistic": 0.40}   # heat, dust, non-MPPT charger, Li-ion charge loss


def sample_joules(esp_wait_A):
    return SPS30_W * T_ON + V_BAT * esp_wait_A * T_ON + LORA_J + WAKE_J


def hourly_energy_wh(interval_min, e_sample, sleep_w):
    n = 60.0 / interval_min
    awake = min(3600.0, n * (T_ON + 2))
    return (n * e_sample + sleep_w * (3600 - awake)) / 3600




def solar_wh(idx_utc, cloud, eff):
    loc = idx_utc.tz_convert(TZ)
    shape = pd.Series(sun_factor(loc), index=idx_utc) * cloud.reindex(idx_utc).ffill().bfill().fillna(1)
    month = loc.month
    out = pd.Series(0.0, index=idx_utc)
    for m in np.unique(month):
        sel = month == m
        days = sel.sum() / 24
        daily_shape = shape[sel].sum() / days
        # a month with only night hours in the window (e.g. the evening of 31 Aug) gets no sun, not 0/0
        out[sel] = PANEL_W * eff * PSH[m] * shape[sel] / daily_shape if daily_shape > 0 else 0.0
    return out


def replay(risk, solar, e_sample, sleep_w, policy, alert=None, pm_now=None, avail=None, start_soc=0.8):
    soc = start_soc * BATTERY_WH
    ivs, socs, dead = [], [], []
    loc = risk.index.tz_convert(TZ)
    sun = sun_factor(loc) > 0.05
    al = np.zeros(len(risk), bool) if alert is None else alert.values
    pm = np.full(len(risk), np.nan) if pm_now is None else pm_now.values
    av = np.ones(len(risk), bool) if avail is None else np.asarray(avail)
    sup = None
    if str(policy).startswith("final"):
        opts = {"final": {}, "final+fallback": dict(fallback=True), "final-no-escalation": dict(escalation=False),
                "final-no-hysteresis": dict(hysteresis=False)}[policy]
        sup = Supervisor(**opts)
    for r, g, s, a, pmn, fav in zip(risk.values, solar.values, sun, al, pm, av):
        if sup is not None:
            iv = sup.step(r, a, 100 * soc / BATTERY_WH, float(s), pmn, bool(fav))
        elif policy in ("adaptive", "adaptive+alert"):
            iv = sampling_interval(r, 100 * soc / BATTERY_WH, float(s))
            if policy == "adaptive+alert" and a and soc / BATTERY_WH > 0.25:
                iv = 1.0                        # model alert (incl. early warning) -> continuous sampling
        else:
            iv = float(policy)
        need = hourly_energy_wh(iv, e_sample, sleep_w)
        avail = soc + g
        if avail >= need:
            soc = min(BATTERY_WH, avail - need); dead.append(False)
        else:                                   # brown-out: no samples this hour
            soc = min(BATTERY_WH, avail); dead.append(True); iv = np.inf
        ivs.append(iv); socs.append(100 * soc / BATTERY_WH)
    return np.array(ivs), np.array(socs), np.array(dead)


POLICIES = [1, 2, 5, 10, 15, "adaptive", "adaptive+alert", "final", "final+fallback",
            "final-no-escalation", "final-no-hysteresis"]


def compare_policies(P, cloud, model="sensor_model", out=None, level=20.0):
    """P = test predictions from stage 4 (one row per test hour). Returns one row per firmware x solar x policy."""
    idx = pd.date_range(P.index.min(), P.index.max(), freq="h", tz="UTC")
    # row t holds the forecast made at the end of hour t for hour t+1 -> it sets hour t+1's interval
    risk = P[model + "_p"].reindex(idx).ffill().fillna(0)
    y_ev = P["y_event"].reindex(idx)
    onset = ((P["y_event"] == 1) & (P["pm25_now"] < level)).reindex(idx).fillna(False).astype(bool)
    alert = P[model + "_alert"].reindex(idx).fillna(0).astype(bool)
    pm_now = P["pm25_now"].reindex(idx)
    avail = idx.isin(P.index)
    hours_next = idx + pd.Timedelta(hours=1)
    rows, traces = [], {}
    for scen, cfg in SCENARIOS.items():
        e_s = sample_joules(cfg["esp_wait_A"])
        for eff_name, eff in SOLAR_EFF.items():
            sol = pd.Series(solar_wh(hours_next, cloud, eff).values, index=idx)
            for pol in POLICIES:
                iv, soc, dead = replay(risk, sol, e_s, cfg["sleep_W"], pol, alert, pm_now, avail)
                use = np.array([0 if d else hourly_energy_wh(v, e_s, cfg["sleep_W"]) for v, d in zip(iv, dead)])
                ev = (y_ev == 1).values
                iv_ev = np.where(np.isinf(iv), 60.0, iv)
                days = len(idx) / 24
                rows.append(dict(
                    firmware=scen, solar=eff_name, policy=pol if isinstance(pol, str) else f"fixed {pol} min",
                    energy_Wh_per_day=use.sum() / days, solar_Wh_per_day=sol.sum() / days,
                    battery_min_pct=soc.min(), dead_hours=int(dead.sum()), high_hours=int(ev.sum()),
                    pct_high_hours_sampled_fast=100 * np.mean(iv_ev[ev] <= 2.0),
                    pct_onset_hours_sampled_fast=100 * np.mean(iv_ev[onset.values] <= 2.0),
                    mean_interval_high_hours_min=iv_ev[ev].mean(), mean_interval_clean_hours_min=iv_ev[(y_ev == 0).values].mean(),
                    samples_per_day=np.sum(np.where(np.isinf(iv), 0, 60 / iv)) / days))
                if eff_name == "realistic" and scen == "careful_firmware":
                    traces[rows[-1]["policy"]] = soc
    R = pd.DataFrame(rows)
    always = R[(R.policy == "fixed 1 min")].set_index(["firmware", "solar"]).energy_Wh_per_day
    R["energy_saved_vs_1min_pct"] = [100 * (1 - r.energy_Wh_per_day / always[(r.firmware, r.solar)]) for r in R.itertuples()]
    T = pd.DataFrame(traces, index=idx)
    if out:
        os.makedirs(out, exist_ok=True)
        R.round(3).to_csv(os.path.join(out, "energy_by_policy.csv"), index=False)
    return R, T

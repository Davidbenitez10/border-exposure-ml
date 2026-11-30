"""
Stage 6b - SAMPLING CONTROLLER (decision making, part 2): how often the sensor samples next hour.

Two layers, chosen after comparing 11 sampling policies on a full year (see energy.py and results/06):
  1. FUZZY CONTROLLER (Mamdani). Inputs: event probability from the model (0-1), battery charge (%),
     sun (1 = the panel is charging). Output: minutes between PM2.5 samples (1 ... 15).
     Sample densely when a high hour is likely, never drain the battery, be more careful at night.
  2. SUPERVISOR (rules around the fuzzy controller):
       alert -> fast mode      any model alert switches to 1-minute sampling (if battery > 25 %)
       escalation              while measured PM2.5 >= the event level, stay in fast mode
       hysteresis + dwell      leave fast mode only after 2 hours AND once the probability is < 0.10
     This combination ("final") caught the most high hours per watt-hour in the comparison.
"""
import numpy as np



def trap(x, a, b, c, d):
    x = np.asarray(x, float)
    up = np.ones_like(x) if b == a else (x - a) / (b - a)
    down = np.ones_like(x) if d == c else (d - x) / (d - c)
    return np.clip(np.minimum(np.minimum(up, 1), down), 0, 1)


RISK = {"low": (0, 0, 0.1, 0.25), "medium": (0.1, 0.25, 0.4, 0.6), "high": (0.4, 0.6, 1, 1)}
BATT = {"critical": (0, 0, 15, 25), "low": (15, 25, 35, 50), "ok": (35, 50, 100, 100)}
INTERVAL = {"dense": (1, 1, 1.5, 3), "normal": (2, 4, 6, 8), "sparse": (6, 10, 15, 15)}
Z = np.linspace(1, 15, 141)
OUT = {k: trap(Z, *v) for k, v in INTERVAL.items()}

RULES = [
    ({"risk": "high", "batt": "ok"}, "dense"),
    ({"risk": "high", "batt": "low", "sun": "day"}, "dense"),
    ({"risk": "high", "batt": "low", "sun": "night"}, "normal"),
    ({"risk": "medium", "batt": "ok"}, "normal"),
    ({"risk": "medium", "batt": "low"}, "normal"),
    ({"risk": "low", "batt": "ok", "sun": "day"}, "normal"),
    ({"risk": "low", "batt": "ok", "sun": "night"}, "sparse"),
    ({"risk": "low", "batt": "low"}, "sparse"),
    ({"batt": "critical"}, "sparse"),
]


def sampling_interval(risk, battery, sun):
    risk, battery, sun = (np.atleast_1d(np.asarray(v, float)) for v in (risk, battery, sun))
    mu = {"risk": {k: trap(risk, *p) for k, p in RISK.items()},
          "batt": {k: trap(battery, *p) for k, p in BATT.items()},
          "sun": {"day": sun, "night": 1 - sun}}
    agg = np.zeros((risk.size, Z.size))
    for ante, cons in RULES:
        a = np.ones(risk.size)
        for var, term in ante.items():
            a = np.minimum(a, mu[var][term])
        agg = np.maximum(agg, np.minimum(a[:, None], OUT[cons][None, :]))
    den = agg.sum(1)
    out = np.where(den > 0, (agg * Z).sum(1) / np.where(den > 0, den, 1), 15.0)
    return out if out.size > 1 else float(out[0])



class Supervisor:
    """Rules around the fuzzy controller:

      alert -> fast mode   any model alert switches to 1-min sampling (if battery > reserve)
      escalation           while measured PM2.5 >= the event level, stay in fast mode
      hysteresis + dwell   leave fast mode only after `dwell_h` hours AND once risk < `off_p`
      fallback (OFF)       fast mode when no forecast is available. Tested and rejected: +0.5 Wh/day for no
                           measured gain (the no-forecast hours are gaps in TCEQ data, which a node does not have)
    Each rule can be switched off to measure its effect (model/energy_test.py).
    """

    def __init__(self, off_p=0.10, dwell_h=2, reserve_pct=25.0, event_level=20.0,
                 escalation=True, fallback=False, hysteresis=True):
        self.off_p, self.dwell_h, self.reserve, self.level = off_p, dwell_h, reserve_pct, event_level
        self.escalation, self.fallback, self.hysteresis = escalation, fallback, hysteresis
        self.fast, self.hours_in_mode = False, 0

    def step(self, risk, alert, battery_pct, sun, pm_now=np.nan, forecast_available=True):
        trigger = bool(alert)
        trigger |= self.escalation and np.isfinite(pm_now) and pm_now >= self.level
        trigger |= self.fallback and not forecast_available
        if trigger:
            if not self.fast:
                self.hours_in_mode = 0
            self.fast = True
        elif self.fast:
            keep = self.hysteresis and (self.hours_in_mode < self.dwell_h or risk >= self.off_p)
            if not keep:
                self.fast, self.hours_in_mode = False, 0
        self.hours_in_mode += 1
        if self.fast and battery_pct > self.reserve:
            return 1.0
        return float(sampling_interval(risk, battery_pct, sun))


def sun_factor(ts_local):
    """Clear-sky fraction of panel output from the sun's elevation at Laredo (27.55 N)."""
    h = ts_local.hour + 0.5
    doy = ts_local.dayofyear
    decl = 23.44 * np.sin(np.deg2rad(360 / 365 * (doy - 81)))
    noon = np.where(np.asarray([str(z) for z in ts_local.strftime("%Z")]) == "CDT", 13.65, 12.65)
    el = np.arcsin(np.sin(np.deg2rad(27.55)) * np.sin(np.deg2rad(decl)) +
                   np.cos(np.deg2rad(27.55)) * np.cos(np.deg2rad(decl)) * np.cos(np.deg2rad(15 * (h - noon))))
    return np.clip(np.sin(el), 0, None)

"""
Stage 3a - MODEL INPUTS. Built in ONE place, so training, testing, the live gateway and the digital twin always
compute them exactly the same way.

Timing rule: the forecast for hour t+h is issued at the END of hour t. A row may only hold what is known by then:
the hourly PM2.5 of hour t, the airport observation made during hour t, the truck value for hour t, upwind
monitors up to hour t, and forecasts that were already issued for the target hour.

SENSOR MODEL (1 h ahead), 21 inputs
  clock (7)     hour, weekday, month as sin/cos pairs + weekend flag           (America/Chicago civil time)
  PM2.5 (5)     now, 1 h ago, 24 h ago, 3-h average, 24-h average
  weather (7)   temperature, dew point, humidity, wind speed, calm flag, wind direction as sin/cos
  trucks (2)    CBP average commercial wait for this hour, commercial bridge open (0/1)

EARLY-WARNING MODEL (3, 6, 12, 24 h ahead) = the 21 inputs plus
  upwind (12)            PM2.5 now / 3-h mean / 3-h change in the Rio Grande Valley, Corpus Christi coast,
                         Eagle Pass and San Antonio
  air-quality fcst (8)   CAMS PM2.5, dust, CO, aerosol optical depth: now and for the target hour
  weather fcst (~9)      forecast issued the day before for the target hour (temperature, humidity, dew point,
                         rain, pressure, wind speed, wind direction, clouds)
"""
import numpy as np
import pandas as pd

from . import data_acquisition as A
from .config import EVENT_LEVEL, TZ

CAL = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_weekend"]
PM = ["pm25_now", "pm25_lag1h", "pm25_lag24h", "pm25_avg_3h", "pm25_avg_24h"]
WX = ["temp_c", "dewpoint_c", "rh", "wind_speed", "calm", "wind_sin", "wind_cos"]
TRUCKS = ["truck_wait_min", "bridge_open"]                    # World Trade Bridge truck inputs
BASE = CAL + PM + WX                                          # the 19 environmental inputs
SENSOR_FEATURES = BASE + TRUCKS                               # the sensor model's 21 inputs
TRUCK_COUNTS = ["trucks_to_us", "trucks_to_us_lag24h", "trucks_all", "trucks_all_lag24h"]   # Peace Bridge / Pacific Highway
WAIT_MEASURED = ["wait_to_us_min", "wait_to_us_min_lag24h"]                                 # Pacific Highway
CAMS_VARS = ["pm2_5", "dust", "carbon_monoxide", "aerosol_optical_depth"]


def build_features(d, horizon=1, th=EVENT_LEVEL, tz=TZ):
    """Hourly data -> inputs + targets for a forecast `horizon` hours ahead.

    d must hold the WX_COLS of data_acquisition (pm25, temperature_c, dew_point_c, relative_humidity,
    wind_speed_ms, wind_direction_deg) and may hold truck columns.
    Targets: target_pm25 = PM2.5 `horizon` hours later; target_event = 1 if it is >= th.
    """
    f = pd.DataFrame(index=d.index)
    loc = d.index.tz_convert(tz)
    f["timestamp_local"] = loc.strftime("%Y-%m-%d %H:%M %Z")
    h, dow, m = loc.hour, loc.dayofweek, loc.month
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * (m - 1) / 12), np.cos(2 * np.pi * (m - 1) / 12)
    f["is_weekend"] = (dow >= 5).astype(int)

    pm = d["pm25"].clip(lower=0)                     # negative readings are instrument noise -> 0
    f["pm25_now"] = pm
    f["pm25_lag1h"] = pm.shift(1)
    f["pm25_lag24h"] = pm.shift(24)
    f["pm25_avg_3h"] = pm.rolling(3, min_periods=2).mean()
    f["pm25_avg_24h"] = pm.rolling(24, min_periods=12).mean()

    ws = d["wind_speed_ms"]
    calm = ws < 0.5                                  # calm wind has no direction
    rad = np.deg2rad(d["wind_direction_deg"])
    f["temp_c"], f["dewpoint_c"], f["rh"] = d["temperature_c"], d["dew_point_c"], d["relative_humidity"]
    f["wind_speed"] = ws
    f["calm"] = calm.astype(float).where(ws.notna())
    f["wind_sin"] = np.where(calm, 0.0, np.sin(rad))
    f["wind_cos"] = np.where(calm, 0.0, np.cos(rad))

    for c in ("truck_wait_min", "bridge_open"):                         # World Trade Bridge
        if c in d:
            f[c] = d[c]
    for c in ("trucks_to_us", "trucks_all", "wait_to_us_min"):         # other crossings (real hourly values)
        if c in d:
            f[c] = d[c]
            f[c + "_lag24h"] = d[c].shift(24)

    nxt = pm.shift(-horizon)
    f["target_pm25"] = nxt
    f["target_event"] = (nxt >= th).astype(float).where(nxt.notna())
    f["onset"] = (f["target_event"] == 1) & (pm < th)                  # clean now, high at the target hour
    f["eligible"] = pm.notna() & nxt.notna()
    return f


def add_early_warning_inputs(F, horizon, upwind=True, air_quality=True, weather_fcst=True):
    """Add the early-warning inputs to a feature table F (in place). Returns the list of added columns."""
    cols = []
    if upwind:
        R = A.upwind_monitors(F.index)
        for r in R:
            s = R[r]
            F[f"{r}_now"], F[f"{r}_avg3"], F[f"{r}_chg3"] = s, s.rolling(3, min_periods=2).mean(), s - s.shift(3)
            cols += [f"{r}_now", f"{r}_avg3", f"{r}_chg3"]
    if air_quality:
        aq = A.air_quality_forecast(F.index)
        for c in CAMS_VARS:
            F[f"cams_{c}_now"], F[f"cams_{c}_target"] = aq[c], aq[c].shift(-horizon)
            cols += [f"cams_{c}_now", f"cams_{c}_target"]
    if weather_fcst:
        wf = A.weather_forecast(F.index, "day_ahead")
        for c in wf.columns:
            F[f"wfc_{c}"] = wf[c].shift(-horizon)          # forecast value for the target hour, issued the day before
            cols.append(f"wfc_{c}")
    return cols


def wtb_table(horizon=1, years=(2024, 2025), early_warning=False, upwind=True):
    """World Trade Bridge feature table for one horizon. Returns (F, feature_list)."""
    D = A.load_wtb(years)
    F = build_features(D, horizon=horizon)
    feats = list(SENSOR_FEATURES)
    if early_warning:
        feats += add_early_warning_inputs(F, horizon, upwind=upwind)
    return F, feats

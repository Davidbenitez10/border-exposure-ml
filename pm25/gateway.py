"""
Stage 6d - THE GATEWAY'S HOURLY DECISION (live use): last hours of data -> forecast, range, probability, alert,
and the sensor's next sampling interval. Used by the digital twin and the dashboard, and ready for the real
gateway (Raspberry Pi or a Databricks job) once the nodes send data.

Input: an hourly table (UTC index, at least the last 25 hours) with
    pm25 (calibrated node value), temperature_c, dew_point_c, relative_humidity, wind_speed_ms,
    wind_direction_deg, truck_wait_min, bridge_open
If no airport weather has arrived for 3 hours, the BACKUP model (PM2.5 history only) is used automatically.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import TZ
from .controller import Supervisor, sun_factor
from .features import build_features
from .models import forecast

BACKUP_AFTER_H = 3


def predict_next_hour(hourly, bundle, battery_pct, state=None):
    """One live decision. `state` (dict) keeps the controller's mode from one hour to the next."""
    with threadpool_limits(limits=1):      # one row at a time: extra threads only slow it down
        return _predict_next_hour(hourly, bundle, battery_pct, state)


def _predict_next_hour(hourly, bundle, battery_pct, state=None):
    bundle["model"].rf.n_jobs = 1          # one row at a time: threads only add overhead
    F = build_features(hourly, horizon=1, th=bundle["event_level"])
    row = F.iloc[[-1]]
    pm_now = float(row["pm25_now"].iloc[0])
    if not np.isfinite(pm_now):
        raise ValueError("no PM2.5 for the latest hour")
    weather_missing = F[["temp_c", "dewpoint_c", "wind_speed"]].iloc[-BACKUP_AFTER_H:].isna().all().all()
    if weather_missing and bundle.get("backup") is not None:
        p = float(bundle["backup"].prob(row)[0])
        alert = bool(bundle["backup"].alert([p], [pm_now])[0])
        fc, lo, hi, used = None, None, None, "backup (PM2.5 history only)"
    else:
        r = forecast(bundle, row).iloc[0]
        p, alert, fc, lo, hi, used = float(r.probability), bool(r.alert), float(r.forecast), float(r.low_10), float(r.high_90), "sensor model"
    nxt = row.index[0] + pd.Timedelta(hours=1)
    sun = float(sun_factor(pd.DatetimeIndex([nxt]).tz_convert(TZ))[0] > 0.05)
    sup = Supervisor()
    if state:
        sup.fast, sup.hours_in_mode = bool(state.get("fast", False)), int(state.get("hours_in_mode", 0))
    interval = sup.step(p, alert, battery_pct, sun, pm_now, forecast_available=True)
    if state is not None:
        state.update(fast=sup.fast, hours_in_mode=sup.hours_in_mode)
    return dict(for_hour_utc=nxt, model_used=used, pm25_now=pm_now, forecast=fc, low_10=lo, high_90=hi,
                probability=p, alert=alert, alert_type=("early warning" if pm_now < bundle["event_level"] else "episode") if alert else "none",
                sampling_interval_min=float(interval), fast_mode=sup.fast)

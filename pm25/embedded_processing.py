"""
Stage 2 - EMBEDDED PROCESSING: what runs ON the solar sensor node (ESP32 + Sensirion SPS30 + SHT45).

This Python module is the REFERENCE implementation. The same functions are written in portable C in
embedded/firmware/node_processing.c (unit-tested against this module's numbers), ready to drop into the
node firmware.

Every hour the node:
  1. wakes up every `interval` minutes (set by the gateway's controller), runs the SPS30 for 60 s and keeps
     one PM2.5 reading and one SHT45 humidity reading
  2. QUALITY-CHECKS each reading: out of range, stuck sensor, isolated spike
  3. averages the valid readings of the hour (needs >= 3 valid readings to call the hour complete)
  4. CORRECTS the hourly mean for humidity (optical sensors read high in humid air) and CALIBRATES it with the
     equation fitted beside the state monitor (co-location, 2-3 weeks):
         PM_dry        = PM_raw / (1 + 0.25 * f / (1 - f)),  f = RH/100 (max 0.95)     kappa-Koehler growth
         PM_calibrated = a * PM_dry + b * RH + c                                       unit bias + what is left
  5. packs a 13-byte LoRa message (node, hour, raw and calibrated PM2.5, humidity, battery, samples, flags)
  6. receives the next sampling interval from the gateway (1 byte downlink) and goes back to sleep
"""
import struct

import numpy as np
import pandas as pd

PM_MIN, PM_MAX = 0.0, 1000.0      # SPS30 measuring range (ug/m3)
STUCK_N = 5                       # the same value this many times in a row = stuck sensor
SPIKE_FACTOR, SPIKE_ABS = 5.0, 50.0   # a reading > 5x the hour's median AND > median + 50 = spike
MIN_VALID = 3                     # valid readings needed for a complete hour
EPOCH = pd.Timestamp("2020-01-01", tz="UTC")
FLAG_COMPLETE, FLAG_STUCK, FLAG_RANGE, FLAG_SPIKE = 1, 2, 4, 8
PAYLOAD_FORMAT = "<BIHHBBBB"      # little-endian: node, hour index, raw*10, cal*10, rh, battery, n, flags (13 bytes)


def qc_readings(pm):
    """Quality check of one hour of readings. Returns (valid mask, flags)."""
    pm = np.asarray(pm, float)
    flags = 0
    valid = np.isfinite(pm) & (pm >= PM_MIN) & (pm <= PM_MAX)
    if (~valid & np.isfinite(pm)).any():
        flags |= FLAG_RANGE
    run = 1
    for i in range(1, len(pm)):                       # stuck: same value STUCK_N times in a row
        run = run + 1 if pm[i] == pm[i - 1] else 1
        if run >= STUCK_N:
            flags |= FLAG_STUCK
            valid[i - STUCK_N + 1:i + 1] = False
    if valid.sum() >= 3:                              # spikes, judged against the median of the valid readings
        med = np.median(pm[valid])
        spike = valid & (pm > SPIKE_FACTOR * max(med, 1.0)) & (pm > med + SPIKE_ABS)
        if spike.any():
            flags |= FLAG_SPIKE
            valid &= ~spike
    return valid, flags


def humidity_growth_correction(pm, rh, kappa=0.25):
    """Optional physical correction: optical sensors read high in humid air (particles take up water).
    pm_dry = pm / (1 + kappa * f / (1 - f)), f = RH/100 capped at 0.95 (kappa-Koehler)."""
    f = np.clip(np.asarray(rh, float), 0, 95) / 100
    return np.asarray(pm, float) / (1 + kappa * f / (1 - f))


def calibrate(pm_raw, rh, coef):
    """PM_calibrated = a * PM_dry + b * RH + c (PM_dry = humidity-corrected raw), never below 0."""
    a, b, c = coef
    return np.maximum(0.0, a * humidity_growth_correction(pm_raw, rh) + b * np.asarray(rh, float) + c)


def fit_calibration(pm_raw_hourly, rh_hourly, pm_reference_hourly):
    """Least-squares fit of the calibration equation during co-location beside the state monitor (2-3 weeks)."""
    X = np.c_[humidity_growth_correction(pm_raw_hourly, rh_hourly), rh_hourly, np.ones(len(pm_raw_hourly))]
    y = np.asarray(pm_reference_hourly, float)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    coef, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    pred = X[ok] @ coef
    stats = dict(a=coef[0], b=coef[1], c=coef[2], hours=int(ok.sum()),
                 rmse_raw=float(np.sqrt(np.mean((np.asarray(pm_raw_hourly, float)[ok] - y[ok]) ** 2))),
                 rmse_calibrated=float(np.sqrt(np.mean((pred - y[ok]) ** 2))),
                 r2=float(1 - np.sum((y[ok] - pred) ** 2) / np.sum((y[ok] - y[ok].mean()) ** 2)))
    return tuple(coef), stats


def hourly_summary(pm_readings, rh_readings, coef):
    """One hour of readings -> the numbers the node sends."""
    valid, flags = qc_readings(pm_readings)
    n = int(valid.sum())
    if n >= MIN_VALID:
        flags |= FLAG_COMPLETE
    raw = float(np.mean(np.asarray(pm_readings, float)[valid])) if n else np.nan
    rh = float(np.nanmean(rh_readings)) if len(rh_readings) else np.nan
    cal = float(calibrate(raw, rh if np.isfinite(rh) else 60.0, coef)) if n else np.nan
    return dict(pm25_raw=raw, pm25_calibrated=cal, rh=rh, n_valid=n, n_total=len(pm_readings), flags=flags)


def encode_payload(node_id, hour_utc, s, battery_pct):
    """13-byte LoRa uplink message."""
    t = pd.Timestamp(hour_utc)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    hour_index = int((t - EPOCH) / pd.Timedelta(hours=1))
    rnd = lambda v: int(np.floor(v + 0.5))       # round half away from zero, like C lroundf()  # noqa: E731
    to10 = lambda v: 0xFFFF if not np.isfinite(v) else rnd(min(max(v, 0), 6553.4) * 10)  # noqa: E731
    rh = 255 if not np.isfinite(s["rh"]) else rnd(min(max(s["rh"], 0), 100))
    return struct.pack(PAYLOAD_FORMAT, node_id, hour_index, to10(s["pm25_raw"]), to10(s["pm25_calibrated"]),
                       rh, rnd(min(max(battery_pct, 0), 100)), min(s["n_valid"], 255), s["flags"])


def decode_payload(msg):
    node, hi, raw, cal, rh, batt, n, flags = struct.unpack(PAYLOAD_FORMAT, msg)
    un = lambda v: np.nan if v == 0xFFFF else v / 10  # noqa: E731
    return dict(node_id=node, hour_utc=EPOCH + pd.Timedelta(hours=hi), pm25_raw=un(raw), pm25_calibrated=un(cal),
                rh=np.nan if rh == 255 else rh, battery_pct=batt, n_valid=n, flags=flags,
                complete=bool(flags & FLAG_COMPLETE))


def demo(seed=7):
    """A worked example: simulate a co-location period, fit the calibration, process one hour, pack it."""
    rng = np.random.default_rng(seed)
    ref = np.clip(rng.gamma(4, 2.5, 21 * 24), 0, None)                 # 3 weeks of reference hourly PM2.5
    rh = np.clip(rng.normal(65, 15, len(ref)), 15, 98)
    raw = 1.08 * ref * (1 + 0.25 * (np.clip(rh, 0, 95) / 100) / (1 - np.clip(rh, 0, 95) / 100)) + 0.8 + rng.normal(0, 1, len(ref))
    coef, stats = fit_calibration(raw, rh, ref)
    readings = np.r_[rng.normal(18, 1.5, 9), 140.0, [21.0] * 2]        # one spike
    s = hourly_summary(readings, np.full(len(readings), 70.0), coef)
    msg = encode_payload(1, "2026-10-01 14:00", s, 82)
    return dict(calibration=stats, hour=s, payload_hex=msg.hex(), payload_bytes=len(msg), decoded=decode_payload(msg))

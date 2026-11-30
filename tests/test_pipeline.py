"""Automated checks. Run:  python -m pytest -q tests/        (about 1 minute; no model training needed except
the gateway test, which uses models/sensor_model_1h.joblib if it exists)."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from pm25 import data_acquisition as A  # noqa: E402
from pm25 import embedded_processing as EP  # noqa: E402
from pm25.controller import Supervisor, sampling_interval  # noqa: E402
from pm25.evaluation import confusion, rates  # noqa: E402
from pm25.features import BASE, SENSOR_FEATURES, build_features, wtb_table  # noqa: E402
from pm25.probability import Calibrator  # noqa: E402


@pytest.fixture(scope="module")
def wtb():
    return A.load_wtb()


def test_hourly_timeline_is_continuous(wtb):
    assert (wtb.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert str(wtb.index.tz) == "UTC"


def test_sensor_model_has_21_inputs_with_trucks():
    assert len(SENSOR_FEATURES) == 21 and "truck_wait_min" in SENSOR_FEATURES and len(BASE) == 19


def test_target_is_the_future_and_inputs_are_not(wtb):
    F = build_features(wtb, horizon=6)
    pm = wtb.pm25.clip(lower=0)
    t = F.index[5000]
    assert F.at[t, "target_pm25"] == pm.loc[t + pd.Timedelta(hours=6)] or np.isnan(F.at[t, "target_pm25"])
    assert F.at[t, "pm25_lag1h"] == pm.loc[t - pd.Timedelta(hours=1)] or np.isnan(F.at[t, "pm25_lag1h"])


def test_no_input_changes_when_the_future_changes(wtb):
    """Leakage check: change all PM2.5 AFTER hour t; the inputs at hour t must not move."""
    t = wtb.index[6000]
    F1 = build_features(wtb, horizon=1)
    w2 = wtb.copy()
    w2.loc[w2.index > t, "pm25"] = 999.0
    F2 = build_features(w2, horizon=1)
    pd.testing.assert_series_equal(F1.loc[t, SENSOR_FEATURES], F2.loc[t, SENSOR_FEATURES])


def test_early_warning_forecast_inputs_do_not_use_future_measurements():
    F, feats = wtb_table(horizon=6, early_warning=True)
    assert not any(c.startswith(("future_",)) for c in feats)
    assert all(c in F for c in feats)


def test_clock_inputs_use_local_time_with_dst():
    idx = pd.DatetimeIndex(["2025-03-09 07:00", "2025-03-09 08:00"], tz="UTC")     # DST starts at 2 am CT
    d = pd.DataFrame({c: 1.0 for c in A.WX_COLS}, index=idx)
    F = build_features(d)
    hours = (np.round(np.arctan2(F.hour_sin, F.hour_cos) / (2 * np.pi) * 24) % 24).astype(int).tolist()
    assert hours == [1, 3]


def test_confusion_matrix_arithmetic():
    c = confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    assert c == dict(TP=2, TN=1, FP=1, FN=1)
    r = rates(c)
    assert r["recall_TPR"] == pytest.approx(2 / 3) and r["false_alarm_rate_FPR"] == pytest.approx(0.5)


def test_calibrator_probability_rises_with_forecast():
    rng = np.random.default_rng(0)
    f = rng.uniform(0, 40, 3000)
    y = (f + rng.normal(0, 4, 3000) >= 20).astype(int)
    c = Calibrator(20).fit(f, y, f)
    p = c.prob([5, 15, 25, 35])
    assert np.all(np.diff(p) > 0) and 0 < c.cutoff < 1


def test_controller_limits_and_rules():
    assert 1 <= sampling_interval(0.9, 90, 1) <= 3          # high risk, full battery -> dense
    assert sampling_interval(0.02, 90, 0) >= 8              # low risk at night -> sparse
    assert sampling_interval(0.9, 5, 0) >= 8                # critical battery -> sparse even if risky
    s = Supervisor()
    assert s.step(0.8, True, 80, 1, 15) == 1.0              # alert -> 1-minute sampling
    assert s.step(0.05, False, 80, 1, 25) == 1.0            # PM2.5 still high -> stay fast


def test_embedded_payload_roundtrip():
    s = EP.hourly_summary([12.0, 13.5, 11.8, 12.6], [55, 56, 57, 58], (1.0, 0.0, 0.0))
    m = EP.encode_payload(2, "2026-10-01 14:00", s, 77)
    d = EP.decode_payload(m)
    assert len(m) == 13 and d["node_id"] == 2 and d["battery_pct"] == 77 and d["complete"]
    assert d["pm25_raw"] == pytest.approx(round(s["pm25_raw"], 1), abs=0.051)


def test_embedded_quality_check():
    valid, flags = EP.qc_readings([10, 10, 10, 10, 10, 12, -3, 1500, 11])
    assert flags & EP.FLAG_STUCK and flags & EP.FLAG_RANGE and valid.tolist() == [0, 0, 0, 0, 0, 1, 0, 0, 1]


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_c_firmware_matches_python():
    fw = os.path.join(ROOT, "embedded", "firmware")
    r = subprocess.run("gcc -std=c99 -O2 test_node_processing.c node_processing.c -lm -o /tmp/_t && /tmp/_t",
                       shell=True, cwd=fw, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "models", "sensor_model_1h.joblib")), reason="model not trained")
def test_gateway_decision_and_backup(wtb):
    import joblib
    from pm25.gateway import predict_next_hour
    b = joblib.load(os.path.join(ROOT, "models", "sensor_model_1h.joblib"))
    H = wtb.loc["2025-05-10":"2025-05-11 05:00"].iloc[-30:].copy()
    d = predict_next_hour(H, b, 80, {})
    assert d["model_used"] == "sensor model" and 0 <= d["probability"] <= 1 and 1 <= d["sampling_interval_min"] <= 15
    H.loc[H.index[-4:], ["temperature_c", "dew_point_c", "relative_humidity", "wind_speed_ms", "wind_direction_deg"]] = np.nan
    assert predict_next_hour(H, b, 80, {})["model_used"].startswith("backup")


def test_data_files_are_clean():
    a = A.data_audit()
    assert (a.duplicate_rows.fillna(0) == 0).all(), a[a.duplicate_rows > 0]
    assert (a.outside_physical_range == 0).all(), a[a.outside_physical_range > 0]
    s = A.upwind_sites()
    assert "48-479-0313" not in set(s.site_id)                     # the bridge monitor is not an upwind site
    assert set(s.region) == set(A.REGIONS) and s.km_from_wtb.min() > 100


# ----------------------------------------------------------------------------- extra analyses (Nov 2026)
def test_importance_groups_cover_every_early_warning_input_once():
    from pm25.extra_analyses import _groups
    F, feats = wtb_table(1, early_warning=True)
    G = _groups(feats)
    cols = [c for v in G.values() for c in v]
    assert len(feats) == 50 and sorted(cols) == sorted(feats)


def test_black_carbon_table_is_hourly_utc_and_aligned():
    from pm25.extra_analyses import _peace_bridge_bc_table
    L = _peace_bridge_bc_table()
    assert str(L.index.tz) == "UTC"
    assert (L.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert L.bc_busti.notna().sum() > 3000 and L.trucks_all.notna().sum() > 3000

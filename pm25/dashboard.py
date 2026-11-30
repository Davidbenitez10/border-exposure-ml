"""
Stage 8 - LIVE DASHBOARD for the World Trade Bridge (one self-contained HTML file, no internet needed).

    build()  ->  dashboard/wtb_live_dashboard.html  +  dashboard/live_feed.json

What it shows, hour by hour: PM2.5 now (node 1 and the state monitor), the next-hour forecast with its 80 % range,
the chance of a high hour and the alert, the sensor's sampling interval and battery (controller + digital twin),
the 3/6/12/24-hour early-warning outlook, trucks and weather, a running confusion matrix (TP/FP/FN/TN), forecast
error vs "same as now", energy saved, and the three nodes.

Two modes
  REPLAY (default)  plays fall 2026 one hour at a time, like a live feed (play / pause / speed / slider)
  LIVE              open the page as  wtb_live_dashboard.html?live=1  next to live_feed.json; the page reloads the
                    feed every minute. A gateway or an hourly Databricks job only has to rewrite live_feed.json
                    (notebook 08 shows how) for the dashboard to update as data comes in.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from . import data_acquisition as A
from . import energy as E
from .config import DASHBOARD, EARLY_WARNING_HORIZONS, MODELS, OUT, TZ, ensure
from .controller import sun_factor
from .models import load_bundle

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "dashboard_template.html")


def _v(x, nd=2):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) or pd.isna(x) else round(float(x), nd)


def feed():
    """Assemble one record per hour from the digital twin (nodes, controller, battery), the forward test
    (early-warning forecasts) and the 2026 data (state monitor, weather, trucks)."""
    L = pd.read_csv(os.path.join(OUT["twin"], "twin_log.csv"), parse_dates=["time_utc"])
    n1 = L[L.node == 1].set_index("time_utc")
    others = {k: L[L.node == k].set_index("time_utc") for k in (1, 2, 3)}
    idx = n1.index
    D = A.load_hourly("world_trade_bridge", (2026,)).reindex(idx)
    avg = A.cbp_average_wait(idx)
    livew = A.cbp_live_wait(idx)
    ew = {}
    for h in EARLY_WARNING_HORIZONS:
        f = os.path.join(OUT["evaluation"], "world_trade_bridge_forward_test_2026", f"{h}h_ahead", "test_predictions.csv")
        if os.path.exists(f):
            ew[h] = pd.read_csv(f, index_col=0, parse_dates=True).reindex(idx)
    sun = sun_factor(idx.tz_convert(TZ)) > 0.05
    names = {1: "1 · CAMS 313", 2: "2 · truck queue", 3: "3 · shaded"}
    hours = []
    for k, t in enumerate(idx):
        r = n1.loc[t]
        wl = livew.wait_live_min.iloc[k]
        hours.append(dict(
            t=t.tz_convert(TZ).strftime("%Y-%m-%d %H:%M"), ref=_v(max(D.pm25.iloc[k], 0) if pd.notna(D.pm25.iloc[k]) else None), node=_v(r.pm25_node),
            fc=_v(r.forecast), lo=_v(r.low_10), hi=_v(r.high_90), p=_v(r.probability, 3),
            al=None if pd.isna(r.alert) else int(bool(r.alert)), iv=_v(r.next_interval_min), batt=_v(r.battery_pct, 1),
            used=_v(r.used_wh, 4), solar=_v(r.solar_wh), sun=int(sun[k]),
            wait=_v(wl if pd.notna(wl) else avg.truck_wait_min.iloc[k], 0), wsrc="CBP live" if pd.notna(wl) else "CBP average",
            open=int(avg.bridge_open.iloc[k] or 0), temp=_v(D.temperature_c.iloc[k], 1), rh=_v(D.relative_humidity.iloc[k], 0),
            ws=_v(D.wind_speed_ms.iloc[k], 1), wd=_v(D.wind_direction_deg.iloc[k], 0),
            ew={h: [_v(P.early_warning_model_forecast.iloc[k]), _v(P.early_warning_model_p.iloc[k], 3),
                    int(P.early_warning_model_alert.iloc[k])] for h, P in ew.items() if pd.notna(P.early_warning_model_forecast.iloc[k])},
            nodes=[[names[j], _v(others[j].battery_pct.get(t), 1), _v(others[j].next_interval_min.get(t)),
                    _v(others[j].pm25_node.get(t))] for j in (1, 2, 3)]))
    b = load_bundle("sensor_model_1h")
    c = b["calibrator"]
    s = E.SCENARIOS["careful_firmware"]
    meta = dict(event_level=b["event_level"], cutoff_episode=c.cutoff, cutoff_early_warning=c.cutoff_onset,
                ew_horizons=EARLY_WARNING_HORIZONS, trained_on=b["trained_on"],
                always_on_wh_per_hour=E.hourly_energy_wh(1.0, E.sample_joules(s["esp_wait_A"]), s["sleep_W"]),
                note="Replay of fall 2026 (data the models never saw): state monitor CAMS 313, airport weather, CBP truck waits, "
                     "digital-twin nodes", built=pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d %H:%M %Z"))
    return dict(meta=meta, hours=hours)


def build(out_dir=None):
    out_dir = ensure(out_dir or DASHBOARD)
    data = feed()
    js = json.dumps(data, separators=(",", ":"))
    html = open(TEMPLATE).read().replace("/*__DATA__*/null", js)
    path = os.path.join(out_dir, "wtb_live_dashboard.html")
    open(path, "w").write(html)
    json.dump(data, open(os.path.join(out_dir, "live_feed.json"), "w"), separators=(",", ":"))
    print(f"dashboard: {path} ({len(data['hours'])} hours, {os.path.getsize(path) / 1e6:.1f} MB)")
    return path

"""
Stage 7 - DIGITAL TWIN of the World Trade Bridge sensor network, driven by REAL data.

Three virtual solar nodes + one gateway run hour by hour through fall 2026 (data the final model never saw):
  NODE      samples PM2.5 at its current interval (SPS30 model: unit gain/offset, humidity growth, noise; SHT45
            humidity), pays the energy for each sample (datasheet values), charges from the sun (PVWatts + 2026
            airport clouds), runs the EMBEDDED processing (quality check, humidity correction, calibration) and
            sends the real 13-byte LoRa message (3 % of messages are lost).
  GATEWAY   decodes the message, adds airport weather and the truck input, runs the SENSOR MODEL and the
            CONTROLLER (gateway.predict_next_hour) and sends back the next sampling interval.

What is real: CAMS 313 PM2.5 and airport weather (fall 2026), clouds, PVWatts sun, datasheet energy, the trained
model, the embedded processing and the controller. What is assumed (edit NODES): local PM factors at nodes 2-3,
sensor errors, shading, packet loss.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

from . import data_acquisition as A
from . import embedded_processing as EP
from . import energy as E
from .config import MODELS, OUT, TZ, ensure
from .gateway import predict_next_hour
from .models import load_bundle

SEED = 7
NODES = [
    dict(id=1, name="Node 1 - beside CAMS 313 (co-located)", pm_factor=1.00, unit_gain=1.05, unit_offset=0.8, shade=1.00),
    dict(id=2, name="Node 2 - truck queue", pm_factor=1.15, unit_gain=0.97, unit_offset=1.2, shade=1.00),
    dict(id=3, name="Node 3 - partly shaded", pm_factor=0.90, unit_gain=1.10, unit_offset=0.5, shade=0.25),
]
PACKET_LOSS, KAPPA, START_SOC, DEFAULT_INTERVAL = 0.03, 0.25, 0.8, 5.0
FIRMWARE, SOLAR = "careful_firmware", E.SOLAR_EFF["realistic"]


def sps30_reading(true_pm, rh, gain, offset, rng):
    f = np.clip(rh, 0, 95) / 100
    return np.clip(gain * true_pm * (1 + KAPPA * f / (1 - f)) + offset + rng.normal(0, 1.0 + 0.05 * true_pm), 0, None)


def minute_truth(ref_hourly, factor):
    s = ref_hourly.interpolate(limit=6, limit_area="inside")
    mid = s.copy(); mid.index = mid.index + pd.Timedelta(minutes=30)
    idx = pd.date_range(s.index.min(), s.index.max() + pd.Timedelta(minutes=59), freq="min", tz="UTC")
    return factor * mid.reindex(mid.index.union(idx)).interpolate(limit_area="inside").ffill().bfill().reindex(idx)


class Node:
    def __init__(self, cfg, truth, coef, rng):
        self.cfg, self.truth, self.coef, self.rng = cfg, truth, coef, rng
        self.soc, self.interval = START_SOC * E.BATTERY_WH, DEFAULT_INTERVAL
        s = E.SCENARIOS[FIRMWARE]
        self.e_sample, self.sleep_w = E.sample_joules(s["esp_wait_A"]), s["sleep_W"]

    def run_hour(self, hour, rh_true, solar_wh):
        need = E.hourly_energy_wh(self.interval, self.e_sample, self.sleep_w)
        avail = self.soc + solar_wh * self.cfg["shade"]
        sol = solar_wh * self.cfg["shade"]
        if avail < need:                              # brown-out: no samples, no message
            self.soc = min(E.BATTERY_WH, avail)
            return None, dict(dead=True, used_wh=0.0, n_samples=0, battery_pct=100 * self.soc / E.BATTERY_WH, solar_wh=sol)
        self.soc = min(E.BATTERY_WH, avail - need)
        n = max(1, int(round(60 / self.interval)))
        times = hour + pd.to_timedelta(np.linspace(0, 60, n, endpoint=False), unit="min")
        rh = np.clip((rh_true if np.isfinite(rh_true) else 60.0) + 1.0 + self.rng.normal(0, 1.0, n), 0, 100)
        pm = sps30_reading(self.truth.reindex(times).values, rh, self.cfg["unit_gain"], self.cfg["unit_offset"], self.rng)
        s = EP.hourly_summary(pm, rh, self.coef)                                  # EMBEDDED processing
        batt = 100 * self.soc / E.BATTERY_WH
        msg = EP.encode_payload(self.cfg["id"], hour, s, batt)                    # 13-byte LoRa message
        return msg, dict(dead=False, used_wh=need, n_samples=n, battery_pct=batt, pm25_raw=s["pm25_raw"],
                         pm25_node=s["pm25_calibrated"], solar_wh=sol)


def colocation_calibration(ref, rh, rng, cfg):
    """2-3 weeks beside CAMS 313: hourly raw means vs the monitor -> calibration coefficients."""
    raw, rhs = [], []
    for v, h in zip(ref.values, rh.values):
        hh = (h if np.isfinite(h) else 60.0) + 1.0 + rng.normal(0, 1.0)
        raw.append(np.mean(sps30_reading(np.full(12, v), np.full(12, hh), cfg["unit_gain"], cfg["unit_offset"], rng)))
        rhs.append(hh)
    return EP.fit_calibration(np.array(raw), np.array(rhs), ref.values)


def run(start="2026-09-22", end="2026-11-06", out=None, model_path=None):
    rng = np.random.default_rng(SEED)
    out = ensure(out or OUT["twin"])
    bundle = joblib.load(model_path) if model_path else load_bundle("sensor_model_1h")
    D = A.load_hourly("world_trade_bridge", (2026,))
    D = D.join(A.cbp_average_wait(D.index))
    ref = D.pm25.clip(lower=0)
    s_utc, e_utc = pd.Timestamp(start, tz=TZ).tz_convert("UTC"), pd.Timestamp(end, tz=TZ).tz_convert("UTC")

    co = ref.loc[s_utc - pd.Timedelta(days=20):s_utc - pd.Timedelta(hours=31)].dropna()   # co-location period
    calib = {n["id"]: colocation_calibration(co, D.relative_humidity.reindex(co.index), rng, n) for n in NODES}

    idx = D.index
    solar = E.solar_wh(idx, A.clouds("world_trade_bridge", (2026,)), SOLAR)
    hours = pd.date_range(s_utc - pd.Timedelta(hours=30), e_utc, freq="h", tz="UTC")
    truth = {n["id"]: minute_truth(ref.loc[hours[0]:hours[-1] + pd.Timedelta(hours=2)], n["pm_factor"]) for n in NODES}
    nodes = [Node(n, truth[n["id"]], calib[n["id"]][0], rng) for n in NODES]
    buf = {n["id"]: [] for n in NODES}
    state = {n["id"]: {} for n in NODES}
    rows = []
    for h in hours:
        for nd in nodes:
            nid = nd.cfg["id"]
            msg, rec = nd.run_hour(h, D.relative_humidity.get(h, np.nan), solar.get(h, 0.0))
            got = msg is not None and rng.random() > PACKET_LOSS
            dec = None
            if got:
                m = EP.decode_payload(msg)                                       # gateway receives
                w = D.loc[h]
                buf[nid].append(dict(t=h, pm25=m["pm25_calibrated"], temperature_c=w.temperature_c, dew_point_c=w.dew_point_c,
                                     relative_humidity=w.relative_humidity, wind_speed_ms=w.wind_speed_ms,
                                     wind_direction_deg=w.wind_direction_deg, truck_wait_min=w.truck_wait_min,
                                     bridge_open=w.bridge_open))
                buf[nid] = buf[nid][-30:]
                H = pd.DataFrame(buf[nid]).set_index("t")
                H = H.reindex(pd.date_range(H.index.min(), h, freq="h", tz="UTC"))
                if H.pm25.notna().sum() >= 25:
                    try:
                        dec = predict_next_hour(H, bundle, m["battery_pct"], state[nid])
                        nd.interval = dec["sampling_interval_min"]               # downlink
                    except ValueError:
                        dec = None
            elif msg is None:
                nd.interval = max(nd.interval, 15.0)
            r_now, r_next = ref.get(h, np.nan), ref.get(h + pd.Timedelta(hours=1), np.nan)
            rows.append(dict(time_utc=h, node=nid, pm25_reference=r_now, pm25_true_at_node=r_now * nd.cfg["pm_factor"],
                             pm25_true_next_hour=r_next * nd.cfg["pm_factor"], message_received=got, **rec,
                             forecast=dec["forecast"] if dec else np.nan, low_10=dec["low_10"] if dec else np.nan,
                             high_90=dec["high_90"] if dec else np.nan, probability=dec["probability"] if dec else np.nan,
                             alert=dec["alert"] if dec else np.nan, next_interval_min=nd.interval))
    L = pd.DataFrame(rows)
    L = L[L.time_utc >= s_utc].reset_index(drop=True)
    L.assign(time_utc=L.time_utc.dt.strftime("%Y-%m-%dT%H:%MZ")).round(3).to_csv(os.path.join(out, "twin_log.csv"), index=False)

    summ = []
    lvl = bundle["event_level"]
    for nid, g in L.groupby("node"):
        f = g.dropna(subset=["forecast", "pm25_true_next_hour"])
        ev, al = (f.pm25_true_next_hour >= lvl), f.alert.astype(bool)
        c = g.dropna(subset=["pm25_node", "pm25_true_at_node"])
        summ.append(dict(
            node=NODES[nid - 1]["name"], hours=len(g), messages_received_pct=100 * g.message_received.mean(),
            dead_hours=int(g.dead.sum()), energy_Wh_per_day=g.used_wh.sum() / (len(g) / 24),
            battery_min_pct=g.battery_pct.min(), battery_end_pct=g.battery_pct.iloc[-1],
            samples_per_day=g.n_samples.sum() / (len(g) / 24),
            sensor_error_raw_rmse=float(np.sqrt(np.mean((c.pm25_raw - c.pm25_true_at_node) ** 2))),
            sensor_error_calibrated_rmse=float(np.sqrt(np.mean((c.pm25_node - c.pm25_true_at_node) ** 2))),
            forecast_rmse=float(np.sqrt(np.mean((f.forecast - f.pm25_true_next_hour) ** 2))),
            high_hours=int(ev.sum()), TP=int((al & ev).sum()), FN=int((~al & ev).sum()),
            FP=int((al & ~ev).sum()), TN=int((~al & ~ev).sum()),
            mean_interval_high_hours=g.loc[f.index[ev], "next_interval_min"].mean(),
            mean_interval_clean_hours=g.loc[f.index[~ev], "next_interval_min"].mean()))
    S = pd.DataFrame(summ)
    S.round(3).to_csv(os.path.join(out, "twin_summary.csv"), index=False)
    meta = dict(window_local=f"{start} .. {end}", model=bundle.get("name"), trained_on=bundle["trained_on"],
                calibration={NODES[k - 1]["name"]: {kk: round(float(vv), 4) for kk, vv in v[1].items()} for k, v in calib.items()},
                nodes=NODES, packet_loss=PACKET_LOSS, firmware=FIRMWARE, solar_efficiency=SOLAR, battery_Wh=E.BATTERY_WH)
    json.dump(meta, open(os.path.join(out, "twin_settings_and_calibration.json"), "w"), indent=2, default=str)
    return L, S, meta

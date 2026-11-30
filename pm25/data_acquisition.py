"""
Stage 1 - DATA ACQUISITION: load every data source on one hourly UTC timeline, check coverage, and (optionally)
download fresh copies from the public sources.

Every hour is labelled by its START in UTC. A value that is not measured stays empty (NaN): it is never filled
with zero or an average, because "no reading" and "zero" are different things.

Sources (all public, see data/README.md):
  World Trade Bridge   PM2.5: TCEQ CAMS 313 (EPA 48-479-0313); weather: Laredo airport KLRD (IEM ASOS);
                       trucks: CBP commercial wait (2025 averages table, 2026 live postings)
  Upwind monitors      15 EPA/TCEQ PM2.5 monitors in South Texas (EPA AirData, 2024-2025)
  Forecasts            Open-Meteo archived weather forecasts (short range, issued the day before),
                       Copernicus CAMS air-quality forecast, NOAA HMS satellite smoke polygons
  Other bridges        Peace Bridge (Buffalo, 2014-2015) and Pacific Highway (Blaine, 2024-2025): PM2.5,
                       weather and REAL hourly truck counts
"""
import csv
import glob
import io
import json
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .config import DATA, SITES, TZ

WX_COLS = ["pm25", "temperature_c", "dew_point_c", "relative_humidity", "wind_speed_ms", "wind_direction_deg"]
REGIONS = ["valley", "coast", "eaglepass", "sanantonio"]   # Rio Grande Valley (SE), Corpus Christi coast (E), Eagle Pass (NW), San Antonio (N)


def _utc_index(series):
    return pd.to_datetime(series, utc=True)


def _hourly(idx_like):
    return pd.date_range(idx_like.min(), idx_like.max(), freq="h", tz="UTC")


# ============================================================================= PM2.5 + weather
def load_hourly(site="world_trade_bridge", years=None):
    """PM2.5 + airport weather for a site and years, on one continuous hourly UTC timeline."""
    s = SITES[site]
    years = years or s["years"]
    frames = []
    for y in years:
        h = pd.read_csv(os.path.join(DATA, s["folder"], f"hourly_{y}.csv"))
        h.index = _utc_index(h["timestamp_utc"])
        frames.append(h[WX_COLS])
    D = pd.concat(frames).sort_index()
    D = D[~D.index.duplicated()]
    return D.reindex(_hourly(D.index))


# ============================================================================= trucks
def cbp_average_wait(idx):
    """CBP's published AVERAGE commercial wait at the World Trade Bridge for each month x weekday x hour (2025 table),
    plus whether the commercial bridge is open. 2025 hours get CBP's own value; other years get the same
    month x weekday x hour value (CBP publishes one table)."""
    w = pd.read_csv(os.path.join(DATA, "world_trade_bridge", "cbp_wait_average_2025.csv"))
    w.index = _utc_index(w["timestamp_utc"])
    loc = w.index.tz_convert(TZ)
    w["key"] = list(zip(loc.month, loc.dayofweek, loc.hour))
    table = w.groupby("key")[["wait_lookup_min", "bridge_open"]].mean()
    l2 = idx.tz_convert(TZ)
    keys = list(zip(l2.month, l2.dayofweek, l2.hour))
    out = pd.DataFrame(index=idx)
    out["truck_wait_min"] = [table.wait_lookup_min.get(k, np.nan) for k in keys]
    out["bridge_open"] = [table.bridge_open.get(k, np.nan) for k in keys]
    exact = w[["wait_lookup_min", "bridge_open"]].reindex(idx)
    out.loc[exact.wait_lookup_min.notna(), "truck_wait_min"] = exact.wait_lookup_min
    out.loc[exact.bridge_open.notna(), "bridge_open"] = exact.bridge_open
    return out


def cbp_live_wait(idx, site_folder="world_trade_bridge"):
    """REAL commercial wait CBP posted during each hour (only where the live feed was saved: fall 2026)."""
    t = pd.read_csv(os.path.join(DATA, site_folder, "cbp_wait_live_2026.csv"))
    t.index = _utc_index(t["timestamp_utc"])
    t = t[~t.index.duplicated(keep="last")]
    return pd.DataFrame({"wait_live_min": t["wait_std_min"].reindex(idx),
                         "lanes_open_live": t["lanes_open_std"].reindex(idx)}, index=idx)


def truck_counts(site, idx):
    """REAL hourly truck counts (and measured wait at Pacific Highway) for the two other crossings."""
    t = pd.read_csv(os.path.join(DATA, SITES[site]["folder"], "truck_counts_hourly.csv"))
    t.index = _utc_index(t["timestamp_utc"])
    cols = [c for c in t.columns if c not in ("timestamp_utc", "timestamp_local", "complete")
            and pd.api.types.is_numeric_dtype(t[c])]
    return t[cols].reindex(idx)


def load_wtb(years=(2024, 2025)):
    """World Trade Bridge: PM2.5 + weather + truck inputs, the data both models are trained on."""
    D = load_hourly("world_trade_bridge", years)
    return D.join(cbp_average_wait(D.index))


def load_site(site):
    """Any site with its truck data attached (CBP average wait at the WTB, real counts elsewhere)."""
    if site == "world_trade_bridge":
        return load_wtb(SITES[site]["years"])
    D = load_hourly(site)
    return D.join(truck_counts(site, D.index))


# ============================================================================= upwind monitors and forecasts
def upwind_sites():
    """The 14 upwind monitors: region, location, distance (km) and direction (degrees) from the World Trade Bridge."""
    return pd.read_csv(os.path.join(DATA, "upwind_monitors", "south_texas_pm25_sites.csv"))


def upwind_monitors(idx):
    """Regional hourly PM2.5: the mean of the monitors in each region (EPA AirData, values as reported)."""
    h = pd.read_csv(os.path.join(DATA, "upwind_monitors", "south_texas_pm25_hourly.csv"), usecols=["site_id", "timestamp_utc", "pm25"])
    h["t"] = _utc_index(h.timestamp_utc)
    S = h.pivot(index="t", columns="site_id", values="pm25").reindex(idx)
    sites = upwind_sites()
    return pd.DataFrame({r: S[[c for c in sites.site_id[sites.region == r] if c in S]].mean(axis=1) for r in REGIONS}, index=idx)


def _openmeteo(fn, idx):
    o = pd.read_csv(os.path.join(DATA, "forecasts", fn))
    o.index = _utc_index(o.pop("time_utc"))
    o = o[~o.index.duplicated()].reindex(idx)
    o.columns = [c.replace("_previous_day1", "") for c in o.columns]
    return o


def weather_forecast(idx, kind="day_ahead"):
    """Archived weather forecast for each hour: 'day_ahead' = issued the day before (realistic),
    'short_range' = the latest short-range run (best case). Wind direction is turned into sin/cos."""
    o = _openmeteo(f"weather_forecast_{kind}.csv", idx)
    o = o.loc[:, o.notna().mean() > 0.5]                  # drop variables the archive did not provide
    if "wind_direction_10m" in o:
        r = np.deg2rad(o.pop("wind_direction_10m"))
        o["wind_sin"], o["wind_cos"] = np.sin(r), np.cos(r)
    return o


def air_quality_forecast(idx):
    """Copernicus CAMS air-quality forecast for the bridge: PM2.5, PM10, dust, CO (smoke tracer), aerosol optical depth."""
    return _openmeteo("air_quality_forecast_cams.csv", idx)


def satellite_smoke(idx):
    """NOAA HMS smoke over Laredo: today's highest density (0 none, 1 light, 2 medium, 3 heavy) and yesterday's."""
    s = pd.read_csv(os.path.join(DATA, "forecasts", "satellite_smoke_hms_laredo.csv"), dtype={"date": str})
    covered = set(s.date)
    daily = s.set_index("date").max_density.astype(float)
    days = pd.Series(idx.tz_convert(TZ).date.astype(str), index=idx)
    prev = days.map(lambda d: str(pd.Timestamp(d) - pd.Timedelta(days=1))[:10])
    return pd.DataFrame({"smoke_today": days.map(daily).fillna(0).where(days.isin(covered)),
                         "smoke_yesterday": prev.map(daily).fillna(0).where(prev.isin(covered))}, index=idx)


def clouds(site_folder, years):
    """Hourly clear-sky fraction from airport cloud reports (used for solar charging)."""
    frames = []
    for y in years:
        f = os.path.join(DATA, site_folder, f"clouds_{y}.csv")
        if os.path.exists(f):
            c = pd.read_csv(f)
            frames.append(pd.Series(c["clear_sky_fraction"].values, index=_utc_index(c["timestamp_utc"])))
    return pd.concat(frames).sort_index() if frames else pd.Series(dtype=float)


# ============================================================================= data audit
RANGES = {"pm25": (-10, 1000), "temperature_c": (-30, 50), "dew_point_c": (-40, 35), "relative_humidity": (0, 100),
          "wind_speed_ms": (0, 40), "wind_direction_deg": (0, 360), "clear_sky_fraction": (0, 1)}


def data_audit():
    """One row per data file: rows, time span, duplicate and missing hours, values outside physical ranges,
    negative PM2.5 readings, and the share of hours with a value in the main column."""
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "**", "*.csv"), recursive=True)):
        d = pd.read_csv(f, low_memory=False)
        name = os.path.relpath(f, DATA)
        r = dict(file=name, rows=len(d))
        tcol = next((c for c in ("timestamp_utc", "time_utc", "date") if c in d), None)
        if tcol:
            key = ["site_id", tcol] if "site_id" in d else [tcol]
            r["duplicate_rows"] = int(d.duplicated(key).sum())
            t = pd.to_datetime(d[tcol], utc=True) if tcol != "date" else pd.to_datetime(d[tcol])
            r["first"], r["last"] = str(t.min())[:16], str(t.max())[:16]
            if tcol != "date" and "site_id" not in d:
                step = t.sort_values().diff().dropna()
                r["missing_hours_inside_span"] = int((step / pd.Timedelta(hours=1) - 1).clip(lower=0).sum())
        main = next((c for c in ("pm25", "pm2_5", "wait_std_min", "wait_lookup_min", "trucks_all", "smoke_over_laredo",
                                 "temperature_2m", "temperature_2m_previous_day1", "clear_sky_fraction", "latitude") if c in d), None)
        if main:
            r["main_column"], r["share_present"] = main, round(float(d[main].notna().mean()), 3)
        r["negative_pm25"] = int((d["pm25"] < 0).sum()) if "pm25" in d else 0
        r["outside_physical_range"] = int(sum(((d[c] < lo) | (d[c] > hi)).sum() for c, (lo, hi) in RANGES.items() if c in d))
        rows.append(r)
    return pd.DataFrame(rows).convert_dtypes()


# ============================================================================= downloads (need internet)
UA = {"User-Agent": "TAMIU-senior-design-pm25/1.0"}


def _get(url, timeout=300):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def download_airport_weather(station="LRD", start="2026-01-01", end="2026-12-31", out=None):
    """Hourly airport observations (temperature, dew point, humidity, wind) from the Iowa Environmental Mesonet."""
    y1, m1, d1 = start.split("-"); y2, m2, d2 = end.split("-")
    url = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=" + station +
           "&data=tmpc&data=dwpc&data=relh&data=sknt&data=drct&data=skyc1&data=skyc2&data=skyc3"
           f"&year1={y1}&month1={int(m1)}&day1={int(d1)}&year2={y2}&month2={int(m2)}&day2={int(d2)}"
           "&tz=Etc/UTC&format=onlycomma&latlon=no&missing=empty&report_type=3")
    df = pd.read_csv(io.StringIO(_get(url).decode()))
    if out:
        df.to_csv(out, index=False)
    return df


def download_epa_pm25(year, out_csv, box=(25.5, 30.0, -101.5, -96.8), exclude=("48-479-0313",)):
    """Hourly PM2.5 at every EPA/TCEQ monitor in South Texas for one year (EPA AirData pre-generated files), written in
    the same format as data/upwind_monitors/south_texas_pm25_hourly.csv: one row per site and hour (collocated
    instruments averaged). Streams the two ~100 MB national files and keeps only rows inside the lat/lon box.
    The World Trade Bridge monitor itself is excluded (it is the forecast target, not an upwind site)."""
    lat0, lat1, lon0, lon1 = box
    rows = []
    for param in ("88101", "88502"):
        raw = _get(f"https://aqs.epa.gov/aqsweb/airdata/hourly_{param}_{year}.zip", 900)
        with zipfile.ZipFile(io.BytesIO(raw)) as z, z.open(z.namelist()[0]) as fh:
            for r in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8", errors="replace")):
                la, lo = float(r["Latitude"]), float(r["Longitude"])
                sid = f'48-{r["County Code"]}-{r["Site Num"]}'
                if r["State Code"] == "48" and lat0 <= la <= lat1 and lon0 <= lo <= lon1 and sid not in exclude:
                    rows.append((sid, param, f'{r["Date GMT"]}T{r["Time GMT"]}Z', float(r["Sample Measurement"])))
    d = pd.DataFrame(rows, columns=["site_id", "parameter", "timestamp_utc", "pm25"])
    g = d.groupby(["site_id", "timestamp_utc"]).agg(pm25=("pm25", "mean"), instruments=("pm25", "size"),
                                                   parameter=("parameter", lambda s: "/".join(sorted(set(s))))).reset_index()
    g.round({"pm25": 2}).sort_values(["site_id", "timestamp_utc"]).to_csv(out_csv, index=False)
    return out_csv


def download_openmeteo(kind, start, end, out_csv, lat=27.60, lon=-99.55):
    """kind: 'weather_short_range', 'weather_day_ahead' or 'air_quality'."""
    base, vars_ = {
        "weather_short_range": ("https://historical-forecast-api.open-meteo.com/v1/forecast",
                                ["temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation", "pressure_msl",
                                 "wind_speed_10m", "wind_direction_10m", "cloud_cover", "boundary_layer_height"]),
        "weather_day_ahead": ("https://previous-runs-api.open-meteo.com/v1/forecast",
                              [v + "_previous_day1" for v in ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
                                                              "precipitation", "pressure_msl", "wind_speed_10m",
                                                              "wind_direction_10m", "cloud_cover"]]),
        "air_quality": ("https://air-quality-api.open-meteo.com/v1/air-quality",
                        ["pm2_5", "pm10", "dust", "carbon_monoxide", "aerosol_optical_depth"]),
    }[kind]
    table = {}
    for v in vars_:
        url = (f"{base}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}&hourly={v}"
               "&timezone=GMT&wind_speed_unit=ms")
        j = json.loads(_get(url))
        for t, x in zip(j["hourly"]["time"], j["hourly"][v]):
            table.setdefault(t, {})[v] = x
    pd.DataFrame.from_dict(table, orient="index").rename_axis("time_utc").reset_index().to_csv(out_csv, index=False)
    return out_csv


def fetch_cbp_now(port_name="Laredo", crossing="World Trade Bridge"):
    """The commercial wait CBP is posting right now (bwt.cbp.gov). Save one value per hour to build a live series."""
    data = json.loads(_get("https://bwt.cbp.gov/api/bwtnew", 60))
    for p in data:
        if p.get("port_name") == port_name and crossing.lower() in str(p.get("crossing_name", "")).lower():
            lanes = p.get("commercial_vehicle_lanes", {}).get("standard_lanes", {})
            return dict(port=port_name, crossing=crossing, delay_minutes=lanes.get("delay_minutes"),
                        lanes_open=lanes.get("lanes_open"), update_time=lanes.get("update_time"))
    return None

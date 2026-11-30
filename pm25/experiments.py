"""
Stage 5 - RESEARCH-QUESTION TESTS. Each function is one test and writes its tables to
results/05_research_questions/<test name>/.

  RQ1  Does traffic (trucks) improve the PM2.5 forecast?
       traffic_with_without()      every input set x horizon, with and without the truck inputs (WTB)
       trucks_follow_the_clock()   how much of the truck traffic the clock alone explains (real counts, 2 bridges)
       trucks_local_layer()        Peace Bridge: do trucks raise the bridge's OWN pollution (near-road minus background)?
       trucks_idling_physics()     how many µg/m³ idling trucks add (Little's law + box model), and whether that
                                   physics-based input helps the forecast (Peace Bridge, Pacific Highway)
       (cross-bridge truck tests with confusion matrices are in pipeline.stage_evaluation)
  How far ahead can we forecast?
       forecast_horizons()         1-24 h ahead at the three bridges vs "same as now" and a typical day
  Which data make the forecast better?
       weather_inputs()            which weather inputs matter, and in which conditions
       perfect_weather_forecast()  upper bound: give the model the weather that really happened later
       extra_data_sources()        rain, pressure, mixing height, satellite smoke, weather forecasts
       upwind_and_air_quality()    upwind PM2.5 monitors and the CAMS air-quality forecast
       all_inputs_every_horizon()  every realistic source in ONE model, at 1/3/6/12/24 h, with confusion matrices
  Model choice
       model_comparison_svm()      Support Vector Machine vs our Random Forest + Gradient Boosting

All tests use the same protocol as the evaluation (5 time-ordered test blocks in the test year, training on earlier
hours only, gap 24 h + horizon) and the same model (Random Forest + Gradient Boosting average). Differences are
judged with a paired block bootstrap (95 % interval; "significant" = the interval does not include 0).
quick=True runs a small version (2 folds, 50 resamples) to check that the code works.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from . import data_acquisition as A
from .config import OUT, SEED, SITES, TZ, ensure
from .evaluation import block_bootstrap
from .features import BASE, CAL, PM, SENSOR_FEATURES, TRUCK_COUNTS, TRUCKS, add_early_warning_inputs, build_features
from .models import choose_leaf, make_gb, make_rf


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def _cv(F, sets, horizon, test_year, tz=TZ, n_folds=5, leaf_set=None, svm=None, verbose=True):
    """Regression-only cross-validation of several input sets on the same folds. One row per test hour."""
    year = F.index.tz_convert(tz).year
    T = F[pd.Index(year == test_year) & F.eligible.values]
    gap = 24 + horizon
    leaf_cols = sets[leaf_set] if leaf_set else list(sets.values())[0]
    P = []
    for k, (_, pos) in enumerate(TimeSeriesSplit(n_folds, gap=gap).split(np.arange(len(T))), 1):
        te = T.iloc[pos]
        tr = F[(F.index < te.index.min() - pd.Timedelta(hours=gap)) & F.eligible]
        leaf = choose_leaf(tr[leaf_cols], tr.target_pm25, tr.index, SEED)
        o = pd.DataFrame({"fold": k, "y": te.target_pm25.values, "persistence": te.pm25_now.values}, index=te.index)
        for name, cols in sets.items():
            rf, gb = make_rf(leaf).fit(tr[cols], tr.target_pm25), make_gb().fit(tr[cols], tr.target_pm25)
            o[name] = (rf.predict(te[cols]) + gb.predict(te[cols])) / 2
        for name, (cols, C) in (svm or {}).items():
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(C=C, epsilon=0.5, cache_size=2000))
            o[name] = m.fit(tr[cols], tr.target_pm25).predict(te[cols])
        loc = te.index.tz_convert(tz)
        o["hour"], o["month"] = loc.hour, loc.month
        clim = tr.assign(month=tr.index.tz_convert(tz).month, hour=tr.index.tz_convert(tz).hour)
        g1, g2 = clim.groupby(["month", "hour"]).target_pm25.mean(), clim.groupby("hour").target_pm25.mean()
        o["typical_day"] = [g1.get((m, h), g2.get(h, tr.target_pm25.mean())) for m, h in zip(o.month, o.hour)]
        P.append(o)
        if verbose:
            print(f"      h={horizon} fold {k}/{n_folds}", flush=True)
    return pd.concat(P)


def _compare(P, models, ref, reps=300, block=168):
    """RMSE of each model, its change vs `ref` with a paired block-bootstrap 95 % interval, R2, and skill."""
    Pr = P.reset_index(drop=True)
    boot = list(block_bootstrap(len(Pr), block, reps))
    var = Pr.y.var(ddof=0)
    base = _rmse(Pr.y, Pr[ref])
    rows = []
    for m in models:
        e = _rmse(Pr.y, Pr[m])
        d = [_rmse(Pr.y[ix], Pr[m][ix]) - _rmse(Pr.y[ix], Pr[ref][ix]) for ix in boot]
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(dict(model=m, RMSE=e, R2=1 - e ** 2 / var, change_vs_reference=e - base,
                         change_pct=100 * (e / base - 1), ci95_low=lo, ci95_high=hi,
                         significant=bool(hi < 0 or lo > 0), reference=ref,
                         better_than_persistence_pct=100 * (1 - e / _rmse(Pr.y, Pr.persistence))))
    return pd.DataFrame(rows)


def _dir(name, quick):
    """Full runs write to results/05_research_questions/<name>; quick checks to .../_quick_check/<name>."""
    return os.path.join(OUT["research"], "_quick_check", name) if quick else os.path.join(OUT["research"], name)


def _settings(quick):
    return dict(n_folds=2 if quick else 5), (50 if quick else 300)


# ============================================================================= RQ1: traffic
def traffic_with_without(horizons=(1, 3, 6, 12, 24), quick=False, out=None):
    """Every input set, with and without the truck inputs, at each horizon (World Trade Bridge)."""
    out = ensure(out or _dir("rq1_traffic_with_without_trucks", quick))
    cv_kw, reps = _settings(quick)
    rows = []
    for h in (horizons[:1] if quick else horizons):
        D = A.load_wtb()
        F = build_features(D, horizon=h)
        up = add_early_warning_inputs(F, h, upwind=True, air_quality=False, weather_fcst=False)
        aq = add_early_warning_inputs(F, h, upwind=False, air_quality=True, weather_fcst=False)
        wf = add_early_warning_inputs(F, h, upwind=False, air_quality=False, weather_fcst=True)
        sets = {"A. PM2.5 + clock (no weather)": CAL + PM, "B. + current weather (sensor model)": BASE,
                "C. + weather forecast": BASE + wf, "D. + upwind monitors + air-quality forecast": BASE + up + aq,
                "E. everything (early-warning model)": BASE + wf + up + aq}
        sets.update({k + " + trucks": v + TRUCKS for k, v in list(sets.items())})
        P = _cv(F, sets, h, 2025, leaf_set="B. + current weather (sensor model)", **cv_kw)
        for name in [k for k in sets if not k.endswith(" + trucks")]:
            c = _compare(P, [name + " + trucks"], name, reps).iloc[0]
            e = _rmse(P.y, P[name])
            rows.append(dict(horizon_h=h, inputs=name, RMSE_without_trucks=e, RMSE_with_trucks=c.RMSE,
                             truck_effect=c.change_vs_reference, truck_effect_ci95=f"[{c.ci95_low:.3f}, {c.ci95_high:.3f}]",
                             trucks_help=bool(c.ci95_high < 0), trucks_hurt=bool(c.ci95_low > 0),
                             R2_without_trucks=1 - e ** 2 / P.y.var(ddof=0), R2_with_trucks=c.R2,
                             better_than_persistence_pct=100 * (1 - e / _rmse(P.y, P.persistence))))
        pd.DataFrame(rows).round(4).to_csv(os.path.join(out, "with_without_trucks.csv"), index=False)
    return pd.DataFrame(rows)


def trucks_follow_the_clock(quick=False, out=None):
    """R2 of the weekday x hour average for hourly truck counts at the two crossings with real counts."""
    out = ensure(out or _dir("rq1_trucks_follow_the_clock", quick))
    rows, profiles = [], []
    for site in ("peace_bridge", "pacific_highway"):
        s = SITES[site]
        D = A.load_site(site).dropna(subset=["trucks_all"])
        loc = D.index.tz_convert(s["tz"])
        D["weekday"], D["hour"] = loc.dayofweek, loc.hour
        m = D.groupby(["weekday", "hour"]).trucks_all.transform("mean")
        r2 = 1 - ((D.trucks_all - m) ** 2).sum() / ((D.trucks_all - D.trucks_all.mean()) ** 2).sum()
        rows.append(dict(site=s["name"], hours=len(D), R2_clock_explains_trucks=r2))
        p = D.groupby(["weekday", "hour"]).trucks_all.mean().rename("mean_trucks_per_hour").reset_index()
        profiles.append(p.assign(site=s["name"]))
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(out, "clock_explains_trucks.csv"), index=False)
    pd.concat(profiles).round(1).to_csv(os.path.join(out, "weekly_truck_profile.csv"), index=False)
    return R


def trucks_local_layer(quick=False, out=None):
    """Peace Bridge: the LOCAL layer = near-road monitor (Busti Ave) minus the background monitor (PS 198).
    Regional pollution cancels in the difference, so what is left is the bridge's own contribution.
    Tests: weekday vs weekend, change per 100 trucks/hour (with hour-of-day controls), wind from the plaza vs other
    directions, and the link with trucks after removing the daily schedule. 95 % intervals: weekly-block bootstrap."""
    out = ensure(out or _dir("rq1_trucks_local_layer_peace_bridge", quick))
    s = SITES["peace_bridge"]
    D = A.load_site("peace_bridge")
    bg = pd.concat([pd.read_csv(os.path.join(A.DATA, "peace_bridge", "background", f"hourly_{y}.csv")) for y in s["years"]])
    bg.index = pd.to_datetime(bg.timestamp_utc, utc=True)
    L = pd.DataFrame({"local": D.pm25.clip(lower=0) - bg.pm25.clip(lower=0).reindex(D.index),
                      "trucks": D.trucks_all, "wind_dir": D.wind_direction_deg, "wind_speed": D.wind_speed_ms}, index=D.index).dropna()
    loc = L.index.tz_convert(s["tz"])
    L["hour"], L["weekend"], L["week"] = loc.hour, loc.dayofweek >= 5, (L.index - L.index.min()).days // 7
    L["from_plaza"] = L.wind_dir.between(180, 270) & (L.wind_speed >= 1)          # customs plaza lies SW of Busti Ave

    def stats(g):
        X = np.c_[g.trucks / 100, pd.get_dummies(g.hour, drop_first=True).values.astype(float), np.ones(len(g))]
        slope = np.linalg.lstsq(X, g.local.values, rcond=None)[0][0]
        clock = g.groupby(["hour", "weekend"])[["local", "trucks"]].transform("mean")
        return dict(weekday_minus_weekend=g.local[~g.weekend].mean() - g.local[g.weekend].mean(), per_100_trucks=slope,
                    from_plaza_minus_other=g.local[g.from_plaza].mean() - g.local[~g.from_plaza].mean(),
                    corr_after_clock=(g.local - clock.local).corr(g.trucks - clock.trucks))
    obs = stats(L)
    rng = np.random.default_rng(SEED)
    weeks = L.week.unique()
    B = pd.DataFrame([stats(pd.concat([L[L.week == w] for w in rng.choice(weeks, len(weeks))])) for _ in range(50 if quick else 300)])
    R = pd.DataFrame([dict(test=k, value=v, ci95_low=B[k].quantile(.025), ci95_high=B[k].quantile(.975),
                           significant=bool(B[k].quantile(.025) > 0 or B[k].quantile(.975) < 0)) for k, v in obs.items()])
    R["unit"] = ["ug/m3", "ug/m3 per 100 trucks/h", "ug/m3", "correlation"]
    R["hours"] = len(L)
    R.round(4).to_csv(os.path.join(out, "local_layer_tests.csv"), index=False)
    L.assign(day=np.where(L.weekend, "weekend", "weekday")).groupby(["day", "hour"])[["local", "trucks"]].mean().round(3).to_csv(
        os.path.join(out, "local_layer_daily_profile.csv"))
    return R


def _idling_load(trucks_per_h, wait_min, wind_speed, wind_dir, plaza_deg):
    """Physics feature for idling trucks (box model), in units of (100 idling trucks) / (m/s) x downwind weight.
      1. Little's law: trucks idling now  N = arrival rate x wait          (N = lambda * W)
      2. emissions:    E = N x EF                                            (EF = idle emission factor, unknown)
      3. dilution:     added concentration = E / (L x u x H)  ~  N / u      (u = wind speed, floored at 1 m/s)
      4. direction:    only when the wind blows from the queue to the monitor: weight max(0, cos(wind - plaza))
    With no measured wait (Peace Bridge) W is treated as constant, so N is proportional to the arrival rate."""
    n = trucks_per_h * (wait_min / 60.0 if wait_min is not None else 1.0)
    w = np.clip(np.cos(np.deg2rad(wind_dir - plaza_deg)), 0, None).fillna(0)
    return (n / 100.0) / np.maximum(wind_speed, 1.0) * w


def _fe_matrix(g, cols):
    """Regressors + fixed effects for hour x weekend and month (the clock), so the slope is not just the daily cycle."""
    fe = pd.concat([pd.get_dummies(g.hour.astype(str) + "_" + g.weekend.astype(str), drop_first=True).astype(float),
                    pd.get_dummies(g.month, prefix="m", drop_first=True).astype(float)], axis=1)
    return np.c_[g[cols].values if cols else np.empty((len(g), 0)), fe.values, np.ones(len(g))]


def trucks_idling_physics(quick=False, out=None):
    """RQ1 extended: how many µg/m³ do idling trucks ADD, and does a physics-based idling input help the forecast?

    A. Peace Bridge local layer (near-road Busti Ave minus background PS 198) explained by the idling load
       (trucks to the U.S. / wind speed x wind-from-plaza weight), with clock fixed effects.
       - slope (µg/m³ per unit of idling load) with a weekly-block bootstrap 95 % interval
       - out-of-sample test (time-ordered folds): clock only vs + raw trucks vs + idling load
       - average truck contribution and its share of the near-road PM2.5; dose-response table
       - wind-direction check: local layer by wind sector on busy weekday hours
    B. Forecast test 1 h ahead (RF + GB, same protocol as every other test) at Peace Bridge (counts only) and
       Pacific Highway (counts AND measured waits, so Little's law gives the number of idling trucks)."""
    out = ensure(out or _dir("rq1_trucks_idling_physics", quick))
    cv_kw, reps = _settings(quick)
    s = SITES["peace_bridge"]
    D = A.load_site("peace_bridge")
    bg = pd.concat([pd.read_csv(os.path.join(A.DATA, "peace_bridge", "background", f"hourly_{y}.csv")) for y in s["years"]])
    bg.index = pd.to_datetime(bg.timestamp_utc, utc=True)
    PLAZA = 225.0                                   # customs plaza lies SW of the Busti Ave monitor (same as trucks_local_layer)
    L = pd.DataFrame({"near_road": D.pm25.clip(lower=0), "background": bg.pm25.clip(lower=0).reindex(D.index),
                      "trucks_us": D.trucks_to_us, "trucks_all": D.trucks_all,
                      "u": D.wind_speed_ms, "wdir": D.wind_direction_deg}, index=D.index).dropna()
    L["local"] = L.near_road - L.background
    L["idle_load"] = _idling_load(L.trucks_us, None, L.u, L.wdir, PLAZA)
    L["trucks100"] = L.trucks_all / 100
    loc = L.index.tz_convert(s["tz"])
    L["hour"], L["weekend"], L["month"] = loc.hour, (loc.dayofweek >= 5).astype(int), loc.month
    L["week"] = (L.index - L.index.min()).days // 7

    def ols(g, cols):
        X = _fe_matrix(g, cols)
        b = np.linalg.lstsq(X, g.local.values, rcond=None)[0]
        return b[:len(cols)], X, b

    # A1. slope + bootstrap
    beta = ols(L, ["idle_load"])[0][0]
    rng = np.random.default_rng(SEED)
    weeks = L.week.unique()
    bs = []
    for _ in range(50 if quick else 300):
        g = pd.concat([L[L.week == w] for w in rng.choice(weeks, len(weeks))])
        bs.append(ols(g, ["idle_load"])[0][0])
    lo, hi = np.percentile(bs, [2.5, 97.5])

    # A2. out-of-sample: does the idling load explain the local layer better than raw truck counts?
    sets = {"clock only": [], "+ trucks per hour": ["trucks100"], "+ idling load": ["idle_load"],
            "+ trucks per hour + idling load": ["trucks100", "idle_load"]}
    pred = {k: [] for k in sets}
    ys = []
    for tr, te in TimeSeriesSplit(5, gap=24).split(np.arange(len(L))):
        a, b_ = L.iloc[tr], L.iloc[te]
        ys.append(b_.local.values)
        for k, cols in sets.items():
            Xa = _fe_matrix(pd.concat([a, b_]), cols)
            coef = np.linalg.lstsq(Xa[:len(a)], a.local.values, rcond=None)[0]
            pred[k].append(Xa[len(a):] @ coef)
    y = np.concatenate(ys)
    P = pd.DataFrame({k: np.concatenate(v) for k, v in pred.items()})
    boot = list(block_bootstrap(len(y), 168, reps))
    rows = []
    for k in sets:
        e = _rmse(y, P[k])
        for ref in ("clock only", "+ trucks per hour"):
            if k == ref:
                continue
            d = [_rmse(y[ix], P[k].values[ix]) - _rmse(y[ix], P[ref].values[ix]) for ix in boot]
            rows.append(dict(model=k, reference=ref, RMSE=e, change_pct=100 * (e / _rmse(y, P[ref]) - 1),
                             ci95_low=np.percentile(d, 2.5), ci95_high=np.percentile(d, 97.5),
                             significant=bool(np.percentile(d, 97.5) < 0 or np.percentile(d, 2.5) > 0)))
    oos = pd.DataFrame(rows)

    # A3. contribution of idling trucks to the near-road PM2.5
    L["truck_contribution"] = beta * L.idle_load
    busy = (L.weekend == 0) & L.hour.between(8, 18)
    down = np.cos(np.deg2rad(L.wdir - PLAZA)) > 0.7
    def share(m):
        return dict(hours=int(m.sum()), near_road_pm25=L.near_road[m].mean(), background_pm25=L.background[m].mean(),
                    local_layer_measured=L.local[m].mean(), idling_contribution=L.truck_contribution[m].mean(),
                    idling_share_pct=100 * L.truck_contribution[m].mean() / L.near_road[m].mean())
    contrib = pd.DataFrame([dict(condition="all hours", **share(L.index == L.index)),
                            dict(condition="busy weekday hours (8 am - 6 pm)", **share(busy)),
                            dict(condition="busy weekday hours, wind from the plaza", **share(busy & down)),
                            dict(condition="busy weekday hours, wind from the plaza, wind < 3 m/s", **share(busy & down & (L.u < 3)))])
    # dose-response: local layer by idling-load bin
    q = L.idle_load[L.idle_load > 0].quantile([0, .2, .4, .6, .8, 1]).values
    bins = pd.cut(L.idle_load, [-0.001, 1e-9] + list(q[1:]), include_lowest=True)
    dose = L.groupby(bins, observed=True).agg(hours=("local", "size"), idle_load_mean=("idle_load", "mean"),
                                               local_layer_mean=("local", "mean"), trucks_us_mean=("trucks_us", "mean"),
                                               wind_mean=("u", "mean")).reset_index(drop=True)
    dose.insert(0, "bin", ["no idling load (wind away / no trucks)"] + [f"quintile {i}" for i in range(1, len(dose))])
    dose["fitted"] = beta * dose.idle_load_mean + (L.local[L.idle_load == 0].mean())
    # wind-direction check on busy weekday hours
    sect = ((L.wdir + 22.5) % 360 // 45).astype(int)
    names = np.array(["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    wind_check = L[busy & (L.u >= 1)].assign(sector=names[sect[busy & (L.u >= 1)]]).groupby("sector").agg(
        hours=("local", "size"), local_layer_mean=("local", "mean"), trucks_us_mean=("trucks_us", "mean")).reindex(names)

    summary = pd.DataFrame([
        dict(item="slope: µg/m³ added per unit idling load", value=beta, ci95_low=lo, ci95_high=hi,
             significant=bool(lo > 0 or hi < 0), note="unit = (100 trucks to U.S. per hour) / (wind m/s) x downwind weight"),
        dict(item="example: 250 trucks/h, wind 3 m/s straight from the plaza", value=beta * 2.5 / 3,
             ci95_low=lo * 2.5 / 3, ci95_high=hi * 2.5 / 3, significant=bool(lo > 0 or hi < 0), note="µg/m³"),
    ])
    summary.round(4).to_csv(os.path.join(out, "idling_slope.csv"), index=False)
    oos.round(4).to_csv(os.path.join(out, "local_layer_out_of_sample.csv"), index=False)
    contrib.round(3).to_csv(os.path.join(out, "idling_contribution.csv"), index=False)
    dose.round(3).to_csv(os.path.join(out, "dose_response.csv"), index=False)
    wind_check.round(3).to_csv(os.path.join(out, "local_layer_by_wind_sector.csv"))

    # B. forecast test, 1 h ahead, total PM2.5 at the near-road monitor
    frows = []
    for site in ("peace_bridge", "pacific_highway"):
        si = SITES[site]
        d = A.load_site(site)
        F = build_features(d, horizon=1, th=si["event_level"], tz=si["tz"])
        wait = d["wait_to_us_min"] if "wait_to_us_min" in d else None
        n_idle = d.trucks_to_us * (wait / 60.0 if wait is not None else 1.0)
        F["idle_trucks"] = n_idle / 100
        F["idle_load_u"] = F.idle_trucks / np.maximum(d.wind_speed_ms, 1.0)            # direction left to the trees
        F["idle_load_sin"], F["idle_load_cos"] = F.idle_load_u * F.wind_sin, F.idle_load_u * F.wind_cos
        phys = ["idle_trucks", "idle_load_u", "idle_load_sin", "idle_load_cos"]
        trucks = TRUCK_COUNTS + (["wait_to_us_min", "wait_to_us_min_lag24h"] if wait is not None else [])
        sets = {"sensor inputs (no trucks)": BASE, "+ truck counts" + (" & waits" if wait is not None else ""): BASE + trucks,
                "+ idling physics": BASE + phys, "+ truck data + idling physics": BASE + trucks + phys}
        Pf = _cv(F, sets, 1, si["test_year"], tz=si["tz"], leaf_set="sensor inputs (no trucks)", **cv_kw)
        names_ = list(sets)
        C = pd.concat([_compare(Pf, names_[1:], names_[0], reps), _compare(Pf, names_[2:], names_[1], reps)])
        frows.append(C.assign(site=si["name"], idling_trucks="Little's law: counts x measured wait" if wait is not None
                              else "counts (wait not measured)"))
    FC = pd.concat(frows)
    FC.round(4).to_csv(os.path.join(out, "forecast_with_idling_physics.csv"), index=False)
    return summary, oos, contrib, FC


def all_inputs_every_horizon(horizons=(1, 3, 6, 12, 24), quick=False, out=None):
    """ONE input set with every realistic source together, tested at every horizon (World Trade Bridge, 2025),
    next to the 21-input sensor model on the same folds. Full evaluation: error, confusion matrix, variance.

    'All inputs' = sensor model (21: clock, PM2.5 history, current weather, trucks)
                 + upwind monitors (12) + CAMS air-quality forecast (8) + weather forecast issued the day before (~9)
                 + rain, air pressure and its 3-h change, mixing height (weather-model values for the current hour)
                 + yesterday's satellite smoke map.
    Left out on purpose: the short-range weather forecast for the target hour (a best case that would not be
    available in real time)."""
    from .evaluation import all_scores, paired_differences
    from .evaluation import cross_validate as ev_cv
    out = ensure(out or _dir("all_inputs_every_horizon", quick))
    reps = 50 if quick else 300
    D = A.load_wtb()
    rows, diffs = [], []
    for h in (horizons[:1] if quick else horizons):
        F = build_features(D, horizon=h)
        ew = add_early_warning_inputs(F, h, upwind=True, air_quality=True, weather_fcst=True)
        sr = A.weather_forecast(F.index, "short_range")
        F["rain_1h"] = sr.get("precipitation"); F["rain_3h"] = F.rain_1h.rolling(3, min_periods=1).sum()
        F["pressure"] = sr.get("pressure_msl"); F["pressure_change_3h"] = F.pressure - F.pressure.shift(3)
        F["mixing_height"] = sr.get("boundary_layer_height").fillna(-1)      # archive starts Sep 2024; -1 = unknown
        F = F.join(A.satellite_smoke(F.index))
        extra_now = ["rain_1h", "rain_3h", "pressure", "pressure_change_3h", "mixing_height", "smoke_yesterday"]
        allf = list(dict.fromkeys(SENSOR_FEATURES + ew + extra_now))
        P = ev_cv(F, allf, horizon=h, name="all_inputs", extra={"sensor_model": SENSOR_FEATURES},
                  n_folds=2 if quick else 5)
        for m in ("all_inputs", "sensor_model", "persistence"):
            s = all_scores(P, m)
            fold = [all_scores(g, m) for _, g in P.groupby("fold")]
            rows.append(dict(horizon_h=h, model=m, inputs=len(allf) if m == "all_inputs" else (21 if m == "sensor_model" else 1),
                             RMSE=s["RMSE"], R2=s["R2"], TP=s["TP"], FN=s["FN"], FP=s["FP"], TN=s["TN"],
                             recall=s["recall_TPR"], precision=s["precision"], false_alarm_rate=s["false_alarm_rate_FPR"],
                             F1=s["F1"], early_warnings_caught=s["early_warnings_caught"],
                             recall_fold_sd=float(np.nanstd([f["recall_TPR"] for f in fold], ddof=1)),
                             recall_fold_min=float(np.nanmin([f["recall_TPR"] for f in fold])),
                             recall_fold_max=float(np.nanmax([f["recall_TPR"] for f in fold]))))
        d = paired_differences(P, [("all_inputs", "sensor_model"), ("all_inputs", "persistence")],
                               metrics=("RMSE", "recall_TPR", "false_alarm_rate_FPR", "F1"), reps=reps)
        diffs.append(d.assign(horizon_h=h))
        pd.DataFrame(rows).round(4).to_csv(os.path.join(out, "all_inputs_by_horizon.csv"), index=False)
        pd.concat(diffs).round(4).to_csv(os.path.join(out, "paired_differences.csv"), index=False)
        pd.DataFrame({"input": allf}).to_csv(os.path.join(out, "input_list.csv"), index=False)
    return pd.DataFrame(rows)


# ============================================================================= forecast range
def forecast_horizons(horizons=(1, 2, 3, 6, 9, 12, 18, 24), quick=False, out=None):
    """How far ahead the model is useful at each bridge (sensor-model inputs, no trucks so the 3 sites compare)."""
    out = ensure(out or _dir("forecast_horizons_three_bridges", quick))
    cv_kw, reps = _settings(quick)
    rows = []
    for site, s in SITES.items():
        D = A.load_hourly(site)
        for h in (horizons[:1] if quick else horizons):
            F = build_features(D, horizon=h, th=s["event_level"], tz=s["tz"])
            P = _cv(F, {"model": BASE}, h, s["test_year"], tz=s["tz"], **cv_kw)
            C = _compare(P, ["model", "typical_day"], "persistence", reps).set_index("model")
            cmp_t = _compare(P, ["model"], "typical_day", reps).iloc[0]
            rows.append(dict(site=s["name"], horizon_h=h, test_hours=len(P), RMSE_model=C.at["model", "RMSE"],
                             RMSE_persistence=_rmse(P.y, P.persistence), RMSE_typical_day=C.at["typical_day", "RMSE"],
                             R2_model=C.at["model", "R2"], better_than_persistence_pct=C.at["model", "better_than_persistence_pct"],
                             beats_persistence=bool(C.at["model", "ci95_high"] < 0),
                             better_than_typical_day_pct=-cmp_t.change_pct, beats_typical_day=bool(cmp_t.ci95_high < 0)))
            pd.DataFrame(rows).round(4).to_csv(os.path.join(out, "horizon_results.csv"), index=False)
    return pd.DataFrame(rows)


# ============================================================================= weather and other data
def weather_inputs(quick=False, out=None):
    """Which weather inputs help: add one group at a time to PM2.5 + clock, and remove one at a time."""
    out = ensure(out or _dir("weather_inputs", quick))
    cv_kw, reps = _settings(quick)
    groups = {"wind speed": ["wind_speed", "calm"], "wind direction": ["wind_sin", "wind_cos"],
              "temperature": ["temp_c"], "humidity & dew point": ["rh", "dewpoint_c"]}
    rows = []
    for h in ((1,) if quick else (1, 6)):
        F = build_features(A.load_wtb(), horizon=h)
        sets = {"PM2.5 only": PM, "PM2.5 + clock": CAL + PM, "all weather": BASE,
                **{f"PM2.5 + clock + {g}": CAL + PM + c for g, c in groups.items()},
                **{f"all minus {g}": [f for f in BASE if f not in c] for g, c in groups.items()}}
        P = _cv(F, sets, h, 2025, leaf_set="all weather", **cv_kw)
        C1 = _compare(P, [k for k in sets if k.startswith("PM2.5 + clock +") or k in ("PM2.5 only", "all weather")], "PM2.5 + clock", reps)
        C2 = _compare(P, [k for k in sets if k.startswith("all minus")], "all weather", reps)
        rows.append(pd.concat([C1, C2]).assign(horizon_h=h))
    R = pd.concat(rows)
    R.round(4).to_csv(os.path.join(out, "add_and_remove_weather_groups.csv"), index=False)
    D = A.load_wtb()
    pm = D.pm25.clip(lower=0)
    loc = D.index.tz_convert(TZ)
    sector = pd.cut((D.wind_direction_deg + 22.5) % 360, np.arange(0, 361, 45),
                    labels=["N", "NE", "E", "SE", "S", "SW", "W", "NW"], right=False).astype(object).where(D.wind_speed_ms >= 0.5, "calm")
    cond = {"wind direction": sector,
            "wind speed": pd.cut(D.wind_speed_ms, [-0.1, 0.5, 2, 4, 6, 99], labels=["calm <0.5 m/s", "0.5-2", "2-4", "4-6", ">6 m/s"]),
            "humidity": pd.cut(D.relative_humidity, [0, 40, 60, 80, 90, 101], labels=["<40%", "40-60%", "60-80%", "80-90%", ">90%"]),
            "temperature": pd.cut(D.temperature_c, [-20, 10, 20, 25, 30, 50], labels=["<10 C", "10-20", "20-25", "25-30", ">30 C"]),
            "season": pd.Series(loc.month, index=D.index).map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                                                                 6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"})}
    W = []
    for var, c in cond.items():
        for lvl, g in pm.groupby(np.asarray(c)):
            g = g.dropna()
            if len(g) >= 100:
                W.append(dict(condition=var, value=lvl, hours=len(g), mean_pm25=g.mean(), pct_hours_ge20=100 * (g >= 20).mean()))
    pd.DataFrame(W).round(3).to_csv(os.path.join(out, "pm25_by_weather_condition.csv"), index=False)
    return R


def perfect_weather_forecast(horizons=(1, 3, 6, 12), quick=False, out=None):
    """Upper bound: the model is given the weather that ACTUALLY happened at the target hour."""
    out = ensure(out or _dir("perfect_weather_forecast", quick))
    cv_kw, reps = _settings(quick)
    rows = []
    D = A.load_wtb()
    for h in (horizons[:1] if quick else horizons):
        F = build_features(D, horizon=h)
        fut = []
        for c in ["temp_c", "dewpoint_c", "rh", "wind_speed", "wind_sin", "wind_cos"]:
            F["future_" + c] = F[c].shift(-h); fut.append("future_" + c)
        P = _cv(F, {"current weather": SENSOR_FEATURES, "perfect forecast": SENSOR_FEATURES + fut}, h, 2025, **cv_kw)
        rows.append(_compare(P, ["perfect forecast"], "current weather", reps).assign(horizon_h=h))
    R = pd.concat(rows)
    R.round(4).to_csv(os.path.join(out, "perfect_forecast_upper_bound.csv"), index=False)
    return R


def extra_data_sources(horizons=(1, 6, 12), quick=False, out=None):
    """Rain, pressure, mixing height (weather model), satellite smoke maps, and weather forecasts."""
    out = ensure(out or _dir("extra_data_sources", quick))
    cv_kw, reps = _settings(quick)
    rows = []
    D = A.load_wtb()
    for h in (horizons[:1] if quick else horizons):
        F = build_features(D, horizon=h)
        sr = A.weather_forecast(F.index, "short_range")
        F["rain_1h"] = sr.get("precipitation"); F["rain_3h"] = F.rain_1h.rolling(3, min_periods=1).sum()
        F["pressure"] = sr.get("pressure_msl"); F["pressure_change_3h"] = F.pressure - F.pressure.shift(3)
        F["mixing_height"] = sr.get("boundary_layer_height")
        F = F.join(A.satellite_smoke(F.index))
        fc_short = []
        for c in sr.columns:
            F["fs_" + c] = sr[c].shift(-h); fc_short.append("fs_" + c)
        fc_day = add_early_warning_inputs(F, h, upwind=False, air_quality=False, weather_fcst=True)
        sets = {"sensor model": SENSOR_FEATURES, "+ rain": SENSOR_FEATURES + ["rain_1h", "rain_3h"],
                "+ air pressure": SENSOR_FEATURES + ["pressure", "pressure_change_3h"],
                "+ mixing height": SENSOR_FEATURES + ["mixing_height"],
                "+ satellite smoke (yesterday's map)": SENSOR_FEATURES + ["smoke_yesterday"],
                "+ weather forecast (issued day before)": SENSOR_FEATURES + fc_day,
                "+ weather forecast (short-range)": SENSOR_FEATURES + fc_short}
        P = _cv(F, sets, h, 2025, **cv_kw)
        rows.append(_compare(P, [k for k in sets if k != "sensor model"], "sensor model", reps).assign(horizon_h=h))
    R = pd.concat(rows)
    R.round(4).to_csv(os.path.join(out, "extra_data_sources.csv"), index=False)
    return R


def upwind_and_air_quality(horizons=(1, 6, 12), quick=False, out=None):
    """Upwind PM2.5 monitors (by region) and the CAMS air-quality forecast."""
    out = ensure(out or _dir("upwind_monitors_and_air_quality_forecast", quick))
    cv_kw, reps = _settings(quick)
    rows = []
    D = A.load_wtb()
    R0 = A.upwind_monitors(D.index)
    for h in (horizons[:1] if quick else horizons):
        F = build_features(D, horizon=h)
        groups = {}
        for r in R0:
            s = R0[r]
            F[f"{r}_now"], F[f"{r}_avg3"], F[f"{r}_chg3"] = s, s.rolling(3, min_periods=2).mean(), s - s.shift(3)
            groups[r] = [f"{r}_now", f"{r}_avg3", f"{r}_chg3"]
        cams = add_early_warning_inputs(F, h, upwind=False, air_quality=True, weather_fcst=False)
        names = {"valley": "+ Rio Grande Valley", "coast": "+ Corpus Christi coast", "eaglepass": "+ Eagle Pass", "sanantonio": "+ San Antonio"}
        sets = {"sensor model": SENSOR_FEATURES, **{names[r]: SENSOR_FEATURES + c for r, c in groups.items()},
                "+ all 4 upwind regions": SENSOR_FEATURES + sum(groups.values(), []),
                "+ CAMS air-quality forecast": SENSOR_FEATURES + cams,
                "+ upwind + CAMS": SENSOR_FEATURES + sum(groups.values(), []) + cams}
        P = _cv(F, sets, h, 2025, **cv_kw)
        rows.append(_compare(P, [k for k in sets if k != "sensor model"], "sensor model", reps).assign(horizon_h=h))
    R = pd.concat(rows)
    R.round(4).to_csv(os.path.join(out, "upwind_and_air_quality.csv"), index=False)
    # lead-lag: does a region's PM2.5 now match the bridge k hours later? (anomalies from hour x month means)
    loc = D.index.tz_convert(TZ)
    key = [loc.month, loc.hour]
    anom = lambda s: s - s.groupby(key).transform("mean")  # noqa: E731
    b = anom(D.pm25.clip(lower=0))
    L = [dict(region=r, **{f"{k}h": anom(R0[r]).corr(b.shift(-k)) for k in (0, 1, 2, 3, 6, 9, 12, 18, 24)}) for r in R0]
    spring_se = pd.Series(loc.month.isin([3, 4, 5]), index=D.index) & D.wind_direction_deg.between(90, 180) & (D.wind_speed_ms > 2)
    a = anom(R0["valley"])
    L.append(dict(region="valley, spring with SE wind", **{f"{k}h": a[spring_se].corr(b.shift(-k)[spring_se]) for k in (0, 1, 2, 3, 6, 9, 12, 18, 24)}))
    pd.DataFrame(L).round(3).to_csv(os.path.join(out, "upwind_lead_correlation.csv"), index=False)
    return R


def model_comparison_svm(quick=False, out=None):
    """Support Vector Machine (two settings) vs our Random Forest + Gradient Boosting, 1 h ahead."""
    out = ensure(out or _dir("model_comparison_svm", quick))
    cv_kw, reps = _settings(quick)
    F = build_features(A.load_wtb(), horizon=1)
    P = _cv(F, {"RF + GB (our model)": SENSOR_FEATURES}, 1, 2025,
            svm={"SVM (C=1)": (SENSOR_FEATURES, 1.0), "SVM (C=10)": (SENSOR_FEATURES, 10.0)}, **cv_kw)
    R = _compare(P, ["SVM (C=1)", "SVM (C=10)", "persistence"], "RF + GB (our model)", reps)
    R.round(4).to_csv(os.path.join(out, "svm_vs_rf_gb.csv"), index=False)
    return R


ALL_TESTS = [trucks_follow_the_clock, trucks_local_layer, trucks_idling_physics, traffic_with_without, forecast_horizons, weather_inputs,
             perfect_weather_forecast, extra_data_sources, upwind_and_air_quality, all_inputs_every_horizon, model_comparison_svm]


def run_all(quick=False):
    for f in ALL_TESTS:
        t0 = time.time()
        print(f"--- {f.__name__}", flush=True)
        f(quick=quick)
        print(f"    done in {time.time() - t0:.0f} s", flush=True)

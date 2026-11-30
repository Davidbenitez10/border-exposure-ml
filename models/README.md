# Trained models

| File | Model | Horizon | Inputs | Use |
|---|---|---|---|---|
| `sensor_model_1h.joblib` | Random Forest + Gradient Boosting (averaged), 80 % range, probability + 2 alert cutoffs, backup (PM2.5 history only) | 1 h | 21 | runs the sensors every hour |
| `early_warning_model.joblib` | same algorithm, one model per horizon | 3, 6, 12, 24 h | 50 | warnings (needs upwind monitors + forecasts) |
| `early_warning_model_no_upwind.joblib` | same, without the upwind monitors | 3, 6, 12, 24 h | 38 | used on 2026 data (EPA has not published 2026 upwind data) and as a fallback |

All trained on 2024-01-01 00:00 CST .. 2025-12-31 22:00 CST (16,340 hours), World Trade Bridge, event level 20 µg/m³.

**File format.** Each file is a scikit-learn model saved with `joblib` (xz-compressed). Saved with scikit-learn 1.9.1,
joblib 1.6.0 and numpy 2.5.3; load them with the same scikit-learn version (`requirements.txt` pins it). If your
environment has another version, re-create the three files with `pipeline.stage_3_training()` (a few minutes).
Only load `.joblib` files you produced yourself: loading one runs Python code.

## Sensor model card
- Inputs (21): `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`, `is_weekend`, `pm25_now`, `pm25_lag1h`, `pm25_lag24h`, `pm25_avg_3h`, `pm25_avg_24h`, `temp_c`, `dewpoint_c`, `rh`, `wind_speed`, `calm`, `wind_sin`, `wind_cos`, `truck_wait_min`, `bridge_open`
- Random Forest leaf size: 5 (chosen on the last 30 days of training)
- Probability: P = 1 / (1 + exp(-(-8.677 + 0.4174 × forecast)))
- Alert if P ≥ 0.134 when PM2.5 now < 20 (early warning), or P ≥ 0.315 when PM2.5 now ≥ 20 (episode)

## Early-warning model cards

| Horizon | Inputs | Leaf | Platt a | Platt b | Cutoff (episode) | Cutoff (early warning) |
|---|---|---|---|---|---|---|
| 3 h | 50 | 5 | -7.338 | 0.3657 | 0.310 | 0.142 |
| 6 h | 50 | 5 | -6.756 | 0.3408 | 0.204 | 0.197 |
| 12 h | 50 | 5 | -6.049 | 0.2940 | 0.208 | 0.208 |
| 24 h | 50 | 10 | -5.896 | 0.2838 | 0.222 | 0.174 |

Early-warning inputs (6 h): `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`, `is_weekend`, `pm25_now`, `pm25_lag1h`, `pm25_lag24h`, `pm25_avg_3h`, `pm25_avg_24h`, `temp_c`, `dewpoint_c`, `rh`, `wind_speed`, `calm`, `wind_sin`, `wind_cos`, `truck_wait_min`, `bridge_open`, `valley_now`, `valley_avg3`, `valley_chg3`, `coast_now`, `coast_avg3`, `coast_chg3`, `eaglepass_now`, `eaglepass_avg3`, `eaglepass_chg3`, `sanantonio_now`, `sanantonio_avg3`, `sanantonio_chg3`, `cams_pm2_5_now`, `cams_pm2_5_target`, `cams_dust_now`, `cams_dust_target`, `cams_carbon_monoxide_now`, `cams_carbon_monoxide_target`, `cams_aerosol_optical_depth_now`, `cams_aerosol_optical_depth_target`, `wfc_cloud_cover`, `wfc_dew_point_2m`, `wfc_precipitation`, `wfc_pressure_msl`, `wfc_relative_humidity_2m`, `wfc_temperature_2m`, `wfc_wind_speed_10m`, `wfc_wind_sin`, `wfc_wind_cos`

## Load and use
```python
import joblib
from pm25.models import forecast
b = joblib.load("models/sensor_model_1h.joblib")
out = forecast(b, feature_table)     # forecast, low_10, high_90, probability, alert
```
For live use call `pm25.gateway.predict_next_hour(hourly_table, b, battery_pct, state)`. Retrain with `notebooks/03_train_models` (about 10 minutes).
The `pm25` package must be importable to load these files (they contain its `Ensemble` class).

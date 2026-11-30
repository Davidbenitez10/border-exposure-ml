# Live data contract (what the gateway needs every hour)

One row per hour, labelled with the hour START in UTC; each value is the hour's mean. Keep at least the last 25 hours.

| Column | Unit | Source in operation |
|---|---|---|
| index `timestamp_utc` | ISO 8601 UTC | gateway clock (DS3231 RTC set to UTC) |
| `pm25` | µg/m³ | node SPS30 hourly mean, **after calibration** (from the LoRa message) |
| `temperature_c`, `dew_point_c`, `relative_humidity` | °C, °C, % | Laredo airport KLRD: `api.weather.gov/stations/KLRD/observations` |
| `wind_speed_ms`, `wind_direction_deg` | m/s, degrees FROM | KLRD (blank when calm) |
| `truck_wait_min`, `bridge_open` | minutes, 0/1 | CBP commercial wait for the World Trade Bridge (`bwt.cbp.gov/api/bwtnew`); the model was trained on CBP's month × weekday × hour average, so use that value (`data_acquisition.cbp_average_wait`) and log the live posting next to it |

Early-warning model, additionally (refresh every hour):
- upwind PM2.5: TCEQ real-time hourly data for the Rio Grande Valley, Corpus Christi, Eagle Pass and San Antonio monitors
- CAMS air-quality forecast and the weather forecast for the target hour: Open-Meteo APIs (`data_acquisition.download_openmeteo`)

Call: `pm25.gateway.predict_next_hour(hourly_table, sensor_bundle, battery_pct, state)` → forecast, range, probability,
alert, next sampling interval. Keep `state` (a small dict) between hours: it holds the controller's fast-mode memory.

## Node requirements
1. Calibrate every SPS30 beside CAMS 313 for 2-3 weeks before deployment (fit `a, b, c`; the co-location example
   cuts the error from about 15 to about 1 µg/m³).
2. Keep the SHT45 in a radiation shield.
3. Measure the real energy per sample with the INA219 and replace the datasheet values in `pm25/energy.py`.

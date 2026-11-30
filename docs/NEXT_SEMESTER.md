# Next semester: what to build on

## Keep
- **Sensor model (1 h)** as it is: 21 local inputs, works without internet feeds, 10 % smaller error than
  "same as now" (2025) and 16 % on unseen fall-2026 data.
- **Early-warning model (3-24 h)**: up to 18 % smaller error than the sensor inputs alone at 24 h.
- **Controller** (fuzzy + supervisor) and the energy replay; the embedded C library.

## Do
1. **Retrain with 2026 data** (three years) and **test on spring 2027**, the smoke season with most high hours.
2. **Deploy the nodes** with the co-location calibration first; feed their hourly messages to `gateway.predict_next_hour`.
3. **Connect the live feeds** for the early-warning model (TCEQ upwind monitors, Open-Meteo forecasts) and schedule
   notebook 08 as an hourly Databricks job.
4. **Measure the truck effect directly (RQ1)**: one sensor upwind and one downwind of the truck queue, plus an NO2 or
   black-carbon sensor, minute readings, and live CBP waits. Test whether trucks predict the downwind − upwind difference.
5. **Replace datasheet energy numbers** with INA219 measurements and re-run the energy test.
6. **Try reinforcement learning** for the sampling controller, using the digital twin as the training environment.

## Data gaps found this semester
- No public hourly truck COUNTS at the World Trade Bridge (only CBP waits).
- No black carbon / NO2 near the bridge; the closest NO2 at the Peace Bridge was 8-11 km away.
- EPA publishes upwind monitor data with a delay (2026 not yet available); use TCEQ's real-time feed in operation.

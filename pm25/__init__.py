"""
pm25: next-hour and early-warning PM2.5 forecasting for the World Trade Bridge (Laredo, TX).

Pipeline stages (one module each):
  1. data_acquisition     load and check every data source (and download fresh copies)
  2. embedded_processing  what happens on the solar sensor node: quality checks, humidity correction,
                          calibration, hourly averages, the radio message
  3. features + models    model inputs, training of the sensor model (1 h) and the early-warning model (3-24 h)
  4. evaluation           honest time-ordered testing, confusion matrices (TP/TN/FP/FN) and their variance
  5. experiments          the research-question tests (traffic, forecast range, weather, upwind data, other bridges)
  6. probability + controller + energy   event probability, alert rule and adaptive sampling (decision making)
  7. digital_twin         virtual sensor network driven by real data
  8. dashboard            live World Trade Bridge dashboard
"""
from . import config  # noqa: F401

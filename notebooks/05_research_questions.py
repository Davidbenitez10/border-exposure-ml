# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Research-question tests
# MAGIC **RQ1 - does traffic improve the forecast?** every input set × horizon with and without trucks; trucks vs the clock;
# MAGIC do trucks raise the bridge's own pollution (Peace Bridge near-road minus background monitor)?
# MAGIC **How far ahead?** 1-24 h at three bridges. **Which data help?** weather inputs, a perfect weather forecast,
# MAGIC rain / pressure / mixing height / satellite smoke / weather forecasts, upwind monitors + air-quality forecast.
# MAGIC **Model choice:** SVM vs Random Forest + Gradient Boosting.
# MAGIC `RUN_FULL_TESTS = False` keeps the stored full results and re-runs the fast tests plus a quick code check.

# COMMAND ----------

# MAGIC %md
# MAGIC ### Setup
# MAGIC Finds the project folder and loads the `pm25` package. Works when the project is a Databricks Git folder / Workspace
# MAGIC folder, when it is unzipped from a Volume (set `ZIP_PATH`), or on a laptop (`python notebooks/<name>.py`).

# COMMAND ----------

# MAGIC %pip install -q "scikit-learn>=1.4" "pandas>=2.0" matplotlib joblib pytest tabulate

# COMMAND ----------

try:
    dbutils.library.restartPython()   # noqa: F821  (Databricks: load the libraries just installed)
except NameError:
    pass

# COMMAND ----------

import os, sys, zipfile

ZIP_PATH = ""   # optional, e.g. "/Volumes/workspace/default/pm25/WTB_PM25_Forecasting.zip"
try:
    ZIP_PATH = dbutils.widgets.get("ZIP_PATH") or ZIP_PATH          # noqa: F821  (Databricks widget, if created)
except Exception:
    pass


def _find_root(start):
    p = os.path.abspath(start)
    while p != os.path.dirname(p):
        if os.path.isdir(os.path.join(p, "pm25")) and os.path.isdir(os.path.join(p, "data")):
            return p
        p = os.path.dirname(p)
    return None


if ZIP_PATH and os.path.exists(ZIP_PATH):
    work = "/tmp/wtb_pm25"
    if not os.path.isdir(os.path.join(work, "WTB_PM25_Forecasting")):
        zipfile.ZipFile(ZIP_PATH).extractall(work)
    ROOT = os.path.join(work, "WTB_PM25_Forecasting")
else:
    here = os.getcwd()
    try:
        here = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        pass
    ROOT = os.environ.get("PM25_ROOT") or _find_root(here) or _find_root(os.getcwd())
assert ROOT, "Project folder not found: set ZIP_PATH or open this notebook inside the project folder"
os.environ["PM25_ROOT"] = ROOT
sys.path.insert(0, ROOT)
os.chdir(ROOT)

try:
    display  # noqa: F821  (Databricks / Jupyter)
except NameError:
    def display(x):  # plain Python: print tables
        print(x.to_string() if hasattr(x, "to_string") else x)


def show_figure(name):
    """Show a saved figure from results/figures."""
    p = os.path.join(ROOT, "results", "figures", name)
    if not os.path.exists(p):
        print("not made yet:", name); return
    try:
        from IPython.display import Image, display as _d
        _d(Image(filename=p))
    except Exception:
        print("figure:", p)

print("project folder:", ROOT)

# COMMAND ----------

RUN_FULL_TESTS = False
from pm25 import pipeline as P, figures
import pandas as pd
P.stage_5_research_questions(full=RUN_FULL_TESTS)
R = os.path.join(ROOT, "results", "05_research_questions")

# COMMAND ----------

# MAGIC %md
# MAGIC ### RQ1: trucks

# COMMAND ----------

display(pd.read_csv(os.path.join(R, "rq1_traffic_with_without_trucks", "with_without_trucks.csv")))
display(pd.read_csv(os.path.join(R, "rq1_trucks_follow_the_clock", "clock_explains_trucks.csv")))
display(pd.read_csv(os.path.join(R, "rq1_trucks_local_layer_peace_bridge", "local_layer_tests.csv")))
# how many µg/m³ idling trucks add (Little's law + box model) and whether it helps the forecast
display(pd.read_csv(os.path.join(R, "rq1_trucks_idling_physics", "idling_slope.csv")))
display(pd.read_csv(os.path.join(R, "rq1_trucks_idling_physics", "idling_contribution.csv")))
display(pd.read_csv(os.path.join(R, "rq1_trucks_idling_physics", "forecast_with_idling_physics.csv")))
for f in (figures.f09_traffic, figures.f18_trucks_clock, figures.f19_local_layer, figures.f20_idling_physics): f()
for n in ("09_rq1_traffic_with_without_trucks.png", "18_trucks_follow_the_clock.png", "19_rq1_trucks_local_layer_peace_bridge.png",
          "20_rq1_idling_trucks_physics_peace_bridge.png"): show_figure(n)

# COMMAND ----------

# MAGIC %md
# MAGIC ### How far ahead

# COMMAND ----------

display(pd.read_csv(os.path.join(R, "forecast_horizons_three_bridges", "horizon_results.csv")))
figures.f08_horizons(); show_figure("08_forecast_horizons_three_bridges.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Which data improve the forecast

# COMMAND ----------

for f in ("weather_inputs/add_and_remove_weather_groups.csv", "perfect_weather_forecast/perfect_forecast_upper_bound.csv",
          "extra_data_sources/extra_data_sources.csv", "upwind_monitors_and_air_quality_forecast/upwind_and_air_quality.csv",
          "upwind_monitors_and_air_quality_forecast/upwind_lead_correlation.csv"):
    p = os.path.join(R, f)
    if os.path.exists(p):
        print(f); display(pd.read_csv(p))
for f in (figures.f10_data_sources, figures.f11_wind): f()
show_figure("10_extra_data_sources_gain.png"); show_figure("11_high_pm25_by_wind_direction.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Model choice

# COMMAND ----------

display(pd.read_csv(os.path.join(R, "model_comparison_svm", "svm_vs_rf_gb.csv")))
figures.f17_svm(); show_figure("17_model_comparison_svm.png")

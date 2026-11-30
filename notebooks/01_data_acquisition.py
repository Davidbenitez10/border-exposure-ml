# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Data acquisition
# MAGIC Loads every data source on one hourly UTC timeline and checks every file: duplicate rows, missing hours, values
# MAGIC outside physical ranges, negative PM2.5. Sources, units and timing rules: `data/README.md`. The download functions at the end fetch fresh copies (they need internet access from the cluster).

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

from pm25 import pipeline as P, data_acquisition as A, figures
C, M = P.stage_1_data_acquisition()
display(C)

# COMMAND ----------

# MAGIC %md
# MAGIC ### World Trade Bridge: PM2.5 + airport weather + truck inputs (2024-2025)

# COMMAND ----------

D = A.load_wtb()
print(D.shape, D.index.min(), "->", D.index.max())
display(D.describe().T.round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ### When is the air bad? Share of hours ≥ 20 µg/m³ by month

# COMMAND ----------

display(M)
figures.f01_monthly(); show_figure("01_wtb_high_pm25_hours_by_month.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Other inputs: upwind monitors, forecasts, other bridges

# COMMAND ----------

idx = D.index
display(A.upwind_monitors(idx).describe().T.round(2))
display(A.air_quality_forecast(idx).describe().T.round(2))
display(A.weather_forecast(idx, "day_ahead").describe().T.round(2))
for s in ("peace_bridge", "pacific_highway"):
    d = A.load_site(s); print(s, d.shape, list(d.columns))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Fresh downloads (optional, need internet)
# MAGIC ```python
# MAGIC A.download_airport_weather("LRD", "2026-11-01", "2026-11-14", out="/tmp/klrd.csv")
# MAGIC A.download_openmeteo("air_quality", "2026-11-01", "2026-11-14", "/tmp/cams.csv")
# MAGIC A.download_epa_pm25(2025, "/tmp/south_texas_pm25_2025.csv")   # ~10 min, two 100 MB files
# MAGIC A.fetch_cbp_now()                                             # the truck wait CBP is posting right now
# MAGIC ```

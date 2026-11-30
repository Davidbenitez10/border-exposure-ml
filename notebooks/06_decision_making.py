# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Decision making: probability, alert, sampling controller, energy (RQ2)
# MAGIC 1. The forecast becomes a **probability** of a high hour (Platt scaling) and an **alert** (two cutoffs: early warning
# MAGIC when the air is still clean, episode when it is already high).
# MAGIC 2. The **controller** picks the next sampling interval: fuzzy controller (probability, battery, sun) + supervisor
# MAGIC (alert → 1-minute sampling, stay fast while PM2.5 is high, 2-hour dwell + hysteresis).
# MAGIC 3. **RQ2**: replay of the 2025 test period and fall 2026 for 11 sampling policies: energy vs high hours sampled fast.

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

from pm25 import pipeline as P, figures
E25, E26 = P.stage_6_decision_making()
cols = ["policy", "energy_Wh_per_day", "energy_saved_vs_1min_pct", "pct_high_hours_sampled_fast", "pct_onset_hours_sampled_fast", "battery_min_pct", "dead_hours"]
display(E25[(E25.firmware == "careful_firmware") & (E25.solar == "realistic")][cols])
display(E26[(E26.firmware == "careful_firmware") & (E26.solar == "realistic")][cols])

# COMMAND ----------

for f in (figures.f12_reliability, figures.f13_controller, figures.f14_energy): f()
for n in ("12_probability_reliability.png", "13_controller_decision_surface.png", "14_rq2_energy_by_sampling_policy.png"): show_figure(n)

# COMMAND ----------

# MAGIC %md
# MAGIC ### One live decision, exactly as the gateway makes it

# COMMAND ----------

from pm25 import data_acquisition as A
from pm25.gateway import predict_next_hour
from pm25.models import load_bundle
bundle = load_bundle("sensor_model_1h")   # retrains automatically if your scikit-learn version differs
D = A.load_hourly("world_trade_bridge", (2026,)); D = D.join(A.cbp_average_wait(D.index))
last30 = D.loc[:"2026-10-15 23:00"].iloc[-30:]
print(predict_next_hour(last30, bundle, battery_pct=72, state={}))

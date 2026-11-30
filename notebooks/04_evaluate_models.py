# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Evaluate the models: confusion matrices and their variance
# MAGIC Honest time-ordered test (5 consecutive test blocks in the test year, training only on earlier hours).
# MAGIC For every model: **TP, TN, FP, FN**, recall, specificity, precision, false-alarm rate, F1, forecast error, and the
# MAGIC **variance** of each, across the 5 test blocks and by block bootstrap (95 % intervals).
# MAGIC Covers the sensor model and the early-warning model at the World Trade Bridge, the Peace Bridge and Pacific Highway
# MAGIC (with and without real truck counts), and the 2026 forward test (frozen models, unseen data). About 40 minutes.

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

RUN = True   # False = only show the stored results
from pm25 import pipeline as P, figures
import pandas as pd
if RUN:
    H = P.stage_4_evaluation()
else:
    H = pd.read_csv(os.path.join(ROOT, "results", "04_model_evaluation", "headline_confusion_matrices.csv"))
display(H)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Sensor model (1 h): confusion matrix, and how it varies across the year

# COMMAND ----------

for f in (figures.f03_sensor_confusion, figures.f04_sensor_by_fold): f()
show_figure("03_confusion_matrix_sensor_model_1h.png"); show_figure("04_sensor_model_confusion_by_fold_variance.png")
S = pd.read_csv(os.path.join(ROOT, "results/04_model_evaluation/world_trade_bridge_sensor_model_1h/confusion_matrix_with_variance.csv"))
display(S[S.model == "sensor_model"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Early-warning model (3-24 h) and both models side by side

# COMMAND ----------

for f in (figures.f06_early_warning_confusion, figures.f05_rates_with_variance): f()
show_figure("06_confusion_matrix_early_warning_model.png"); show_figure("05_alert_quality_both_models_with_variance.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Three border crossings, with and without trucks

# COMMAND ----------

figures.f07_three_bridges(); show_figure("07_three_bridges_with_without_trucks.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2026 forward test (frozen models, data never seen)

# COMMAND ----------

figures.f16_forward_2026(); show_figure("16_forward_test_2026_timeline.png")

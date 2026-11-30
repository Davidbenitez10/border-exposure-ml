# Databricks notebook source
# MAGIC %md
# MAGIC # 09 · Extra analyses (final presentation, Nov 2026)
# MAGIC Four tests added after the main pipeline, each saved in `results/05_research_questions/<name>/`:
# MAGIC 1. **Benchmark of 8 methods**: why Random Forest + Gradient Boosting (sensor model's 21 inputs, 1 h ahead)
# MAGIC 2. **What drives the forecast**: grouped permutation importance of the 50-input model at 1, 3, 6, 12, 24 h
# MAGIC 3. **50-input model at 1 h**: completes the 21 / 50 / 56-input comparison at every horizon
# MAGIC 4. **Black carbon at the Peace Bridge**: would a diesel marker make trucks useful for forecasting?
# MAGIC
# MAGIC `RUN_TESTS = False` only shows the stored results. `True` re-runs all four (~25 min on a 2-core cluster).

# COMMAND ----------

# MAGIC %md
# MAGIC ### Setup
# MAGIC Finds the project folder and loads the `pm25` package. Works when the project is a Databricks Git folder / Workspace
# MAGIC folder, when it is unzipped from a Volume (set `ZIP_PATH`), or on a laptop (`python notebooks/<name>.py`).

# COMMAND ----------

# MAGIC %pip install -q "scikit-learn>=1.4" "pandas>=2.0" matplotlib joblib pytest tabulate lightgbm xgboost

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

RUN_TESTS = False
QUICK = False          # True = small version (2 folds) to check that the code works
import pandas as pd
from pm25 import extra_analyses as X
if RUN_TESTS:
    X.run_all(quick=QUICK)
R = os.path.join(ROOT, "results", "05_research_questions")

# COMMAND ----------

# MAGIC %md
# MAGIC ### 1. Benchmark of 8 methods (1 h ahead, 21 inputs)
# MAGIC `rmse` = typical miss (µg/m³), `vs_persistence_pct` = % better than "next hour = this hour",
# MAGIC `rmse_polluted_hours` = miss on hours >= 20 µg/m³, `ap20` = how well the forecast ranks polluted hours (1 = perfect).
# MAGIC The second table starts with only ~4 months of training: a stress test for small data.

# COMMAND ----------

display(pd.read_csv(os.path.join(R, "model_benchmark_methods", "benchmark_21_inputs_test_2025.csv")))
display(pd.read_csv(os.path.join(R, "model_benchmark_methods", "benchmark_21_inputs_test_2024_2025.csv")))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 2. What drives the forecast, 1 to 24 hours ahead
# MAGIC `share_pct` = share of the model's skill that each input group carries (shuffle the group, see how much worse it gets).

# COMMAND ----------

G = pd.read_csv(os.path.join(R, "input_importance_by_horizon", "group_importance_by_horizon.csv"))
display(G.pivot(index="group", columns="horizon_h", values="share_pct").round(1))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. All three models vs persistence at every horizon
# MAGIC 21 inputs = sensor model · 50 = early-warning model · 56 = all inputs. Typical miss (RMSE, µg/m³), 2025 test.

# COMMAND ----------

E = pd.read_csv(os.path.join(R, "early_warning_model_1h", "early_warning_model_1h.csv"))
display(E)
A_ = pd.read_csv(os.path.join(R, "all_inputs_every_horizon", "all_inputs_by_horizon.csv"))
EW = {1: float(E.RMSE[E.model == "early_warning_model"].iloc[0])}
for h in (3, 6, 12, 24):      # stored predictions of the 50-input model from stage 4
    p = pd.read_csv(os.path.join(ROOT, "results", "04_model_evaluation", "world_trade_bridge_early_warning_model",
                                 f"{h}h_ahead", "test_predictions.csv"))
    EW[h] = float(((p.y - p.early_warning_model_forecast) ** 2).mean() ** 0.5)
T = A_.pivot(index="horizon_h", columns="model", values="RMSE").rename(
    columns={"sensor_model": "21 inputs", "all_inputs": "56 inputs", "persistence": "persistence"})
T["50 inputs"] = pd.Series(EW)
display(T[["persistence", "21 inputs", "50 inputs", "56 inputs"]].round(2))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Black carbon and trucks at the Peace Bridge (Aug-Dec 2014)

# COMMAND ----------

display(pd.read_csv(os.path.join(R, "black_carbon_peace_bridge", "forecast_with_without_trucks.csv")))
display(pd.read_csv(os.path.join(R, "black_carbon_peace_bridge", "trucks_vs_pollutant.csv")))

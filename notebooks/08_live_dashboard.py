# Databricks notebook source
# MAGIC %md
# MAGIC # 08 · Live World Trade Bridge dashboard
# MAGIC Builds `dashboard/wtb_live_dashboard.html`, one self-contained page. By default it **replays fall 2026 like a live
# MAGIC feed** (one hour per step). For a real live dashboard, schedule this notebook as an **hourly Databricks Job**: it
# MAGIC rebuilds `live_feed.json` from the newest data, and the page opened with `?live=1` reloads it every minute.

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

from pm25 import pipeline as P
path = P.stage_8_dashboard()
try:
    displayHTML(open(path).read())          # noqa: F821  (Databricks)
except NameError:
    print("open in a browser:", path)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Make it live (hourly job)
# MAGIC 1. Workflows → Jobs → Create job → task = this notebook, schedule = every hour.
# MAGIC 2. Before `stage_8_dashboard()`, append the newest hour to the data (node messages from the gateway, `A.download_airport_weather`, `A.fetch_cbp_now`) and re-run stages 7 / 4 for the new hours, or call `pm25.gateway.predict_next_hour` directly.
# MAGIC 3. Copy `dashboard/` to a Volume or web host; open `wtb_live_dashboard.html?live=1`.

# COMMAND ----------

import shutil
VOLUME_DIR = ""   # e.g. "/Volumes/workspace/default/pm25/dashboard"
if VOLUME_DIR:
    shutil.copytree(os.path.join(ROOT, "dashboard"), VOLUME_DIR, dirs_exist_ok=True); print("published to", VOLUME_DIR)

# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Embedded processing (sensor node)
# MAGIC What runs ON each solar node every hour: quality check of the SPS30 readings, humidity correction, calibration,
# MAGIC hourly mean, and a 13-byte LoRa message. The Python reference (`pm25/embedded_processing.py`) and the C firmware
# MAGIC library (`embedded/firmware/node_processing.c`) give identical results (unit test below).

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

from pm25 import pipeline as P, embedded_processing as EP, figures
demo, stats = P.stage_2_embedded_processing()
print("one hour of readings ->", demo["hour"])
print("LoRa message:", demo["payload_hex"], f"({demo['payload_bytes']} bytes)")
print("decoded at the gateway:", demo["decoded"])

# COMMAND ----------

# MAGIC %md
# MAGIC ### Co-location calibration (3 weeks beside CAMS 313)

# COMMAND ----------

print({k: round(float(v), 3) for k, v in stats.items()})
figures.f02_colocation(); show_figure("02_embedded_colocation_calibration.png")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quality check examples

# COMMAND ----------

for readings in ([10, 10, 10, 10, 10, 12, 11], [18, 19, 17, 140, 18, 20], [-3, 1500, 12, 13, 12]):
    valid, flags = EP.qc_readings(readings)
    print(readings, "-> valid", valid.astype(int).tolist(), "flags", flags, "(1 complete, 2 stuck, 4 range, 8 spike)")

# COMMAND ----------

# MAGIC %md
# MAGIC ### C firmware unit test (needs gcc on the driver; skipped otherwise)

# COMMAND ----------

import shutil, subprocess
fw = os.path.join(ROOT, "embedded", "firmware")
if shutil.which("gcc"):
    r = subprocess.run("gcc -std=c99 -Wall -O2 test_node_processing.c node_processing.c -lm -o /tmp/test_node && /tmp/test_node",
                       shell=True, cwd=fw, capture_output=True, text=True)
    print(r.stdout, r.stderr)
else:
    print("gcc not available on this cluster: run embedded/firmware test on any computer with gcc")

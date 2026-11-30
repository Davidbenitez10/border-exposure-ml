# Databricks notebook source
# MAGIC %md
# MAGIC # 00 · Run the full pipeline
# MAGIC Runs every stage in order: data → embedded processing → training → evaluation → research-question tests →
# MAGIC decision making → digital twin → dashboard → figures. About 1 hour on a small cluster (2 cores); the full
# MAGIC research-question re-run adds about 2.5 hours (`RUN_FULL_TESTS = True`).
# MAGIC 
# MAGIC | Stage | Notebook | Output folder |
# MAGIC |---|---|---|
# MAGIC | 1 Data acquisition | 01 | `results/01_data_acquisition` |
# MAGIC | 2 Embedded processing | 02 | `results/02_embedded_processing` |
# MAGIC | 3 Train both models | 03 | `models/`, `results/03_model_training` |
# MAGIC | 4 Evaluation, confusion matrices + variance | 04 | `results/04_model_evaluation` |
# MAGIC | 5 Research-question tests | 05 | `results/05_research_questions` |
# MAGIC | 6 Decision making (probability, controller, energy) | 06 | `results/06_decision_making` |
# MAGIC | 7 Digital twin | 07 | `results/07_digital_twin` |
# MAGIC | 8 Live dashboard | 08 | `dashboard/` |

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

RETRAIN = True          # False = use the trained models already in models/
RUN_FULL_TESTS = False  # True = re-run every research-question test completely (~2.5 h)
SAVE_TO = ""            # optional: copy results/ models/ dashboard/ here, e.g. "/Volumes/workspace/default/pm25/output"

# COMMAND ----------

import time
from pm25 import pipeline as P, figures
t0 = time.time()
P.stage_1_data_acquisition();      print("1 data acquisition", round(time.time() - t0), "s")
P.stage_2_embedded_processing();   print("2 embedded processing", round(time.time() - t0), "s")
if RETRAIN:
    P.stage_3_training();          print("3 training", round(time.time() - t0), "s")
H = P.stage_4_evaluation();        print("4 evaluation", round(time.time() - t0), "s")
P.stage_5_research_questions(full=RUN_FULL_TESTS); print("5 research questions", round(time.time() - t0), "s")
P.stage_6_decision_making();       print("6 decision making", round(time.time() - t0), "s")
P.stage_7_digital_twin();          print("7 digital twin", round(time.time() - t0), "s")
P.stage_8_dashboard();             print("8 dashboard", round(time.time() - t0), "s")
figures.make_all()
display(H)

# COMMAND ----------

import subprocess
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-2000:])

# COMMAND ----------

import shutil
if SAVE_TO:
    for d in ("results", "models", "dashboard"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(SAVE_TO, d), dirs_exist_ok=True)
    print("copied to", SAVE_TO)

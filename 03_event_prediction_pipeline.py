# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Border Exposure – PM2.5 event prediction (improved pipeline)
# MAGIC
# MAGIC Question 1: can we predict an ELEVATED PM2.5 hour (>= THRESHOLD) one hour ahead?
# MAGIC Question 2: does adding freight (truck wait) information help, compared with environment only?
# MAGIC
# MAGIC How to run in Databricks:
# MAGIC   1. Keep Laredo_Combined_Hourly_2025.csv in the SAME folder as this notebook
# MAGIC   2. Attach to serverless compute (pandas, numpy, scikit-learn, matplotlib are preinstalled)
# MAGIC   3. Click "Run all"
# MAGIC
# MAGIC Every setting you may want to change is in the CONFIG cell below.

# COMMAND ----------

# DBTITLE 1,CONFIG
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error,
    precision_score, recall_score, f1_score, average_precision_score,
)

warnings.filterwarnings("ignore", category=UserWarning)

THRESHOLD = 20.0     # ug/m3. An "event" = PM2.5 at or above this. Change it and re-run everything.
HORIZON = 1          # predict PM2.5 this many HOURS ahead
N_FOLDS = 5          # number of time-ordered test blocks (cross-validation)
GAP = 24             # hours skipped between train and test, so neighbours do not leak
RANDOM_STATE = 42    # makes the random forests repeatable
OUT_DIR = Path("outputs")   # figures + tables are saved here
OUT_DIR.mkdir(exist_ok=True)


def find_csv(name="Laredo_Combined_Hourly_2025.csv"):
    """Look for the CSV in the usual places, starting from the current folder."""
    bases = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]
    try:
        bases.insert(0, Path(__file__).resolve().parent)
    except NameError:               # running as an interactive cell: __file__ does not exist
        pass
    for base in bases:
        for rel in ("data/raw", "data", "."):
            p = base / rel / name
            if p.exists():
                return p
    raise FileNotFoundError(f"Could not find {name}. Put it in data/raw/ next to the project root.")


CSV_PATH = find_csv()
print("Using data file:", CSV_PATH)

# COMMAND ----------

# DBTITLE 1,1. LOAD + CLEAN
# Rule: only use information that would have been KNOWN at prediction time.
# So gaps are filled from the PAST only (forward fill), never by looking at the future.
raw = pd.read_csv(CSV_PATH, parse_dates=["datetime"]).sort_values("datetime").reset_index(drop=True)

# Data check 1: the timeline must be exactly one row per hour
steps = raw["datetime"].diff().dropna().value_counts()
print("Time steps between rows:", steps.to_dict(), "| duplicates:", int(raw["datetime"].duplicated().sum()))

df = raw.copy()

# Impossible values -> missing (one row in this file reads ~229 degC)
bad_temp = (df["temperature"] > 50) | (df["temperature"] < -20)
print("Impossible temperatures set to missing:", int(bad_temp.sum()))
df.loc[bad_temp, "temperature"] = np.nan

# Negative PM2.5 is sensor noise around zero: a concentration cannot be below 0
print("Negative PM2.5 values clipped to 0:", int((df["pm25"] < 0).sum()))
df["pm25"] = df["pm25"].clip(lower=0)

# Short weather gaps (<= 3 h): carry the last known value forward (past only = no leakage)
for col in ["temperature", "relative_humidity", "wind_speed"]:
    df[col] = df[col].ffill(limit=3)

# COMMAND ----------

# DBTITLE 1,2. FREIGHT: what is this column really?
# truck_wait_time_type says how the number was made. If it is an AVERAGE LOOKUP TABLE by
# (month, weekday, hour), it only repeats the calendar and cannot carry NEW information.
print("\ntruck_wait_time_type:", df["truck_wait_time_type"].value_counts(dropna=False).to_dict())

fr = df.dropna(subset=["truck_wait_time"]).copy()
fr["month"], fr["dow"], fr["hour"] = fr["datetime"].dt.month, fr["datetime"].dt.dayofweek, fr["datetime"].dt.hour
table_pred = fr.groupby(["month", "dow", "hour"])["truck_wait_time"].transform("mean")
ss_res = ((fr["truck_wait_time"] - table_pred) ** 2).sum()
ss_tot = ((fr["truck_wait_time"] - fr["truck_wait_time"].mean()) ** 2).sum()
LOOKUP_R2 = 1 - ss_res / ss_tot
print(f"R2 of 'truck wait' explained by month+weekday+hour alone: {LOOKUP_R2:.3f}")
if LOOKUP_R2 > 0.9:
    print("-> WARNING: freight here is almost purely calendar-driven. Model B cannot learn real traffic from it.")
    print("   You need LIVE wait times (log the CBP page every hour) for a fair freight test.")

# COMMAND ----------

# DBTITLE 1,3. FEATURES
# Everything below uses only the current hour and the past. The target looks forward.
f = pd.DataFrame({"datetime": df["datetime"]})
f["pm25"] = df["pm25"]
for k in (1, 2, 3):
    f[f"pm25_lag{k}"] = df["pm25"].shift(k)                    # value k hours ago
f["pm25_roll3"] = df["pm25"].rolling(3).mean()                 # average of last 3 h (incl. now)
f["pm25_change"] = df["pm25"] - df["pm25"].shift(1)            # trend: now minus 1 h ago

f["temperature"] = df["temperature"]
f["relative_humidity"] = df["relative_humidity"]
f["wind_speed"] = df["wind_speed"]

# Wind direction is an angle: 359 deg and 1 deg are neighbours, so do not feed raw degrees.
# Convert to a vector (u = east-west, v = north-south) of the wind the air is moving WITH.
status = df["wind_direction_status"]
theta = np.deg2rad(df["wind_direction"])
usable = status.eq("numeric") & df["wind_direction"].notna()
f["wind_u"] = np.where(usable, -df["wind_speed"] * np.sin(theta), 0.0)
f["wind_v"] = np.where(usable, -df["wind_speed"] * np.cos(theta), 0.0)
f["wind_calm"] = status.eq("calm").astype(int)                 # direction meaningless when calm
f["wind_variable"] = status.isin(["variable", "missing"]).astype(int)  # kept as a flag, row is NOT dropped

# Time of day as a circle (23:00 is close to 00:00). Month is deliberately NOT used:
# with one year of data a month feature just memorises that year.
hour = df["datetime"].dt.hour
f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
f["day_of_week"] = df["datetime"].dt.dayofweek
f["is_weekend"] = (f["day_of_week"] >= 5).astype(int)

# Freight: 'available' is read from the DATA (is there a value?), not from a hard-coded schedule.
f["freight_available"] = df["truck_wait_time"].notna().astype(int)
f["freight_wait"] = df["truck_wait_time"].fillna(0)            # 0 only where freight_available == 0

# Target: PM2.5 HORIZON hours from now, and whether it is an event
f["target_pm25"] = df["pm25"].shift(-HORIZON)
f["target_event"] = (f["target_pm25"] >= THRESHOLD).astype(int)

ENV_FEATURES = [
    "pm25", "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_roll3", "pm25_change",
    "temperature", "relative_humidity", "wind_speed", "wind_u", "wind_v", "wind_calm", "wind_variable",
    "hour_sin", "hour_cos", "day_of_week", "is_weekend",
]
FREIGHT_FEATURES = ["freight_wait", "freight_available"]
FEATURES = {"A (environment)": ENV_FEATURES, "B (env + freight)": ENV_FEATURES + FREIGHT_FEATURES}

# Keep rows where the PM2.5 inputs and the target exist. Weather gaps are handled by the
# imputer INSIDE each model (fitted on training data only), so we do not throw rows away.
need = ["pm25", "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_roll3", "target_pm25"]
data = f.dropna(subset=need).reset_index(drop=True)
print(f"\nRows after requiring PM2.5 inputs + target: {len(data)} of {len(f)}")
print(f"Event definition: PM2.5 >= {THRESHOLD} ug/m3, {HORIZON} h ahead -> "
      f"{int(data['target_event'].sum())} event hours ({data['target_event'].mean():.1%} of rows)")

# COMMAND ----------

# DBTITLE 1,4. WHEN DO EVENTS HAPPEN?
by_month = data.groupby(data["datetime"].dt.month)["target_event"].sum()
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].bar(by_month.index, by_month.values)
ax[0].set_xlabel("Month"); ax[0].set_ylabel("Event hours"); ax[0].set_title(f"Event hours per month (>= {THRESHOLD} ug/m3)")
ax[1].plot(data["datetime"], data["pm25"], lw=0.5)
ax[1].axhline(THRESHOLD, color="red", ls="--", label=f"threshold {THRESHOLD}")
ax[1].set_title("PM2.5 over 2025"); ax[1].legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "01_events_by_month.png", dpi=130); plt.show()
print("Events are seasonal -> a single 80/20 split can miss whole seasons. We use several time folds instead.")

# COMMAND ----------

# DBTITLE 1,5. MODELS
def reg_model():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                                               n_jobs=-1, random_state=RANDOM_STATE))

def rf_clf():
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=RANDOM_STATE))

def log_clf():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=2000))

# COMMAND ----------

# DBTITLE 1,6. TIME-ORDERED CROSS-VALIDATION
# Expanding window: fold 1 trains on the earliest data and tests on the next block, fold 2 trains
# on more and tests on the block after it, and so on. The model never sees the future.
tscv = TimeSeriesSplit(n_splits=N_FOLDS, gap=GAP)
y_reg = data["target_pm25"].to_numpy()
y_evt = data["target_event"].to_numpy()

def event_scores(y_true, y_pred_label, y_score=None):
    out = {
        "precision": precision_score(y_true, y_pred_label, zero_division=0),
        "recall": recall_score(y_true, y_pred_label, zero_division=0),
        "f1": f1_score(y_true, y_pred_label, zero_division=0),
    }
    out["pr_auc"] = average_precision_score(y_true, y_score) if y_score is not None else np.nan
    return out

rows = []
last_fold = {}
for fold, (tr, te) in enumerate(tscv.split(data), start=1):
    d_tr, d_te = data.iloc[tr], data.iloc[te]
    info = dict(fold=fold, test_start=d_te["datetime"].iloc[0].date(), test_end=d_te["datetime"].iloc[-1].date(),
                n_test=len(te), test_events=int(y_evt[te].sum()))

    # Baseline: "next hour = this hour"  (and, for events: "event if the CURRENT hour is already >= threshold")
    base_pred = d_te["pm25"].to_numpy()
    rows.append({**info, "model": "Persistence",
                 "MAE": mean_absolute_error(y_reg[te], base_pred),
                 "RMSE": mean_squared_error(y_reg[te], base_pred) ** 0.5,
                 **event_scores(y_evt[te], (base_pred >= THRESHOLD).astype(int), y_score=base_pred)})

    for name, cols in FEATURES.items():
        # (a) regression: how many ug/m3 off? then also "predicted value >= threshold" as an event call
        reg = reg_model().fit(d_tr[cols], y_reg[tr])
        p = reg.predict(d_te[cols])
        rows.append({**info, "model": f"RF regressor {name}",
                     "MAE": mean_absolute_error(y_reg[te], p),
                     "RMSE": mean_squared_error(y_reg[te], p) ** 0.5,
                     **event_scores(y_evt[te], (p >= THRESHOLD).astype(int), y_score=p)})
        # (b) classifiers: directly learn event / no event
        for label, make in (("Logistic", log_clf), ("RF classifier", rf_clf)):
            clf = make().fit(d_tr[cols], y_evt[tr])
            prob = clf.predict_proba(d_te[cols])[:, 1]
            rows.append({**info, "model": f"{label} {name}", "MAE": np.nan, "RMSE": np.nan,
                         **event_scores(y_evt[te], (prob >= 0.5).astype(int), y_score=prob)})
            if label == "RF classifier":
                last_fold[name] = (clf, d_te[cols], y_evt[te])
    print(f"fold {fold} done: tests {info['test_start']} -> {info['test_end']}, {info['test_events']} event hours")

res = pd.DataFrame(rows)
res.to_csv(OUT_DIR / "results_by_fold.csv", index=False)

# COMMAND ----------

# DBTITLE 1,7. RESULTS
summary = (res.groupby("model")[["MAE", "RMSE", "precision", "recall", "f1", "pr_auc"]]
              .agg(["mean", "std"]).round(3))
print("\n=== Mean and spread (std) across folds ===")
print(summary.to_string())

# Paired comparison: for each fold, B minus A (same fold = same test hours)
print("\n=== Does freight help?  (B minus A, per fold) ===")
pairs = [("RF regressor", "RMSE", -1), ("RF regressor", "f1", +1),
         ("Logistic", "f1", +1), ("Logistic", "pr_auc", +1),
         ("RF classifier", "f1", +1), ("RF classifier", "pr_auc", +1)]
for fam, metric, better in pairs:
    a = res[res["model"] == f"{fam} A (environment)"].set_index("fold")[metric]
    b = res[res["model"] == f"{fam} B (env + freight)"].set_index("fold")[metric]
    diff = (b - a)
    wins = int((diff * better > 0).sum())
    flag = "inside the noise" if abs(diff.mean()) < diff.std(ddof=1) else "larger than the noise"
    print(f"{fam:14s} {metric:7s} mean diff {diff.mean():+.4f}  (fold std {diff.std(ddof=1):.4f})  "
          f"B better in {wins}/{len(diff)} folds  -> {flag}")

# COMMAND ----------

# DBTITLE 1,8. FIGURES
show = ["Persistence", "Logistic A (environment)", "Logistic B (env + freight)",
        "RF classifier A (environment)", "RF classifier B (env + freight)"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, metric in zip(axes, ["f1", "pr_auc"]):
    for m in show:
        s = res[res["model"] == m].sort_values("fold")
        ax.plot(s["fold"], s[metric], marker="o", label=m)
    ax.set_xlabel("Fold (later = later in the year)"); ax.set_ylabel(metric.upper()); ax.set_title(f"Event detection: {metric.upper()} per fold")
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT_DIR / "02_event_scores_by_fold.png", dpi=130); plt.show()

# Permutation importance on the LAST fold's test hours: shuffle one feature and see how much
# the score drops. Fairer than the forest's built-in importance, which favours correlated lags.
name = "B (env + freight)"
clf, X_te, y_te = last_fold[name]
pi = permutation_importance(clf, X_te, y_te, scoring="average_precision",
                            n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values()
plt.figure(figsize=(8, 6)); imp.tail(12).plot.barh()
plt.xlabel("Drop in PR-AUC when the feature is shuffled"); plt.title("Permutation importance – RF classifier B, last fold")
plt.tight_layout(); plt.savefig(OUT_DIR / "03_permutation_importance.png", dpi=130); plt.show()

print("\nSaved tables and figures in:", OUT_DIR.resolve())

# COMMAND ----------

# MAGIC %md
# MAGIC ## How to read the output
# MAGIC * **Persistence** is the bar to beat. A model that does not beat it is not adding value.
# MAGIC * **PR-AUC** ignores the 0.5 cut-off. With rare events, accuracy is misleading; look at precision, recall, F1, PR-AUC.
# MAGIC * **B minus A** tells you whether freight helps. If the difference is "inside the noise", there is no evidence it does.
# MAGIC * If the freight R2 in section 2 is near 1, the freight column is a calendar table. Fix the DATA (live wait times), not the model.
# MAGIC
"""
Stage 4 - EVALUATION: honest, time-ordered testing and the confusion matrix (TP / TN / FP / FN) with its variance.

PROTOCOL (same for every model, site and horizon)
  Test year      split into 5 consecutive blocks (TimeSeriesSplit). Each block is a test fold.
  Training       every hour BEFORE the test block, minus a gap of 24 h + horizon (no information leaks forward).
                 Leaf size, probability calibration and alert cutoffs are chosen inside the training period only.
  Event          the target hour's PM2.5 >= the site's event level (20 ug/m3 at the World Trade Bridge).
  Baseline       persistence: "the target hour will be the same as now" (alert if PM2.5 now >= level).

CONFUSION MATRIX, for the yes/no alert "the target hour will be high"
  TP  alert and the hour was high          (caught)
  FN  no alert but the hour was high       (missed)
  FP  alert but the hour was not high      (false alarm)
  TN  no alert and the hour was not high   (correct quiet)
  From these: recall (TPR) = TP/(TP+FN), specificity (TNR) = TN/(TN+FP), precision = TP/(TP+FP),
  false-alarm rate (FPR) = FP/(FP+TN), F1, accuracy, balanced accuracy.

VARIANCE, two ways
  across folds   mean, standard deviation and variance of each count and rate over the 5 test blocks
                 (how much the result changes from one part of the year to another)
  bootstrap      paired moving-block bootstrap of the pooled test hours (1-week blocks, 500 resamples):
                 standard deviation, variance and 95 % interval
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit

from .config import BOOT_BLOCK, BOOT_REPS, GAP_HOURS, N_FOLDS, SEED
from .models import Ensemble, choose_leaf
from .probability import Calibrator


# ============================================================================= basic metrics
def confusion(y, alert):
    y, a = np.asarray(y).astype(int), np.asarray(alert).astype(int)
    tp, fn = int(((a == 1) & (y == 1)).sum()), int(((a == 0) & (y == 1)).sum())
    fp, tn = int(((a == 1) & (y == 0)).sum()), int(((a == 0) & (y == 0)).sum())
    return dict(TP=tp, TN=tn, FP=fp, FN=fn)


def rates(c):
    tp, tn, fp, fn = c["TP"], c["TN"], c["FP"], c["FN"]
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    rec, spec, prec = div(tp, tp + fn), div(tn, tn + fp), div(tp, tp + fp)
    return dict(recall_TPR=rec, specificity_TNR=spec, precision=prec, false_alarm_rate_FPR=div(fp, fp + tn),
                miss_rate_FNR=div(fn, fn + tp), F1=div(2 * tp, 2 * tp + fp + fn), accuracy=div(tp + tn, tp + tn + fp + fn),
                balanced_accuracy=np.nanmean([rec, spec]))


def forecast_scores(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = yhat - y
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))), bias=float(np.mean(e)),
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)))


def all_scores(g, m):
    """Every score of model m on the rows of g (forecast error, ranking, confusion matrix, early warnings)."""
    c = confusion(g.y_event, g[m + "_alert"])
    s = dict(hours=len(g), high_hours=int(g.y_event.sum()), **forecast_scores(g.y, g[m + "_forecast"]), **c, **rates(c))
    s["AP"] = average_precision_score(g.y_event, g[m + "_p"]) if g.y_event.sum() else np.nan
    s["Brier"] = brier_score_loss(g.y_event, np.clip(g[m + "_p"], 0, 1)) if m != "persistence" else np.nan
    s["alerts_per_day"] = 24 * g[m + "_alert"].mean()
    on = g.onset.astype(bool)
    s["early_warnings_caught"] = float(g.loc[on, m + "_alert"].mean()) if on.any() else np.nan
    return s


def block_bootstrap(n, block=BOOT_BLOCK, reps=BOOT_REPS, seed=SEED):
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    for _ in range(reps):
        st = rng.integers(0, max(n - block, 1), nb)
        yield np.concatenate([np.arange(s, min(s + block, n)) for s in st])[:n]


# ============================================================================= cross-validated test
def cross_validate(F, feats, horizon=1, level=20.0, test_year=2025, tz="America/Chicago", n_folds=N_FOLDS,
                   name="model", seed=SEED, extra=None, verbose=True):
    """Time-ordered test of one input set. Returns one row per test hour with the model's forecast, probability
    and alert, and the persistence baseline. `extra` = {name: feature list} adds more input sets to compare
    (same folds, same leaf size)."""
    year = F.index.tz_convert(tz).year
    T = F[pd.Index(year == test_year) & F.eligible.values]
    gap = GAP_HOURS + horizon
    sets = {name: feats, **(extra or {})}
    out = []
    for k, (_, pos) in enumerate(TimeSeriesSplit(n_splits=n_folds, gap=gap).split(np.arange(len(T))), 1):
        te = T.iloc[pos]
        tr = F[(F.index < te.index.min() - pd.Timedelta(hours=gap)) & F.eligible]
        leaf = choose_leaf(tr[feats], tr.target_pm25, tr.index, seed)
        P = pd.DataFrame({"fold": k, "y": te.target_pm25.values, "y_event": te.target_event.astype(int).values,
                          "pm25_now": te.pm25_now.values, "onset": te.onset.values,
                          "persistence_forecast": te.pm25_now.values, "persistence_p": te.pm25_now.values,
                          "persistence_alert": (te.pm25_now >= level).astype(int).values}, index=te.index)
        for m, cols in sets.items():
            ens = Ensemble(leaf, seed)
            oof = ens.honest_training_forecasts(tr[cols], tr.target_pm25)
            cal = Calibrator(level).fit(oof, tr.target_event.values, tr.pm25_now.values)
            ens.fit(tr[cols], tr.target_pm25)
            yhat = ens.predict(te[cols])
            p = cal.prob(yhat)
            P[m + "_forecast"], P[m + "_p"], P[m + "_alert"] = yhat, p, cal.alert(p, te.pm25_now.values)
        out.append(P)
        if verbose:
            print(f"    fold {k}/{n_folds}: train {len(tr)} h, test {len(te)} h", flush=True)
    return pd.concat(out)


# ============================================================================= summaries with variance
def by_fold(P, models):
    rows = []
    for m in models:
        for k, g in P.groupby("fold"):
            rows.append(dict(model=m, fold=k, start=str(g.index.min())[:10], end=str(g.index.max())[:10], **all_scores(g, m)))
    return pd.DataFrame(rows)


CM_COLS = ["TP", "TN", "FP", "FN", "recall_TPR", "specificity_TNR", "precision", "false_alarm_rate_FPR",
           "F1", "accuracy", "balanced_accuracy"]
FC_COLS = ["RMSE", "MAE", "R2", "AP", "early_warnings_caught", "alerts_per_day"]


def confusion_summary(P, models, reps=BOOT_REPS, block=BOOT_BLOCK, seed=SEED):
    """For every model and metric: pooled value, mean / SD / variance across folds, and bootstrap SD /
    variance / 95 % interval."""
    F = by_fold(P, models)
    Pr = P.reset_index(drop=True)
    boots = {m: [] for m in models}
    for ix in block_bootstrap(len(Pr), block, reps, seed):
        g = Pr.iloc[ix]
        for m in models:
            boots[m].append(all_scores(g, m))
    rows = []
    for m in models:
        pooled = all_scores(P, m)
        B = pd.DataFrame(boots[m])
        f = F[F.model == m]
        for met in CM_COLS + FC_COLS:
            rows.append(dict(model=m, metric=met, pooled=pooled[met],
                             fold_mean=f[met].mean(), fold_sd=f[met].std(ddof=1), fold_variance=f[met].var(ddof=1),
                             fold_min=f[met].min(), fold_max=f[met].max(),
                             bootstrap_sd=B[met].std(ddof=1), bootstrap_variance=B[met].var(ddof=1),
                             ci95_low=B[met].quantile(0.025), ci95_high=B[met].quantile(0.975)))
    return pd.DataFrame(rows), F


def paired_differences(P, pairs, metrics=("RMSE", "F1", "recall_TPR", "false_alarm_rate_FPR", "AP"),
                       reps=BOOT_REPS, block=BOOT_BLOCK, seed=SEED):
    """Model A minus model B with a paired block-bootstrap 95 % interval. significant = interval excludes 0."""
    Pr = P.reset_index(drop=True)
    obs = {(a, b): (all_scores(P, a), all_scores(P, b)) for a, b in pairs}
    draws = {(a, b, m): [] for a, b in pairs for m in metrics}
    for ix in block_bootstrap(len(Pr), block, reps, seed):
        g = Pr.iloc[ix]
        cache = {}
        for a, b in pairs:
            for x in (a, b):
                cache.setdefault(x, all_scores(g, x))
            for m in metrics:
                draws[(a, b, m)].append(cache[a][m] - cache[b][m])
    rows = []
    for a, b in pairs:
        for m in metrics:
            lo, hi = np.nanpercentile(draws[(a, b, m)], [2.5, 97.5])
            rows.append(dict(model=a, minus=b, metric=m, difference=obs[(a, b)][0][m] - obs[(a, b)][1][m],
                             ci95_low=lo, ci95_high=hi, significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def save_evaluation(P, models, out, pairs=None, reps=BOOT_REPS, block=BOOT_BLOCK):
    """Write predictions, per-fold scores, the confusion summary with variance and paired differences."""
    os.makedirs(out, exist_ok=True)
    P.to_csv(os.path.join(out, "test_predictions.csv"), index_label="timestamp_utc")
    S, F = confusion_summary(P, models, reps, block)
    F.round(4).to_csv(os.path.join(out, "scores_by_fold.csv"), index=False)
    S.round(5).to_csv(os.path.join(out, "confusion_matrix_with_variance.csv"), index=False)
    D = None
    if pairs:
        D = paired_differences(P, pairs, reps=reps, block=block)
        D.round(5).to_csv(os.path.join(out, "paired_differences.csv"), index=False)
    return S, F, D

"""
Stage 6a - PROBABILITY AND ALERT RULE (decision making, part 1).

The forecast (ug/m3) is turned into the probability that the target hour is a high-PM2.5 hour, and the
probability into a yes/no alert:

    P(event) = 1 / (1 + exp(-(a + b * forecast)))          Platt scaling, fitted on HONEST training forecasts
    alert    = P >= cutoff         if PM2.5 now >= level   (episode continuing)
               P >= cutoff_onset   if PM2.5 now <  level   (early warning: still clean now)

Both cutoffs maximise F1 on the honest training forecasts (never on test data). Using two cutoffs lets the
system warn earlier when the air is still clean, without raising false alarms during long episodes.

ARLogistic is the BACKUP model: logistic regression on PM2.5 history only, used when no airport weather has
arrived for 3 hours.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED

MIN_EVENTS = 5   # fewer high hours than this in training -> no calibration (neutral rule instead)


def best_f1_cutoff(y, p):
    """Probability cutoff with the highest F1 score."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    return float(th[np.nanargmax(f1[:-1])]) if len(th) else 0.5


class Calibrator:
    """Forecast -> P(event) -> alert with two cutoffs (see module docstring)."""

    def __init__(self, level):
        self.level = level

    def fit(self, forecast, y_event, pm_now):
        ok = ~np.isnan(forecast) & ~np.isnan(pm_now)
        f, y, n = np.asarray(forecast)[ok], np.asarray(y_event)[ok].astype(int), np.asarray(pm_now)[ok]
        self.n_events = int(y.sum())
        self.feasible = self.n_events >= MIN_EVENTS and len(np.unique(y)) == 2
        if not self.feasible:
            self.platt, self.cutoff, self.cutoff_onset = None, 0.5, 0.5
            return self
        self.platt = LogisticRegression().fit(f.reshape(-1, 1), y)
        p = self.prob(f)
        self.cutoff = best_f1_cutoff(y, p)
        low = n < self.level
        self.cutoff_onset = best_f1_cutoff(y[low], p[low]) if y[low].sum() >= MIN_EVENTS else self.cutoff
        return self

    def prob(self, forecast):
        x = np.asarray(forecast, float).reshape(-1, 1)
        if self.platt is None:
            return 1 / (1 + np.exp(-(x[:, 0] - self.level) / 2))
        return self.platt.predict_proba(x)[:, 1]

    def alert(self, p, pm_now):
        cut = np.where(np.asarray(pm_now) < self.level, self.cutoff_onset, self.cutoff)
        return (np.asarray(p) >= cut).astype(int)

    def describe(self):
        a, b = (float(self.platt.intercept_[0]), float(self.platt.coef_[0][0])) if self.platt is not None else (None, None)
        return dict(platt_a=a, platt_b=b, cutoff_episode=self.cutoff, cutoff_early_warning=self.cutoff_onset,
                    training_events=self.n_events)


def _logit(seed=SEED):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(max_iter=1500, class_weight="balanced", random_state=seed))


class ARLogistic:
    """BACKUP: P(event) from PM2.5 history only (no weather), with the same two-cutoff rule."""

    def __init__(self, cols, level, seed=SEED):
        self.cols, self.level, self.seed = cols, level, seed

    def fit(self, X, y, pm_now, n_inner=3):
        y = np.asarray(y).astype(int)
        oof = np.full(len(X), np.nan)
        for a, b in TimeSeriesSplit(n_inner, gap=24).split(X):
            if y[a].sum() >= MIN_EVENTS and len(np.unique(y[a])) == 2:
                oof[b] = _logit(self.seed).fit(X[self.cols].iloc[a], y[a]).predict_proba(X[self.cols].iloc[b])[:, 1]
        ok = ~np.isnan(oof)
        self.cutoff = best_f1_cutoff(y[ok], oof[ok]) if y[ok].sum() >= MIN_EVENTS else 0.5
        low = np.asarray(pm_now)[ok] < self.level
        self.cutoff_onset = best_f1_cutoff(y[ok][low], oof[ok][low]) if y[ok][low].sum() >= MIN_EVENTS else self.cutoff
        self.model = _logit(self.seed).fit(X[self.cols], y)
        return self

    def prob(self, X):
        return self.model.predict_proba(X[self.cols])[:, 1]

    def alert(self, p, pm_now):
        cut = np.where(np.asarray(pm_now) < self.level, self.cutoff_onset, self.cutoff)
        return (np.asarray(p) >= cut).astype(int)

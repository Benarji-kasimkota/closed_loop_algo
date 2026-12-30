"""Personalizing in three steps (Team 1, Phase B day 3, Dec 29).

  1. Personal baseline: every z-score is against the wearer's own baseline
     (baseline.py), from day one.
  2. Personal model of all labelled arousal: once about 10 labelled events
     exist (personalize.min_labelled_events), a small logistic model learns,
     from the wearer's own one-tap labels, which flagged rises were arousal
     (sudden fear, dizzy or short of air, stress) and which were not
     (exercise, "fine"). "Something else" is left out as unclear.
     The wearer is switched to it only when it beats the generic rules on
     their own held-out labels (the newest personalize.holdout_frac), by
     personalize.min_gain balanced accuracy. Team 1: a personal model with
     about 10 windows beat a generic one (61.6 vs 42.5%), but in daily life the
     gap was small (47 vs 53-61%), so the switch has to be earned.
  3. Panic weighting later: once personalize.panic_weighting_after sudden-fear
     or dizzy labels exist, those labels weigh personalize.panic_weight times
     more in training. Few people will ever reach it (13 attacks in 1,960
     monitored hours, Meuret 2011).
  Optional (personalize.pretrain_on_unlabelled): learn the features' scaling
  from the wearer's unlabelled wear before any label arrives. This is the
  simplest form of pre-training; a learned representation is later work.

Hard rules (classifier.py): the personal model can only hold back a gentle
offer (Level 1). It never lowers a safety message and never touches Level 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import PersonalizeConfig

AROUSAL = {"sudden_fear", "dizzy_or_short_of_air", "stress", "stressed"}
NOT_AROUSAL = {"exercise", "exercising", "fine", "body"}
PANIC_LIKE = {"sudden_fear", "dizzy_or_short_of_air"}
FEATURES = ("hr", "ln_rmssd", "breathing_rate", "eda_tonic", "eda_scr_per_min", "skin_temp_c", "motion_intensity")


def balanced_accuracy(y, pred) -> float:
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    recalls = [float(np.mean(pred[y == k] == k)) for k in (0, 1) if np.any(y == k)]
    return float(np.mean(recalls)) if recalls else 0.0


def rules_predict(rows) -> np.ndarray:
    """The generic rules flagged every labelled episode, so they call each one arousal."""
    return np.ones(len(rows), int)


@dataclass
class _Running:
    """Running mean and variance per feature (Welford), for unlabelled-wear scaling."""
    n: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURES)))
    mean: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURES)))
    m2: np.ndarray = field(default_factory=lambda: np.zeros(len(FEATURES)))

    def add(self, x: np.ndarray) -> None:
        ok = np.isfinite(x)
        self.n[ok] += 1
        d = x[ok] - self.mean[ok]
        self.mean[ok] += d / self.n[ok]
        self.m2[ok] += d * (x[ok] - self.mean[ok])

    def sd(self) -> np.ndarray:
        return np.sqrt(np.where(self.n > 1, self.m2 / np.maximum(self.n - 1, 1), 1.0))


def vector(features: dict) -> np.ndarray:
    return np.array([np.nan if features.get(k) is None else float(features[k]) for k in FEATURES])


class Personalizer:
    def __init__(self, cfg: PersonalizeConfig, generic=rules_predict):
        self.cfg = cfg
        self.generic = generic
        self.unlabelled = _Running()
        self.w: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.use_personal = False
        self.last_check: dict | None = None
        self.panic_weighting = False

    # ------------------------------------------------------------------
    @property
    def stage(self) -> str:
        if self.use_personal:
            return "personal model" + (" with panic weighting" if self.panic_weighting else "")
        if self.last_check is not None and self.last_check.get("tested"):
            return "personal baseline (personal model tested, not better yet)"
        return "personal baseline"

    def observe_unlabelled(self, features: dict) -> None:
        if self.cfg.pretrain_on_unlabelled:
            self.unlabelled.add(vector(features))

    @staticmethod
    def labelled(rows) -> list:
        """(t, features, y) for labels that say arousal or not, oldest first."""
        out = [(t, f, 1 if a in AROUSAL else 0) for t, f, a in rows if a in AROUSAL or a in NOT_AROUSAL]
        return sorted(out, key=lambda r: r[0])

    def update(self, label_rows) -> dict:
        """Retrain and re-test after a new label. Returns what was checked."""
        c = self.cfg
        rows = self.labelled(label_rows)
        n_panic = sum(1 for _, _, a in label_rows if a in PANIC_LIKE)
        self.panic_weighting = n_panic >= c.panic_weighting_after
        if not c.enabled or len(rows) < c.min_labelled_events:
            self.use_personal = False
            self.last_check = {"tested": False, "labelled_events": len(rows), "needed": c.min_labelled_events}
            return self.last_check
        n_hold = max(c.min_holdout, int(np.ceil(c.holdout_frac * len(rows))))
        train, hold = rows[:-n_hold], rows[-n_hold:]
        y_tr = np.array([y for _, _, y in train])
        if len(train) < 2 or len(set(y_tr)) < 2:
            self.use_personal = False
            self.last_check = {"tested": False, "labelled_events": len(rows),
                               "reason": "the training labels are all one kind"}
            return self.last_check
        w, mu, sd = self._fit(train, label_rows)
        y_ho = np.array([y for _, _, y in hold])
        p_ho = self._prob(np.array([vector(f) for _, f, _ in hold]), w, mu, sd)
        personal = balanced_accuracy(y_ho, (p_ho >= 0.5).astype(int))
        generic = balanced_accuracy(y_ho, self.generic(hold))
        better = personal >= generic + c.min_gain
        self.last_check = {"tested": True, "labelled_events": len(rows), "held_out": len(hold),
                           "personal_balanced_accuracy": personal, "generic_balanced_accuracy": generic,
                           "switched": better, "panic_weighting": self.panic_weighting}
        self.use_personal = better
        if better:  # refit on every label once it has earned the switch
            self.w, self.mu, self.sd = self._fit(rows, label_rows)
        return self.last_check

    def prob_arousal(self, features: dict) -> float | None:
        if not self.use_personal or self.w is None:
            return None
        return float(self._prob(vector(features)[None, :], self.w, self.mu, self.sd)[0])

    # ------------------------------------------------------------------
    def _scaling(self, X: np.ndarray):
        c = self.cfg
        if c.pretrain_on_unlabelled and np.all(self.unlabelled.n >= c.min_unlabelled):
            return self.unlabelled.mean.copy(), np.maximum(self.unlabelled.sd(), 1e-6)
        mu, sd = np.zeros(X.shape[1]), np.ones(X.shape[1])
        for j in range(X.shape[1]):  # a feature no label has stays at 0 with scale 1
            col = X[np.isfinite(X[:, j]), j]
            if len(col):
                mu[j] = col.mean()
            if len(col) > 1 and col.std() > 1e-6:
                sd[j] = col.std()
        return mu, sd

    def _fit(self, rows, label_rows, l2: float = 1.0, steps: int = 500, lr: float = 0.1):
        X = np.array([vector(f) for _, f, _ in rows])
        y = np.array([yy for _, _, yy in rows], float)
        answers = {t: a for t, _, a in label_rows}
        weights = np.array([self.cfg.panic_weight if self.panic_weighting and answers.get(t) in PANIC_LIKE else 1.0
                            for t, _, _ in rows])
        mu, sd = self._scaling(X)
        Z = np.nan_to_num((X - mu) / sd)  # a missing feature sits at the mean
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        w = np.zeros(Z.shape[1])
        for _ in range(steps):
            p = 1.0 / (1.0 + np.exp(-Z @ w))
            g = Z.T @ (weights * (p - y)) / weights.sum() + l2 * np.r_[w[:-1], 0.0] / len(Z)
            w -= lr * g
        return w, mu, sd

    @staticmethod
    def _prob(X: np.ndarray, w, mu, sd) -> np.ndarray:
        Z = np.nan_to_num((X - mu) / sd)
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        return 1.0 / (1.0 + np.exp(-Z @ w))

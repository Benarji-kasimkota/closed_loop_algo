"""Motion-aware pulse quality for wrist PPG (Team 2 sensing doc section 16, Dec 31; starting values).

Why: the signal-to-noise check (section 15) failed on synthetic data because walking and
arm swing are as rhythmic as a pulse, so a "clean peak" in the spectrum can be the arm.
Team 2's replacement grades every 10 s part in three steps:

1. **Pulse likeness.** Each beat is cut out (from 30% of the beat interval before its peak
   to 60% after), resampled to a fixed length and correlated with a template of the
   person's own recent pulses, built in two passes: the median of the recent beats, then
   the mean of the recent beats that match that median well. A part is poor when its median
   likeness is below ``poor_below`` (0.80) and can be good from ``good_at`` (0.92, Moscato
   2022: one cut-off of 0.922 gave 92.5% on 24 h E4 data).
2. **Two estimates agree.** The beat-interval heart rate and the spectral heart rate of the
   part must agree within 8 bpm or 10%. ``rates_agree`` is the one shared function: Team 3's
   two-signal rule (Part A, shape_rules.py) uses the same test, through these records.
3. **Accelerometer as context only.** It sets the motion level and catches rhythm lock (the
   "pulse" sits on the arm's rhythm or its double). It never grades a part on its own, since
   the signal can go bad with no motion at all (poor skin contact).

Each part writes one ``QualityRecord``: grade, agreement, motion level, and which step set
the grade. A minute agrees when at least ``minute_min_pass`` (5) of its six parts pass;
fewer is unknown, not disagreement (Team 3 section 14.3).

The template only learns from parts that were still, agreed and looked like a pulse, so a
run of arm swing cannot teach it the arm's shape. Every number is in
``config.PulseQualityConfig``; Team 2's test plan (chest ECG as truth, PPG-DaLiA
leave-one-person-out, then WESAD with thresholds frozen) has not been run.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..config import PulseQualityConfig, SignalConfig
from ..records import MotionClass
from . import motion as motion_mod
from .safety_rate import spectral_rate

GOOD, FAIR, POOR = "good", "fair", "poor"


def rates_agree(beat_hr: float | None, spectral_hr: float | None, cfg: PulseQualityConfig) -> bool | None:
    """The shared agreement test (Team 2 step 2 and Team 3 Part A): within agree_bpm or agree_frac.
    None when either estimate is missing."""
    if beat_hr is None or spectral_hr is None:
        return None
    return abs(beat_hr - spectral_hr) <= max(cfg.agree_bpm, cfg.agree_frac * beat_hr)


@dataclass
class QualityRecord:
    t0: float  # seconds from the window's start
    t1: float
    grade: str
    agree: bool | None
    motion: str
    set_by: str  # "too_few_beats", "rhythm_lock", "agreement", "likeness"
    likeness: float | None
    beat_hr: float | None
    spectral_hr: float | None

    @property
    def passed(self) -> bool:
        return self.grade != POOR and self.agree is True

    def as_dict(self) -> dict:
        return {"t0": self.t0, "t1": self.t1, "grade": self.grade, "agree": self.agree, "motion": self.motion,
                "set_by": self.set_by, "likeness": self.likeness, "beat_hr": self.beat_hr,
                "spectral_hr": self.spectral_hr}


def snippets(x: np.ndarray, peaks: np.ndarray, fs: float, cfg: PulseQualityConfig) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-length beat snippets, one row per peak that fits; returns (rows, peak indices kept)."""
    if len(peaks) < 2:
        return np.empty((0, cfg.template_points)), np.array([], dtype=int)
    ibi = float(np.median(np.diff(peaks)))
    pre, post = int(round(cfg.template_pre_frac * ibi)), int(round(cfg.template_post_frac * ibi))
    if pre + post < 4:
        return np.empty((0, cfg.template_points)), np.array([], dtype=int)
    grid = np.linspace(0.0, 1.0, cfg.template_points)
    rows, kept = [], []
    for p in peaks:
        a, b = int(p) - pre, int(p) + post
        if a < 0 or b > len(x):
            continue
        seg = np.asarray(x[a:b], float)
        seg = np.interp(grid, np.linspace(0.0, 1.0, len(seg)), seg)
        sd = seg.std()
        if sd <= 0:
            continue
        rows.append((seg - seg.mean()) / sd)
        kept.append(int(p))
    if not rows:
        return np.empty((0, cfg.template_points)), np.array([], dtype=int)
    return np.vstack(rows), np.asarray(kept, dtype=int)


def _corr(rows: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = (t - t.mean()) / (t.std() or 1.0)
    return rows @ t / rows.shape[1]


def two_pass_template(rows: np.ndarray, cfg: PulseQualityConfig) -> np.ndarray | None:
    if len(rows) < 3:
        return None
    first = np.median(rows, axis=0)
    good = rows[_corr(rows, first) >= cfg.template_pass2_min_corr]
    return first if len(good) < 3 else good.mean(axis=0)


class RecentPulses:
    """The person's recent good pulses (Team 2 step 1)."""

    def __init__(self, cfg: PulseQualityConfig):
        self.cfg = cfg
        self.rows: deque = deque(maxlen=cfg.template_beats)
        self._template: np.ndarray | None = None

    @property
    def template(self) -> np.ndarray | None:
        return self._template

    def learn(self, rows: np.ndarray) -> None:
        for r in rows:
            self.rows.append(r)
        self._template = two_pass_template(np.asarray(self.rows), self.cfg)


def _beat_hr(peak_times_s: np.ndarray) -> float | None:
    if len(peak_times_s) < 3:
        return None
    gaps = np.diff(peak_times_s)
    gaps = gaps[(gaps > 0.27) & (gaps < 2.0)]
    return None if len(gaps) < 2 else float(60.0 / np.median(gaps))


def grade_parts(x: np.ndarray, peaks: np.ndarray, acc: np.ndarray | None, sig: SignalConfig,
                cfg: PulseQualityConfig, recent: RecentPulses | None = None) -> list[QualityRecord]:
    """One quality record for every 10 s part of the window. x is the band-passed PPG."""
    fs = sig.ppg_fs
    part = sig.grade_window_s
    n_parts = max(1, int(round(len(x) / fs / part)))
    rows, kept = snippets(x, peaks, fs, cfg)
    tmpl = recent.template if recent is not None else None
    own = tmpl is None
    if own:
        tmpl = two_pass_template(rows, cfg)  # no history yet: the window's own two-pass template
    like = _corr(rows, tmpl) if (tmpl is not None and len(rows)) else np.array([])
    out: list[QualityRecord] = []
    learn = []
    for i in range(n_parts):
        lo, hi = i * part, (i + 1) * part
        a, b = int(lo * fs), min(len(x), int(hi * fs))
        seg = x[a:b]
        in_part = (peaks >= a) & (peaks < b)
        pk = peaks[in_part] / fs
        k_in = (kept >= a) & (kept < b)
        lk = float(np.median(like[k_in])) if like.size and np.any(k_in) else None
        bhr = _beat_hr(pk)
        shr = spectral_rate(seg, fs) if len(seg) >= int(8 * fs) else None
        agree = rates_agree(bhr, shr, cfg)
        mot = MotionClass.STILL.value
        locked = False
        if acc is not None and len(acc):
            aa, ab = int(lo * sig.acc_fs), min(len(acc), int(hi * sig.acc_fs))
            pa = acc[aa:ab]
            if len(pa) >= int(2 * sig.acc_fs):
                mot = motion_mod.classify(pa, sig)[0].value
                if mot != MotionClass.STILL.value and bhr is not None:
                    f_arm, share = motion_mod.dominant_rhythm_hz(pa, sig.acc_fs, sig.rhythm_lock_band_hz)
                    if f_arm is not None and share >= sig.rhythm_lock_min_share:
                        arm = 60.0 * f_arm
                        locked = min(abs(bhr - arm), abs(bhr - 2 * arm)) <= sig.rhythm_lock_tol_bpm
        if int(np.sum(in_part)) < cfg.min_beats_per_part:
            grade, why = POOR, "too_few_beats"
        elif locked:
            grade, why = POOR, "rhythm_lock"
        elif agree is not True:
            grade, why = POOR, "agreement"
        elif lk is None or lk < cfg.poor_below:
            grade, why = POOR, "likeness"
        else:
            grade, why = (GOOD if lk >= cfg.good_at else FAIR), "likeness"
        out.append(QualityRecord(lo, hi, grade, agree, mot, why, lk, bhr, shr))
        if recent is not None and grade != POOR and mot == MotionClass.STILL.value and np.any(k_in):
            learn.append(rows[k_in])
    if recent is not None and learn:
        recent.learn(np.vstack(learn))
    return out


def minute_agrees(records: list, cfg: PulseQualityConfig, min_pass: int | None = None) -> bool | None:
    """True when at least min_pass of the minute's parts pass; otherwise None (unknown, not 'no')."""
    k = cfg.minute_min_pass if min_pass is None else min_pass
    n = sum(1 for r in records if (r.passed if isinstance(r, QualityRecord) else (r["grade"] != POOR and r["agree"] is True)))
    return True if n >= k else None


def summary_grade(records: list, min_usable: int) -> str:
    usable = [r for r in records if r.grade != POOR]
    if not records or len(usable) < min_usable:
        return POOR
    return GOOD if all(r.grade == GOOD for r in records) else FAIR

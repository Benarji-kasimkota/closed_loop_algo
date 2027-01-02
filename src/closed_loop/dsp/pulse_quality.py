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
run of arm swing cannot teach it the arm's shape.

Team 2's PR 8 check (sensing doc section 17.1, Jan 1) added these rules:

* **Cold start.** Until a template has been learned from ``cold_start_min_beats`` beats of
  still parts, no part can be good (fair at most): a window graded against its own template
  made running look like clean pulses. ``RecentPulses.learned`` says when it is ready, and the
  pipeline holds gentle offers until then (Team 3 15.6).
* **Rhythm lock on both rates.** The beat rate and the spectral rate are each tested against
  the arm's rhythm, twice it and half it. The share rule is a setting (``rhythm_lock_share_rule``)
  to tune on PPG-DaLiA.
* **Motion cap.** A part that is not still is fair at most.
* **Good needs close agreement.** Good needs the two estimates within ``good_agree_bpm`` (5 bpm);
  the wider 8 bpm or 10% rule still decides pass or poor.
* **Contact check.** A part with clipped samples, or far below the person's usual pulse size,
  is poor (set_by "contact").
* The record carries the accelerometer's strongest frequency (``acc_peak_hz``). Every number is in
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
    acc_peak_hz: float | None = None  # the accelerometer's strongest rhythm (Team 2 17.1 item 8)
    cold_start: bool = False  # graded before a template was learned from still parts

    @property
    def passed(self) -> bool:
        return self.grade != POOR and self.agree is True

    def as_dict(self) -> dict:
        return {"t0": self.t0, "t1": self.t1, "grade": self.grade, "agree": self.agree, "motion": self.motion,
                "set_by": self.set_by, "likeness": self.likeness, "beat_hr": self.beat_hr,
                "spectral_hr": self.spectral_hr, "acc_peak_hz": self.acc_peak_hz, "cold_start": self.cold_start}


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
    """The person's recent good pulses (Team 2 step 1).

    Windows overlap (60 s, every 10 s), so one 10 s part is seen up to six times. When the
    part's clock time is known, each part is learned once (Team 2 17.3 item 6: "60 beats from
    3 separate still parts" must not be met by one part seen six times).
    """

    def __init__(self, cfg: PulseQualityConfig):
        self.cfg = cfg
        self.rows: deque = deque(maxlen=cfg.template_beats)
        self._template: np.ndarray | None = None
        self.n_learned = 0  # beats learned from still, passing parts
        self.n_parts = 0  # separate still, passing parts learned from
        self._seen: deque = deque(maxlen=64)  # clock times of parts already learned
        # (clock time or None, pulse size) of still parts (contact check, Team 2 17.3 item 4)
        self.amplitudes: deque = deque(maxlen=max(cfg.usual_size_min_parts, int(cfg.usual_size_span_s / 10.0) + 1))
        self._amp_seen: deque = deque(maxlen=64)

    @property
    def learned(self) -> bool:
        """Team 2 17.1 item 1 and 17.3 item 6: a template learned from enough still beats,
        from enough separate parts."""
        return (self._template is not None and self.n_learned >= self.cfg.cold_start_min_beats
                and self.n_parts >= self.cfg.cold_start_min_parts)

    @property
    def template(self) -> np.ndarray | None:
        return self._template

    def seen(self, t: float | None) -> bool:
        return t is not None and any(abs(t - u) < 1.0 for u in self._seen)

    def learn(self, rows: np.ndarray, n_parts: int = 1, times: list | None = None) -> None:
        for r in rows:
            self.rows.append(r)
        self.n_learned += len(rows)
        self.n_parts += n_parts
        for t in times or []:
            if t is not None:
                self._seen.append(t)
        self._template = two_pass_template(np.asarray(self.rows), self.cfg)

    def add_size(self, t: float | None, size: float) -> None:
        if t is not None:
            if any(abs(t - u) < 1.0 for u in self._amp_seen):
                return
            self._amp_seen.append(t)
        self.amplitudes.append((t, float(size)))

    def usual_size(self, now: float | None = None) -> float | None:
        """Median pulse size over the last usual_size_span_s (all kept sizes when clock time is unknown)."""
        span = self.cfg.usual_size_span_s
        vals = [a for (t, a) in self.amplitudes if now is None or t is None or now - t <= span]
        if len(vals) < self.cfg.usual_size_min_parts:
            return None
        return float(np.median(vals))


def _beat_hr(peak_times_s: np.ndarray) -> float | None:
    if len(peak_times_s) < 3:
        return None
    gaps = np.diff(peak_times_s)
    gaps = gaps[(gaps > 0.27) & (gaps < 2.0)]
    return None if len(gaps) < 2 else float(60.0 / np.median(gaps))


def _locked(rate: float | None, arm: float, tol: float) -> bool:
    return rate is not None and min(abs(rate - arm), abs(rate - 2 * arm), abs(rate - 0.5 * arm)) <= tol


def _arm_rhythm(pa: np.ndarray, sig: SignalConfig, cfg: PulseQualityConfig) -> tuple[float | None, float]:
    """(strongest arm rhythm in Hz, its share), by the chosen share rule."""
    if cfg.rhythm_lock_share_rule == "peak_over_all":  # PR 8: power near the peak over all power from 0.3 Hz
        return motion_mod.dominant_rhythm_hz(pa, sig.acc_fs, sig.rhythm_lock_band_hz)
    if cfg.rhythm_lock_share_rule == "peak_over_band":  # Team 2 spec: near the peak over the band's power
        f, _ = motion_mod.dominant_rhythm_hz(pa, sig.acc_fs, sig.rhythm_lock_band_hz)
        if f is None:
            return None, 0.0
        freqs, spec = motion_mod._power(pa, sig.acc_fs)
        band = (freqs >= sig.rhythm_lock_band_hz[0]) & (freqs <= sig.rhythm_lock_band_hz[1])
        near = (freqs >= f - 0.15) & (freqs <= f + 0.15)
        tot = float(np.sum(spec[band]))
        return f, (float(np.sum(spec[near & band])) / tot if tot > 0 else 0.0)
    raise ValueError(f"unknown pulse_quality.rhythm_lock_share_rule: {cfg.rhythm_lock_share_rule}")


def _contact_bad(raw_seg: np.ndarray | None, seg: np.ndarray, usual: float | None,
                 cfg: PulseQualityConfig) -> bool:
    """Team 2 17.1 item 7: clipping (samples stuck at the part's extremes) or a pulse far
    smaller than the person's usual size."""
    if raw_seg is not None and len(raw_seg) > 10:
        r = np.asarray(raw_seg, float)
        lo, hi = float(np.min(r)), float(np.max(r))
        if hi > lo:
            at_edge = np.mean((r >= hi - 1e-9) | (r <= lo + 1e-9))
            if at_edge >= cfg.clip_frac:
                return True
    if usual is not None and usual > 0 and len(seg):
        if float(np.std(seg)) < cfg.low_amplitude_frac * usual:
            return True
    return False


def grade_parts(x: np.ndarray, peaks: np.ndarray, acc: np.ndarray | None, sig: SignalConfig,
                cfg: PulseQualityConfig, recent: RecentPulses | None = None,
                raw: np.ndarray | None = None, t_end: float | None = None) -> list[QualityRecord]:
    """One quality record for every 10 s part of the window. x is the band-passed PPG, raw the
    unfiltered PPG (for the clipping check), t_end the window's clock time (so each part is
    learned once; without it every call's parts count as new)."""
    if cfg.cold_start_moving not in ("poor", "fair"):
        raise ValueError(f"unknown pulse_quality.cold_start_moving: {cfg.cold_start_moving}")
    if cfg.usual_size_from not in ("good", "passing"):
        raise ValueError(f"unknown pulse_quality.usual_size_from: {cfg.usual_size_from}")
    fs = sig.ppg_fs
    part = sig.grade_window_s
    n_parts = max(1, int(round(len(x) / fs / part)))
    rows, kept = snippets(x, peaks, fs, cfg)
    tmpl = recent.template if recent is not None else None
    cold = recent is None or not recent.learned
    own = tmpl is None
    if own:
        tmpl = two_pass_template(rows, cfg)  # no history yet: the window's own two-pass template
    like = _corr(rows, tmpl) if (tmpl is not None and len(rows)) else np.array([])
    t0 = None if t_end is None else t_end - len(x) / fs
    usual = recent.usual_size(t_end) if recent is not None else None
    out: list[QualityRecord] = []
    learn, learn_t = [], []
    for i in range(n_parts):
        lo, hi = i * part, (i + 1) * part
        t_part = None if t0 is None else round(t0 + lo, 3)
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
        f_acc = None
        if acc is not None and len(acc):
            aa, ab = int(lo * sig.acc_fs), min(len(acc), int(hi * sig.acc_fs))
            pa = acc[aa:ab]
            if len(pa) >= int(2 * sig.acc_fs):
                mot = motion_mod.classify(pa, sig)[0].value
                f_arm, share = _arm_rhythm(pa, sig, cfg)
                f_acc = f_arm
                if mot != MotionClass.STILL.value and f_arm is not None:
                    min_share = sig.rhythm_lock_min_share if cfg.rhythm_lock_share_rule == "peak_over_all" \
                        else cfg.rhythm_lock_band_share
                    if share >= min_share:
                        arm = 60.0 * f_arm
                        rates = (bhr, shr) if cfg.rhythm_lock_both_rates else (bhr,)
                        locked = any(_locked(r, arm, sig.rhythm_lock_tol_bpm) for r in rates)
        raw_seg = None if raw is None else raw[a:b]
        if int(np.sum(in_part)) < cfg.min_beats_per_part:
            grade, why = POOR, "too_few_beats"
        elif cfg.contact_check and _contact_bad(raw_seg, seg, usual, cfg):
            grade, why = POOR, "contact"
        elif locked:
            grade, why = POOR, "rhythm_lock"
        elif agree is not True:
            grade, why = POOR, "agreement"
        elif lk is None or lk < cfg.poor_below:
            grade, why = POOR, "likeness"
        elif cold and cfg.cold_start_cap and cfg.cold_start_moving == "poor" and mot != MotionClass.STILL.value:
            # 17.3 item 2: no template yet, so a moving part that passed every other check is poor
            grade, why = POOR, "cold_start_moving"
        else:
            grade, why = (GOOD if lk >= cfg.good_at else FAIR), "likeness"
            if grade == GOOD and abs(bhr - shr) > cfg.good_agree_bpm:
                grade, why = FAIR, "agreement_good"  # 17.1 item 6: good needs 5 bpm
            if grade == GOOD and cfg.motion_cap and mot != MotionClass.STILL.value:
                grade, why = FAIR, "motion_cap"  # 17.1 item 3: moving means fair at most
            if grade == GOOD and cfg.cold_start_cap and cold:
                grade, why = FAIR, "cold_start"  # 17.1 item 1: no good before a learned template
        out.append(QualityRecord(lo, hi, grade, agree, mot, why, lk, bhr, shr, f_acc, cold))
        if recent is not None and grade != POOR and mot == MotionClass.STILL.value and np.any(k_in):
            if not recent.seen(t_part):
                learn.append(rows[k_in])
                learn_t.append(t_part)
            if len(seg) and (cfg.usual_size_from == "passing" or grade == GOOD):
                recent.add_size(t_part, float(np.std(seg)))
    if recent is not None and learn:
        recent.learn(np.vstack(learn), n_parts=len(learn), times=learn_t)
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

"""Signal-quality grade for every 10 s part of a window (Team 2 sensing doc, section 12).

Team 2, Phase B day 2: motion cannot be removed from wrist PPG, but it can be
detected, so grade every 10 s good / fair / poor and say "don't know" for the
rest. Every number is a placeholder to tune on PPG-DaLiA, WESAD and GalaxyPPG.

Per 10 s part:
  * poor if more than about 1 in 10 beat intervals is marked (rejected by the
    beat rules), if it holds under 5 s of clean beats, or if the pulse shapes
    fit the wearer's own template badly (score below 0.5);
  * fair at best if the wrist moves above a set level (trembling alone does
    not lower the grade: Team 2 found it costs little data);
  * otherwise good.
Per window:
  * poor everywhere if the pulse estimate sits on the arm-movement rhythm or
    its double ("rhythm lock", Bent 2020), because then the "pulse" is the arm.
  * pulse skewness is reported for the lab sessions to check against ECG
    (Elgendi 2016: best of eight scores, but on finger PPG at rest); it does
    not change the grade yet.

Team 2, section 15 (Dec 31): each part's signal-to-noise ratio (power at the pulse
rate and its double against the rest of the 0.5-8 Hz band) is another grade input. A
part below ``grade_min_snr_db`` is poor. Placeholder: tune on PPG-DaLiA.

A poor part counts as unknown: never calm, never an attack.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import SignalConfig
from . import motion as motion_mod
from .quality import BeatQuality

GOOD, FAIR, POOR = "good", "fair", "poor"


@dataclass
class WindowGrade:
    parts: tuple  # one grade per 10 s part
    part_bounds_s: tuple  # (start, end) of each part, seconds from window start
    rhythm_locked: bool
    motion_limited: tuple  # True where a part was held at fair by movement
    skewness: float | None
    snr_db: tuple = ()  # one per 10 s part, None where there is no pulse rate

    @property
    def usable(self) -> int:
        return sum(g != POOR for g in self.parts)

    def summary(self, min_usable: int) -> str:
        if not self.parts or self.usable < min_usable:
            return POOR
        return GOOD if all(g == GOOD for g in self.parts) else FAIR


def skewness(x: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    if len(x) < 8 or np.std(x) == 0:
        return None
    z = (x - np.mean(x)) / np.std(x)
    return float(np.mean(z**3))


def snr_db(x: np.ndarray, fs: float, pulse_bpm: float | None, band=(0.5, 8.0), half_width_hz: float = 0.2) -> float | None:
    """Power at the pulse rate and its double, against the rest of the band, in dB."""
    x = np.asarray(x, dtype=float)
    if pulse_bpm is None or len(x) < int(2 * fs):
        return None
    x = (x - np.mean(x)) * np.hanning(len(x))
    p = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / fs)
    inband = (f >= band[0]) & (f <= band[1])
    f0 = pulse_bpm / 60.0
    sig = inband & ((np.abs(f - f0) <= half_width_hz) | (np.abs(f - 2 * f0) <= half_width_hz))
    noise = inband & ~sig
    ps, pn = float(np.sum(p[sig])), float(np.sum(p[noise]))
    if ps <= 0 or pn <= 0:
        return None
    return float(10.0 * np.log10(ps / pn))


def rhythm_lock(acc: np.ndarray, pulse_bpm: float | None, cfg: SignalConfig) -> bool:
    if pulse_bpm is None:
        return False
    f, share = motion_mod.dominant_rhythm_hz(acc, cfg.acc_fs, cfg.rhythm_lock_band_hz)
    if f is None or share < cfg.rhythm_lock_min_share:
        return False
    arm = 60.0 * f
    return min(abs(pulse_bpm - arm), abs(pulse_bpm - 2 * arm)) <= cfg.rhythm_lock_tol_bpm


def grade_window(ppg_filtered: np.ndarray, beat_times_s: np.ndarray, bq: BeatQuality | None,
                 shape_corr: np.ndarray | None, acc: np.ndarray, still_by_tremor: bool,
                 pulse_bpm: float | None, cfg: SignalConfig) -> WindowGrade:
    dur = len(ppg_filtered) / cfg.ppg_fs
    n_parts = max(int(round(dur / cfg.grade_window_s)), 1)
    bounds = tuple((k * cfg.grade_window_s, min((k + 1) * cfg.grade_window_s, dur)) for k in range(n_parts))
    locked = rhythm_lock(acc, pulse_bpm, cfg)

    # movement per part (the arm-swing part only, when the window is trembling-still)
    acc = np.asarray(acc, dtype=float)
    acc_n = len(acc)
    move = []
    for lo, hi in bounds:
        a = acc[int(lo * cfg.acc_fs) : max(int(hi * cfg.acc_fs), int(lo * cfg.acc_fs) + 1)] if acc_n else acc
        if len(a) < 4:
            move.append(0.0)
        elif still_by_tremor:
            move.append(motion_mod.slow_part_sd(a, cfg.acc_fs, cfg.arm_swing_band_hz[1]))
        else:
            move.append(motion_mod.vector_sd(a))

    snrs = tuple(snr_db(ppg_filtered[int(lo * cfg.ppg_fs):int(hi * cfg.ppg_fs)], cfg.ppg_fs, pulse_bpm, cfg.ppg_band_hz)
                 for lo, hi in bounds)
    parts, limited = [], []
    ends = np.asarray(beat_times_s[1:], dtype=float) if len(beat_times_s) > 1 else np.array([])
    for k, (lo, hi) in enumerate(bounds):
        if locked or bq is None or len(bq.ibis_ms) == 0:
            parts.append(POOR)
            limited.append(False)
            continue
        m = (ends >= lo) & (ends < hi)
        n = int(np.sum(m))
        acc_mask = bq.accepted[m]
        marked = 1.0 - float(np.mean(acc_mask)) if n else 1.0
        clean_s = float(np.sum(bq.ibis_ms[m][acc_mask])) / 1000.0 if n else 0.0
        shape_bad = False
        if shape_corr is not None and len(shape_corr) == len(bq.ibis_ms) and n:
            shape_bad = float(np.median(np.asarray(shape_corr)[m])) < cfg.grade_min_template_corr
        low_snr = cfg.grade_min_snr_db is not None and snrs[k] is not None and snrs[k] < cfg.grade_min_snr_db
        if n == 0 or marked > cfg.grade_poor_marked_frac or clean_s < cfg.grade_min_clean_s or shape_bad or low_snr:
            parts.append(POOR)
            limited.append(False)
        elif move[k] >= cfg.grade_fair_motion_sd_g:
            parts.append(FAIR)
            limited.append(True)
        else:
            parts.append(GOOD)
            limited.append(False)

    sk = None
    if len(ppg_filtered):
        sk = skewness(ppg_filtered)
    return WindowGrade(tuple(parts), bounds, locked, tuple(limited), sk, snrs)

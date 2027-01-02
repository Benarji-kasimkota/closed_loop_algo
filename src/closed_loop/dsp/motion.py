"""Motion gate (Team 3 6.1) and rhythmic-motion check (Team 3 section 7).

The accelerometer is used to refuse to judge stress when the wrist moves too
much. Per 5 s epoch we take the SD of the acceleration vector (each axis with
its own mean removed, then combined); the window takes the class of its worst
epoch, so one burst of movement is enough to gate it.

v0.2 change: v0.1 used the SD of the acceleration magnitude. Magnitude barely
changes when the wrist shakes or turns sideways to gravity (a 0.06 g sideways
shake changes it by about 0.002 g), so v0.1 could call a trembling or turning
wrist still. The vector SD sees both. Rotation counts as movement, which is
what the PPG artifact cares about. Thresholds stay per device (Team 2).
"""

from __future__ import annotations

import numpy as np

from ..config import SignalConfig
from ..records import MotionClass


def magnitude(acc: np.ndarray) -> np.ndarray:
    acc = np.asarray(acc, dtype=float)
    if acc.ndim == 1:
        return np.abs(acc)
    return np.sqrt(np.sum(acc**2, axis=1))


def axes(acc: np.ndarray) -> np.ndarray:
    """Acceleration as (n, k) with each axis's mean removed (k = 1 for a 1-D input)."""
    a = np.asarray(acc, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    return a - np.mean(a, axis=0, keepdims=True) if len(a) else a


def vector_sd(acc: np.ndarray) -> float:
    a = axes(acc)
    return float(np.sqrt(np.sum(np.var(a, axis=0)))) if len(a) else 0.0


def epoch_sds(acc: np.ndarray, fs: float, epoch_s: float) -> np.ndarray:
    a = np.asarray(acc, dtype=float)
    n = max(int(round(epoch_s * fs)), 1)
    k = len(a) // n
    if k == 0:
        return np.array([vector_sd(a)]) if len(a) else np.array([0.0])
    return np.array([vector_sd(a[i * n:(i + 1) * n]) for i in range(k)])


def _power(acc: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Movement power spectrum, summed over axes (gravity removed per axis)."""
    a = axes(acc)
    w = np.hanning(len(a))[:, None]
    spec = np.sum(np.abs(np.fft.rfft(a * w, axis=0)) ** 2, axis=1)
    return np.fft.rfftfreq(len(a), 1.0 / fs), spec


def classify(acc: np.ndarray, cfg: SignalConfig) -> tuple[MotionClass, float]:
    sds = epoch_sds(acc, cfg.acc_fs, cfg.motion_epoch_s)
    worst = float(np.max(sds))
    if worst >= cfg.motion_active_sd_g:
        return MotionClass.ACTIVE, worst
    if worst >= cfg.motion_still_sd_g:
        return MotionClass.LIGHT, worst
    return MotionClass.STILL, worst


def is_rhythmic(acc: np.ndarray, cfg: SignalConfig) -> bool:
    """True when acceleration repeats at a stride-like rate (walking, running, cycling arm swing).

    A cheap stand-in for Team 3's 'stride atoms firing at 2.5 Hz'. Non-rhythmic
    gestures (reaching for a cup) return False and need an activity classifier.
    """
    a = axes(acc)
    if vector_sd(acc) < cfg.motion_still_sd_g:
        return False
    ac = sum(np.correlate(a[:, j], a[:, j], mode="full")[len(a) - 1 :] for j in range(a.shape[1]))
    if ac[0] <= 0:
        return False
    ac = ac / ac[0]
    lo = int(cfg.acc_fs / cfg.rhythmic_band_hz[1])
    hi = int(cfg.acc_fs / cfg.rhythmic_band_hz[0])
    hi = min(hi, len(ac) - 1)
    if hi <= lo:
        return False
    return bool(np.max(ac[lo : hi + 1]) >= cfg.rhythmic_min_autocorr)


# ---------------------------------------------------------------- v0.2
# Trembling (Team 3 6.1; Team 2 Phase B day 2). Walking is a slow, regular
# swing of about 1-3 Hz; trembling is a small, fast shake (Team 2: 3-8 Hz,
# Team 3: 4-12 Hz; the teams to agree, see OPEN_QUESTIONS). A window that
# trembles but does not swing counts as still for the safety rules, is logged
# as possible trembling, and is never treated as exercise. Needs an
# accelerometer of at least 25 Hz (32 Hz default) to see 8 Hz at all.

from dataclasses import dataclass


@dataclass
class MotionResult:
    motion: MotionClass
    intensity: float  # g; for a trembling-still window, only the slow (arm-swing) part
    trembling: bool
    rhythmic: bool
    tremor_share: float
    swing_share: float


def drop_motor_samples(acc: np.ndarray, motor_on: np.ndarray | None) -> np.ndarray:
    """Team 3 6.1: samples taken while the haptic motor runs are dropped, not filtered."""
    if motor_on is None:
        return np.asarray(acc, dtype=float)
    keep = ~np.asarray(motor_on, dtype=bool)[: len(acc)]
    if len(keep) < len(acc):
        keep = np.concatenate([keep, np.ones(len(acc) - len(keep), dtype=bool)])
    return np.asarray(acc, dtype=float)[keep]


def band_shares(acc: np.ndarray, fs: float, bands: list[tuple[float, float]], total=(0.3, 15.0)) -> list[float]:
    """Share of movement power (gravity removed) in each band."""
    if len(acc) < int(2 * fs):
        return [0.0 for _ in bands]
    freqs, spec = _power(acc, fs)
    tot_mask = (freqs >= total[0]) & (freqs <= min(total[1], fs / 2))
    tot = float(np.sum(spec[tot_mask]))
    if tot <= 0:
        return [0.0 for _ in bands]
    return [float(np.sum(spec[(freqs >= lo) & (freqs <= min(hi, fs / 2))]) / tot) for lo, hi in bands]


def dominant_rhythm_hz(acc: np.ndarray, fs: float, band: tuple[float, float]) -> tuple[float | None, float]:
    """Strongest movement frequency inside `band` and its share of all movement power."""
    if len(acc) < int(4 * fs) or vector_sd(acc) < 1e-6:
        return None, 0.0
    freqs, spec = _power(acc, fs)
    inb = (freqs >= band[0]) & (freqs <= band[1])
    allb = (freqs >= 0.3) & (freqs <= fs / 2)
    if not np.any(inb) or np.sum(spec[allb]) <= 0:
        return None, 0.0
    k = int(np.argmax(np.where(inb, spec, 0.0)))
    near = (freqs >= freqs[k] - 0.15) & (freqs <= freqs[k] + 0.15)
    return float(freqs[k]), float(np.sum(spec[near]) / np.sum(spec[allb]))


def slow_part_sd(acc: np.ndarray, fs: float, cutoff_hz: float) -> float:
    """Vector SD of the acceleration below `cutoff_hz` (the arm-swing part)."""
    a = axes(acc)
    if len(a) < 8:
        return 0.0
    spec = np.fft.rfft(a, axis=0)
    freqs = np.fft.rfftfreq(len(a), 1.0 / fs)
    spec[freqs > cutoff_hz, :] = 0.0
    return vector_sd(np.fft.irfft(spec, n=len(a), axis=0))


def assess(acc: np.ndarray, cfg: SignalConfig, motor_on: np.ndarray | None = None) -> MotionResult:
    acc = drop_motor_samples(acc, motor_on)
    if len(acc) == 0:
        return MotionResult(MotionClass.STILL, 0.0, False, False, 0.0, 0.0)
    mclass, intensity = classify(acc, cfg)
    tremor_share, swing_share = band_shares(acc, cfg.acc_fs, [cfg.tremor_band_hz, cfg.arm_swing_band_hz])
    trembling = (
        mclass != MotionClass.STILL
        and cfg.acc_fs >= 2.5 * cfg.tremor_band_hz[0]
        and tremor_share >= cfg.tremor_min_share
        and swing_share <= cfg.arm_swing_max_share
    )
    if trembling:
        slow = slow_part_sd(acc, cfg.acc_fs, cfg.arm_swing_band_hz[1])
        if slow < cfg.motion_still_sd_g:
            return MotionResult(MotionClass.STILL, slow, True, False, tremor_share, swing_share)
        trembling = False  # shaking while also moving the arm: treat as movement
    rhythmic = is_rhythmic(acc, cfg) if mclass != MotionClass.STILL else False
    return MotionResult(mclass, intensity, trembling, rhythmic, tremor_share, swing_share)


# ---- Team 2 sensing doc 17.3 (Jan 2): what counts as a response during the countdown -------------
def roll_deg(acc: np.ndarray, fs: float, smooth_s: float = 0.2) -> np.ndarray:
    """Wrist roll in degrees from the gravity direction (x across the wrist, z out of its back).

    A turn of the forearm (palm up, palm down) swings gravity between z and y; arm swing and
    limb jerks change it much less than 60 degrees.
    """
    a = np.asarray(acc, dtype=float)
    if a.ndim != 2 or a.shape[1] < 3 or not len(a):
        return np.zeros(len(a))
    n = max(int(round(smooth_s * fs)), 1)
    k = np.ones(n) / n
    ay = np.convolve(a[:, 1], k, mode="same")
    az = np.convolve(a[:, 2], k, mode="same")
    return np.degrees(np.unwrap(np.arctan2(ay, az)))


def twist_check(acc: np.ndarray, fs: float, min_deg: float = 60.0, within_s: float = 3.0,
                settle_deg: float = 10.0, steady_s: float = 1.0, steady_deg: float = 10.0,
                min_turn_s: float = 0.15, turns_min: int = 2, turns_max: int = 4,
                tremor_max_hz: float = 3.0) -> tuple[float | None, bool]:
    """Find a deliberate double wrist twist: (seconds from the window's start to its end, tremor seen).

    Team 2 sensing 17.3 (Jan 2, proposals until bench-tested with volunteers):
    - ``turns_min`` to ``turns_max`` turns in alternating directions, first turn's start to last
      turn's end within ``within_s``;
    - each turn at least ``min_deg`` and at least ``min_turn_s`` long;
    - the wrist steady (roll range within ``steady_deg``) for ``steady_s`` before and after;
    - steady repeats faster than ``tremor_max_hz`` a second are tremor: they never count and the
      second value is True so the caller can log it.
    A turn starts when the roll leaves its resting angle by ``settle_deg`` and ends when it comes
    within ``settle_deg`` of its next resting angle. Severe tremor turns the wrist under half a
    degree and faint jerks last under 0.1 s, so neither meets these numbers (Team 2 17.3).
    """
    r = roll_deg(acc, fs, smooth_s=0.05)
    n = len(r)
    if n < 3:
        return None, False
    piv: list[int] = []
    lo = hi = ext = 0
    direction = 0
    for i in range(1, n):
        if direction == 0:
            lo = i if r[i] < r[lo] else lo
            hi = i if r[i] > r[hi] else hi
            if r[i] - r[lo] >= min_deg:
                piv, direction, ext = [lo], 1, i
            elif r[hi] - r[i] >= min_deg:
                piv, direction, ext = [hi], -1, i
        elif direction == 1:
            if r[i] > r[ext]:
                ext = i
            elif r[ext] - r[i] >= min_deg:
                piv.append(ext)
                direction, ext = -1, i
        else:
            if r[i] < r[ext]:
                ext = i
            elif r[i] - r[ext] >= min_deg:
                piv.append(ext)
                direction, ext = 1, i
    if direction != 0:
        piv.append(ext)
    legs = []  # (start, end) sample index of each turn
    for k in range(len(piv) - 1):
        a, c = piv[k], piv[k + 1]
        st = a
        while st < c and abs(r[st] - r[a]) < settle_deg:
            st += 1
        en = st
        while en < c and abs(r[en] - r[c]) >= settle_deg:
            en += 1
        legs.append((st, en))
    tremor = False
    for j in range(len(legs) - 2):  # three or more fast alternating turns in a row
        d = (legs[j + 2][1] - legs[j][0]) / fs
        if d > 0 and 1.5 / d > tremor_max_hz:
            tremor = True
    w = max(int(round(steady_s * fs)), 1)

    def steady(i0, i1):
        if i0 < 0 or i1 > n or i1 - i0 < w:
            return False
        seg = r[i0:i1]
        return float(seg.max() - seg.min()) <= steady_deg

    found = None
    for j in range(len(legs)):
        for m in range(turns_min, turns_max + 1):
            if j + m > len(legs):
                break
            grp = legs[j:j + m]
            st, en = grp[0][0], grp[-1][1]
            if (en - st) / fs > within_s:
                continue
            if any((e - s) / fs < min_turn_s for s, e in grp):
                continue
            if m >= 2 and (m / 2) / max((en - st) / fs, 1e-9) > tremor_max_hz:
                continue
            if not steady(st - w, st) or not steady(en, en + w):
                continue
            found = en / fs
    return found, tremor


def double_twist_end(acc: np.ndarray, fs: float, min_deg: float = 60.0, within_s: float = 3.0,
                     settle_deg: float = 10.0, **kw) -> float | None:
    """Seconds from the window's start to the end of the last deliberate double twist, or None."""
    return twist_check(acc, fs, min_deg, within_s, settle_deg, **kw)[0]


def steady_walking(acc: np.ndarray, fs: float, span_s: float = 30.0, min_steps: int = 40,
                   max_cv: float = 0.25, band=(1.2, 3.0)) -> bool:
    """Steady walking over the last ``span_s``: at least ``min_steps`` even steps (Team 2 17.3).

    Steps are peaks of the acceleration vector's size in the stepping band; even means the gaps
    between steps vary by at most ``max_cv`` (coefficient of variation).
    """
    from .filters import bandpass
    a = np.asarray(acc, dtype=float)
    n = int(round(span_s * fs))
    if a.ndim != 2 or len(a) < n or n < 10:
        return False
    m = magnitude(a[-n:])
    m = m - np.mean(m)
    if np.std(m) < 0.02:
        return False
    try:
        x = bandpass(m, fs, band[0], band[1])
    except Exception:
        return False
    thr = 0.5 * np.std(x)
    gap = int(fs / band[1])
    peaks = [i for i in range(1, len(x) - 1) if x[i] > thr and x[i] >= x[i - 1] and x[i] > x[i + 1]]
    kept = []
    for p in peaks:
        if not kept or p - kept[-1] >= gap:
            kept.append(p)
    if len(kept) < min_steps:
        return False
    d = np.diff(kept)
    return bool(np.std(d) / np.mean(d) <= max_cv)

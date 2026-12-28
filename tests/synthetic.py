"""Synthetic data for tests. No real person's data is used anywhere in this repo.

Two levels:
  * raw signals (PPG, accelerometer, EDA) to test the signal processing,
  * feature-level windows to test the baseline, detector, safety and actions
    quickly over days of simulated wear.

These generators are deliberately simple. They check that the code does what
the design says; they say nothing about real-world accuracy. That needs the
test dataset the research teams are building.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from closed_loop.records import Features, MotionClass, SensorWindow, SweatReading

PPG_FS = 64.0
ACC_FS = 32.0
EDA_FS = 4.0


# ---------------------------------------------------------------- raw signals
def pulse_shape(fs: float = PPG_FS, length_s: float = 1.0) -> np.ndarray:
    t = np.arange(0, length_s, 1 / fs)
    return np.exp(-((t - 0.20) ** 2) / (2 * 0.055**2)) + 0.4 * np.exp(-((t - 0.45) ** 2) / (2 * 0.09**2))


def beat_times(duration_s: float, hr: float, rmssd_ms: float = 40.0, breath_bpm: float = 12.0,
               rsa_ms: float = 30.0, irregular_frac: float = 0.0, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    t, out = 0.3, []
    sd = rmssd_ms / np.sqrt(2) / 1000.0
    while t < duration_s:
        out.append(t)
        ibi = 60.0 / hr + (rsa_ms / 1000.0) * np.sin(2 * np.pi * breath_bpm / 60.0 * t) + rng.normal(0, sd)
        if irregular_frac and rng.random() < irregular_frac:
            ibi *= 1 + rng.choice([-1, 1]) * rng.uniform(0.3, 0.45)
        t += max(ibi, 0.3)
    return np.asarray(out)


def ppg_from_beats(duration_s: float, beats: np.ndarray, breath_bpm: float = 12.0, noise: float = 0.02,
                   fs: float = PPG_FS, rng=None, artifact: np.ndarray | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(1)
    n = int(duration_s * fs)
    x = np.zeros(n)
    shape = pulse_shape(fs)
    for b in beats:
        i = int(round(b * fs))
        amp = 1.0 + 0.1 * np.sin(2 * np.pi * breath_bpm / 60.0 * b)
        j = min(i + len(shape), n)
        if i < n:
            x[i:j] += amp * shape[: j - i]
    t = np.arange(n) / fs
    x += 0.2 * np.sin(2 * np.pi * 0.05 * t)  # baseline wander
    x += rng.normal(0, noise, n)
    if artifact is not None:
        x += artifact[:n]
    return x


def accelerometer(duration_s: float, kind: str = "still", fs: float = ACC_FS, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(2)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    acc = np.zeros((n, 3))
    acc[:, 2] = 1.0
    acc += rng.normal(0, 0.004, (n, 3))
    if kind == "light":
        acc[:, 0] += 0.04 * np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.01, n)
    elif kind == "tremor":
        # 6 Hz trembling of the hand, little slow movement (Team 2: 3-8 Hz band)
        acc[:, 0] += 0.06 * np.sin(2 * np.pi * 6.0 * t)
        acc[:, 1] += 0.04 * np.sin(2 * np.pi * 6.0 * t + 1.0)
    elif kind == "arm_swing":
        # walking with a 1.1 Hz arm swing (66 swings a minute)
        acc[:, 0] += 0.25 * np.sin(2 * np.pi * 1.1 * t)
    elif kind == "run":
        acc[:, 0] += 0.6 * np.sin(2 * np.pi * 2.6 * t)
        acc[:, 2] += 0.4 * np.sin(2 * np.pi * 2.6 * t + 0.5)
    return acc


def eda_signal(duration_s: float, tonic: float = 2.0, scr_per_min: float = 2.0, fs: float = EDA_FS, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(3)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    x = np.full(n, tonic) + rng.normal(0, 0.003, n)
    n_scr = rng.poisson(scr_per_min * duration_s / 60.0)
    for onset in rng.uniform(0, duration_s - 5, n_scr):
        k = t >= onset
        x[k] += 0.15 * (np.exp(-(t[k] - onset) / 4.0) - np.exp(-(t[k] - onset) / 0.75))
    return x


def raw_window(t_end: float, hr: float = 65.0, rmssd_ms: float = 45.0, breath_bpm: float = 12.0, motion: str = "still",
               irregular_frac: float = 0.0, eda_tonic: float = 2.0, seed: int = 0, duration_s: float = 60.0,
               sweat: SweatReading | None = None, skin_temp: float | None = 33.0) -> SensorWindow:
    rng = np.random.default_rng(seed)
    beats = beat_times(duration_s, hr, rmssd_ms, breath_bpm, irregular_frac=irregular_frac, rng=rng)
    acc = accelerometer(duration_s, motion, rng=rng)
    artifact = None
    tt = np.arange(int(duration_s * PPG_FS)) / PPG_FS
    if motion == "run":
        artifact = 0.8 * np.sin(2 * np.pi * 2.6 * tt)
    elif motion == "arm_swing":
        artifact = 1.5 * np.sin(2 * np.pi * 1.1 * tt)  # sensor slides at the arm rhythm
    ppg = ppg_from_beats(duration_s, beats, breath_bpm, rng=rng, artifact=artifact)
    return SensorWindow(t_end=t_end, ppg=ppg, acc=acc, eda=eda_signal(duration_s, eda_tonic, rng=rng),
                        skin_temp_c=skin_temp, sweat=sweat, hour_of_day=10.0)


# ------------------------------------------------------- feature-level sim
@dataclass
class Person:
    resting_hr: float = 66.0
    ln_rmssd: float = 3.8
    breathing: float = 13.0
    eda: float = 2.0
    skin_temp: float = 33.0
    hr_per_g: float = 120.0  # HR rise per g of motion intensity


def features(t: float, p: Person, rng, *, hr_add: float = 0.0, ln_rmssd_add: float = 0.0, breath_add: float = 0.0,
             eda_add: float = 0.0, temp_add: float = 0.0, motion: MotionClass = MotionClass.STILL, intensity: float = 0.005,
             irregular_frac: float = 0.0, sweat_active: bool | None = None, hour: float = 10.0, hr_ok: bool = True,
             asleep: bool = False, trembling: bool = False, grade: str | None = None, night_fraction: float | None = None) -> Features:
    hr = p.resting_hr + p.hr_per_g * intensity + hr_add + rng.normal(0, 2.0)
    return Features(
        t_end=t, motion=motion, motion_intensity=intensity, rhythmic_motion=motion == MotionClass.ACTIVE,
        hr=hr, safety_hr=hr, ln_rmssd=p.ln_rmssd + ln_rmssd_add + rng.normal(0, 0.12) if motion != MotionClass.ACTIVE else None,
        pnn50=20.0, breathing_rate=p.breathing + breath_add + rng.normal(0, 0.8) if motion == MotionClass.STILL else None,
        eda_tonic=p.eda + eda_add + rng.normal(0, 0.15), eda_scr_per_min=2.0, skin_temp_c=p.skin_temp + temp_add + rng.normal(0, 0.2),
        sweat_active=sweat_active, n_beats=int(hr), accepted_frac=0.95 if hr_ok else 0.3, irregular_frac=irregular_frac,
        hrv_ok=hr_ok and motion != MotionClass.ACTIVE, hr_ok=hr_ok, asleep=asleep, hour_of_day=hour,
        trembling=trembling, signal_grade=grade or ("good" if hr_ok else "poor"), ibi_cv=0.03,
        on_wrist=True, night_fraction=night_fraction,
    )


def warm_up(loop, p: Person, days: float = 8.0, every_s: float = 300.0, seed: int = 0, active_share: float = 0.1) -> float:
    """Feed calm (and some movement) windows so the baseline and activity model are learned. Returns the end time."""
    rng = np.random.default_rng(seed)
    t = 0.0
    end = days * 86400.0
    while t < end:
        hour = 10.0  # one time-of-day bin keeps the tests small
        if (t % 86400.0) >= 79200.0:
            # the last 2 hours of each simulated day are sleep, so the 7-night gate is met
            loop.process_features(features(t, p, rng, asleep=True, hr_add=-6.0, hour=3.0, night_fraction=0.5))
        elif rng.random() < active_share:
            inten = rng.uniform(0.03, 0.09)
            loop.process_features(features(t, p, rng, motion=MotionClass.LIGHT, intensity=inten, hour=hour))
        else:
            loop.process_features(features(t, p, rng, hour=hour))
        t += every_s
    return t


def run(loop, start: float, n: int, p: Person, rng, hop: float = 10.0, **kw):
    out = []
    t = start
    for i in range(n):
        args = {k: (v(i) if callable(v) else v) for k, v in kw.items()}
        out.append(loop.process_features(features(t, p, rng, **args)))
        t += hop
    return out, t


def ramp(n_flat, n_ramp, peak):
    """Flat for n_flat windows, then a linear rise to peak over n_ramp windows."""
    return lambda i: 0.0 if i < n_flat else min(peak, peak * (i - n_flat) / max(n_ramp, 1))

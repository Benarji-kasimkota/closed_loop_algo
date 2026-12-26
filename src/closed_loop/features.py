"""Turn one SensorWindow into Features (Team 3 6.1, 'Features per window').

Order: motion gate -> bandpass PPG -> peaks -> beat quality -> HR / HRV ->
breathing rate -> EDA -> skin temperature -> sweat context.

HRV is computed only on still or light windows with enough accepted beats.
On active windows only HR is kept (Team 3 section 3: during movement only HR,
not HRV, can be trusted). PPG gives pulse rate variability, not true HRV, and
underestimates RMSSD unevenly (Kantrowitz 2025), so values are only ever
compared with the same wearer's own PPG baseline, never with ECG norms.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .dsp import eda as eda_mod
from .dsp import motion, quality, respiration
from .dsp.filters import bandpass
from .dsp.safety_rate import safety_rate
from .dsp.ppg_peaks import detect_peaks, peak_times
from .dsp.waveforms import WaveformModel
from .records import Features, MotionClass, SensorWindow


def extract(window: SensorWindow, cfg: Config, template: WaveformModel | None = None) -> Features:
    s = cfg.signal
    mclass, intensity = motion.classify(window.acc, s)
    rhythmic = motion.is_rhythmic(window.acc, s) if mclass != MotionClass.STILL else False
    hour = window.hour_of_day if window.hour_of_day is not None else (window.t_end % 86400.0) / 3600.0

    f = Features(
        t_end=window.t_end,
        motion=mclass,
        motion_intensity=intensity,
        rhythmic_motion=rhythmic,
        skin_temp_c=window.skin_temp_c,
        asleep=window.asleep,
        hour_of_day=hour,
    )

    x = bandpass(window.ppg, s.ppg_fs, *s.ppg_band_hz)
    peaks = detect_peaks(x, s.ppg_fs, s)
    f.n_beats = int(len(peaks))
    # Safety heart rate (Team 1 and Team 3 Day 2 review): read before and apart from the
    # beat-quality rules, so a fast irregular rhythm cannot hide itself from the ceiling.
    f.safety_hr = safety_rate(x, peaks, s.ppg_fs, cfg.safety.safety_hr_min_beats)
    if len(peaks) >= 3:
        times = peak_times(x, peaks, s.ppg_fs)
        corr = template.shape_correlation(x, peaks) if (template is not None and template.fitted) else None
        bq = quality.assess(times, cfg.quality, corr)
        f.accepted_frac = bq.accepted_frac
        f.irregular_frac = bq.irregular_frac
        clean = bq.clean_ibis()
        if len(clean) >= 3:
            f.hr = float(60000.0 / np.mean(clean))
            f.hr_ok = f.accepted_frac >= cfg.quality.window_min_accept_frac or mclass == MotionClass.ACTIVE
        if mclass != MotionClass.ACTIVE and f.accepted_frac >= cfg.quality.window_min_accept_frac:
            diffs = bq.successive_pairs()
            if len(diffs) >= 5:
                rmssd = float(np.sqrt(np.mean(diffs**2)))
                f.ln_rmssd = float(np.log(max(rmssd, 1e-3)))
                f.pnn50 = float(np.mean(np.abs(diffs) > 50.0) * 100.0)
                f.hrv_ok = True
            if mclass == MotionClass.STILL:
                f.breathing_rate = respiration.breathing_rate(times, x[peaks], bq.accepted)

    if window.eda is not None and len(window.eda):
        f.eda_tonic, f.eda_scr_per_min = eda_mod.features(window.eda, s.eda_fs, s.eda_scr_min_us)

    if window.sweat is not None:
        rate = window.sweat.sweat_rate_nl_min_cm2
        f.sweat_active = None if rate is None else bool(rate >= s.sweat_active_nl_min_cm2)
        f.sweat_sodium = window.sweat.sodium_mmol_l
    return f

"""Turn one SensorWindow into Features (Team 3 6.1, 'Features per window').

Order (v0.2): drop motor-on samples -> motion gate with the trembling check ->
bandpass PPG -> peaks -> safety heart rate -> beat quality -> 10 s signal
grades -> HR / HRV -> breathing rate -> EDA -> skin temperature -> sweat.

Rules from Team 2's Phase B day 2 section 12 (all placeholders):
  * HR needs at least 3 usable 10 s parts, each with at least 5 s of clean
    beats; otherwise HR is unknown.
  * HRV (RMSSD) needs the whole 60 s usable, at least 80% clean beats, no
    part held back by movement, and no activity; otherwise unknown.
  * Breathing rate only when every part is graded good on a still wrist
    (Team 1 Phase B day 2: breathing features only on a good grade).
  * A poor window is unknown: it never feeds the baseline and is never scored.

PPG gives pulse rate variability, not true HRV, and underestimates RMSSD
unevenly (Kantrowitz 2025), so values are only compared with the same
wearer's own PPG baseline. The safety heart rate (dsp/safety_rate.py) ignores
the grade on purpose, so no quality rule can switch off the safety rules.
"""

from __future__ import annotations

import numpy as np

from .config import Config
from .dsp import eda as eda_mod
from .dsp import grade as grade_mod
from .dsp import motion, pulse_quality, quality, respiration
from .dsp.filters import bandpass
from .dsp.ppg_peaks import detect_peaks, peak_times, refine_peaks, second_look
from .dsp.safety_rate import safety_rate, spectral_rate
from .dsp.waveforms import WaveformModel
from .records import Features, MotionClass, SensorWindow


def _drop_motor_peaks(peaks: np.ndarray, motor_on: np.ndarray | None, ppg_fs: float, acc_fs: float) -> np.ndarray:
    """Team 3 6.1: beats found while the haptic motor runs are dropped from beat detection."""
    if motor_on is None or len(peaks) == 0:
        return peaks
    m = np.asarray(motor_on, dtype=bool)
    idx = np.clip((peaks / ppg_fs * acc_fs).astype(int), 0, len(m) - 1)
    return peaks[~m[idx]]


def extract(window: SensorWindow, cfg: Config, template: WaveformModel | None = None,
            pulses: pulse_quality.RecentPulses | None = None) -> Features:
    s = cfg.signal
    mres = motion.assess(window.acc, s, window.motor_on)
    mclass, intensity = mres.motion, mres.intensity
    acc_kept = motion.drop_motor_samples(window.acc, window.motor_on)
    hour = window.hour_of_day if window.hour_of_day is not None else (window.t_end % 86400.0) / 3600.0

    f = Features(
        t_end=window.t_end,
        motion=mclass,
        motion_intensity=intensity,
        rhythmic_motion=mres.rhythmic,
        skin_temp_c=window.skin_temp_c,
        asleep=window.asleep,
        hour_of_day=hour,
        trembling=mres.trembling,
        on_wrist=window.on_wrist,
        night_fraction=window.night_fraction,
    )
    e = cfg.escalation
    tw, f.twist_tremor = motion.twist_check(
        window.acc, s.acc_fs, e.twist_min_deg, e.twist_within_s, steady_s=e.twist_steady_s,
        steady_deg=e.twist_steady_deg, min_turn_s=e.twist_min_turn_s, turns_min=e.twist_turns_min,
        turns_max=e.twist_turns_max, tremor_max_hz=e.tremor_max_hz)
    if tw is not None:
        f.twist_end_t = window.t_end - len(window.acc) / s.acc_fs + tw
    f.steady_walking = motion.steady_walking(window.acc, s.acc_fs, e.walk_span_s, e.walk_min_steps, e.walk_max_cv)

    x = bandpass(window.ppg, s.ppg_fs, *s.ppg_band_hz)
    raw_peaks = _drop_motor_peaks(detect_peaks(x, s.ppg_fs, s), window.motor_on, s.ppg_fs, s.acc_fs)
    # Safety heart rate (Team 1 and Team 3 Day 2 review): read before and apart from the
    # beat-quality rules and the grade, so a fast irregular rhythm cannot hide itself.
    # It uses the raw peaks, before the lockout and second-hump rules (Team 2, Dec 31).
    f.safety_hr = safety_rate(x, raw_peaks, s.ppg_fs, cfg.safety.safety_hr_min_beats)
    peaks = refine_peaks(x, raw_peaks, s.ppg_fs, s)
    f.n_beats = int(len(peaks))
    recovered = np.array([], dtype=int)
    if s.second_look and mclass == MotionClass.STILL and not mres.trembling:
        # Team 2 section 15: a second look only when the motion sensor is quiet
        recovered = second_look(x, peaks, s.ppg_fs, s)
    f.recovered_beats = int(len(recovered))

    bq = None
    corr = None
    times = np.array([])
    if len(peaks) >= 3:
        times = peak_times(x, peaks, s.ppg_fs)
        corr = template.shape_correlation(x, peaks) if (template is not None and template.fitted) else None
        bq = quality.assess(times, cfg.quality, corr)
        f.accepted_frac = bq.accepted_frac
        f.irregular_frac = bq.irregular_frac
        f.rr_irregular_frac = bq.rr_irregular_frac
        clean_all = bq.clean_ibis()
        if len(clean_all) >= 3:
            f.ibi_cv = float(np.std(bq.ibis_ms) / np.mean(bq.ibis_ms))

    g = grade_mod.grade_window(x, times, bq, corr, acc_kept, mres.trembling and mclass == MotionClass.STILL, f.safety_hr, s)
    pq = cfg.pulse_quality
    if pq.enabled:
        # Team 2 section 16: one quality record per 10 s part (likeness, agreement, motion as context)
        recs = pulse_quality.grade_parts(x, peaks, acc_kept, s, pq, pulses, raw=np.asarray(window.ppg, float),
                                         t_end=window.t_end)
        f.template_learned = pulses.learned if pulses is not None else False
        f.quality_records = [r.as_dict() for r in recs]
        f.pulse_grade = pulse_quality.summary_grade(recs, s.grade_min_usable_subwindows)
        f.minute_agrees = pulse_quality.minute_agrees(recs, pq)
        f.spectral_hr = spectral_rate(x, s.ppg_fs)
        if pq.use_for_grade and len(recs) == len(g.parts):
            # Team 2 17.1 item 4: the new grade joins the old rules instead of replacing them, so
            # the interval rule, the clean-seconds check and the motion cap all still apply
            from dataclasses import replace as _replace
            rank = {grade_mod.POOR: 0, grade_mod.FAIR: 1, grade_mod.GOOD: 2}
            parts = tuple(min(old, r.grade, key=lambda v: rank[v]) for old, r in zip(g.parts, recs))
            g = _replace(g, parts=parts, rhythm_locked=g.rhythm_locked or any(r.set_by == "rhythm_lock" for r in recs))
    f.grades = g.parts
    f.rhythm_locked = g.rhythm_locked
    f.signal_grade = g.summary(s.grade_min_usable_subwindows)
    known = [v for v in g.snr_db if v is not None]
    f.snr_db = float(np.median(known)) if known else None
    f.snr_parts = tuple(g.snr_db)

    if bq is not None and f.signal_grade != grade_mod.POOR:
        # Only beats that end inside a usable 10 s part count.
        ends = times[1:]
        usable = np.zeros(len(ends), dtype=bool)
        for (lo, hi), gr in zip(g.part_bounds_s, g.parts):
            if gr != grade_mod.POOR:
                usable |= (ends >= lo) & (ends < hi)
        clean = bq.ibis_ms[bq.accepted & usable]
        if len(recovered):
            # recovered beats count toward heart rate only (Team 2 section 15)
            merged = np.sort(np.concatenate([times, peak_times(x, recovered, s.ppg_fs)]))
            bq_hr = quality.assess(merged, cfg.quality)
            ends_hr = merged[1:]
            use_hr = np.zeros(len(ends_hr), dtype=bool)
            for (lo, hi), gr in zip(g.part_bounds_s, g.parts):
                if gr != grade_mod.POOR:
                    use_hr |= (ends_hr >= lo) & (ends_hr < hi)
            clean = bq_hr.ibis_ms[bq_hr.accepted & use_hr]
        if len(clean) >= 3:
            f.hr = float(60000.0 / np.mean(clean))
            f.hr_ok = True
        no_motion_gate = not any(g.motion_limited)
        all_usable = all(p != grade_mod.POOR for p in g.parts)
        if pq.enabled and pq.use_for_grade:
            # 17.1 item 4: HRV only from a run of good parts lasting hrv_needs_good_s
            run = longest = 0.0
            for (lo, hi), gr in zip(g.part_bounds_s, g.parts):
                run = run + (hi - lo) if gr == grade_mod.GOOD else 0.0
                longest = max(longest, run)
            all_usable = all_usable and longest >= pq.hrv_needs_good_s - 1e-6
        if mclass != MotionClass.ACTIVE and all_usable and no_motion_gate and f.accepted_frac >= cfg.quality.window_min_accept_frac:
            diffs = bq.successive_pairs(regular_only=cfg.quality.hrv_drop_rr_irregular)
            if len(diffs) >= 5:
                rmssd = float(np.sqrt(np.mean(diffs**2)))
                f.ln_rmssd = float(np.log(max(rmssd, 1e-3)))
                f.pnn50 = float(np.mean(np.abs(diffs) > 50.0) * 100.0)
                f.hrv_ok = True
        else:
            f.hrv_blocked_reason = "movement" if (not no_motion_gate or mclass == MotionClass.ACTIVE) else "too few clean beats"
        if mclass == MotionClass.STILL and f.signal_grade == grade_mod.GOOD:
            f.breathing_rate = respiration.breathing_rate(times, x[peaks], bq.accepted)

    if window.eda is not None and len(window.eda):
        f.eda_tonic, f.eda_scr_per_min = eda_mod.features(window.eda, s.eda_fs, s.eda_scr_min_us)

    if window.sweat is not None:
        rate = window.sweat.sweat_rate_nl_min_cm2
        f.sweat_active = None if rate is None else bool(rate >= s.sweat_active_nl_min_cm2)
        f.sweat_sodium = window.sweat.sodium_mmol_l
    return f

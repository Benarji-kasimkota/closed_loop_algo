"""Every tunable number in the model, with where it came from.

Nothing in the rest of the package hard-codes a threshold: it reads it from
here. Each field has an entry in PROVENANCE that says what the number rests on
and how far it can be trusted:

* ``published``     - taken from a paper the research teams read.
* ``team-default``  - a research team's starting guess for tuning.
* ``needs-review``  - a guess that Team 1 and a clinician must review before
                      any person wears the device. All safety cut-offs are here.
* ``device``        - depends on the hardware; Team 2 to set.
* ``developer``     - a developer's choice for this draft, open to change.

``tests/test_config.py`` fails if a field has no provenance entry, so a new
number cannot slip in unexplained.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields


@dataclass(frozen=True)
class SignalConfig:
    ppg_fs: float = 64.0
    acc_fs: float = 32.0
    eda_fs: float = 4.0
    ppg_band_hz: tuple[float, float] = (0.5, 8.0)
    elgendi_w1_s: float = 0.111
    elgendi_w2_s: float = 0.667
    elgendi_beta: float = 0.02
    window_s: float = 60.0
    hop_s: float = 10.0
    motion_epoch_s: float = 5.0
    motion_still_sd_g: float = 0.02
    motion_active_sd_g: float = 0.10
    rhythmic_band_hz: tuple[float, float] = (1.0, 3.5)
    rhythmic_min_autocorr: float = 0.5
    eda_scr_min_us: float = 0.02
    waveform_atoms: int = 2
    waveform_atom_frac_of_ibi: float = 0.8
    waveform_window_pre_frac: float = 0.25
    waveform_window_post_frac: float = 0.5
    sweat_active_nl_min_cm2: float = 20.0


@dataclass(frozen=True)
class QualityConfig:
    ibi_min_ms: float = 300.0
    ibi_max_ms: float = 2000.0
    neighbour_max_dev: float = 0.20
    neighbour_count: int = 5
    template_min_corr: float = 0.90
    window_min_accept_frac: float = 0.80


@dataclass(frozen=True)
class BaselineConfig:
    target_days: float = 28.0
    min_days_before_alerts: float = 7.0
    n_time_of_day_bins: int = 4
    separate_sleep: bool = True
    mad_to_sd: float = 1.4826
    min_windows_per_bin: int = 30
    update_every_days: float = 7.0
    drift_alpha: float = 0.01
    rebaseline_days: float = 7.0
    exclude_after_stressed_s: float = 3600.0


@dataclass(frozen=True)
class DetectorConfig:
    l1_enter_score: float = 2.0
    l1_enter_k: int = 2
    l1_enter_n: int = 3
    l1_exit_score: float = 1.0
    l1_exit_n: int = 3
    l1_threshold_min: float = 1.5
    l1_threshold_max: float = 3.0
    l1_threshold_step: float = 0.25
    fine_answers_per_week: int = 3
    l2_hr_rise_bpm: float = 25.0
    l2_onset_s: float = 120.0
    l2_sustain_s: float = 60.0
    l2_corroborate_z: float = 2.0
    l2_exit_score: float = 1.5
    l2_exit_n: int = 5
    post_exercise_lockout_s: float = 600.0
    post_exercise_return_z: float = 1.0
    cooldown_after_dismiss_s: float = 900.0
    labels_before_personal_model: int = 20
    unscored_reset_s: float = 300.0
    heat_context_suppresses_level1: bool = True
    heat_skin_temp_z: float = 2.0


@dataclass(frozen=True)
class SafetyConfig:
    hr_ceiling_still_bpm: float = 150.0
    safety_hr_min_beats: int = 10
    first_episode_alone: str = "get_help_now"  # or "first_episode_check"
    not_settling_s: float = 600.0
    irregular_window_s: float = 120.0
    irregular_beat_frac: float = 0.10
    sustained_load_weeks: int = 4
    sustained_load_frac: float = 0.10


@dataclass(frozen=True)
class ActionConfig:
    pacer_inhale_s: float = 4.0
    pacer_exhale_s: float = 6.0
    pacer_min_minutes: float = 5.0
    pacer_mode: str = "fixed"  # "fixed" or "step_down"
    pacer_target_bpm: float = 6.0
    pacer_step_bpm_per_min: float = 1.0
    level1_silent: bool = False


@dataclass(frozen=True)
class Config:
    signal: SignalConfig = field(default_factory=SignalConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    action: ActionConfig = field(default_factory=ActionConfig)


T3 = "Team 3 review, section 6"
PROVENANCE: dict[str, tuple[str, str]] = {
    # signal
    "signal.ppg_fs": ("device", "Team 3 6.1 (E4 rate); Team 2 to say if 128 Hz is possible (Team 3 section 7: 64 Hz gives 15.6 ms beat steps)"),
    "signal.acc_fs": ("device", "Team 3 6.1, Empatica E4 rate"),
    "signal.eda_fs": ("device", "Empatica E4 rate (WESAD)"),
    "signal.ppg_band_hz": ("published", "Elgendi et al. 2013, PLoS ONE"),
    "signal.elgendi_w1_s": ("published", "Elgendi et al. 2013 (fingertip PPG, not wrist)"),
    "signal.elgendi_w2_s": ("published", "Elgendi et al. 2013"),
    "signal.elgendi_beta": ("published", "Elgendi et al. 2013"),
    "signal.window_s": ("team-default", T3 + " (60 s window)"),
    "signal.hop_s": ("team-default", T3 + " (runs every 10 s)"),
    "signal.motion_epoch_s": ("team-default", T3 + " 6.1 motion gate"),
    "signal.motion_still_sd_g": ("device", "Team 3 6.1: thresholds per device, Team 2 to set"),
    "signal.motion_active_sd_g": ("device", "Team 3 6.1: thresholds per device, Team 2 to set"),
    "signal.rhythmic_band_hz": ("developer", "Team 3 section 7: stride atoms ~2.5 Hz mark rhythmic cardio"),
    "signal.rhythmic_min_autocorr": ("developer", "Developer guess; tune on PPG-DaLiA"),
    "signal.eda_scr_min_us": ("developer", "Common SCR amplitude cut-off range 0.01-0.05 uS; wrist responses are smaller (Tronstad 2022, via Team 3)"),
    "signal.waveform_atoms": ("team-default", "Team 3 section 7: learn 1 to 3 pulse atoms per person (Brockmeier and Principe 2016 used 3-4 per scale on EEG)"),
    "signal.sweat_active_nl_min_cm2": ("published", "Nyein et al. 2021: resting sweat about 1-20 nL/min/cm2 at most sites (Team 2)"),
    "signal.waveform_window_pre_frac": ("needs-review", "Developer choice: beat-shape check starts this share of the beat interval before the peak, so it never reaches the previous pulse (Team 2/3 Day 2 overlap point); tuned on synthetic pulses only"),
    "signal.waveform_window_post_frac": ("needs-review", "Developer choice: beat-shape check ends this share of the beat interval after the peak, before the next pulse; tuned on synthetic pulses only"),
    "signal.waveform_atom_frac_of_ibi": ("needs-review", "Team 2 Day 2: a fixed 0.75 s template overlaps the next beat above 80 bpm; Team 3 now scales the template to the wearer's beat length. Share of the beat interval is a developer guess for Team 3"),
    # quality
    "quality.ibi_min_ms": ("team-default", T3 + " 6.1 beat quality"),
    "quality.ibi_max_ms": ("team-default", T3 + " 6.1 beat quality"),
    "quality.neighbour_max_dev": ("team-default", T3 + " 6.1 beat quality"),
    "quality.neighbour_count": ("team-default", T3 + " 6.1 beat quality"),
    "quality.template_min_corr": ("team-default", T3 + " 6.1 beat quality"),
    "quality.window_min_accept_frac": ("team-default", T3 + " 6.1 window quality"),
    # baseline
    "baseline.target_days": ("team-default", "The PI's central idea (~1 month routine); Fitbit Body Response also learns over about a month (Team 2)"),
    "baseline.min_days_before_alerts": ("team-default", T3 + " 6.2 (7 to 14 days)"),
    "baseline.n_time_of_day_bins": ("team-default", T3 + " 6.2 (four 6-hour bins)"),
    "baseline.separate_sleep": ("team-default", T3 + " 6.2; Team 1: nocturnal attacks in NREM 2-3 (Mellman 2008)"),
    "baseline.mad_to_sd": ("published", "Standard constant for MAD under normality"),
    "baseline.min_windows_per_bin": ("developer", "Developer guess; researchers to set in the Day 3 sample-size discussion"),
    "baseline.update_every_days": ("team-default", T3 + " 6.2 weekly refresh"),
    "baseline.drift_alpha": ("developer", "Kernel landmarks paper does not state how its p-value is set (Team 3 6.2)"),
    "baseline.exclude_after_stressed_s": ("developer", "Developer guess: after a 'stressed' answer, keep the next hour out of the baseline (Team 3 6.2: no user-reported stress)"),
    "baseline.rebaseline_days": ("team-default", T3 + " 6.2 drift check"),
    # detector
    "detector.l1_enter_score": ("team-default", T3 + " 6.3"),
    "detector.l1_enter_k": ("team-default", T3 + " 6.3 (2 of last 3 windows)"),
    "detector.l1_enter_n": ("team-default", T3 + " 6.3"),
    "detector.l1_exit_score": ("team-default", T3 + " 6.3"),
    "detector.l1_exit_n": ("team-default", T3 + " 6.3"),
    "detector.l1_threshold_min": ("team-default", T3 + " 6.4"),
    "detector.l1_threshold_max": ("team-default", T3 + " 6.4"),
    "detector.l1_threshold_step": ("team-default", T3 + " 6.4"),
    "detector.fine_answers_per_week": ("team-default", T3 + " 6.4"),
    "detector.l2_hr_rise_bpm": ("needs-review", T3 + " 6.3 placeholder; Team 1 to confirm onset profile"),
    "detector.l2_onset_s": ("needs-review", T3 + " 6.3 placeholder; DSM-5 'peaks within minutes' (Team 1)"),
    "detector.l2_sustain_s": ("team-default", T3 + " 6.3"),
    "detector.l2_corroborate_z": ("developer", "Developer choice replacing Team 3's z(ln RMSSD) >= 3 rule after Team 1 Day 1 (Seier 1997: HF can rise in panickers)"),
    "detector.l2_exit_score": ("team-default", T3 + " 6.3"),
    "detector.l2_exit_n": ("team-default", T3 + " 6.3"),
    "detector.post_exercise_lockout_s": ("team-default", T3 + " 6.4; Team 2: van de Ven 2024 post-exercise trap"),
    "detector.post_exercise_return_z": ("team-default", T3 + " 6.4"),
    "detector.cooldown_after_dismiss_s": ("team-default", T3 + " 6.4"),
    "detector.unscored_reset_s": ("developer", "Developer choice: an episode level is dropped after 5 min with no judgeable window (e.g. the wearer walks away); open question"),
    "detector.heat_context_suppresses_level1": ("developer", "Team 3 8.1: heat shows sodium rising with no motion; skin temperature separates it. Only Level 1 is softened, never Level 2"),
    "detector.heat_skin_temp_z": ("developer", "Developer guess"),
    "detector.labels_before_personal_model": ("team-default", T3 + " 6.4 (about 20 labelled episodes)"),
    # safety: every number here must be reviewed by Team 1 and a clinician
    "safety.hr_ceiling_still_bpm": ("needs-review", T3 + " 6.7 'hard ceiling', Team 3's own assumption"),
    "safety.safety_hr_min_beats": ("needs-review", "Developer guess: fewest detected pulses in a 60 s window before the safety heart rate is read; below it the sensor is likely off the skin"),
    "safety.first_episode_alone": ("needs-review", "Team 1 Day 2: whether a first-ever episode with no other red flag needs emergency care or a prompt medical check is a clinician's call; kept at emergency until then"),
    "safety.not_settling_s": ("needs-review", T3 + " 6.7, from usual panic time course (Tunnell 2024; Team 1: peak ~10 min)"),
    "safety.irregular_window_s": ("needs-review", T3 + " 6.7, Team 3's own assumption"),
    "safety.irregular_beat_frac": ("needs-review", T3 + " 6.7, Team 3's own assumption; wrist PPG is not a validated rhythm test"),
    "safety.sustained_load_weeks": ("needs-review", T3 + " 6.7 month-long load; Faresjo 2020 is group-level only"),
    "safety.sustained_load_frac": ("needs-review", "Developer guess for 'flagged-arousal time stays high'"),
    # action
    "action.pacer_inhale_s": ("published", "You et al. 2021 (6 breaths/min); Team 3 6.5"),
    "action.pacer_exhale_s": ("published", "You et al. 2021; Team 3 6.5"),
    "action.pacer_min_minutes": ("team-default", T3 + " 6.5 (at least 5 min)"),
    "action.pacer_mode": ("needs-review", "Team 3 open question to Team 1: start near current rate and slow down? PIV pacer personalised 5-9 breaths/min (Miri 2020)"),
    "action.pacer_target_bpm": ("published", "You et al. 2021"),
    "action.pacer_step_bpm_per_min": ("developer", "Developer guess for step_down mode"),
    "action.level1_silent": ("needs-review", "Team 1: alerts can raise anxiety (Ehlers 1988); should Level 1 default to silent logging?"),
}


def all_parameter_names(cfg: Config | None = None) -> list[str]:
    cfg = cfg or Config()
    names = []
    for section in fields(cfg):
        sub = getattr(cfg, section.name)
        for f in fields(sub):
            names.append(f"{section.name}.{f.name}")
    return names


def parameters_needing_review(cfg: Config | None = None) -> list[str]:
    """Names of every number a clinician or Team 1 must sign off on."""
    return [n for n in all_parameter_names(cfg) if PROVENANCE.get(n, ("", ""))[0] == "needs-review"]

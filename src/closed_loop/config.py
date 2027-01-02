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
    # v0.2: trembling and the 10 s signal grade (Team 2 Phase B day 2, Team 3 6.1)
    tremor_band_hz: tuple[float, float] = (3.0, 8.0)
    arm_swing_band_hz: tuple[float, float] = (0.5, 3.0)
    tremor_min_share: float = 0.5
    arm_swing_max_share: float = 0.3
    grade_window_s: float = 10.0
    grade_fair_motion_sd_g: float = 0.02
    rhythm_lock_band_hz: tuple[float, float] = (0.5, 3.5)
    rhythm_lock_min_share: float = 0.4
    rhythm_lock_tol_bpm: float = 6.0
    grade_poor_marked_frac: float = 0.10
    grade_min_clean_s: float = 5.0
    grade_min_template_corr: float = 0.5
    grade_min_usable_subwindows: int = 3
    # Pan-Tompkins ideas for PPG (Team 2 sensing doc section 15, Dec 31; placeholders)
    grade_min_snr_db: float | None = None  # Team 2 17.1 item 5: logged only; -3.0 was PR 7
    beat_lockout_ms: float = 273.0
    second_hump_reject: bool = True
    second_hump_window_ms: float = 360.0
    second_hump_max_gap_frac: float = 0.7
    second_hump_amp_frac: float = 0.5
    second_look: bool = True
    second_look_gap_frac: float = 1.66
    second_look_amp_frac: float = 0.5


@dataclass(frozen=True)
class QualityConfig:
    ibi_min_ms: float = 270.0
    ibi_max_ms: float = 2000.0
    neighbour_max_dev: float = 0.30
    neighbour_count: int = 5
    template_min_corr: float = 0.90
    window_min_accept_frac: float = 0.80
    # Pan-Tompkins regular-rhythm band (Team 1, Dec 31; placeholders)
    rr_band: tuple[float, float] = (0.92, 1.16)
    rr_avg_n: int = 8
    hrv_drop_rr_irregular: bool = True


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
    # v0.2 rolling baseline (Team 3 11.2 and 12.3)
    refresh_every_days: float = 1.0
    min_nights_before_alerts: int = 7
    drift_pause_days: float = 7.0
    exclude_after_exercise_s: float = 5400.0
    exclude_around_episode_s: float = 1800.0
    exclude_flagged_surges: bool = True  # Team 1, Dec 31: flagged surges never feed the resting baseline
    hrv_avg_days: int = 7
    hrv_min_good_nights: int = 3
    hrv_typical_days: int = 60
    hrv_change_cv_mult: float = 0.5
    reference_days: float = 28.0
    slow_rise_bpm: float = 3.0
    slow_rise_weeks: int = 2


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
    # v0.2 (Team 1 Phase B day 2)
    hrv_direction_free: bool = True
    l2_hrv_alone_corroborates: bool = False
    calm_context_weight: float = 1.2
    early_night_share: float = 1 / 3
    cp_minute_s: float = 60.0
    cp_drift_z: float = 0.5
    cp_threshold_z: float = 4.0
    trembling_peak_needs_next_minute: bool = True
    confidence_slope: float = 1.5


@dataclass(frozen=True)
class SafetyConfig:
    hr_ceiling_still_bpm: float = 150.0
    safety_hr_min_beats: int = 10
    first_episode_alone: str = "get_help_now"  # or "first_episode_check"
    not_settling_s: float = 600.0
    not_settling_firm_s: float = 1800.0
    sustained_hr_bpm: float = 120.0
    sustained_hr_s: float = 600.0
    sustained_min_cover: float = 0.5
    sustained_share_above: float = 0.9
    jump_bpm: float = 40.0
    jump_within_s: float = 60.0
    jump_min_bpm: float = 130.0
    jump_max_ibi_cv: float = 0.04
    irregular_window_s: float = 1800.0
    irregular_beat_frac: float = 0.15
    irregular_min_readings: int = 10
    irregular_reading_share: float = 0.8
    irregular_measure: str = "neighbour"  # or "rr_band" (Team 1, Dec 31: 92-116% of the running average)
    trembling_confirm_s: float = 60.0
    weak_pulse_drop: float = 0.4
    weak_pulse_floor: float = 0.4
    sustained_load_weeks: int = 4
    sustained_load_frac: float = 0.10


@dataclass(frozen=True)
class ActionConfig:
    offer_lockout_s: float = 1800.0  # Team 1, Dec 31: one episode, one offer, for 30 min
    pacer_inhale_s: float = 4.0
    pacer_exhale_s: float = 6.0
    pacer_min_minutes: float = 5.0
    pacer_mode: str = "fixed"  # "fixed" or "step_down"
    pacer_target_bpm: float = 6.0
    pacer_step_bpm_per_min: float = 1.0
    level1_silent: bool = False
    max_gentle_offers_per_week: int | None = 1
    panic_history_pacer_mode: str = "step_down"
    panic_history_level1_silent: bool = True
    # Team 1, Phase B day 3: the pacer's pulse runs about 20% below the wearer's resting heart rate
    pacer_pulse_frac_of_resting_hr: float = 0.8
    # Team 1, Phase B day 4: vibration strength the wearer can adjust (0 to 1 of the motor's range)
    vibration_strength: float = 0.6
    vibration_strength_min: float = 0.1
    vibration_strength_max: float = 1.0
    # Team 3 day 4: an always-on one-tap "start pacer" for the wearer; it never counts as an offer
    wearer_pacer_button: bool = True
    # Team 1 day 3: watch arousal while the cue runs and stop or switch it if arousal rises
    # (relaxation-induced anxiety in about 15-53%). "off", "stop" or "switch".
    cue_monitor: str = "switch"
    cue_monitor_grace_s: float = 60.0
    cue_monitor_rise_bpm: float = 8.0
    cue_monitor_hold_s: float = 60.0
    # Team 1 day 3: recovery log after the cue (HR, HRV, motion each minute) and two taps
    recovery_log_s: float = 1800.0
    recovery_reading_s: float = 60.0
    recovery_taps_at_s: tuple = (0.0, 600.0)
    # Team 2, Phase B day 4: breathing cue v0.1 (lab only). pacer_mode "ramp" uses these:
    # start about 30% below the current breathing rate (or 10 a minute if unknown), step
    # down 1 a minute to pacer_target_bpm, never below the floor; equal inhale and exhale,
    # no holds; vibration rises on the inhale and falls on the exhale, with a short gap at
    # each turn; an LRA motor driven by a DRV2605L in streaming mode for smooth ramps.
    pacer_start_below_frac: float = 0.3
    pacer_start_default_bpm: float = 10.0
    pacer_start_max_bpm: float = 20.0
    pacer_floor_bpm: float = 5.5
    pacer_turn_gap_ms: float = 300.0
    pacer_motor: str = "LRA, DRV2605L streamed"
    # Team 2 day 4: the motor spoils the wrist pulse, so detection, baseline, the two checks and
    # the cue monitor's heart-rate reading pause while the cue runs. Safety rules keep their reading.
    pause_pulse_scoring_during_cue: bool = False


@dataclass(frozen=True)
class EscalationConfig:
    """The emergency step the PI asked for on Dec 27 (Feasibility Report, Team 3 design).

    Every number here is a placeholder for Teams 1 and 2 and a clinician, and
    auto_call is also a legal question (Illinois bans automatic 9-1-1 dialers
    with no two-way talk). It is off by default.
    """

    session_s: float = 300.0
    prompt_timeout_s: float = 60.0
    prompts_before_no_answer: int = 2
    settle_toward_baseline_frac: float = 0.5
    hard_sign_hr_bpm: float = 150.0
    still_before_countdown_s: float = 60.0
    countdown_s: float = 30.0
    auto_call: bool = False
    message_contact_on_no_answer: bool = True
    check_in_only_awake: bool = True
    # Team 1, Phase B day 3: settled = the person's tap first, then heart rate trending
    # toward their baseline; it does not need to be back within 10 minutes.
    # "tap_then_trend" (default) or "fraction" (v0.2: a share of the rise must be gone).
    settle_rule: str = "tap_then_trend"
    settle_trend_window_s: float = 300.0
    settle_max_slope_bpm_per_min: float = 0.0
    # Phase B day 6 (Jan 1): Team 1's no-calm step with Team 3's amendments (Team 3 doc 15.7)
    responsive_timeout_s: float = 60.0
    # Team 2 sensing doc 17.3 (Jan 2), answering Team 1's day 7 gap 2 (limb jerks while fainted,
    # Lempert 1994): only these count as a response from the responsiveness check on. "touch" is
    # the button or touch pad (an accelerometer tap never counts); "double_twist" two wrist turns
    # after the device asks; "walking" steady walking once no hard sign holds. Other movement
    # never cancels the countdown or restarts its stillness clock.
    response_kinds: tuple = ("touch", "double_twist", "walking")
    movement_counts_as_response: bool = False  # PR 9 behaviour (any movement); kept for comparison
    twist_min_deg: float = 60.0
    twist_within_s: float = 3.0
    twist_steady_s: float = 1.0       # wrist steady this long before the first turn and after the last
    twist_steady_deg: float = 10.0    # "steady": roll range within this many degrees
    twist_min_turn_s: float = 0.15    # each turn at least this long
    twist_turns_min: int = 2
    twist_turns_max: int = 4
    tremor_max_hz: float = 3.0        # steady repeats faster than this are tremor, logged, never counted
    walk_span_s: float = 30.0
    walk_min_steps: int = 40
    walk_max_cv: float = 0.25
    extra_rounds_max: int = 1
    offer_crisis_line: bool = True
    crisis_line: str = "988"
    # Team 1 day 7 gap 4: 988 reaches the US and Canada only; elsewhere, or with the wearer's
    # country unknown, the screen is not shown. Offering it at all stays bennu's choice.
    crisis_line_countries: tuple = ("US", "CA")
    low_hr_bpm: float = 40.0
    low_hr_below_rest_bpm: float = 20.0
    low_hr_hold_s: float = 60.0
    pulse_lost_good_before_s: float = 120.0
    sudden_fall_bpm: float = 30.0
    sudden_fall_window_s: float = 120.0
    asleep_min_s: float = 300.0
    # Team 1 day 7 gap 1: a faint can look like sleep, so hard signs are checked while asleep, and
    # the wearer counts as asleep only after asleep_min_s of sleep-like stillness
    hard_signs_while_asleep: bool = True
    # Team 3 16.3 (Jan 2, answers Team 1's day 7 gap 3): a fall of at least sudden_fall_bpm within
    # sudden_fall_window_s counts only if it ends at least sudden_fall_below_rest_bpm under the
    # wearer's own resting level, both estimates agree on the new rate for sudden_fall_agree_s, and
    # the wearer is awake. After a calming session the rate often settles a little under resting,
    # so "below resting" alone would fire when the session worked. None = the Jan 1 rule.
    sudden_fall_below_rest_bpm: float | None = 10.0
    sudden_fall_agree_s: float = 30.0
    sudden_fall_awake_only: bool = True
    recheck_s: float = 300.0
    raised_above_rest_bpm: float = 10.0
    easing_slope_bpm_per_min: float = 0.5
    hr_state_window_s: float = 120.0


@dataclass(frozen=True)
class TwoCheckConfig:
    """Team 3's two-check method (Feasibility Report, "Bennu's adapting-window method"; proposed, untested).

    A gentle offer needs two comparisons to agree while the wearer is at rest:
    short (the newest stretch against the one just before it, Cheng et al. 2019)
    and long (the newest stretch against the wearer's lagged baseline). The
    strict tests run only after a cheap gate (raised heart rate at rest) opens,
    and their significance level comes from the weekly offer budget.
    """

    enabled: bool = True
    gate_hr_z: float = 2.0
    gate_share: float = 0.8
    gate_needs_awake: bool = True
    # Team 3, Phase B day 4: the gate also needs a rise in bpm above resting heart rate,
    # judged over its own stretch, with no steps for a while before. Defaults keep v0.2:
    # no bpm floor, the short window's stretch, no step check.
    gate_min_rise_bpm: float = 0.0
    gate_window_s: float | None = None  # None = short_window_s
    gate_no_steps_before_s: float = 0.0
    short_window_s: float = 300.0
    reading_s: float = 60.0
    min_readings: int = 4
    baseline_lag_days: float = 3.0
    # Team 3, Phase B day 3: compare against the baseline's top 1%, not its middle.
    # "top_percentile" (default), "rank" (one-sided Mann-Whitney, v0.2) or "kernel_landmarks"
    long_test: str = "top_percentile"
    long_percentile: float = 99.0
    # Team 3 day 3: one-minute readings are correlated. "autocorr" (default) uses an effective
    # sample size from the readings' lag-1 autocorrelation; "spaced" keeps one reading every
    # reading_spacing_s; "every_minute" is v0.2 (every minute counted as independent).
    reading_spacing: str = "autocorr"
    reading_spacing_s: float = 120.0
    offers_per_week_for_alpha: float = 1.0
    assumed_tests_per_week: float = 14.0
    alpha_max: float = 0.05
    retest_s: float = 600.0
    pass_hold_s: float = 600.0
    apply_to_level2: bool = False


@dataclass(frozen=True)
class LabelConfig:
    """Team 1, Phase B day 4: low-burden labelling for about 100 personal episodes.

    One label format everywhere: four choices, the time, and where the label came from.
    An evening check asks one tap for each of the day's top unexplained surges; it does not
    vibrate and does not count toward the false-alarm limit. Surges explained by movement
    are labelled "body" automatically, and surges in sleep are marked as sleep.
    """

    evening_check: bool = True
    evening_hour: float = 20.0
    evening_top_n: int = 3
    surge_hr_z: float = 2.0
    surge_min_s: float = 60.0
    surge_motion_lookback_s: float = 300.0
    auto_labels: bool = True
    auto_labels_train: bool = False
    answer_drop: float = 0.10
    answer_rate_min_prompts: int = 3
    symptom_questions: bool = True
    shadow_gate_preset: str = ""  # Team 3, Dec 31: a stricter live preset can run a looser one silently
    symptoms_in_evening: bool = True  # Team 1 day 5: after a live panic tap, offer the pacer, ask symptoms later


@dataclass(frozen=True)
class AdaptiveConfig:
    """Pan-Tompkins ideas for the gate (Teams 1 and 3, Dec 31; proposed, untested). See adaptive.py."""

    enabled: bool = True
    weight: float = 0.125
    position: float = 0.25
    min_confirmed: int = 5
    min_rise_bpm: float = 8.0
    min_sd: float = 2.0
    max_rise_bpm: float = 40.0
    lookback_s: float = 3600.0
    lookback_z: float = 1.0
    lookback_gap_s: float = 120.0
    searchback_s: float = 1800.0
    report_after: int = 5
    works_share: float = 0.5
    gate_match_before_s: float = 600.0
    # Team 1 day 5 and Team 3 14.5 (Dec 31): which labels move the levels, and how much
    weight_live: float = 0.125  # a live tap
    weight_evening: float = 0.0625  # an evening answer
    max_delay_h: float = 36.0
    panic_min_symptoms: int = 4
    slow_building_counts: bool = True  # Team 1 and Team 3 (Jan 1): a full-symptom episode without a fast build-up is confirmed
    slow_building_weight: str = "same"  # "same" as a fast episode (Team 3) or "evening" (Team 1: 1/16)
    one_move_per_day: bool = True
    ordinary_from_auto: bool = False  # Team 1 counts passive context; Team 3 Dec 31 said wearer labels only
    episode_merge_s: float = 1800.0
    match_tolerance_s: float = 300.0
    min_answer_s: float = 1.0  # faster answers are low-confidence and move nothing


@dataclass(frozen=True)
class PulseQualityConfig:
    """Team 2's motion-aware pulse quality check (sensing doc section 16, Dec 31; starting values).

    The SNR check failed because walking and arm swing are as rhythmic as a pulse. Each
    10 s part gets one quality record from three steps: how much each beat looks like the
    person's own recent pulses (two-pass template), whether the beat-interval heart rate and
    the spectral heart rate agree, and the accelerometer as context only (motion level and
    rhythm lock; it never judges quality alone). See dsp/pulse_quality.py.
    """

    enabled: bool = True  # write the records (cheap); use_for_grade decides whether they set the grade
    use_for_grade: bool = False  # off until tuned on PPG-DaLiA (Team 2 test plan)
    poor_below: float = 0.80
    good_at: float = 0.92
    template_beats: int = 120
    template_pass2_min_corr: float = 0.80
    template_points: int = 32
    template_pre_frac: float = 0.3
    template_post_frac: float = 0.6
    min_beats_per_part: int = 4
    agree_bpm: float = 8.0
    agree_frac: float = 0.10
    minute_min_pass: int = 5  # of the minute's six 10 s parts (Team 3 14.3)
    # Team 2 sensing doc 17.1 (Jan 1): PR 8 check
    cold_start_cap: bool = True  # no good grade until a template is learned from still parts
    cold_start_min_beats: int = 60  # Team 2 17.3 item 6 (Jan 2): 60 beats (was 30, one still minute)
    cold_start_min_parts: int = 3  # ... from at least 3 separate 10 s still parts (each part counted once)
    cold_start_moving: str = "poor"  # Team 2 17.3 item 2: before a template, a part that isn't still is poor ("fair": PR 9)
    hold_offers_until_learned: bool = True  # Team 3 15.6: no gentle offer in the cold start either
    motion_cap: bool = True  # a part that is not still is fair at most
    good_agree_bpm: float = 5.0  # good needs the two estimates within 5 bpm
    rhythm_lock_both_rates: bool = True  # test the beat rate and the spectral rate, against x0.5, x1, x2
    rhythm_lock_share_rule: str = "peak_over_all"  # or "peak_over_band" (the spec); tune on PPG-DaLiA
    rhythm_lock_band_share: float = 0.30  # share needed with "peak_over_band"
    contact_check: bool = True  # clipping or a pulse far below the usual size is poor
    clip_frac: float = 0.05  # share of a part's raw samples at its extremes that counts as clipped
    low_amplitude_frac: float = 0.25  # Team 2 17.3 item 4: pulse size below 25% of the usual is poor (was 20%)
    usual_size_span_s: float = 86400.0  # Team 2 17.3 item 4: usual size = median over the last 24 h (was ~10 min)
    usual_size_from: str = "good"  # still parts graded "good" (Team 2 17.3) or "passing" (PR 9: good or fair)
    usual_size_min_parts: int = 6  # parts needed before the size check runs
    hrv_needs_good_s: float = 60.0  # with use_for_grade on: HRV only from runs of good parts this long


@dataclass(frozen=True)
class ShapeConfig:
    """Team 3's rise-slope and two-signal rules (Team 3 doc sections 14, 14.2, 14.3; starting values).

    They run only after the gate opens and the two checks pass, and only ever hold back a
    gentle offer (Level 1); they never touch the safety path. Off by default until the
    public-data round (R1-R6) has been run. See shape_rules.py.
    """

    rise_slope: bool = False
    pre_len_s: float = 600.0
    pre_gap_s: float = 2400.0  # must be >= personal_cap_s (Team 3 14.2 fix)
    pre_min_good_minutes: int = 6
    low_frac: float = 0.2
    high_frac: float = 0.7
    fast_rise_s: float = 600.0  # Team 3 also asks for 300 and 900 on replay
    late_jump_s: float = 180.0
    late_jump_frac: float = 0.5
    late_jump_median_s: float = 120.0  # Team 3 M5: median of the last 2 min vs the 2 min ending 3 min earlier
    # Team 3 16.2 N1: "median" reads both crossings on a running median of crossing_median_s;
    # "last_below" is PR 9's (Team 3 M1) and "first_above" PR 8's
    t20_rule: str = "median"
    crossing_median_s: float = 180.0
    plateau_rise_bpm: float = 5.0  # Team 3 15.2: a smaller rise takes the slow-rise path
    drift_stat: str = "median"  # Team 3 M2; "mean" is PR 8's
    slow_extra_bpm: float = 5.0
    drift_s: float = 7200.0
    drift_max_above_rest_bpm: float = 6.0
    drift_ends_at_pre_level: bool = True
    drift_min_good_minutes: int = 60
    personal_after_days: int = 3
    personal_factor: float = 1.5
    personal_cap_s: float = 2400.0
    no_pre_level: str = "slow_path"  # "slow_path" (extra margin or evening list), "evening" or "allow"
    two_signal: bool = False  # Part A
    min_agree_share: float = 0.8
    eda_mode: str = "off"  # Part B: "off", "veto" or "require"
    eda_min_good_share: float = 0.8
    eda_rise_frac: float = 0.10  # require: level up at least 10% on the pre-level stretch, or more responses
    eda_min_level_us: float = 0.05  # quality: a level above this
    eda_clip_us: float = 60.0  # quality: readings at or above this count as clipped (developer placeholder)
    eda_flat_run_minutes: int = 5  # quality: this many identical minutes in a row is a stuck sensor
    keep_s: float = 11400.0


@dataclass(frozen=True)
class PersonalizeConfig:
    """Team 1, Phase B day 3: personalize in three steps.

    1. Personal baseline (baseline.py), from day one.
    2. A personal model of all labelled arousal, once about 10 labelled events exist.
       It is used only when it beats the generic rules on this person's own held-out labels.
    3. Panic weighting later, once enough sudden-fear labels exist.
    Optional: learn feature scaling from the person's unlabelled wear first.
    """

    enabled: bool = True
    min_labelled_events: int = 10
    holdout_frac: float = 0.3
    min_holdout: int = 3
    min_gain: float = 0.05
    panic_weighting_after: int = 20
    panic_weight: float = 2.0
    pretrain_on_unlabelled: bool = False
    min_unlabelled: int = 500


@dataclass(frozen=True)
class Config:
    signal: SignalConfig = field(default_factory=SignalConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    escalation: EscalationConfig = field(default_factory=EscalationConfig)
    two_check: TwoCheckConfig = field(default_factory=TwoCheckConfig)
    personalize: PersonalizeConfig = field(default_factory=PersonalizeConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)
    pulse_quality: PulseQualityConfig = field(default_factory=PulseQualityConfig)
    shape: ShapeConfig = field(default_factory=ShapeConfig)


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
    "quality.ibi_min_ms": ("team-default", "Team 2 sensing doc section 12: accept intervals 0.27-2.0 s (30-220 bpm); was 300 ms in v0.1"),
    "quality.ibi_max_ms": ("team-default", T3 + " 6.1 beat quality"),
    "quality.neighbour_max_dev": ("needs-review", "Team 2 sensing doc section 12: a person-specific share starting near 30%, not a fixed 20% (Karlsson 2012); was 0.20 in v0.1"),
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
    "safety.not_settling_s": ("needs-review", "Feasibility Report: gentle advice at 10 min (Marshall-Berenz 2011: 58.5% of attacks under 10 min)"),
    "safety.irregular_window_s": ("needs-review", "Feasibility Report: irregular readings for at least 30 min at rest, outside pacer sessions (Team 1 Day 4; Lubitz 2022). Replaces the unsourced 2 min"),
    "safety.irregular_beat_frac": ("needs-review", "Developer guess: share of timing-only rejects that makes one 60 s reading count as irregular. Replaces the unsourced 10% rule"),
    "safety.sustained_load_weeks": ("needs-review", T3 + " 6.7 month-long load; Faresjo 2020 is group-level only"),
    "safety.sustained_load_frac": ("needs-review", "Developer guess for 'flagged-arousal time stays high'"),
    # action
    "action.pacer_inhale_s": ("published", "You et al. 2021 (6 breaths/min); Team 3 6.5"),
    "action.pacer_exhale_s": ("published", "You et al. 2021; Team 3 6.5"),
    "action.pacer_min_minutes": ("team-default", T3 + " 6.5 (at least 5 min)"),
    "action.pacer_mode": ("needs-review", "Team 3 open question to Team 1: start near current rate and slow down? PIV pacer personalised 5-9 breaths/min (Miri 2020). 'ramp' = Team 2 breathing cue v0.1 (Phase B day 4, Dec 30, lab only)"),
    "action.pacer_target_bpm": ("published", "You et al. 2021"),
    "action.pacer_pulse_frac_of_resting_hr": ("needs-review", "Team 1, Phase B day 3 (Dec 29): pacer pulse about 20% below resting heart rate (slow haptic heartbeat, Costa et al. 2016 and 2019)"),
    "action.cue_monitor": ("needs-review", "Team 1, Phase B day 3 (Dec 29): monitor arousal while the cue runs; stop or switch it if arousal rises (relaxation-induced anxiety in about 15-53%)"),
    "action.cue_monitor_grace_s": ("developer", "Developer guess: no stop in the cue's first minute, while heart rate settles into the pace"),
    "action.cue_monitor_rise_bpm": ("developer", "Developer guess: heart rate this far above its level at the cue's start counts as rising"),
    "action.cue_monitor_hold_s": ("developer", "Developer guess: the rise must hold this long before the cue stops"),
    "action.recovery_log_s": ("team-default", "Team 1, Phase B day 3 (Dec 29): log heart rate, HRV and motion every minute for 30 min after the cue"),
    "action.recovery_reading_s": ("team-default", "Team 1, Phase B day 3 (Dec 29): one recovery reading a minute"),
    "action.recovery_taps_at_s": ("team-default", "Team 1, Phase B day 3 (Dec 29): taps at cue end and at 10 min"),
    "action.pacer_step_bpm_per_min": ("developer", "Developer guess for step_down mode"),
    "signal.tremor_band_hz": ("needs-review", "Team 2 sensing doc section 12 (Phase B day 2): 3-8 Hz trembling flag. Team 3 6.1 wrote 4-12 Hz; the two teams to agree"),
    "signal.arm_swing_band_hz": ("team-default", "Team 3 6.1: walking is a slow regular swing of about 1-3 Hz"),
    "signal.tremor_min_share": ("developer", "Developer guess: share of movement power in the trembling band before a window is called trembling; tune on lab data with a known tremor"),
    "signal.arm_swing_max_share": ("developer", "Developer guess: a trembling window must have little arm-swing power, or it is movement"),
    "signal.grade_window_s": ("team-default", "Team 2 sensing doc section 12 (Phase B day 2): grade every 10 s window"),
    "signal.grade_fair_motion_sd_g": ("device", "Team 2 sensing doc section 12 (Phase B day 2): above a set movement level a window is fair at best; set from PPG-DaLiA sitting vs stairs"),
    "signal.rhythm_lock_band_hz": ("team-default", "Team 2 sensing doc section 12 (Phase B day 2): arm rhythm in the heart-rate range 0.5-3.5 Hz (Bent 2020)"),
    "signal.rhythm_lock_min_share": ("developer", "Developer guess: how dominant the arm rhythm must be before the lock check applies"),
    "signal.rhythm_lock_tol_bpm": ("developer", "Developer guess: pulse estimate within this many bpm of the arm rhythm or its double counts as locked"),
    "signal.grade_poor_marked_frac": ("team-default", "Team 2 sensing doc section 12 (Phase B day 2): more than about 1 in 10 beats marked -> poor"),
    "signal.grade_min_clean_s": ("team-default", "Team 2 sensing doc section 12 (Phase B day 2): heart rate needs at least 5 s of clean beats"),
    "signal.grade_min_template_corr": ("team-default", "Team 2 sensing doc section 12 (Phase B day 2): pulses below 0.5 quality rejected (TU/e 2017 abstract, not peer reviewed)"),
    "signal.grade_min_usable_subwindows": ("developer", "Developer guess: a 60 s window reports heart rate only if at least 3 of its six 10 s parts are fair or good"),
    "baseline.refresh_every_days": ("team-default", "Team 3 11.2 and 12.3: 28-day median updated each night"),
    "baseline.min_nights_before_alerts": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: no gentle offers until 7 nights and 7 days (Alavi 2022)"),
    "baseline.drift_pause_days": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: when the drift check fires, pause offers and relearn for 7 days"),
    "baseline.exclude_after_exercise_s": ("team-default", "Team 3 6.4: HR only, no HRV, for about 90 min after exercise; also kept out of the baseline"),
    "baseline.exclude_around_episode_s": ("developer", "Developer guess: calm windows within 30 min of a flagged episode stay out of the baseline (Team 3 12.3: flagged episodes left out)"),
    "baseline.hrv_avg_days": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: lnRMSSD 7-day rolling average (AIS guide, Plews)"),
    "baseline.hrv_min_good_nights": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: valid only with at least 3 good nights in 7"),
    "baseline.hrv_typical_days": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: compared with a 60-day typical value"),
    "baseline.hrv_change_cv_mult": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: change counts beyond 0.5 x the person's 60-day CV"),
    "baseline.reference_days": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: fixed reference from the first month"),
    "baseline.slow_rise_bpm": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3: a 3 bpm rise held for 2 weeks gives a weekly note, not an alert (Alavi 2022: daily 3 bpm too noisy)"),
    "baseline.slow_rise_weeks": ("team-default", "Team 3 doc section 12 (Phase B day 2) 12.3"),
    "detector.l2_hrv_alone_corroborates": ("developer", "Team 1 Phase B day 2 ranks HRV weakest with a disputed direction, so an HRV change alone does not confirm Level 2; needs Team 1 review"),
    "detector.hrv_direction_free": ("team-default", "Team 1 doc, Phase B day 2: don't hard-code an HRV direction; use HRV only as deviation from the person's baseline"),
    "detector.calm_context_weight": ("needs-review", "Team 1 doc, Phase B day 2: weight up a surge at rest, while relaxing and in the first third of sleep; the weight is a developer guess"),
    "detector.early_night_share": ("team-default", "Team 1 doc, Phase B day 2: most night attacks in the first third of the night (Nakamura 2013)"),
    "detector.cp_minute_s": ("team-default", "Team 1 doc, Phase B day 2: work at minute resolution (Meuret 2011)"),
    "detector.cp_drift_z": ("developer", "Developer guess: CUSUM allowance in z units"),
    "detector.cp_threshold_z": ("developer", "Developer guess: CUSUM alarm level in z units; report-only in v0.2"),
    "detector.trembling_peak_needs_next_minute": ("team-default", "Team 2 sensing doc section 12 (Phase B day 2): don't trust a peak HR from trembling windows unless the next minute agrees"),
    "detector.confidence_slope": ("developer", "Developer choice: logistic slope turning the stress score into the 0-1 confidence that goes with 'unexplained arousal'"),
    "safety.not_settling_firm_s": ("needs-review", "Feasibility Report safety table: firmer advice at about 30 min (Marshall-Berenz 2011: 4.9% of attacks last 30-60 min)"),
    "safety.sustained_hr_bpm": ("needs-review", "Feasibility Report: 120 bpm while still for 10 min, an advice step, not an emergency (Apple high heart rate alert)"),
    "safety.sustained_hr_s": ("needs-review", "Feasibility Report: 10 minutes"),
    "safety.sustained_share_above": ("needs-review", "developer choice: 90% of rated windows at or above the rate count as 'for 10 minutes', so one noisy reading does not cancel the advice"),
    "safety.sustained_min_cover": ("needs-review", "Developer guess: share of the 10 min that must have a heart-rate reading (Team 3 T7: rules must still fire with lost windows)"),
    "safety.jump_bpm": ("needs-review", "Feasibility Report: sudden step to a high steady rate (PSVT); a cardiologist to set the numbers"),
    "safety.jump_within_s": ("needs-review", "Feasibility Report: within a few beats; 60 s is the shortest step the 60 s windows can see"),
    "safety.jump_min_bpm": ("needs-review", "Feasibility Report: PSVT runs at 120-230 bpm (Johns Hopkins); cardiologist to set"),
    "safety.jump_max_ibi_cv": ("needs-review", "Developer guess for 'very steady rate'; cardiologist to set"),
    "safety.irregular_min_readings": ("needs-review", "Feasibility Report: repeated readings over at least 30 min (Lubitz 2022; Perez 2019 repeated readings 84% vs 71% for one)"),
    "safety.irregular_reading_share": ("needs-review", "Developer guess: share of 60 s readings that must look irregular across the 30 min"),
    "safety.trembling_confirm_s": ("needs-review", "Team 2 sensing doc section 12 (Phase B day 2): a peak heart rate from a trembling window counts only if the next minute agrees"),
    "safety.weak_pulse_drop": ("needs-review", "Team 3 6.1: log a sudden fall in accepted beats while still, never treat it as normal; size is a developer guess"),
    "safety.weak_pulse_floor": ("needs-review", "Developer guess, as above"),
    "action.vibration_strength": ("needs-review", "Team 1, Phase B day 4 (Dec 30): vibration strength the wearer can change; 0.6 of the motor's range is a developer guess for Team 2"),
    "action.vibration_strength_min": ("developer", "Developer guess: lowest strength the wearer can pick, so a cue is still felt; the cue can be switched off separately"),
    "action.vibration_strength_max": ("device", "Top of the motor's range"),
    "action.wearer_pacer_button": ("team-default", "Team 3, Phase B day 4 (Dec 30): an always-on one-tap start pacer in both presets; a wearer's start is never counted as an offer"),
    "action.pacer_start_below_frac": ("team-default", "Team 2, Phase B day 4 (Dec 30), sensing doc section 14: breathing cue v0.1 starts about 30% below the current breathing rate"),
    "action.pacer_start_default_bpm": ("team-default", "Team 2, Phase B day 4 (Dec 30), sensing doc section 14: start at 10 breaths a minute when the current rate is unknown"),
    "action.pacer_start_max_bpm": ("developer", "Developer guess: never start faster than 20 a minute (as step_down mode)"),
    "action.pacer_floor_bpm": ("team-default", "Team 2, Phase B day 4 (Dec 30), sensing doc section 14: never below 5.5 breaths a minute"),
    "action.pacer_turn_gap_ms": ("team-default", "Team 2, Phase B day 4 (Dec 30), sensing doc section 14: 300 ms gap at each turn between inhale and exhale"),
    "action.pacer_motor": ("device", "Team 2, Phase B day 4 (Dec 30), sensing doc section 14: LRA motor with a DRV2605L driver in streaming mode, for smooth ramps"),
    "action.pause_pulse_scoring_during_cue": ("needs-review", "Team 2, Phase B day 4 (Dec 30), sensing doc section 14: pause pulse scoring while the motor runs. Off by default here because it also blinds the cue monitor's heart-rate check (Team 1 day 3); Teams 1 and 2 to decide"),
    "action.max_gentle_offers_per_week": ("needs-review", "Team 3 11.3 and 12.4: at most one gentle offer a week (disputed: Sense2Stop used one a day); Team 1 and the PI decide; None turns the cap off for testing"),
    "action.panic_history_pacer_mode": ("team-default", "Team 3 6.5: step-down pacer by default for people with a panic disorder history"),
    "action.panic_history_level1_silent": ("team-default", "Team 3 6.5: silent Level 1 by default for people with a panic disorder history (Ehlers 1988)"),
    "escalation.session_s": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): pacer session length before the check-in; from the pacer settings (5 min)"),
    "escalation.prompt_timeout_s": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): placeholder wait for an answer to each prompt"),
    "escalation.prompts_before_no_answer": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): 'did not answer two prompts'"),
    "escalation.settle_toward_baseline_frac": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): settled = says yes, backed by HR moving back toward baseline (Team 2); share of the rise that must be gone is a developer guess"),
    "escalation.hard_sign_hr_bpm": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): hard sign, at least 150 bpm at rest (Team 1)"),
    "escalation.still_before_countdown_s": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): about a minute without movement (Apple fall detection waits about a minute)"),
    "escalation.countdown_s": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): loud 30 s countdown with a cancel button"),
    "escalation.auto_call": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): legal question (Illinois bans automatic dialers with no two-way talk); the parts list says apps cannot call 9-1-1 themselves. Off by default"),
    "escalation.message_contact_on_no_answer": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): without a hard sign, message the trusted contact and keep prompting; needs the wearer's consent at setup"),
    "escalation.check_in_only_awake": ("needs-review", "Feasibility Report, proposed emergency step (Team 3 design with Teams 1 and 2): the check-in runs only while awake and while HR is still high (Team 3 assumption)"),
    "escalation.settle_rule": ("needs-review", "Team 1, Phase B day 3 (Dec 29): settled check = the person's tap first, then heart rate trending toward their baseline; heart rate need not be back within 10 min"),
    "escalation.settle_trend_window_s": ("needs-review", "Developer guess: the trend is the slope of heart rate over the last 5 minutes"),
    "escalation.settle_max_slope_bpm_per_min": ("needs-review", "Developer guess: flat or falling counts as trending toward baseline"),
    "escalation.responsive_timeout_s": ("needs-review", "Team 1, Phase B day 6 (Jan 1), no-calm step: wait for each responsiveness try; the second try is one stronger vibration with sound (Team 3 doc section 15.7 (Jan 1, agreed with Teams 1 and 2)); placeholder"),
    "escalation.movement_counts_as_response": ("needs-review", "Team 1, Phase B day 6 (Jan 1), no-calm step and Team 3 R6: any tap or purposeful movement is a response and cancels the countdown"),
    "escalation.extra_rounds_max": ("needs-review", "Team 1, Phase B day 6 (Jan 1), no-calm step: at most one extra breathing round on the not-yet path"),
    "escalation.offer_crisis_line": ("needs-review", "Team 1, Phase B day 6 (Jan 1), no-calm step: optional 'talk to someone now (call or text 988)' screen; US only, a clinician should confirm"),
    "escalation.crisis_line": ("needs-review", "Team 1, Phase B day 6 (Jan 1), no-calm step: US 988 Suicide and Crisis Lifeline (call or text); other countries need their own number"),
    "escalation.low_hr_bpm": ("needs-review", "Team 1, Phase B day 6 (Jan 1), no-calm step: low hard sign, under about 40 bpm; a cardiologist sets the number"),
    "escalation.low_hr_below_rest_bpm": ("needs-review", "Team 3 doc section 15.7 (Jan 1, agreed with Teams 1 and 2): and more than 20 bpm under the person's own time-of-day resting median"),
    "escalation.low_hr_hold_s": ("needs-review", "Team 3 doc section 15.7 (Jan 1, agreed with Teams 1 and 2): low heart rate held at least 1 minute, both estimates agreeing, awake"),
    "escalation.pulse_lost_good_before_s": ("needs-review", "Team 3 doc section 15.7 (Jan 1, agreed with Teams 1 and 2): a lost pulse counts only with a good signal just before the loss; developer guess for 'just before'"),
    "escalation.sudden_fall_bpm": ("needs-review", "Team 3 doc section 15.7 (Jan 1), amended in 16.3 (Jan 2): a fall of at least 30 bpm within 2 minutes, one of four conditions. Team 1 had not reviewed the Jan 1 rule before Jan 2; their day 7 check asked that it count only when the rate ends below resting, and Team 3 amended it along that line. A cardiologist sets the numbers"),
    "escalation.sudden_fall_below_rest_bpm": ("needs-review", "Team 3 doc section 16.3 (Jan 2), placeholder for a cardiologist: the fall must end at least 10 bpm under the wearer's own resting level; in 149 tilt-table faints the rate fell a median 65 bpm to a median low of 35 (Team 3 ref 68)"),
    "escalation.sudden_fall_agree_s": ("needs-review", "Team 3 doc section 16.3 (Jan 2), placeholder for a cardiologist: both estimates agree on the new rate for at least 30 s (guards partly against a halved-rate error)"),
    "escalation.sudden_fall_awake_only": ("needs-review", "Team 3 doc section 16.3 (Jan 2): the fall counts only while the wearer is awake (asleep means asleep_min_s of sleep-like stillness, Team 1 day 7)"),
    "escalation.hard_signs_while_asleep": ("needs-review", "Team 1 review, Phase B day 7 (Jan 2): a faint can look like sleep, so hard signs stay on while asleep"),
    "escalation.crisis_line_countries": ("needs-review", "Team 1 review, Phase B day 7 (Jan 2): 988 reaches the US and Canada only; whether to offer it is bennu's choice"),
    "escalation.response_kinds": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2, starting numbers to test): a touch, a prompted double wrist twist, or 30 s of steady walking once no hard sign holds; other movement never counts (limb jerks in fainting, Lempert 1994)"),
    "escalation.movement_counts_as_response": ("needs-review", "PR 9 rule (any movement counts), off since Team 1 and Team 2's day 7 check (Jan 2)"),
    "escalation.twist_min_deg": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2): a wrist turn is at least 60 degrees, starting number to test"),
    "escalation.twist_within_s": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2): two to four alternating turns within 3 s"),
    "escalation.twist_steady_s": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2, proposal until bench-tested with volunteers): wrist steady 1 s before and after the twist"),
    "escalation.twist_steady_deg": ("needs-review", "Developer placeholder for Team 2's 'steady' (Jan 2): roll range within 10 degrees"),
    "escalation.twist_min_turn_s": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2, proposal): each turn at least 0.15 s; faint jerks last under 0.1 s each"),
    "escalation.twist_turns_min": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2, proposal): two to four turns count"),
    "escalation.twist_turns_max": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2, proposal): two to four turns count"),
    "escalation.tremor_max_hz": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2, proposal): steady repeats faster than 3 a second are logged as tremor and never count"),
    "escalation.walk_span_s": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2): steady walking for 30 s"),
    "escalation.walk_min_steps": ("needs-review", "Team 2 sensing doc 17.3 (Jan 2): about 40 even steps in 30 s"),
    "escalation.walk_max_cv": ("needs-review", "developers' reading of 'even steps' (Jan 2): step gaps vary by at most 25%; for Team 2 to set"),
    "escalation.sudden_fall_window_s": ("needs-review", "Team 3 doc section 15.7 (Jan 1, agreed with Teams 1 and 2): within 2 minutes"),
    "escalation.asleep_min_s": ("needs-review", "Team 3 doc section 15.7 (Jan 1, agreed with Teams 1 and 2): 'asleep' needs at least 5 minutes of sleep-like stillness"),
    "escalation.recheck_s": ("needs-review", "Team 3 doc section 15.7 (Jan 1, agreed with Teams 1 and 2): with no answer and no hard sign, check again every 5 minutes; no call"),
    "escalation.raised_above_rest_bpm": ("needs-review", "Developer guess: heart rate within 10 bpm of the person's resting level counts as easing for the contact rule"),
    "escalation.hr_state_window_s": ("needs-review", "Developer guess: raised or easing is read from the median heart rate of the last 2 minutes, so one noisy window does not decide"),
    "escalation.easing_slope_bpm_per_min": ("needs-review", "Developer guess: a fall faster than 0.5 bpm per minute over the trend window counts as easing"),
    "labels.evening_check": ("needs-review", "Team 1, Phase B day 4 (Dec 30, proposed): one daily prompt with a tap for each of the day's top unexplained surges; no vibration, not counted toward the false-alarm limit"),
    "labels.evening_hour": ("developer", "Developer guess: 8 PM local; Team 1 to set or let the wearer choose"),
    "labels.evening_top_n": ("needs-review", "Team 1, Phase B day 4 (Dec 30, proposed): the day's top 2 to 3 unexplained surges"),
    "labels.surge_hr_z": ("developer", "Developer guess: a surge for the evening check is heart rate at least 2 SD above baseline (the v0.2 gate level), so surges are found whichever gate preset runs"),
    "labels.surge_min_s": ("developer", "Developer guess: a surge lasts at least 1 min"),
    "labels.surge_motion_lookback_s": ("developer", "Developer guess: movement in the 5 min before or during a surge explains it"),
    "labels.auto_labels": ("needs-review", "Team 1, Phase B day 4 (Dec 30, proposed): movement-explained surges are labelled 'body' and sleep surges are marked as sleep, automatically"),
    "labels.auto_labels_train": ("developer", "Developer choice: automatic labels are kept but do not train the personal model or count toward its 10 labels until Team 1 says so"),
    "labels.answer_drop": ("needs-review", "Team 1, Phase B day 4 (Dec 30, proposed): if a wearer's answers drop by more than about 10% in a week, switch the evening check to every other day; read here as 10 percentage points, week on week"),
    "labels.answer_rate_min_prompts": ("developer", "Developer guess: a week needs at least 3 evening checks before its answer rate is compared"),
    "signal.grade_min_snr_db": ('team-default', 'Team 2 sensing doc 17.1 item 5 (Jan 1): signal-to-noise is logged only and never lowers a grade (None), since PR 7 showed it does not separate good from bad; -3 dB was the PR 7 placeholder'),
    "signal.beat_lockout_ms": ('published', 'Pan & Tompkins 1985: 200 ms refractory; Team 2, Pan-Tompkins study (Dec 31, sensing doc section 15, proposed): 273 ms for wrist pulses (220 bpm ceiling)'),
    "signal.second_hump_reject": ('team-default', 'Team 2, Pan-Tompkins study (Dec 31, sensing doc section 15, proposed): reject the second hump of one pulse (Pan-Tompkins T-wave check, carried to PPG)'),
    "signal.second_hump_window_ms": ('published', 'Pan & Tompkins 1985: T-wave check within 360 ms of the last beat'),
    "signal.second_hump_max_gap_frac": ('developer', 'Developer guess: a second hump comes sooner than 0.7 of the usual beat gap'),
    "signal.second_hump_amp_frac": ('published', "Pan & Tompkins 1985: a candidate under half the previous peak's slope is a T wave; carried to amplitude"),
    "signal.second_look": ('team-default', 'Team 2, Pan-Tompkins study (Dec 31, sensing doc section 15, proposed): look again for a missed beat, only when the motion sensor is quiet; recovered beats count for heart rate, not HRV'),
    "signal.second_look_gap_frac": ('published', 'Pan & Tompkins 1985: search back when no beat comes in 166% of the average gap'),
    "signal.second_look_amp_frac": ('published', 'Pan & Tompkins 1985: search back at half the threshold'),
    "quality.rr_band": ('published', 'Pan & Tompkins 1985: beat gaps outside 92-116% of the running average are irregular; Team 1, Pan-Tompkins study (Dec 31, proposed)'),
    "quality.rr_avg_n": ('published', 'Pan & Tompkins 1985: running average of the last 8 beat gaps'),
    "quality.hrv_drop_rr_irregular": ('needs-review', 'Team 1, Pan-Tompkins study (Dec 31, proposed): drop irregular beat gaps before HRV; on synthetic data the band flags a third of gaps at 130 bpm, so this may bias RMSSD'),
    "baseline.exclude_flagged_surges": ('team-default', 'Team 1, Pan-Tompkins study (Dec 31, proposed): flagged surges never feed the resting baseline'),
    "safety.irregular_measure": ('needs-review', 'Team 1, Pan-Tompkins study (Dec 31, proposed): irregular rhythm from the 92-116% band, or the day-2 neighbour test (default, because the band is tight)'),
    "action.offer_lockout_s": ('needs-review', 'Team 1, Pan-Tompkins study (Dec 31, proposed): one offer per episode, 30-min same-episode lockout (Pan-Tompkins refractory period carried to episodes)'),
    "labels.shadow_gate_preset": ('team-default', 'Team 3, Pan-Tompkins study (Dec 31, Team 3 doc section 13, proposed): the daily preset runs silently and lists possible episodes for the evening check'),
    "adaptive.enabled": ('needs-review', 'Team 1, Pan-Tompkins study (Dec 31, proposed): two running levels per person with the threshold between them'),
    "adaptive.weight": ('published', 'Pan & Tompkins 1985: running levels move 1/8 toward each new peak; Team 1, Pan-Tompkins study (Dec 31, proposed)'),
    "adaptive.position": ('team-default', 'Team 1, Pan-Tompkins study (Dec 31, proposed): the preset sets where the threshold sits between ordinary surges and confirmed episodes (Pan & Tompkins 1985 used 0.25)'),
    "adaptive.min_confirmed": ('team-default', 'Team 3, Pan-Tompkins study (Dec 31, Team 3 doc section 13, proposed): after 5-10 confirmed episodes'),
    "adaptive.min_rise_bpm": ('developer', 'Developer guess: the per-person threshold never drops under 8 bpm above resting'),
    "adaptive.min_sd": ('needs-review', 'Team 1, Pan-Tompkins study (Dec 31, proposed): cap the threshold with the stable 28-day baseline; 2 SD is a developer placeholder'),
    "adaptive.max_rise_bpm": ('developer', 'Developer guess: the per-person threshold never rises over 40 bpm above resting'),
    "adaptive.lookback_s": ('team-default', 'Team 3, Pan-Tompkins study (Dec 31, Team 3 doc section 13, proposed): look back 60 min when the wearer taps the pacer or reports an episode'),
    "adaptive.lookback_z": ('team-default', 'Team 3, Pan-Tompkins study (Dec 31, Team 3 doc section 13, proposed): the look-back uses a lower threshold; z 1.0 is a developer placeholder'),
    "adaptive.lookback_gap_s": ('developer', 'Developer guess: a rise stays one stretch across gaps up to 2 min'),
    "adaptive.searchback_s": ('team-default', 'Team 1, Pan-Tompkins study (Dec 31, proposed): a reported panic with no offer keeps the biggest near-miss of the prior 30 min'),
    "adaptive.report_after": ('team-default', 'Team 3, Pan-Tompkins study (Dec 31, Team 3 doc section 13, proposed): 5-10 confirmed episodes show whether the heart-rate gate works for the person'),
    "adaptive.works_share": ('developer', 'Developer guess: the gate works for the person if it opened for at least half their confirmed episodes'),
    "adaptive.gate_match_before_s": ('developer', 'Developer guess: a gate opening up to 10 min before the label counts for that episode'),
    "labels.symptom_questions": ("needs-review", "Team 1, Phase B day 4 (Dec 30, proposed): three skippable symptom questions, only after a sudden-fear tap"),
    "personalize.enabled": ("needs-review", "Team 1, Phase B day 3 (Dec 29): personalize in three steps (baseline, personal model of all labelled arousal, panic weighting later)"),
    "personalize.min_labelled_events": ("team-default", "Team 1, Phase B day 3 (Dec 29): personal model after about 10 labelled events (personal model with about 10 windows beat generic, 61.6 vs 42.5%)"),
    "personalize.holdout_frac": ("developer", "Developer choice: the newest 30% of labels are held out to compare personal and generic"),
    "personalize.min_holdout": ("developer", "Developer guess: at least 3 held-out labels before any switch"),
    "personalize.min_gain": ("developer", "Developer guess: personal must beat generic by this much balanced accuracy on held-out labels"),
    "personalize.panic_weighting_after": ("needs-review", "Team 1, Phase B day 3 (Dec 29): panic weighting comes later; 20 sudden-fear labels is a developer guess (13 attacks in 1,960 h, Meuret 2011)"),
    "personalize.panic_weight": ("developer", "Developer guess: weight of a sudden-fear label once panic weighting starts"),
    "personalize.pretrain_on_unlabelled": ("needs-review", "Team 1, Phase B day 3 (Dec 29): optional pre-training on each person's unlabelled wear; here only feature scaling learned from it"),
    "personalize.min_unlabelled": ("developer", "Developer guess: unlabelled windows needed before their scaling is used"),
    "two_check.enabled": ("needs-review", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): offer the pacer only when the short and long comparisons agree at rest; untested, so the teams decide whether it stays on"),
    "two_check.gate_hr_z": ("needs-review", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): cheap gate = raised heart rate at rest; how raised is a developer guess"),
    "two_check.gate_share": ("developer", "Developer guess: share of the gate stretch's readings that must be raised, so one low reading does not close it"),
    "two_check.gate_min_rise_bpm": ("needs-review", "Team 3, Phase B day 4 (Dec 30, modelled, untested): the gate needs heart rate this many bpm above resting as well as gate_hr_z SD; 20 for the 1-a-week preset, 12 for 1 a day; 0 = off (v0.2)"),
    "two_check.gate_window_s": ("needs-review", "Team 3 day 4: the stretch the gate judges, 10 min (8 of 10 raised) for 1 a week, 5 min (4 of 5) for 1 a day; None = short_window_s (v0.2)"),
    "two_check.gate_no_steps_before_s": ("needs-review", "Team 3 day 4: no steps (walking motion) for 15 min (1 a week) or 10 min (1 a day) before the gate can open; 0 = off (v0.2)"),
    "two_check.gate_needs_awake": ("developer", "Developer choice: an offer during sleep would not be seen; Team 1 to say whether early-night surges should be tested too"),
    "two_check.short_window_s": ("needs-review", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): newest window against the one just before it (Cheng et al. 2019); 5 min is a developer guess"),
    "two_check.reading_s": ("developer", "Developer choice: one heart-rate reading per minute, so overlapping 60 s windows are not counted as separate evidence (Team 3: overlapping windows make false alarms clump)"),
    "two_check.min_readings": ("developer", "Developer guess: fewest minute readings on each side before a comparison runs"),
    "two_check.baseline_lag_days": ("needs-review", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): start the baseline a few days back, as WHOOP did (Miller et al. 2020 used nights 7 to 21 back); 3 days is a developer guess"),
    "two_check.long_test": ("needs-review", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): Kernel Landmarks or a simpler median test; Team 3 day 3 (Dec 29): default is now the baseline's top 1%; the v0.2 rank test and Kernel Landmarks are selectable"),
    "two_check.offers_per_week_for_alpha": ("needs-review", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): alpha = offers allowed a week / tests run a week. 1 a week (Team 3) or 1 a day (apps) is the PI's decision; keep equal to action.max_gentle_offers_per_week"),
    "two_check.assumed_tests_per_week": ("team-default", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): the gate fires about twice a day, 14 tests a week; used until a week of real counts exists"),
    "two_check.alpha_max": ("team-default", "Feasibility Report, Team 3 section on Bennu's adapting-window method (Dec 28, proposed, untested): never looser than the usual 95% (alpha 0.05)"),
    "two_check.retest_s": ("developer", "Developer guess: while the gate stays open, test again at most every 10 min; every test counts toward alpha"),
    "two_check.pass_hold_s": ("developer", "Developer guess: a pass allows an offer for the next 10 min"),
    "two_check.long_percentile": ("needs-review", "Team 3, Phase B day 3 (Dec 29): long check against the baseline's top 1% (99th percentile), not its middle; a binomial tail on how many new readings sit above it"),
    "two_check.reading_spacing": ("needs-review", "Team 3, Phase B day 3 (Dec 29): one-minute heart-rate readings are correlated; space them out or use a test that allows for autocorrelation. Default: effective sample size n(1-r)/(1+r) from the lag-1 autocorrelation"),
    "two_check.reading_spacing_s": ("developer", "Developer guess for 'spaced' mode: one reading every 2 minutes"),
    "two_check.apply_to_level2": ("needs-review", "Developer choice: Level 2 (fast surge, pacer at once) is not held back by the two checks in this draft; Team 3 and Team 1 to decide"),
    "action.level1_silent": ("needs-review", "Team 1: alerts can raise anxiety (Ehlers 1988); should Level 1 default to silent logging?"),
    'pulse_quality.enabled': ('developer', 'Developer choice: write a quality record for every 10 s part'),
    'pulse_quality.use_for_grade': ('needs-review', 'Team 2 sensing doc section 16 (Dec 31, starting value): the records set the grade only after tuning on PPG-DaLiA leave-one-person-out; off in this draft'),
    'pulse_quality.poor_below': ('team-default', 'Team 2 sensing doc section 16 (Dec 31, starting value): a part is poor when its median beat likeness is below 0.80'),
    'pulse_quality.good_at': ('published', 'Moscato et al. 2022 via Team 2: one template-correlation cut-off of 0.922 gave 92.5% accuracy on 24 h Empatica E4 data'),
    'pulse_quality.template_beats': ('developer', "Developer guess: about two minutes of the person's recent good pulses"),
    'pulse_quality.template_pass2_min_corr': ('developer', 'Developer guess: second template pass keeps beats that match the first pass at 0.80 or more'),
    'pulse_quality.template_points': ('developer', 'Developer choice: each beat is resampled to 32 points before comparing'),
    'pulse_quality.template_pre_frac': ('developer', 'Developer choice: beat snippet starts 30% of the beat interval before the peak'),
    'pulse_quality.template_post_frac': ('developer', 'Developer choice: beat snippet ends 60% of the beat interval after the peak'),
    'pulse_quality.min_beats_per_part': ('developer', 'Developer guess: fewer than 4 beats in 10 s is poor (under 24 bpm or lost signal)'),
    'pulse_quality.agree_bpm': ('team-default', 'Team 2 sensing doc section 16 (Dec 31, starting value) and Team 3 Part A: the two heart-rate estimates agree within 8 bpm or 10%'),
    'pulse_quality.agree_frac': ('team-default', 'Team 2 sensing doc section 16 (Dec 31, starting value) and Team 3 Part A: or within 10%'),
    'pulse_quality.minute_min_pass': ('team-default', 'Team 3 doc section 14.3 (Dec 31): a minute agrees when 5 of its 6 ten-second parts pass; fewer is unknown. Replay also runs 4 of 6'),
    'pulse_quality.cold_start_cap': ('team-default', 'Team 2 sensing doc 17.1 item 1 (Jan 1): no good grade, fair at most, until a template has been learned from still parts; the probe found running graded good at cold start'),
    'pulse_quality.cold_start_min_beats': ('needs-review', 'Team 2 sensing doc 17.3 item 6 (Jan 2) proposal, needs review on PPG-DaLiA: 60 beats of still, passing parts (was 30, one still minute)'),
    'pulse_quality.cold_start_min_parts': ('needs-review', 'Team 2 sensing doc 17.3 item 6 (Jan 2) proposal, needs review: the 60 beats come from at least 3 separate 10 s still parts'),
    'pulse_quality.cold_start_moving': ('team-default', 'Team 2 sensing doc 17.3 item 2 (Jan 2): before a template is learned, a part that is not still is poor, not fair'),
    'pulse_quality.hold_offers_until_learned': ('team-default', 'Team 3 doc 15.6 (Jan 1): no gentle offer until a template is learned from still minutes; the safety path is not held'),
    'pulse_quality.motion_cap': ('team-default', 'Team 2 sensing doc 17.1 item 3 and section 16 step 7 (Jan 1): moving means fair at most'),
    'pulse_quality.good_agree_bpm': ('team-default', 'Team 2 sensing doc 17.1 item 6 and section 16 step 5 (Jan 1): good needs the two heart-rate estimates within 5 bpm'),
    'pulse_quality.rhythm_lock_both_rates': ('team-default', 'Team 2 sensing doc 17.1 item 2 (Jan 1): test the beat rate and the pulse spectrum peak against the arm rhythm, twice it and half it'),
    'pulse_quality.rhythm_lock_share_rule': ('needs-review', 'Team 2 sensing doc 17.1 item 2 (Jan 1): PR 8 uses power near the peak over all power from 0.3 Hz (0.4 needed); the spec says 30% of the 0.5 to 3.5 Hz band; pick one and tune on PPG-DaLiA'),
    'pulse_quality.rhythm_lock_band_share': ('team-default', 'Team 2 sensing doc section 16 step 3 (Dec 31): 30% of the 0.5 to 3.5 Hz band power, used with the peak_over_band rule'),
    'pulse_quality.contact_check': ('team-default', 'Team 2 sensing doc 17.1 item 7 and section 16 step 2 (Jan 1): a contact check for clipping and low amplitude'),
    'pulse_quality.clip_frac': ('developer', 'Developer placeholder (Jan 1); Team 2 to set: 5% of raw samples sitting at the part extremes counts as clipped'),
    'pulse_quality.low_amplitude_frac': ('needs-review', "Team 2 sensing doc 17.3 item 4 (Jan 2) proposal, needs review: a pulse under 25% of the person's usual size counts as poor contact (was 20%)"),
    'pulse_quality.usual_size_span_s': ('needs-review', 'Team 2 sensing doc 17.3 item 4 (Jan 2) proposal, needs review: usual size is the median over the last 24 h (spec 16 said 7 days; PR 9 used about 10 min)'),
    'pulse_quality.usual_size_from': ('needs-review', 'Team 2 sensing doc 17.3 item 4 (Jan 2) proposal, needs review: usual size learned from still parts graded good'),
    'pulse_quality.usual_size_min_parts': ('developer', 'Developer placeholder (Jan 2): 6 parts before the size check runs'),
    'pulse_quality.hrv_needs_good_s': ('team-default', 'Team 2 sensing doc 17.1 item 4 and section 16 step 8 (Jan 1): with the new grade on, HRV only from runs of good parts lasting 60 s or more'),
    'shape.rise_slope': ('needs-review', 'Team 3 doc section 14.2 (Dec 31, starting value): off until the public-data round (R1-R6) has run'),
    'shape.pre_len_s': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): a 10-min pre-level'),
    'shape.pre_gap_s': ('team-default', 'Team 3 doc section 14.2 fix (Dec 31, starting value): ends 40 min before the held window, at least the 40-min per-person cap (was 15 min, which read long ramps as fast)'),
    'shape.pre_min_good_minutes': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): the pre-level needs 6 good minutes'),
    'shape.low_frac': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): rise time is from 20% of the rise'),
    'shape.high_frac': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): to 70% of the rise'),
    'shape.fast_rise_s': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): a fast rise takes 10 min or less (also test 5 and 15)'),
    'shape.late_jump_s': ('team-default', 'Team 3 doc section 14.2 (Dec 31, starting value): a late jump is the last 3 minutes'),
    'shape.late_jump_frac': ('team-default', 'Team 3 doc section 14.2 (Dec 31, starting value): rising by half the total rise or more counts as fast'),
    'shape.late_jump_median_s': ('team-default', 'Team 3 doc 15.1 M5 and 15.2 (Jan 1): the median of the last 2 minutes against the median of the 2 minutes ending 3 minutes earlier'),
    'shape.t20_rule': ('team-default', 'Team 3 doc 16.2 N1 (Jan 2): both crossings on a 3-minute running median; the 20% minute is the last at or below 20% before the held window, searched from the start of the pre-level stretch, then the first 70% minute after it. last_below was PR 9 (15.1 M1), first_above PR 8'),
    'shape.crossing_median_s': ('team-default', 'Team 3 doc 16.2 N1 (Jan 2): a 3-minute running median; in their test it cut a 14 bpm rise over 40 min read fast from 91% to 34% with 3 bpm noise'),
    'shape.plateau_rise_bpm': ('team-default', 'Team 3 doc 15.2 (Jan 1, default): a rise under 5 bpm over the pre-level takes the slow-rise path and is logged as plateau'),
    'shape.drift_stat': ('team-default', 'Team 3 doc 15.1 M2 (Jan 1): the drift guard uses the median of the 2 hours, so one burst cannot trip it; mean was PR 8'),
    'shape.eda_rise_frac': ('team-default', 'Team 3 doc section 14 and 15.1 M4 (Jan 1): require = level up at least 10% on the pre-level stretch, or a response rate above it'),
    'shape.eda_min_level_us': ('team-default', 'Team 3 doc section 14 and 15.1 M4 (Jan 1): good skin conductance needs a level above 0.05 uS'),
    'shape.eda_clip_us': ('developer', 'Developer placeholder (Jan 1); Team 2 to set for the sensor: readings at or above 60 uS count as clipped (Team 3 M4 asks for a clipped-stretch test)'),
    'shape.eda_flat_run_minutes': ('developer', 'Developer placeholder (Jan 1); Team 2 to set: 5 identical minutes in a row count as a flat (stuck) stretch (Team 3 M4)'),
    'shape.slow_extra_bpm': ('team-default', 'Team 3 doc section 14.2 (Dec 31, starting value): a slow rise gets a live offer only if it clears the gate by 5 bpm more for the whole window'),
    'shape.drift_s': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): the drift guard looks at 2 h'),
    'shape.drift_ends_at_pre_level': ('team-default', 'Team 3 doc section 14.2 fix (Dec 31): the 2 h drift window ends where the pre-level starts, so it never contains the ramp'),
    'shape.drift_min_good_minutes': ('team-default', 'Team 3 doc section 14.2 fix (Dec 31): with under 60 good minutes in the 2 h the drift guard has no vote and does not block'),
    'shape.drift_max_above_rest_bpm': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): more than 6 bpm above resting over those 2 h goes to the evening list'),
    'shape.personal_after_days': ('team-default', 'Team 3 doc section 14.2 (Dec 31, starting value): after 3 days with a confirmed episode'),
    'shape.personal_factor': ('team-default', 'Team 3 doc section 14.2 (Dec 31, starting value): the fast limit becomes 1.5 times the slowest confirmed rise'),
    'shape.personal_cap_s': ('team-default', 'Team 3 doc section 14.2 (Dec 31, starting value): capped at 40 min'),
    'shape.no_pre_level': ('developer', 'Team 3 doc section 14.2 fix (Dec 31): a pre-level with under 6 good minutes takes the slow-rise path (extra margin for a live offer, otherwise the evening list) instead of blocking'),
    'shape.two_signal': ('needs-review', 'Team 3 doc section 14 (Dec 31, starting value): Part A off until the public-data round has run'),
    'shape.min_agree_share': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): at least 80% of held minutes agree, else the window is unknown (8 of 10 weekly, 4 of 5 daily)'),
    'shape.eda_mode': ('team-default', 'Team 3 doc section 14 (Dec 31, starting value): Part B is a setting off / veto / require; missing EDA never blocks'),
    'shape.eda_min_good_share': ('developer', 'Developer placeholder (Dec 31); Team 3 to set: EDA counts as good when 80% of held minutes have a reading'),
    'shape.keep_s': ('developer', 'Developer choice: keep 3 h 10 min of one-minute readings (2 h drift window, 10 min pre-level, 40 min gap, held window up to 10 min, plus slack)'),
    'adaptive.weight_live': ('team-default', "Team 3 doc section 14.5 (Dec 31), settling Team 1's day 5 guards: a live tap moves a level by 1/8"),
    'adaptive.weight_evening': ('team-default', "Team 3 doc section 14.5 (Dec 31), settling Team 1's day 5 guards: an evening answer moves it by 1/16"),
    'adaptive.max_delay_h': ('team-default', 'Team 1 review, Phase B day 5 (Dec 31): ignore answers older than about 36 hours for level updates'),
    'adaptive.panic_min_symptoms': ('team-default', "Team 3 doc section 14.5 (Dec 31) and Team 1/Team 3 (Jan 1): an episode with fewer than 4 symptoms moves neither level"),
    'adaptive.slow_building_counts': ('team-default', "Team 1 day 6 and Team 3 conditions (Jan 1): a full-symptom episode the wearer confirms counts even without a fast build-up; fast or slow is read from heart rate only"),
    'adaptive.slow_building_weight': ('team-default', "Team 3 (Jan 1) and Team 1 review, Phase B day 7 (Jan 2): a slow-building episode moves the episode level the same as a fast one"),
    'adaptive.one_move_per_day': ('team-default', 'Team 1 review, Phase B day 5 (Dec 31): each level moves at most once a day (bad-day drift)'),
    'adaptive.ordinary_from_auto': ('needs-review', "Team 1 day 5 counts passive context (rises with steps) for the ordinary level; Team 3 on Dec 31 said only the wearer's own labels move the levels. Off until they agree"),
    'adaptive.episode_merge_s': ('team-default', 'Team 1 review, Phase B day 5 (Dec 31): a live tap and an evening moment within 30 min are one episode'),
    'adaptive.match_tolerance_s': ('developer', "Developer guess: the wearer's stated start matches a rise if it falls within 5 min of it"),
    'adaptive.min_answer_s': ('team-default', 'Team 1 review, Phase B day 5 (Dec 31): answers under about 1 second a screen are low-confidence (common ESM check; Team 1 found no source for the cut-off)'),
    'labels.symptoms_in_evening': ('team-default', 'Team 1 review, Phase B day 5 (Dec 31): after a live panic tap offer the pacer at once and ask the symptom questions in the evening (Ehlers 1988)'),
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

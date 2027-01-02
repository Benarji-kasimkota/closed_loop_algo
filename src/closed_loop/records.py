"""Data passed between the stages of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

import numpy as np


class MotionClass(str, Enum):
    STILL = "still"
    LIGHT = "light"
    ACTIVE = "active"


class Level(IntEnum):
    NORMAL = 0
    RISING = 1  # "rising stress" in Team 3 6.3
    HIGH = 2  # "likely panic" in Team 3 6.3; never shown to the wearer by that name


@dataclass
class SweatReading:
    """Optional sweat chemistry. Never required for any decision.

    Team 2: wrist resting sweat is too small to read quickly (Nyein 2021),
    sodium mostly tracks sweat rate (Baker 2017), potassium is inconsistent
    (Gao 2016). So this is used only as exercise or heat context.
    """

    sodium_mmol_l: float | None = None
    potassium_mmol_l: float | None = None
    sweat_rate_nl_min_cm2: float | None = None


@dataclass
class SensorWindow:
    """One analysis window of raw sensor data (60 s by default)."""

    t_end: float  # seconds since epoch, end of the window
    ppg: np.ndarray
    acc: np.ndarray  # shape (n, 3), in g
    eda: np.ndarray | None = None  # microsiemens
    skin_temp_c: float | None = None
    sweat: SweatReading | None = None
    asleep: bool = False
    hour_of_day: float | None = None  # local time; defaults from t_end if None
    motor_on: np.ndarray | None = None  # bool per accelerometer sample: haptic motor running (Team 3 6.1)
    on_wrist: bool | None = None  # skin-contact sensor, if the device has one; None = unknown
    night_fraction: float | None = None  # 0 at sleep onset, 1 at wake; None when awake or unknown


@dataclass
class Features:
    t_end: float
    motion: MotionClass
    motion_intensity: float  # SD of acceleration magnitude, g
    rhythmic_motion: bool
    hr: float | None = None
    safety_hr: float | None = None  # beat count and spectral rate, no beat-quality rules (safety only)
    ln_rmssd: float | None = None
    pnn50: float | None = None
    breathing_rate: float | None = None  # breaths per minute, PPG-derived, unvalidated
    eda_tonic: float | None = None
    eda_scr_per_min: float | None = None
    skin_temp_c: float | None = None
    sweat_active: bool | None = None
    sweat_sodium: float | None = None
    n_beats: int = 0
    accepted_frac: float = 0.0
    irregular_frac: float = 0.0  # share of beats dropped only by the neighbour rule
    hrv_ok: bool = False  # enough clean beats for HRV
    hr_ok: bool = False
    asleep: bool = False
    hour_of_day: float = 0.0
    # v0.2
    trembling: bool = False  # 3-8 Hz shake with no arm swing; counted as still for the safety rules
    twist_end_t: float | None = None  # time a double wrist twist ended in this window (Team 2 17.3)
    twist_tremor: bool = False  # fast steady wrist turns seen: tremor, logged, never a response
    steady_walking: bool = False  # steady walking over the last walk_span_s (Team 2 17.3)
    signal_grade: str = "unknown"  # good / fair / poor for the 60 s window (worst usable 10 s part)
    grades: tuple = ()  # one grade per 10 s part (Team 2 Phase B day 2)
    rhythm_locked: bool = False  # pulse estimate sits on the arm-movement rhythm
    ibi_cv: float | None = None  # beat-interval coefficient of variation (steadiness)
    on_wrist: bool | None = None
    night_fraction: float | None = None
    hrv_blocked_reason: str | None = None
    # Pan-Tompkins ideas (Teams 1 and 2, Dec 31)
    rr_irregular_frac: float = 0.0  # share of intervals outside 92-116% of the running average
    snr_db: float | None = None  # median signal-to-noise ratio of the 10 s parts
    snr_parts: tuple = ()  # one per 10 s part, for the ECG comparison of each quality step
    recovered_beats: int = 0  # beats found on the second look, used for heart rate only
    # Team 2's motion-aware pulse quality (sensing doc section 16, Dec 31)
    quality_records: list | None = None  # one dict per 10 s part: grade, agree, motion, set_by, ...
    pulse_grade: str = "unknown"  # the window's grade from those records
    minute_agrees: bool | None = None  # True if >= 5 of 6 parts pass; None is unknown (Team 3 14.3)
    template_learned: bool | None = None  # Team 2 17.1: a pulse template learned from still parts (None: check off)
    spectral_hr: float | None = None  # heart rate from the window's spectrum

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class UserProfile:
    known_heart_disease: bool = False
    confirmed_episodes: int = 0  # 0 means any HIGH episode may be a first-ever one
    panic_disorder_history: bool = False  # set at setup; changes pacer and Level 1 defaults (Team 3 6.5)
    trusted_contact_consented: bool = False  # the wearer named a contact and agreed to automatic messages
    # Team 3 15.7 (Jan 1): with no answer while heart rate is easing or asleep, tell the contact only if the
    # wearer chose that at setup. Never pre-ticked.
    contact_if_no_answer_calm: bool = False
    country: str | None = None  # ISO code set at setup; the 988 screen shows only in the US and Canada (Team 1 day 7)
    twist_practised: bool = False  # optional setup step: the wearer tried the double twist once (Team 1 day 7)


class Command(str, Enum):
    HAPTIC_TAP = "haptic_tap"
    START_PACER = "start_pacer"
    STOP_PACER = "stop_pacer"
    PHONE_CHECK_IN = "phone_check_in"
    PHONE_OFFER_BREATHING = "phone_offer_breathing"
    PHONE_RED_FLAG_QUESTION = "phone_red_flag_question"
    PHONE_MESSAGE = "phone_message"
    LOG_ONLY = "log_only"
    # v0.2 escalation (Feasibility Report emergency step) and labels (Team 1 Phase B day 2)
    PHONE_LABEL_TAP = "phone_label_tap"
    OFFER_SECOND_SESSION = "offer_second_session"
    OFFER_CONTACT_MESSAGE = "offer_contact_message"
    SHOW_CALL_BUTTON = "show_call_button"
    MESSAGE_TRUSTED_CONTACT = "message_trusted_contact"
    START_COUNTDOWN = "start_countdown"
    # Phase B day 4 (Team 1): labelling
    PHONE_EVENING_CHECK = "phone_evening_check"
    PHONE_SYMPTOM_QUESTION = "phone_symptom_question"
    STOP_COUNTDOWN = "stop_countdown"
    CALL_EMERGENCY = "call_emergency"
    # Phase B day 6 (Team 1): optional "talk to someone now" screen on the not-yet path
    OFFER_CRISIS_LINE = "offer_crisis_line"
    OPEN_CRISIS_LINE = "open_crisis_line"


@dataclass
class Action:
    command: Command
    params: dict = field(default_factory=dict)


@dataclass
class SafetyFlag:
    rule: str
    message_id: str
    urgent: bool  # True means "get medical help" wording


@dataclass
class Decision:
    t_end: float
    level: Level
    score: float | None
    reasons: list[str] = field(default_factory=list)
    actions: list[Action] = field(default_factory=list)
    safety: list[SafetyFlag] = field(default_factory=list)
    scored: bool = False  # False when gated out (motion, quality, lockout, no baseline)
    # v0.2 (Team 1 Phase B day 2): the output is "unexplained arousal" with a confidence, never "panic"
    output: str | None = None  # "unexplained_arousal" when level >= RISING, else None
    confidence: float | None = None  # 0-1, developer mapping of the stress score; not a probability of panic
    signal_grade: str = "unknown"
    calm_context: str | None = None  # "rest", "early_sleep" or None
    change_point_t: float | None = None  # minute-level change point, report-only in v0.2
    two_check: dict | None = None  # result of the two checks when they ran this window

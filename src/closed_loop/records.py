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

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class UserProfile:
    known_heart_disease: bool = False
    confirmed_episodes: int = 0  # 0 means any HIGH episode may be a first-ever one


class Command(str, Enum):
    HAPTIC_TAP = "haptic_tap"
    START_PACER = "start_pacer"
    STOP_PACER = "stop_pacer"
    PHONE_CHECK_IN = "phone_check_in"
    PHONE_OFFER_BREATHING = "phone_offer_breathing"
    PHONE_RED_FLAG_QUESTION = "phone_red_flag_question"
    PHONE_MESSAGE = "phone_message"
    LOG_ONLY = "log_only"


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

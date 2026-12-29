"""Watching the calming cue and the half hour after it (Team 1, Phase B day 3, Dec 29).

Two parts, both Team 1's inputs to the developers:

  * CueMonitor: relaxation can raise anxiety in some people (relaxation-induced
    anxiety, about 15-53% across studies, Team 1). While the pacer runs, the
    monitor watches heart rate at rest; if it climbs action.cue_monitor_rise_bpm
    above its level at the cue's start and holds for cue_monitor_hold_s (after
    a first-minute grace), the cue stops ("stop") or stops and offers something
    else ("switch"). The safety rules keep running either way.
  * RecoveryLog: for action.recovery_log_s (30 min) after a cue ends, one row a
    minute with median heart rate, median ln RMSSD and the commonest motion
    class, plus taps at the cue's end and 10 minutes on. This is the record
    Team 1 needs to learn what recovery looks like; it changes no decision.

Placeholders throughout: Team 1 sets the numbers.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .config import ActionConfig
from .messages import RECOVERY_OPTIONS
from .records import Action, Command, Features, MotionClass


@dataclass
class CueMonitor:
    cfg: ActionConfig
    started_at: float | None = None
    hr_at_start: float | None = None
    rising_since: float | None = None
    stopped_for_rise: bool = False

    def start(self, now: float, f: Features | None) -> None:
        self.started_at = now
        self.hr_at_start = _usable_hr(f)
        self.rising_since = None
        self.stopped_for_rise = False

    def stop(self) -> None:
        self.started_at = None

    def step(self, now: float, f: Features) -> list[Action]:
        """Call once per window while the pacer runs. Returns stop or switch actions once."""
        c = self.cfg
        if c.cue_monitor == "off" or self.started_at is None or self.stopped_for_rise:
            return []
        hr = _usable_hr(f)
        if self.hr_at_start is None:
            self.hr_at_start = hr
            return []
        if now - self.started_at < c.cue_monitor_grace_s or hr is None or f.motion == MotionClass.ACTIVE:
            if f.motion == MotionClass.ACTIVE:
                self.rising_since = None
            return []
        if hr >= self.hr_at_start + c.cue_monitor_rise_bpm:
            if self.rising_since is None:
                self.rising_since = now
        else:
            self.rising_since = None
        if self.rising_since is None or now - self.rising_since < c.cue_monitor_hold_s:
            return []
        self.stopped_for_rise = True
        mid = "cue_switch_offer" if c.cue_monitor == "switch" else "cue_stopped"
        return [Action(Command.STOP_PACER, {"reason": "arousal rose during the cue"}),
                Action(Command.PHONE_MESSAGE, {"message_id": mid, "urgent": False,
                                               "rule": "cue_monitor", "hr_at_start": round(self.hr_at_start),
                                               "hr_now": round(hr)})]


def _usable_hr(f: Features | None) -> float | None:
    if f is None or not f.hr_ok or f.hr is None or f.signal_grade == "poor":
        return None
    return float(f.hr)


@dataclass
class RecoveryLog:
    """One log per cue. rows: (minute, hr, ln_rmssd, motion); taps: (t, at_s, answer)."""

    cfg: ActionConfig
    cue_started_at: float | None
    cue_ended_at: float
    stopped_for_rise: bool = False
    rows: list = field(default_factory=list)
    taps: list = field(default_factory=list)
    taps_sent: list = field(default_factory=list)  # (t, at_s, how): "sent", "merged" or "skipped: ..."
    done: bool = False
    _bucket: list = field(default_factory=list)
    _bucket_key: int | None = None

    def step(self, now: float, f: Features, escalation_prompting: bool, merged_prompt: bool = False) -> list[Action]:
        c = self.cfg
        out: list[Action] = []
        if self.done:
            return out
        since = now - self.cue_ended_at
        for i, at in enumerate(c.recovery_taps_at_s):
            if len(self.taps_sent) > i or since < at:
                continue
            if i == 0 and merged_prompt:
                self.taps_sent.append((now, at, "merged with the after-session check-in"))
            elif escalation_prompting:
                self.taps_sent.append((now, at, "skipped: the after-session check-in is running"))
            else:
                self.taps_sent.append((now, at, "sent"))
                out.append(Action(Command.PHONE_CHECK_IN, {
                    "message_id": "recovery_tap" if i == 0 else "recovery_tap_later",
                    "options": list(RECOVERY_OPTIONS), "optional": True, "recovery_at_s": at}))
        key = int(since // c.recovery_reading_s)
        if self._bucket_key is not None and key != self._bucket_key:
            self._flush()
        self._bucket_key = key
        self._bucket.append(f)
        if since >= c.recovery_log_s:
            self._flush()
            self.done = True
            out.append(Action(Command.LOG_ONLY, {"event": "recovery_log", "minutes": len(self.rows),
                                                 "stopped_for_rise": self.stopped_for_rise}))
        return out

    def answer(self, now: float, answer: str) -> None:
        if answer not in RECOVERY_OPTIONS:
            raise ValueError(f"unknown recovery answer: {answer}")
        at = self.taps_sent[-1][1] if self.taps_sent else 0.0
        self.taps.append((now, at, answer))

    def _flush(self) -> None:
        if not self._bucket:
            return
        fs = self._bucket
        hrs = [x.hr for x in fs if x.hr_ok and x.hr is not None and x.signal_grade != "poor"]
        hrv = [x.ln_rmssd for x in fs if x.hrv_ok and x.ln_rmssd is not None]
        motion = Counter(x.motion.value for x in fs).most_common(1)[0][0]
        self.rows.append({"minute": self._bucket_key, "hr": float(np.median(hrs)) if hrs else None,
                          "ln_rmssd": float(np.median(hrv)) if hrv else None, "motion": motion,
                          "windows": len(fs)})
        self._bucket = []

    def as_dict(self) -> dict:
        return {"cue_started_at": self.cue_started_at, "cue_ended_at": self.cue_ended_at,
                "stopped_for_rise": self.stopped_for_rise, "rows": list(self.rows),
                "taps": list(self.taps), "taps_sent": list(self.taps_sent), "done": self.done}

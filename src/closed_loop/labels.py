"""Labelling with low burden (Team 1, Phase B day 4, Dec 30; proposed, untested).

A personal model needs about 100 labelled episodes per person (Team 1 day 2), and the
first step needs 10. This module keeps labels in one format and asks for them gently:

* ``Label``: one record everywhere: the episode's time, the answer's time, one of four
  choices (``messages.LABEL_OPTIONS``), where it came from, and, after a sudden-fear tap
  only, up to three skippable symptom answers.
* ``SurgeTracker``: finds heart-rate surges at rest. A surge with movement just before or
  during it is labelled "body" automatically; a surge in sleep is marked "sleep". The rest
  are unexplained and wait for the evening check.
* ``EveningCheck``: once a day, one prompt with a tap for each of the day's top unexplained
  surges. It never vibrates and is not an offer, so it does not count toward the
  false-alarm limit. If a wearer's answer rate drops by more than ``answer_drop`` from one
  week to the next, it moves to every other day.
* ``LabelLog.progress``: how far the wearer is toward the 10 labels a personal model needs.

Every number is a placeholder in ``config.LabelConfig``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import LabelConfig
from .messages import LABEL_OPTIONS, LEGACY_LABELS, SYMPTOM_QUESTIONS
from .records import Action, Command, MotionClass

DAY = 86400.0
WEEK = 7 * DAY

CHOICES = tuple(k for k, _ in LABEL_OPTIONS)  # sudden_fear, stress, body, not_sure
AUTO_ONLY = ("sleep",)  # never shown to the wearer
WEARER_SOURCES = ("after_episode", "evening_check", "check_in", "recovery")
AUTO_SOURCES = ("auto_motion", "auto_sleep")
SOURCES = WEARER_SOURCES + AUTO_SOURCES
MODEL_CHOICES = ("sudden_fear", "stress", "body")  # "not_sure" and "sleep" do not train


def canonical(choice: str) -> str:
    c = LEGACY_LABELS.get(choice, choice)
    if c not in CHOICES and c not in AUTO_ONLY:
        raise ValueError(f"unknown label: {choice}")
    return c


@dataclass
class Label:
    id: int
    episode_t: float
    answered_t: float
    choice: str
    source: str
    raw: str | None = None
    symptoms: dict | None = None
    # Pan-Tompkins ideas (Teams 1 and 3, Dec 31)
    onset_t: float | None = None  # where the rise began, from the look-back
    rise_bpm: float | None = None  # peak heart rate above resting
    gate_opened: bool | None = None  # did the heart-rate gate (live or silent) open for it
    searchback: bool = False  # reported with no offer: the biggest near-miss was kept as its example

    def as_dict(self) -> dict:
        return {"id": self.id, "episode_t": self.episode_t, "answered_t": self.answered_t, "choice": self.choice,
                "source": self.source, "raw": self.raw, "symptoms": self.symptoms, "onset_t": self.onset_t,
                "rise_bpm": self.rise_bpm, "gate_opened": self.gate_opened, "searchback": self.searchback}


class LabelLog:
    def __init__(self, cfg: LabelConfig):
        self.cfg = cfg
        self.labels: list[Label] = []

    def add(self, episode_t: float, answered_t: float, choice: str, source: str) -> Label:
        if source not in SOURCES:
            raise ValueError(f"unknown label source: {source}")
        c = canonical(choice)
        if c in AUTO_ONLY and source not in AUTO_SOURCES:
            raise ValueError(f"{c!r} is only set automatically")
        lab = Label(len(self.labels) + 1, float(episode_t), float(answered_t), c, source,
                    raw=choice if choice != c else None)
        self.labels.append(lab)
        return lab

    def get(self, label_id: int) -> Label:
        for lab in self.labels:
            if lab.id == label_id:
                return lab
        raise KeyError(label_id)

    def symptom_questions(self, lab: Label) -> list[Action]:
        """The three skippable questions, only after a sudden-fear tap from the wearer."""
        if not self.cfg.symptom_questions or lab.choice != "sudden_fear" or lab.source not in WEARER_SOURCES:
            return []
        return [Action(Command.PHONE_SYMPTOM_QUESTION, {"label_id": lab.id, "key": k, "message_id": m,
                                                         "options": ["yes", "no", "skip"], "optional": True})
                for k, m in SYMPTOM_QUESTIONS]

    def add_symptoms(self, label_id: int, answers: dict) -> Label:
        lab = self.get(label_id)
        if lab.choice != "sudden_fear":
            raise ValueError("symptom questions follow a sudden-fear label only")
        keys = {k for k, _ in SYMPTOM_QUESTIONS}
        for k, v in answers.items():
            if k not in keys:
                raise ValueError(f"unknown symptom question: {k}")
            if v not in (True, False, None):
                raise ValueError(f"{k}: answer yes (True), no (False) or skip (None)")
        lab.symptoms = {**(lab.symptoms or {}), **answers}
        return lab

    def for_model(self) -> list[Label]:
        """Labels that count toward the personal model: the wearer's own, unless auto labels train."""
        ok = SOURCES if self.cfg.auto_labels_train else WEARER_SOURCES
        return [x for x in self.labels if x.choice in MODEL_CHOICES and x.source in ok]

    def progress(self, needed: int) -> dict:
        n = len(self.for_model())
        done = n >= needed
        return {"count": n, "needed": needed, "done": done, "share": min(1.0, n / needed) if needed else 1.0,
                "message_id": "label_progress_done" if done else "label_progress"}

    def per_week(self, t0: float, t1: float) -> dict:
        weeks = max((t1 - t0) / WEEK, 1e-9)
        inside = [x for x in self.labels if t0 <= x.answered_t < t1]
        wearer = [x for x in inside if x.source in WEARER_SOURCES]
        return {"labels": len(inside), "wearer_labels": len(wearer), "auto_labels": len(inside) - len(wearer),
                "wearer_labels_per_week": len(wearer) / weeks}


@dataclass
class Surge:
    id: int
    t0: float
    t1: float
    peak_z: float
    explained_by: str | None  # "body", "sleep" or None (unexplained)
    label_id: int | None = None
    asked: bool = False
    features: dict | None = None  # the window that opened the surge, for training
    source: str = "surge"  # "surge", or "silent_gate" (Team 3, Dec 31: the looser preset, run silently)
    peak_hr: float | None = None


@dataclass
class SurgeTracker:
    cfg: LabelConfig
    surges: list = field(default_factory=list)
    _open: dict | None = None
    _last_moving_t: float = float("-inf")

    def add_candidate(self, t0: float, t1: float, peak_z: float | None, features: dict | None = None,
                      peak_hr: float | None = None, merge_s: float = 600.0) -> Surge:
        """A possible episode from the silent gate (Team 3, Dec 31). It joins an unexplained
        surge that overlaps it, or becomes one of its own, for the evening check."""
        for s in reversed(self.surges):
            if s.explained_by is None and s.t0 - merge_s <= t1 and t0 <= s.t1 + merge_s:
                s.source = "silent_gate"
                return s
        s = Surge(len(self.surges) + 1, t0, t1, float(peak_z or 0.0), None, features=features, source="silent_gate",
                  peak_hr=peak_hr)
        self.surges.append(s)
        return s

    def push(self, t: float, hr_z: float | None, motion: MotionClass, asleep: bool,
             features: dict | None = None, hr: float | None = None) -> Surge | None:
        """One window. Returns a surge when one has just ended."""
        c = self.cfg
        moving = motion != MotionClass.STILL
        if moving:
            self._last_moving_t = t
        high = hr_z is not None and hr_z >= c.surge_hr_z
        if high:
            if self._open is None:
                self._open = {"t0": t, "peak": hr_z, "moving": t - self._last_moving_t <= c.surge_motion_lookback_s,
                              "asleep": 0, "n": 0, "f": features, "hr": hr}
            o = self._open
            o["t1"], o["peak"] = t, max(o["peak"], hr_z)
            if hr is not None:
                o["hr"] = hr if o["hr"] is None else max(o["hr"], hr)
            o["moving"] = o["moving"] or moving
            o["asleep"] += int(asleep)
            o["n"] += 1
            return None
        if self._open is None:
            return None
        o, self._open = self._open, None
        if o["t1"] - o["t0"] < c.surge_min_s:
            return None
        why = "body" if o["moving"] else "sleep" if o["asleep"] * 2 > o["n"] else None
        s = Surge(len(self.surges) + 1, o["t0"], o["t1"], float(o["peak"]), why, features=o["f"], peak_hr=o["hr"])
        self.surges.append(s)
        return s

    def get(self, surge_id: int) -> Surge:
        for s in self.surges:
            if s.id == surge_id:
                return s
        raise KeyError(surge_id)


class EveningCheck:
    def __init__(self, cfg: LabelConfig):
        self.cfg = cfg
        self.prompts: list[dict] = []  # {"t", "surge_ids", "answered"}
        self.every_other_day = False
        self._last_day: int | None = None
        self._last_prompt_day: int | None = None

    @staticmethod
    def _local_day(now: float, hour_of_day: float) -> int:
        # the local calendar day: shift so local midnight is the boundary
        return int((now - hour_of_day * 3600.0) // DAY)

    def due(self, now: float, hour_of_day: float, awake: bool) -> bool:
        c = self.cfg
        if not c.evening_check or not awake or hour_of_day < c.evening_hour:
            return False
        day = self._local_day(now, hour_of_day)
        if self._last_day == day:
            return False
        if self.every_other_day and self._last_prompt_day is not None and day - self._last_prompt_day < 2:
            return False
        return True

    def build(self, now: float, hour_of_day: float, tracker: SurgeTracker) -> Action | None:
        """The day's prompt, or None when there is nothing to ask (then no prompt is sent)."""
        c = self.cfg
        day = self._local_day(now, hour_of_day)
        self._last_day = day
        cand = [s for s in tracker.surges if s.explained_by is None and s.label_id is None and not s.asked
                and now - s.t1 < DAY]
        # the silent gate's possible episodes first (Team 3, Dec 31), then the biggest surges
        top = sorted(cand, key=lambda s: (s.source != "silent_gate", -s.peak_z))[:max(1, c.evening_top_n)]
        if not top:
            return None
        for s in top:
            s.asked = True
        self._last_prompt_day = day
        self.prompts.append({"t": now, "surge_ids": [s.id for s in top], "answered": False})
        return Action(Command.PHONE_EVENING_CHECK, {
            "message_id": "evening_check", "options": list(CHOICES), "optional": True, "vibrate": False,
            "surges": [{"surge_id": s.id, "t0": s.t0, "t1": s.t1, "hours_ago": round((now - s.t0) / 3600.0, 1),
                        "source": s.source}
                       for s in sorted(top, key=lambda s: s.t0)]})

    def answered(self, surge_id: int) -> None:
        for p in reversed(self.prompts):
            if surge_id in p["surge_ids"]:
                p["answered"] = True
                return

    def weekly_rates(self) -> list[float | None]:
        if not self.prompts:
            return []
        t0 = self.prompts[0]["t"]
        weeks: dict = {}
        for p in self.prompts:
            weeks.setdefault(int((p["t"] - t0) // WEEK), []).append(p["answered"])
        out = []
        for w in range(max(weeks) + 1):
            a = weeks.get(w, [])
            out.append(None if len(a) < self.cfg.answer_rate_min_prompts else sum(a) / len(a))
        return out

    def review(self, now: float) -> bool:
        """Once a week: move to every other day if the answer rate fell by more than answer_drop."""
        if self.every_other_day or not self.prompts:
            return self.every_other_day
        t0 = self.prompts[0]["t"]
        done = int((now - t0) // WEEK)  # full weeks finished
        rates = self.weekly_rates()[:done]
        if len(rates) >= 2 and rates[-1] is not None and rates[-2] is not None \
                and rates[-2] - rates[-1] > self.cfg.answer_drop:
            self.every_other_day = True
        return self.every_other_day

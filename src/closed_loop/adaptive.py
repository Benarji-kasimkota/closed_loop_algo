"""Pan-Tompkins ideas for the gate (Teams 1 and 3, Dec 31; proposed, untested).

Pan-Tompkins keeps two running levels, one for real beats and one for noise, moves each
by 1/8 toward every new peak of its kind, and puts its threshold between them. Team 1
carries that idea from beats to episodes, per person:

* ``TwoLevels``: an "ordinary surge" level and a "confirmed episode" level, both in bpm
  above resting heart rate. Each moves by ``weight`` (1/8) toward the rise of every
  labelled surge or episode of its kind. The gate's bpm floor sits ``position`` of the
  way from the ordinary level to the episode level; a preset sets ``position``.
* Team 3: the levels move only on the wearer's own labels, never on the gate's own calls
  or automatic labels, and only after ``min_confirmed`` confirmed episodes does the
  threshold replace the preset's floor. The stable 28-day baseline caps it: it never
  drops below ``min_sd`` of the baseline's heart-rate spread or ``min_rise_bpm``, and
  never rises above ``max_rise_bpm``.
* ``onset``: Team 3's look-back. When the wearer taps the pacer or reports an episode,
  look back up to an hour at a lower threshold for where the rise began.
* ``gate_report``: after 5-10 confirmed episodes, whether the heart-rate gate opened for
  them, so the lab can see whether a heart-rate gate works for this person at all.

Team 1 day 5 and Team 3 14.5 (Dec 31): ``LevelRules`` decides which labels move a level.

* The episode (panic) level moves only on a full-symptom panic label: "Panic or sudden fear"
  and at least 4 symptoms. Fewer than 4 symptoms keeps the record and moves neither level.
* Slow-building episodes (Team 1 and Team 3, Jan 1; ``slow_building_counts``): a full-symptom
  label without a "yes" to building up fast is confirmed too. Whether it was fast or slow comes
  from heart rate only (the rise-slope rule's onset: rise time over the person's limit, or a
  plateau), never from the wearer's own answer. It moves the episode level like a fast one
  (``slow_building_weight`` "same"; Team 1 asked for the evening weight, "evening"), counts in
  the gate report and widens the per-person limit. An episode the drift guard held is
  "confirmed, onset unclear": logged, moves no level and does not widen the limit.
* The ordinary level learns only from days confirmed with no episode: "Nothing I noticed"
  and "Something physical" answers wait until their day closes, and move it only if that
  day had no panic label. Passive context (rises with steps) counts only if
  ``ordinary_from_auto`` is on (Team 1 counts it; Team 3 said wearer labels only).
* "Stress or worry" moves neither level; at a panic-sized rise the label is kept as a record
  (Team 1, Jan 1: no weekly look). "Don't remember" moves nothing and does not count as a calm day.
* A live tap moves a level by 1/8, an evening answer by 1/16; answers older than 36 h,
  low-confidence answers (under about 1 s a screen), a second label of the same episode and a
  near-miss where two rises fit the wearer's start time move nothing.
* Each level moves at most once a day, and the per-person thresholds take over only after
  ``min_confirmed`` days with a confirmed episode, not episodes.
* Level updates use the 30-min search-back; the 60-min look-back (``onset``) is kept only
  for the onset research log.

Every number is a placeholder in ``config.AdaptiveConfig``.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import AdaptiveConfig

EPISODE_CHOICES = ("sudden_fear",)  # day 5: only panic moves the episode level, and only full-symptom
ORDINARY_CHOICES = ("body", "nothing")  # something physical, or nothing the wearer noticed


@dataclass
class TwoLevels:
    cfg: AdaptiveConfig
    ordinary: float | None = None
    episode: float | None = None
    n_ordinary: int = 0
    n_episode: int = 0

    episode_days: set = None  # days with a confirmed episode (Team 3 14.5 counts days)

    def __post_init__(self):
        if self.episode_days is None:
            self.episode_days = set()

    def update(self, choice: str, rise_bpm: float | None, weight: float | None = None, day: int | None = None) -> None:
        """Move one level toward the rise (bpm above resting). LevelRules decides whether a label may."""
        if rise_bpm is None:
            return
        w = self.cfg.weight if weight is None else weight
        if choice in EPISODE_CHOICES:
            self.episode = rise_bpm if self.episode is None else self.episode + w * (rise_bpm - self.episode)
            self.n_episode += 1
            if day is not None:
                self.episode_days.add(day)
        elif choice in ORDINARY_CHOICES:
            self.ordinary = rise_bpm if self.ordinary is None else self.ordinary + w * (rise_bpm - self.ordinary)
            self.n_ordinary += 1

    @property
    def confirmed_count(self) -> int:
        return len(self.episode_days) if self.episode_days else self.n_episode

    @property
    def active(self) -> bool:
        c = self.cfg
        return (c.enabled and self.confirmed_count >= c.min_confirmed and self.ordinary is not None
                and self.episode is not None and self.episode > self.ordinary)

    def threshold(self, baseline_hr_sd: float | None = None) -> float | None:
        """The gate's bpm floor for this person, or None while it is not active."""
        if not self.active:
            return None
        c = self.cfg
        t = self.ordinary + c.position * (self.episode - self.ordinary)
        floor = c.min_rise_bpm
        if baseline_hr_sd is not None:
            floor = max(floor, c.min_sd * baseline_hr_sd)
        return float(min(c.max_rise_bpm, max(floor, t)))

    def as_dict(self) -> dict:
        return {"ordinary_bpm": self.ordinary, "episode_bpm": self.episode, "n_ordinary": self.n_ordinary,
                "n_episode": self.n_episode, "episode_days": len(self.episode_days), "active": self.active}


def onset(history, now: float, cfg: AdaptiveConfig) -> float | None:
    """Team 3's look-back: the start of the latest stretch, in the last lookback_s, where
    heart rate z was at least lookback_z, allowing short gaps. history holds
    (t, hr, z, ...) tuples, oldest first."""
    rows = [r for r in history if now - cfg.lookback_s <= r[0] <= now and r[2] is not None]
    hot = [r[0] for r in rows if r[2] >= cfg.lookback_z]
    if not hot:
        return None
    start = hot[-1]
    for t in reversed(hot[:-1]):
        if start - t > cfg.lookback_gap_s:
            break
        start = t
    return float(start)


def rise_stretches(history, now: float, window_s: float, z_min: float, gap_s: float) -> list[dict]:
    """Every stretch in the last window_s where heart-rate z was at least z_min (short gaps allowed).
    history holds (t, hr, z, features) rows, oldest first."""
    rows = [r for r in history if now - window_s <= r[0] <= now and r[2] is not None]
    out: list[dict] = []
    for r in rows:
        if r[2] < z_min:
            continue
        if out and r[0] - out[-1]["t1"] <= gap_s:
            o = out[-1]
            o["t1"] = r[0]
            if r[2] > o["peak_z"]:
                o["peak_z"], o["row"] = r[2], r
            if r[1] is not None:
                o["peak_hr"] = r[1] if o["peak_hr"] is None else max(o["peak_hr"], r[1])
        else:
            out.append({"t0": r[0], "t1": r[0], "peak_z": r[2], "row": r, "peak_hr": r[1]})
    return out


def match_stated_start(stretches: list[dict], stated_t: float, open_before: bool, tol_s: float) -> list[dict]:
    """Team 1 day 5: rises that fit the wearer's own start time. open_before is the
    "30 min or more" answer: any rise that began by then fits."""
    if open_before:
        return [s for s in stretches if s["t0"] <= stated_t + tol_s]
    return [s for s in stretches if s["t0"] - tol_s <= stated_t <= s["t1"] + tol_s]


class LevelRules:
    """Which labels move the two levels (Team 1 day 5, settled by Team 3 14.5). See the module notes."""

    def __init__(self, levels: TwoLevels):
        self.levels = levels
        self.moved: dict[str, int] = {}  # level -> last day it moved
        self.pending: dict[int, list] = {}  # day -> [(rise, weight, label_id)] for the ordinary level
        self.panic_days: set = set()  # days with any panic label (they never teach the ordinary level)
        self.log: list[dict] = []

    @property
    def cfg(self) -> AdaptiveConfig:
        return self.levels.cfg

    def weight(self, lab) -> float | None:
        c = self.cfg
        if lab.delay_h > c.max_delay_h:
            return None
        return c.weight_live if lab.live else c.weight_evening

    def _note(self, lab, text: str) -> str:
        if lab is not None:
            lab.level_note = text
            self.log.append({"label_id": lab.id, "choice": lab.choice, "note": text})
        return text

    def consider(self, lab, rise: float | None, *, two_candidates: bool = False, already_counted: bool = False,
                 auto: bool = False, onset: str | None = None, onset_unclear: bool = False) -> str:
        """One label. Returns what it did to the levels. A panic label is considered again once its
        symptom answers arrive. onset is the heart-rate onset from the rise-slope rule (fast, slow,
        plateau, not_judged) or None; onset_unclear is True when the drift guard held the window."""
        c = self.cfg
        if lab.choice == "sudden_fear" and lab.day is not None:
            self.panic_days.add(lab.day)
            self.pending.pop(lab.day, None)
        if auto and not c.ordinary_from_auto:
            return self._note(lab, "passive context: moves nothing (ordinary_from_auto is off)")
        if lab.choice == "dont_remember":
            return self._note(lab, "don't remember: moves nothing and is not a calm day")
        if lab.low_confidence:
            return self._note(lab, "answered too fast: low confidence, moves nothing")
        full = lab.choice == "sudden_fear" and (lab.symptom_count or 0) >= c.panic_min_symptoms
        if onset is not None:
            lab.onset_kind = onset  # from heart rate only, never from the wearer's answer (Team 3, Jan 1)
        if full and (lab.built_fast is True or c.slow_building_counts):
            lab.confirmed = True  # a full-symptom episode, whether or not a rise was measured
            lab.onset_unclear = bool(onset_unclear)
            if lab.day is not None:
                self.levels.episode_days.add(lab.day)
        if already_counted:
            return self._note(lab, "same episode as an earlier label: counted once")
        if two_candidates:
            return self._note(lab, "two rises fit the start time: kept as a record only")
        if rise is None:
            return self._note(lab, "no rise measured: moves nothing")
        w = self.weight(lab)
        if w is None:
            return self._note(lab, f"answered more than {c.max_delay_h:g} h later: moves nothing")
        if lab.choice == "stress":
            if self.levels.episode is not None and rise >= self.levels.episode:
                return self._note(lab, "stress at a panic-sized rise: moves neither level; kept as a record")
            return self._note(lab, "stress or worry: moves neither level")
        if lab.choice == "sudden_fear":
            if lab.built_fast is None and lab.symptom_count is None:
                return self._note(lab, "waiting for the symptom answers")
            if (lab.symptom_count or 0) < c.panic_min_symptoms:
                return self._note(lab, f"limited-symptom: fewer than {c.panic_min_symptoms} symptoms, moves neither level")
            slow = lab.built_fast is not True
            if slow and not c.slow_building_counts:
                return self._note(lab, "slow-building: no fast build-up and slow_building_counts is off, moves neither level")
            if lab.onset_unclear:
                return self._note(lab, "confirmed, onset unclear: the drift guard held the window, moves no level")
            if c.one_move_per_day and self.moved.get("episode") == lab.day:
                return self._note(lab, "confirmed; the episode level already moved today")
            if slow and c.slow_building_weight == "evening":
                w = min(w, c.weight_evening)
            self.levels.update("sudden_fear", rise, w, lab.day)
            self.moved["episode"] = lab.day
            kind = lab.onset_kind or "onset not timed"
            return self._note(lab, f"confirmed episode ({kind}): episode level moved by {w:g}")
        if lab.choice in ORDINARY_CHOICES:
            if lab.day in self.panic_days:
                return self._note(lab, "a panic label on the same day: does not teach the ordinary level")
            self.pending.setdefault(lab.day, []).append((rise, w, lab.id))
            return self._note(lab, "waiting for the day to close with no episode")
        return self._note(lab, "moves nothing")

    def close_day(self, day: int) -> str | None:
        """Apply a closed day's ordinary answers: one move, only if the day had no panic label."""
        items = self.pending.pop(day, None)
        if not items:
            return None
        if day in self.panic_days:
            return "day had a panic label: ordinary answers dropped"
        if self.cfg.one_move_per_day and self.moved.get("ordinary") == day:
            return "ordinary level already moved that day"
        rise = float(sorted(r for r, _, _ in items)[len(items) // 2])
        w = max(x for _, x, _ in items)
        self.levels.update("body", rise, w)
        self.moved["ordinary"] = day
        self.log.append({"day": day, "note": f"ordinary level moved by {w:g} toward {rise:.1f} bpm"})
        return "moved"

    def close_days_before(self, day: int) -> None:
        for d in sorted(k for k in self.pending if k < day):
            self.close_day(d)


def gate_report(labels, cfg: AdaptiveConfig) -> dict:
    """Did the heart-rate gate (live or silent) open for this person's confirmed episodes?
    Team 3 14.5: counted by days with a confirmed episode, not by episodes."""
    conf = [x for x in labels if x.choice in EPISODE_CHOICES and getattr(x, "confirmed", False)
            and x.gate_opened is not None]
    by_day: dict = {}
    for x in conf:
        key = x.day if x.day is not None else x.id
        by_day[key] = by_day.get(key, False) or bool(x.gate_opened)
    n = len(by_day)
    k = sum(1 for v in by_day.values() if v)
    share = None if n == 0 else k / n
    if n < cfg.report_after:
        verdict = f"not enough yet: {n} of {cfg.report_after} days with a confirmed episode"
    elif share >= cfg.works_share:
        verdict = "the heart-rate gate opened on most days with a confirmed episode"
    else:
        verdict = "the heart-rate gate missed most days with a confirmed episode; heart rate may not show this person's episodes"
    # Team 1 and Team 3 (Jan 1): the pilot reports the catch rate by heart-rate onset type
    by_onset: dict = {}
    for x in conf:
        kind = "onset_unclear" if getattr(x, "onset_unclear", False) else (getattr(x, "onset_kind", None) or "not_timed")
        kind = "no_rise" if kind == "plateau" else kind
        d = by_onset.setdefault(kind, {"episodes": 0, "gate_opened": 0})
        d["episodes"] += 1
        d["gate_opened"] += int(bool(x.gate_opened))
    for d in by_onset.values():
        d["catch_rate"] = d["gate_opened"] / d["episodes"]
    return {"confirmed_episode_days": n, "gate_opened_days": k, "share": share, "verdict": verdict,
            "enough": n >= cfg.report_after, "by_onset": by_onset}

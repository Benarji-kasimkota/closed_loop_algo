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

Every number is a placeholder in ``config.AdaptiveConfig``.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import AdaptiveConfig

EPISODE_CHOICES = ("sudden_fear", "stress")  # confirmed arousal from the wearer
ORDINARY_CHOICES = ("body",)  # the wearer said it was something physical


@dataclass
class TwoLevels:
    cfg: AdaptiveConfig
    ordinary: float | None = None
    episode: float | None = None
    n_ordinary: int = 0
    n_episode: int = 0

    def update(self, choice: str, rise_bpm: float | None) -> None:
        """One wearer label with the rise (bpm above resting) of what it labels."""
        if rise_bpm is None:
            return
        w = self.cfg.weight
        if choice in EPISODE_CHOICES:
            self.episode = rise_bpm if self.episode is None else self.episode + w * (rise_bpm - self.episode)
            self.n_episode += 1
        elif choice in ORDINARY_CHOICES:
            self.ordinary = rise_bpm if self.ordinary is None else self.ordinary + w * (rise_bpm - self.ordinary)
            self.n_ordinary += 1

    @property
    def active(self) -> bool:
        c = self.cfg
        return (c.enabled and self.n_episode >= c.min_confirmed and self.ordinary is not None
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
                "n_episode": self.n_episode, "active": self.active}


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


def gate_report(labels, cfg: AdaptiveConfig) -> dict:
    """Did the heart-rate gate (live or silent) open for this person's confirmed episodes?"""
    conf = [x for x in labels if x.choice in EPISODE_CHOICES and x.gate_opened is not None]
    n = len(conf)
    k = sum(1 for x in conf if x.gate_opened)
    share = None if n == 0 else k / n
    if n < cfg.report_after:
        verdict = f"not enough yet: {n} of {cfg.report_after} confirmed episodes"
    elif share >= cfg.works_share:
        verdict = "the heart-rate gate opened for most confirmed episodes"
    else:
        verdict = "the heart-rate gate missed most confirmed episodes; heart rate may not show this person's episodes"
    return {"confirmed_episodes": n, "gate_opened": k, "share": share, "verdict": verdict,
            "enough": n >= cfg.report_after}

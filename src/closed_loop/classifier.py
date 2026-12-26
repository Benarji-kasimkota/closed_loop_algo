"""Personal classifier: interface only in this draft.

Team 3 6.4 and 8.2: start with rules, then learn. One month will hold few or
no attacks (Meuret 2011: 13 attacks in 1,960 monitored hours), so the first
version is the rule-based detector (detector.py), which also collects labels
from the wearer's one-tap answers. Once about 20 labelled episodes exist, a
per-person tree model (random forest or gradient boosting, as in Rubin 2016,
Tsai 2022, Vos 2023) on residuals, raw features, motion class and sweat
context is trained and compared with the rules before any switch.

Classes (internal only, never shown to the wearer):
    high_arousal_at_rest, ordinary_stress, exercise, caffeine, heat, calm

Hard rules for whoever implements this:
  * The classifier can raise or lower Level 1 decisions only. It can never
    lower a safety message and never clear Level 2 on its own.
  * Caffeine is not a reason to rule panic out: caffeine triggers panic in
    people with panic disorder (Team 2: 2011 review; Team 1: Hoppe 2025).
  * It must be tested on held-out time and held-out people, not the same
    data it was trained on (Tsai 2022 used the same people in train and test).

Not implemented on purpose: the developers build it after the researchers
finish the test dataset and the sample-size plan (PI, Dec 24).
"""

from __future__ import annotations

from dataclasses import dataclass, field

CLASSES = ("high_arousal_at_rest", "ordinary_stress", "exercise", "caffeine", "heat", "calm")


class NotReadyError(RuntimeError):
    pass


@dataclass
class LabelStore:
    rows: list = field(default_factory=list)  # (t, features_dict, answer)

    def add(self, t: float, features: dict, answer: str) -> None:
        self.rows.append((t, features, answer))

    def count(self, answer: str | None = None) -> int:
        return sum(1 for r in self.rows if answer is None or r[2] == answer)


class PersonalClassifier:
    def __init__(self, min_labels: int):
        self.min_labels = min_labels

    def fit(self, labels: LabelStore) -> None:
        if labels.count() < self.min_labels:
            raise NotReadyError(f"need {self.min_labels} labelled episodes, have {labels.count()}")
        raise NotImplementedError("Personal classifier waits for the researchers' dataset and test plan.")

    def predict_proba(self, features: dict) -> dict[str, float]:
        raise NotReadyError("personal classifier not trained")

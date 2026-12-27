"""Expected heart rate given movement: the 'additional heart rate' idea.

Team 2 (van de Ven et al. 2024, 197 adults): predict how fast the heart should
beat from movement, posture and the previous 3 minutes of movement, and treat
heart rate above that prediction as possible emotional arousal. It explained
much more heart rate (adjusted R2 0.56 -> 0.76) but separated mental from
physical stress only modestly within a person (precision/recall about 0.31).
Team 3 8.2 makes the same residual 'the core panic signal'.

This draft fits a per-person linear model on month-1 data:
    HR - resting_median(bin) = g1 * intensity_now + g2 * intensity_last_3min
Known traps it does not solve (van de Ven): HR stays high after exercise while
sitting (handled by the post-exercise lockout in the detector), stationary
cycling changes effort without wrist movement, stairs and vacuuming.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ActivityHRModel:
    min_samples: int = 30
    gains: np.ndarray | None = None
    _X: list = field(default_factory=list)
    _y: list = field(default_factory=list)
    _recent: deque = field(default_factory=lambda: deque(maxlen=64))  # (t, intensity)

    def push_intensity(self, t: float, intensity: float) -> None:
        self._recent.append((t, intensity))

    def recent_intensity(self, now: float, horizon_s: float = 180.0) -> float:
        vals = [i for (t, i) in self._recent if now - horizon_s <= t < now]
        return float(np.mean(vals)) if vals else 0.0

    def observe(self, hr: float, resting_median: float, intensity: float, recent: float) -> None:
        self._X.append([intensity, recent])
        self._y.append(hr - resting_median)

    def fit(self) -> bool:
        if len(self._y) < self.min_samples:
            return False
        X = np.asarray(self._X)
        y = np.asarray(self._y)
        g, *_ = np.linalg.lstsq(X, y, rcond=None)
        self.gains = np.maximum(g, 0.0)  # movement never lowers expected HR
        return True

    @property
    def fitted(self) -> bool:
        return self.gains is not None

    def expected_hr(self, resting_median: float, intensity: float, recent: float) -> float:
        if not self.fitted:
            return resting_median
        return float(resting_median + self.gains @ np.array([intensity, recent]))

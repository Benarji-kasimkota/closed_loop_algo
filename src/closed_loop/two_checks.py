"""Team 3's two-check method for gentle offers (Feasibility Report, Dec 28; proposed, untested).

Bennu described a method that keeps comparing the newest stretch of data with
the one just before it (window a then b, then b then c) and also with a stable
personal baseline, to cut false alarms. Team 3 could not find it among
Dr. Brockmeier's papers; the rolling part matches Cheng et al. 2019 (Tufts),
and the baseline part matches the lagged, median baseline in Miller et al.
2020 (WHOOP). Team 3's proposal, built here:

  1. A cheap gate first: the heart rate has been raised against the wearer's
     baseline, at rest and awake, for the whole short window (5 min). The strict
     tests run only when this gate opens, which cuts the number of tests about
     50-fold (Team 3).
  2. Short check: the newest 5 minutes against the 5 minutes just before them.
     Did something just change?
  3. Long check: the newest 5 minutes against the wearer's baseline, started a
     few days back so a slow build-up is not already in it. Flagged windows
     never enter the baseline (baseline.py). Is this unusual for this person?
  4. A gentle offer only when both checks agree. Each check uses a
     significance level alpha = offers allowed a week / tests run a week, not
     0.05: a 95% test that runs 672 times a week gives about 34 false offers.

Readings are one per minute (the median of that minute's 60 s windows), so
overlapping windows are not counted as separate evidence. Both checks are
one-sided rank tests on heart rate (median-based, robust to a few bad
readings). The long check can use the Kernel Landmarks test instead
(two_check.long_test).

Phase B day 3 (Team 3, Dec 29):
  * One-minute readings are correlated, so counting each as independent
    overstates the evidence. two_check.reading_spacing "autocorr" (default)
    shrinks each side to its effective size n(1-r)/(1+r), r the lag-1
    autocorrelation, and the short check becomes a one-sided Welch t-test on
    those sizes; "spaced" keeps one reading every reading_spacing_s;
    "every_minute" is the v0.2 rank test.
  * The long check compares against the baseline's top 1% (99th percentile),
    not its middle: p is the binomial tail of how many new readings sit above
    it, each having a 1% chance under "usual for this person". The rank test
    and Kernel Landmarks stay selectable (two_check.long_test).

What this cannot do: neither check can tell panic from strong stress, and
both depend on a heart-rate rise, which about half of attacks do not show
(Team 1). The public-data harness counts how often it lets an offer through.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom, mannwhitneyu, t as t_dist

from .baseline import Baseline, bin_of
from .config import TwoCheckConfig
from .drift import kernel_landmarks_test
from .records import Features, MotionClass

WEEK_S = 7 * 86400.0
DAY_S = 86400.0


@dataclass
class TwoCheckResult:
    t: float
    short_p: float | None
    long_p: float | None
    alpha: float
    passed: bool
    n_new: int
    n_before: int
    n_baseline: int
    reason: str

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class _Entry:
    t: float
    hr: float
    z: float | None
    still: bool
    awake: bool


def _readings(entries, t0: float, t1: float, reading_s: float) -> list[tuple[float, float, list]]:
    """One reading per minute in (t0, t1]: (minute key, median HR, the minute's entries)."""
    buckets: dict = {}
    for e in entries:
        if t0 < e.t <= t1:
            buckets.setdefault(int(e.t // reading_s), []).append(e)
    return [(k, float(np.median([e.hr for e in es])), es) for k, es in sorted(buckets.items())]


def _one_sided_rank_p(higher, lower) -> float | None:
    x, y = np.asarray(higher, float), np.asarray(lower, float)
    if len(x) == 0 or len(y) == 0:
        return None
    if np.all(np.concatenate([x, y]) == x[0]):
        return 1.0
    method = "exact" if len(x) * len(y) <= 400 and len(set(np.concatenate([x, y]))) == len(x) + len(y) else "asymptotic"
    return float(mannwhitneyu(x, y, alternative="greater", method=method).pvalue)


def lag1_autocorr(x) -> float:
    """Lag-1 autocorrelation, clipped to [0, 0.95] (a negative estimate from a few readings is noise)."""
    x = np.asarray(x, float)
    if len(x) < 3 or np.allclose(x, x[0]):
        return 0.0
    d = x - x.mean()
    r = float(np.sum(d[1:] * d[:-1]) / np.sum(d * d))
    return float(min(0.95, max(0.0, r)))


def effective_n(n: int, r: float) -> float:
    """Effective number of independent readings for an AR(1)-like series."""
    return max(1.0, n * (1.0 - r) / (1.0 + r))


def pooled_autocorr(*groups) -> float:
    """r from several stretches, each centred on its own mean, so a step between them is not read as correlation."""
    num = den = 0.0
    for g in groups:
        g = np.asarray(g, float)
        if len(g) < 2:
            continue
        d = g - g.mean()
        num += float(np.sum(d[1:] * d[:-1]))
        den += float(np.sum(d * d))
    if den <= 0:
        return 0.0
    return float(min(0.95, max(0.0, num / den)))


def welch_one_sided_p(higher, lower, n_eff_x: float, n_eff_y: float) -> float | None:
    """One-sided Welch t-test that `higher` has the larger mean, with effective sample sizes."""
    x, y = np.asarray(higher, float), np.asarray(lower, float)
    if len(x) < 2 or len(y) < 2:
        return None
    diff = float(x.mean() - y.mean())
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    se2 = vx / n_eff_x + vy / n_eff_y
    if se2 <= 1e-12:
        return 0.0 if diff > 0 else 1.0
    tv = diff / np.sqrt(se2)
    num = se2 ** 2
    den = (vx / n_eff_x) ** 2 / max(n_eff_x - 1, 1e-6) + (vy / n_eff_y) ** 2 / max(n_eff_y - 1, 1e-6)
    df = max(1.0, num / den if den > 0 else n_eff_x + n_eff_y - 2)
    return float(t_dist.sf(tv, df))


def top_percentile_p(new, base, percentile: float, n_eff: float | None = None) -> tuple[float | None, float]:
    """P(at least k of n new readings above the baseline's percentile | usual for this person).

    With n_eff, k and n shrink in proportion, so correlated readings count for less.
    Returns (p, threshold).
    """
    new = np.asarray(new, float)
    q = float(np.percentile(np.asarray(base, float), percentile))
    n = len(new)
    if n == 0:
        return None, q
    k = int(np.sum(new > q))
    if n_eff is not None and n_eff < n:
        k = int(np.floor(k * n_eff / n))
        n = max(1, int(np.floor(n_eff)))
    if k == 0:
        return 1.0, q
    return float(binom.sf(k - 1, n, 1.0 - percentile / 100.0)), q


def spaced(readings: list, every: int) -> list:
    """Keep every `every`-th reading, counting back from the newest."""
    if every <= 1:
        return readings
    return readings[::-1][::every][::-1]


def min_rank_p(n_x: int, n_y: int) -> float:
    """Smallest one-sided p a rank test can give with these sample sizes (no ties): 1 / C(n_x + n_y, n_x)."""
    from math import comb
    return 1.0 / comb(n_x + n_y, n_x)


class TwoCheck:
    def __init__(self, cfg: TwoCheckConfig):
        self.cfg = cfg
        self.entries: deque = deque()
        self.tests: deque = deque()  # times of every test run, for alpha
        self.gate_open = False
        self.gate_opened_at: float | None = None
        self.last_test_t: float | None = None
        self.last_result: TwoCheckResult | None = None
        self.last_pass_t: float | None = None
        self.results: list[TwoCheckResult] = []
        self.last_steps_t = float("-inf")  # last window with walking motion (Team 3 day 4)
        self.resting_hr: float | None = None
        self.min_rise_override: float | None = None  # the per-person threshold (adaptive.py, Dec 31)

    # ------------------------------------------------------------------
    @property
    def gate_window_s(self) -> float:
        return self.cfg.gate_window_s or self.cfg.short_window_s

    def push(self, f: Features, hr_z: float | None, resting_hr: float | None = None) -> None:
        """Record one judged window. Poor and active windows are left out.

        resting_hr is the wearer's baseline heart rate, for the gate's bpm floor."""
        keep_s = max(2 * self.cfg.short_window_s, self.gate_window_s) + 2 * self.cfg.reading_s
        while self.entries and self.entries[0].t < f.t_end - keep_s:
            self.entries.popleft()
        if resting_hr is not None:
            self.resting_hr = float(resting_hr)
        if f.motion == MotionClass.ACTIVE:
            self.last_steps_t = f.t_end
        if f.hr is None or not f.hr_ok or f.signal_grade == "poor" or f.motion == MotionClass.ACTIVE:
            return
        self.entries.append(_Entry(f.t_end, float(f.hr), hr_z, f.motion == MotionClass.STILL, not f.asleep))

    def alpha(self, now: float) -> float:
        c = self.cfg
        self.tests = deque(t for t in self.tests if t >= now - WEEK_S)
        per_week = max(c.assumed_tests_per_week, float(len(self.tests)))
        return float(min(c.alpha_max, c.offers_per_week_for_alpha / per_week))

    def passed_recently(self, now: float) -> bool:
        return self.last_pass_t is not None and now - self.last_pass_t <= self.cfg.pass_hold_s

    # ------------------------------------------------------------------
    def _gate(self, now: float) -> bool:
        c = self.cfg
        if c.gate_no_steps_before_s > 0 and now - self.last_steps_t < c.gate_no_steps_before_s + self.gate_window_s:
            return False  # steps inside the gate's stretch or the quiet span before it
        new = _readings(self.entries, now - self.gate_window_s, now, c.reading_s)
        if len(new) < c.min_readings:
            return False
        rest = self.resting_hr
        min_rise = c.gate_min_rise_bpm if self.min_rise_override is None else self.min_rise_override
        if min_rise > 0 and rest is None:
            return False

        def raised(es) -> bool:
            zs = [e.z for e in es if e.z is not None]
            ok = all(e.still and (e.awake or not c.gate_needs_awake) for e in es)
            if not (ok and zs and float(np.median(zs)) >= c.gate_hr_z):
                return False
            return min_rise <= 0 or float(np.median([e.hr for e in es])) - rest >= min_rise

        flags = [raised(es) for _, _, es in new]
        return flags[-1] and sum(flags) / len(flags) >= c.gate_share

    def gate_only(self, now: float) -> bool:
        """Run the gate alone, with no tests (Team 3, Dec 31: the silent preset only lists)."""
        self.gate_open = self._gate(now)
        return self.gate_open

    def step(self, now: float, f: Features, baseline: Baseline) -> TwoCheckResult | None:
        """Call once per window after push(). Returns a result when the tests ran."""
        c = self.cfg
        was_open = self.gate_open
        self.gate_open = self._gate(now)
        if not self.gate_open:
            self.gate_opened_at = None
            return None
        if not was_open:
            self.gate_opened_at = now
        due = (not was_open) or self.last_test_t is None or now - self.last_test_t >= c.retest_s
        if not due:
            return None
        return self._test(now, f, baseline)

    def _test(self, now: float, f: Features, baseline: Baseline) -> TwoCheckResult:
        c = self.cfg
        self.last_test_t = now
        self.tests.append(now)
        alpha = self.alpha(now)
        new = [hr for _, hr, _ in _readings(self.entries, now - c.short_window_s, now, c.reading_s)]
        before = [hr for _, hr, _ in _readings(self.entries, now - 2 * c.short_window_s, now - c.short_window_s, c.reading_s)]
        base = self._baseline_readings(now, f, baseline)

        mode = c.reading_spacing
        if mode == "spaced":
            k = max(1, int(round(c.reading_spacing_s / c.reading_s)))
            new, before = spaced(new, k), spaced(before, k)
        r_short = pooled_autocorr(new, before) if mode == "autocorr" else 0.0
        need = c.min_readings if mode != "spaced" else max(2, c.min_readings // max(1, int(round(c.reading_spacing_s / c.reading_s))))
        if len(before) < need:
            short_p = None
        elif mode == "autocorr":
            short_p = welch_one_sided_p(new, before, effective_n(len(new), r_short), effective_n(len(before), r_short))
        else:
            short_p = _one_sided_rank_p(new, before)
        long_p = None
        base_needed = c.min_readings
        if c.long_test == "top_percentile":
            base_needed = max(c.min_readings, int(np.ceil(100.0 / max(1e-6, 100.0 - c.long_percentile))))
        if len(base) >= base_needed:
            if c.long_test == "kernel_landmarks":
                rng = np.random.default_rng(int(now) % (2 ** 32))
                ref = np.asarray(base, float)
                if len(ref) > 300:
                    ref = rng.choice(ref, 300, replace=False)
                res = kernel_landmarks_test(ref[:, None], np.asarray(new, float)[:, None], n_permutations=199, seed=int(now) % 1000)
                long_p = res.p_value if np.median(new) > np.median(ref) else 1.0
            elif c.long_test == "top_percentile":
                n_eff = effective_n(len(new), lag1_autocorr(new)) if mode == "autocorr" else None
                long_p, _ = top_percentile_p(new, base, c.long_percentile, n_eff)
            else:
                long_p = _one_sided_rank_p(new, base)

        floor = min_rank_p(len(new), len(before)) if before and mode != "autocorr" else None
        if short_p is None:
            reason = "short check: not enough readings just before"
        elif floor is not None and floor >= alpha:
            reason = (f"short check cannot reach alpha {alpha:.4f} with {len(new)} and {len(before)} readings "
                      f"(smallest possible p {floor:.4f}); lengthen two_check.short_window_s or raise the offer budget")
        elif long_p is None:
            reason = (f"long check: baseline older than {c.baseline_lag_days:g} days is too small "
                      f"({len(base)} readings, {base_needed} needed)")
        elif short_p >= alpha and long_p >= alpha:
            reason = "neither check agrees"
        elif short_p >= alpha:
            reason = "long check agrees, short check does not (no recent change)"
        elif long_p >= alpha:
            reason = "short check agrees, long check does not (usual for this person)"
        else:
            reason = "both checks agree"
        passed = short_p is not None and long_p is not None and short_p < alpha and long_p < alpha
        if passed:
            self.last_pass_t = now
        r = TwoCheckResult(now, short_p, long_p, alpha, passed, len(new), len(before), len(base), reason)
        self.last_result = r
        self.results.append(r)
        return r

    def _baseline_readings(self, now: float, f: Features, baseline: Baseline) -> list[float]:
        """Baseline heart rate for this time of day, older than the lag, one reading per minute."""
        cut = now - self.cfg.baseline_lag_days * DAY_S
        rows = [(t, row["hr"]) for t, row in baseline.rows.get(bin_of(f, baseline.cfg), []) if t <= cut and row.get("hr") is not None]
        buckets: dict = {}
        for t, hr in rows:
            buckets.setdefault(int(t // self.cfg.reading_s), []).append(hr)
        return [float(np.median(v)) for v in buckets.values()]

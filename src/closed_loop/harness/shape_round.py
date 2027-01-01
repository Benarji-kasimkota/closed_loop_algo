"""T11: Team 3's shape round for the rise-slope and two-signal rules (sec 14, Dec 31).

For each gate preset, every recording is replayed three ways: the rules off, the rules on,
and the rules on with skin conductance as a veto (Part B). A fourth replay of the first
preset uses Team 3 14.3's looser minute (4 of 6 parts instead of 5 of 6) for comparison.

* R1, R2: openings outside the stress task with the rules on (zero on the daily preset;
  zero on the weekly preset, where a full pass needs 336 h of long-wear with none).
* R3: the rules keep at least 80% of the stress-task openings (70% with the veto).
* R4: they remove at least 30% of the openings outside the stress task, if there are at
  least 5 with the rules off.
* R5: rises injected into this recording's own quiet minutes, three kinds (fast, slow,
  late jump), each read by the rise-slope rule. Fast rises and late jumps must keep their
  live offer; slow rises must take the extra-margin path or the evening list. How many slow
  rises were actually read as slow (rather than stopped by the drift guard) is reported
  beside it. The injected stretch has no 2 h of history before the pre-level, so the drift
  guard has no vote there unless the recording itself provides it. Run at each pre-level gap in
  ``compare_pre_gap_s`` (Team 3's old 15 min and the new 40 min, side by side).
* R6: safety flags are the same, at the same times, with the rules off and on.

Also reported: catch rate by onset type (each stress task's first opening with the rules
off, read by the slope rule, and whether the rules-on run still opened during it), and
the 4-of-6 versus 5-of-6 count of stress-task minutes marked unknown.

Every number is Team 3's placeholder in ``runner.DEFAULT_LIMITS["T11_shape"]``.
"""

from __future__ import annotations

from dataclasses import replace

import math

import numpy as np

from ..config import Config
from ..presets import apply_preset
from ..shape_rules import EVENING, FAST, LIVE, NO_RISE, NOT_JUDGED, PLATEAU, SLOW, UNKNOWN, Minute, inject_rise, rise_slope
from .loaders import Recording

KINDS = ("fast", "slow", "late_jump")
ONSETS = (FAST, SLOW, PLATEAU, NO_RISE, NOT_JUDGED)


def variants(pcfg: Config) -> dict:
    off = replace(pcfg.shape, rise_slope=False, two_signal=False, eda_mode="off")
    on = replace(pcfg.shape, rise_slope=True, two_signal=True, eda_mode="off")
    return {"off": replace(pcfg, shape=off), "on": replace(pcfg, shape=on),
            "veto": replace(pcfg, shape=replace(on, eda_mode="veto"))}


def minutes_from_rows(rows: list) -> list[Minute]:
    """One row a minute from replay rows: the median good heart rate, and whether the minute agreed."""
    by: dict = {}
    for r in rows:
        by.setdefault(int(r["t"] // 60.0), []).append(r)
    out = []
    for m in sorted(by):
        rs = by[m]
        hrs = [r["hr"] for r in rs if r.get("hr") is not None and r.get("hr_ok", True) and r.get("grade") != "poor"]
        ag = [r.get("minute_agrees") for r in rs]
        out.append(Minute(60.0 * (m + 1), float(np.median(hrs)) if hrs else None,
                          True if True in ag else None))
    return out


def quiet_stretches(rows: list, need_min: int) -> list[list[float | None]]:
    """Runs of still, non-stress minutes, at least need_min long (a few poor minutes allowed)."""
    by: dict = {}
    for r in rows:
        by.setdefault(int(r["t"] // 60.0), []).append(r)
    runs, cur, last = [], [], None
    for m in sorted(by):
        rs = by[m]
        ok = all(r.get("motion") == "still" for r in rs) and all(r.get("event") != "during" for r in rs) \
            and not any(r.get("asleep") for r in rs)
        hrs = [r["hr"] for r in rs if r.get("hr") is not None and r.get("grade") != "poor"]
        if not ok or (last is not None and m != last + 1):
            if len(cur) >= need_min:
                runs.append(cur)
            cur = []
        if ok:
            cur.append(float(np.median(hrs)) if hrs else None)
        last = m
    if len(cur) >= need_min:
        runs.append(cur)
    return [r for r in runs if sum(x is None for x in r) <= 0.2 * len(r)]


def r5_injections(rows: list, cfg: Config, floor: float, per_type: int, pre_gap_s: float, seed: int = 0) -> dict:
    """Inject per_type rises of each kind into quiet minutes and read each with the slope rule."""
    sc = replace(cfg.shape, pre_gap_s=pre_gap_s, rise_slope=True)
    held = int(round((cfg.two_check.gate_window_s or cfg.two_check.short_window_s) / 60.0))
    pre = int(round(sc.pre_len_s / 60.0))
    gap = int(round(sc.pre_gap_s / 60.0))
    need = pre + gap + held + 2
    runs = quiet_stretches(rows, need)
    out = {k: {"n": 0, "read_fast": 0, "read_slow": 0, "live": 0, "evening": 0, "live_without_margin": 0,
               "late_jump_flagged": 0, "drift_guard": 0, "pass": 0} for k in KINDS}
    if not runs:
        return {"quiet_stretches": 0, "pre_gap_s": pre_gap_s, "by_kind": out}
    rng = np.random.default_rng(seed)
    for kind in KINDS:
        for _ in range(per_type):
            run = runs[int(rng.integers(len(runs)))]
            i0 = int(rng.integers(0, len(run) - need + 1))
            quiet = run[i0:i0 + need]
            good = [x for x in quiet if x is not None]
            rest = float(np.median(good)) if good else None
            amp = float(rng.uniform(floor + 2.0, floor + 15.0))
            if kind == "fast":
                ramp, jump = int(rng.integers(3, 9)), 0
            elif kind == "slow":
                ramp, jump = int(rng.integers(25, 41)), 0
            else:
                ramp, jump = int(rng.integers(20, 31)), 3
            ramp = min(ramp, need - held - 1)
            rows_m = inject_rise(quiet, 0.0, ramp, amp, held, jump)
            t1 = rows_m[-1].t
            v = rise_slope(rows_m, t1 - held * 60.0, t1, rest, floor, sc)
            o = out[kind]
            o["n"] += 1
            o["read_fast"] += v.onset == FAST
            o["read_slow"] += v.onset == SLOW
            o["live"] += v.action == LIVE
            o["evening"] += v.action == EVENING
            o["late_jump_flagged"] += bool(v.late_jump)
            o["drift_guard"] += v.reason.startswith("drift guard")
            margin = rest is not None and amp >= floor + sc.slow_extra_bpm
            if kind == "slow" and v.action == LIVE and not margin:
                o["live_without_margin"] += 1
            if kind == "fast":
                o["pass"] += v.action == LIVE
            elif kind == "slow":
                # Team 3 R5: a slow rise takes the margin path or the evening list, never a live offer without the margin
                o["pass"] += v.action == EVENING or (v.action == LIVE and margin)
            else:
                o["pass"] += v.action == LIVE
    return {"quiet_stretches": len(runs), "pre_gap_s": pre_gap_s, "by_kind": out}


def _openings(rows: list) -> dict:
    live_in = sum(1 for r in rows if r.get("two_check") and r.get("event") == "during")
    live_out = sum(1 for r in rows if r.get("two_check") and r.get("event") != "during")
    held = {a: sum(1 for r in rows if r.get("shape") == a) for a in (EVENING, UNKNOWN)}
    return {"during": live_in, "outside": live_out, "evening": held[EVENING], "unknown": held[UNKNOWN]}


def _safety(rows: list) -> list:
    return [(round(r["t"], 1), tuple(sorted(r["flags"]))) for r in rows if r.get("flags")]


def _events(rows: list) -> list[tuple[float, float]]:
    spans, start, prev = [], None, None
    for r in rows:
        if r.get("event") == "during":
            if start is None:
                start = r["t"]
            prev = r["t"]
        elif start is not None:
            spans.append((start, prev))
            start = None
    if start is not None:
        spans.append((start, prev))
    return spans


def catch_by_onset(off_rows: list, on_rows: list, cfg: Config, floor: float, rest: float | None) -> dict:
    mins = minutes_from_rows(off_rows)
    held = cfg.two_check.gate_window_s or cfg.two_check.short_window_s
    out = {k: {"stress_tasks": 0, "caught_off": 0, "caught_on": 0} for k in ONSETS}
    for t0, t1 in _events(off_rows):
        first = next((r["t"] for r in off_rows if r.get("two_check") and t0 <= r["t"] <= t1), None)
        if first is None:
            kind = NOT_JUDGED
        else:
            kind = rise_slope(mins, first - held, first, rest, floor, cfg.shape).onset
        o = out.get(kind, out[NOT_JUDGED])
        o["stress_tasks"] += 1
        o["caught_off"] += first is not None
        o["caught_on"] += any(r.get("two_check") and t0 <= r["t"] <= t1 for r in on_rows)
    return out


def _unknown_minutes(rows: list) -> dict:
    during = [r for r in rows if r.get("event") == "during" and r.get("hr_ok", True)]
    unk = sum(1 for r in during if r.get("minute_agrees") is None)
    return {"windows": len(during), "unknown": unk, "share": None if not during else unk / len(during)}


class ShapeRun:
    """Scores the shape rules for each preset over recordings one at a time."""

    def __init__(self, cfg: Config, presets: dict, limits: dict):
        from .runner import DEFAULT_LIMITS, EVENT_NEAR_S
        self.cfg = cfg
        self.lim = (limits or DEFAULT_LIMITS).get("T11_shape", DEFAULT_LIMITS["T11_shape"])
        self.near_s = float((limits or DEFAULT_LIMITS).get("T4", {}).get("false_alarm_min_distance_s", EVENT_NEAR_S))
        self.presets = presets
        self.first = next(iter(presets))
        self.acc: dict = {n: {"open": {v: {"during": 0, "outside": 0, "evening": 0, "unknown": 0} for v in ("off", "on", "veto")},
                              "waking_hours": 0.0, "safety_same": True, "safety_diffs": 0,
                              "r5": {}, "onset": {k: {"stress_tasks": 0, "caught_off": 0, "caught_on": 0} for k in ONSETS},
                              "unknown": {"5_of_6": {"windows": 0, "unknown": 0}, "4_of_6": {"windows": 0, "unknown": 0}},
                              "during_4_of_6": 0, "recordings": 0}
                    for n in presets}

    def add(self, rec: Recording) -> None:
        from .runner import replay
        for n, preset in self.presets.items():
            pcfg = apply_preset(self.cfg, preset) if preset else self.cfg
            a = self.acc[n]
            vs = variants(pcfg)
            reps = {k: replay(rec, c, near_s=self.near_s) for k, c in vs.items()}
            floor = float(pcfg.two_check.gate_min_rise_bpm)
            for k, rep in reps.items():
                for kk, vv in _openings(rep["rows"]).items():
                    a["open"][k][kk] += vv
            hop = pcfg.signal.hop_s
            a["waking_hours"] += sum(1 for r in reps["on"]["rows"] if not r.get("asleep") and r.get("armed", True)
                                     and r.get("event") != "during") * hop / 3600.0
            s_off, s_on = _safety(reps["off"]["rows"]), _safety(reps["on"]["rows"])
            if s_off != s_on:
                a["safety_same"] = False
                a["safety_diffs"] += len(set(s_off) ^ set(s_on))
            rest = reps["off"]["loop"].actions.resting_hr
            for k, v in catch_by_onset(reps["off"]["rows"], reps["on"]["rows"], vs["on"], floor, rest).items():
                for kk in v:
                    a["onset"][k][kk] += v[kk]
            for gap in self.lim.get("compare_pre_gap_s", [vs["on"].shape.pre_gap_s]):
                r5 = r5_injections(reps["off"]["rows"], vs["on"], floor, int(self.lim.get("R5_per_type", 200)), float(gap),
                                   seed=a["recordings"])
                g = a["r5"].setdefault(str(int(gap)), {"quiet_stretches": 0,
                                                       "by_kind": {k: {} for k in KINDS}})
                g["quiet_stretches"] += r5["quiet_stretches"]
                for kind, d in r5["by_kind"].items():
                    for kk, vv in d.items():
                        g["by_kind"][kind][kk] = g["by_kind"][kind].get(kk, 0) + vv
            u5 = _unknown_minutes(reps["on"]["rows"])
            a["unknown"]["5_of_6"]["windows"] += u5["windows"]
            a["unknown"]["5_of_6"]["unknown"] += u5["unknown"]
            if n == self.first:
                c4 = replace(vs["on"], pulse_quality=replace(vs["on"].pulse_quality, minute_min_pass=4))
                r4 = replay(rec, c4, near_s=self.near_s)
                u4 = _unknown_minutes(r4["rows"])
                a["unknown"]["4_of_6"]["windows"] += u4["windows"]
                a["unknown"]["4_of_6"]["unknown"] += u4["unknown"]
                a["during_4_of_6"] += _openings(r4["rows"])["during"]
            a["recordings"] += 1

    def results(self) -> list[dict]:
        L = self.lim
        out = []
        for n, a in self.acc.items():
            o = a["open"]
            daily = "day" in n
            r12_key = "R1_daily_openings_outside_stress" if daily else "R2_weekly_openings_outside_stress"
            r12 = {"openings_outside_stress": o["on"]["outside"], "limit": L.get(r12_key, 0),
                   "waking_hours": round(a["waking_hours"], 1),
                   "pass": o["on"]["outside"] <= L.get(r12_key, 0)}
            if not daily:
                r12["full_pass_needs_hours"] = L.get("R2_full_pass_hours", 336)
                r12["enough_hours"] = a["waking_hours"] >= L.get("R2_full_pass_hours", 336)

            def keep(v):
                return None if o["off"]["during"] == 0 else o[v]["during"] / o["off"]["during"]
            r3 = {"stress_openings_off": o["off"]["during"], "kept_on": keep("on"), "kept_veto": keep("veto"),
                  "limit_on": L.get("R3_keep_stress_openings", 0.8), "limit_veto": L.get("R3_keep_stress_openings_veto", 0.7)}
            r3["pass"] = None if r3["kept_on"] is None else (r3["kept_on"] >= r3["limit_on"]
                                                             and r3["kept_veto"] >= r3["limit_veto"])
            n_off = o["off"]["outside"]
            removed = None if n_off == 0 else (n_off - o["on"]["outside"]) / n_off
            r4 = {"outside_openings_off": n_off, "outside_openings_on": o["on"]["outside"], "removed": removed,
                  "limit": L.get("R4_remove_outside_openings", 0.3), "min_openings": L.get("R4_min_openings", 5)}
            r4["pass"] = None if n_off < r4["min_openings"] else removed >= r4["limit"]
            r5 = {}
            for gap, g in a["r5"].items():
                bk = g["by_kind"]
                share = {k: (None if not bk[k].get("n") else bk[k]["pass"] / bk[k]["n"]) for k in KINDS}
                r5[gap] = {"quiet_stretches": g["quiet_stretches"], "by_kind": bk, "pass_share": share,
                           "slow_live_without_margin": bk["slow"].get("live_without_margin", 0),
                           "pass": None if not g["quiet_stretches"] else all(v == 1.0 for v in share.values())}
            u = a["unknown"]
            sh5 = None if not u["5_of_6"]["windows"] else u["5_of_6"]["unknown"] / u["5_of_6"]["windows"]
            sh4 = None if not u["4_of_6"]["windows"] else u["4_of_6"]["unknown"] / u["4_of_6"]["windows"]
            drop = None
            if n == self.first and a["during_4_of_6"]:
                drop = 1.0 - o["on"]["during"] / a["during_4_of_6"]
            u45 = {"unknown_share_5_of_6": sh5, "unknown_share_4_of_6": sh4 if n == self.first else None,
                   "stress_openings_5_of_6": o["on"]["during"],
                   "stress_openings_4_of_6": a["during_4_of_6"] if n == self.first else None,
                   "5_of_6_drops_share": drop, "limit": L.get("unknown_4_of_6_drop_share", 0.2),
                   "keep_5_of_6": None if drop is None else drop <= L.get("unknown_4_of_6_drop_share", 0.2)}
            out.append({"test": "T11_shape", "preset": n, "recordings": a["recordings"], "openings": o,
                        "R1": r12 if daily else None, "R2": None if daily else r12,
                        "R3": r3, "R4": r4, "R5": r5,
                        "R6": {"safety_identical": a["safety_same"], "differences": a["safety_diffs"],
                               "pass": a["safety_same"]},
                        "catch_by_onset": a["onset"], "unknown_4_vs_5": u45})
        return out


def shape_round(recordings: list[Recording], cfg: Config | None = None, presets: dict | None = None,
                limits: dict | None = None) -> list[dict]:
    run = ShapeRun(cfg or Config(), presets or {"main": {}}, limits or {})
    for rec in recordings:
        run.add(rec)
    return run.results()


# ---------------------------------------------------------------- Team 3 M8 and M9 (doc 15.7 and 15.8, Jan 1)
R5_GRID = {"_note": "Team 3 15.7 M8 (Jan 1): injected-rise grid, placeholders",
           "amps_bpm": [12.0, 20.0, 30.0], "reach70_min": [2, 5, 10, 20, 40], "held_min": [5, 8, 15],
           "per_cell": 20, "min_people": 10, "min_per_cell": 200, "gaps_s": [900.0, 2400.0],
           "fast_reach_max_min": 10, "fast_keep": 0.9, "quiet_before_ramp_min": 10}

R5B = {"_note": "Team 3 15.7 M9 (Jan 1): a step 2 to 3 h before the held window goes to the evening list",
       "step_before_min": [120, 180], "step_bpm": [10.0, 20.0], "held_min": 10, "per_person": 20}


def _rest_of(run: list) -> float | None:
    good = [x for x in run if x is not None]
    return float(np.median(good)) if good else None


def r5_grid(people: dict, cfg: Config, floor: float, grid: dict | None = None, seed: int = 0) -> dict:
    """Team 3 M8: rises of +12, +20 and +30 bpm that reach 70% in 2 to 40 min (ramp X / 0.7) and are
    held 5, 8 or 15 min, injected into each person's own quiet minutes and read by the slope rule.

    people: {name: replay rows with the rules off}. Every gap in ``gaps_s`` reads the same stretches,
    which are long enough for the longest gap (Team 3: a 40-min stretch for both gaps). A cell is
    judged only with at least ``min_per_cell`` injections from at least ``min_people`` people.

    The ramp is never cut (Team 3 15.9): a stretch holds 10 quiet minutes, the whole ramp and the
    held window, or the pre-level, the longest gap and the held window, whichever is longer (about
    80 min for the 40-min climb; lab recordings are often too short, BIG IDEAs and ADARP are not).
    When the ramp starts before the pre-level, the pre-level sits on the foot of the ramp: the cell
    is scored with the usual slow-rise mark and reported on its own line as "longer than the rule's
    window".
    """
    g = grid or R5_GRID
    pre = int(round(cfg.shape.pre_len_s / 60.0))
    gap_max = int(round(max(g["gaps_s"]) / 60.0))
    rng = np.random.default_rng(seed)
    cells: dict = {}
    for name, rows in people.items():
        stretches: dict = {}
        for held in g["held_min"]:
            for amp in g["amps_bpm"]:
                for reach in g["reach70_min"]:
                    ramp = int(math.ceil(reach / 0.7))
                    need = max(pre + gap_max + held + 2, int(g.get("quiet_before_ramp_min", 10)) + ramp + held)
                    if need not in stretches:
                        stretches[need] = quiet_stretches(rows, need)
                    runs = stretches[need]
                    if not runs:
                        continue
                    rest = _rest_of([x for r in runs for x in r])
                    for _ in range(int(g["per_cell"])):
                        run = runs[int(rng.integers(len(runs)))]
                        i0 = int(rng.integers(0, len(run) - need + 1))
                        rows_m = inject_rise(run[i0:i0 + need], 0.0, ramp, amp, held, 0)
                        t1 = rows_m[-1].t
                        for gap in g["gaps_s"]:
                            sc = replace(cfg.shape, pre_gap_s=float(gap), rise_slope=True)
                            v = rise_slope(rows_m, t1 - held * 60.0, t1, rest, floor, sc)
                            c = cells.setdefault((float(gap), amp, reach, held), {"n": 0, "people": set(), "live": 0,
                                                                                  "evening": 0, "read_fast": 0,
                                                                                  "read_slow": 0, "plateau": 0,
                                                                                  "slow_mark": 0, "ramp_min": ramp})
                            c["n"] += 1
                            c["people"].add(name)
                            c["live"] += v.action == LIVE
                            c["evening"] += v.action == EVENING
                            c["read_fast"] += v.onset == FAST
                            c["read_slow"] += v.onset == SLOW
                            c["plateau"] += v.onset == PLATEAU
                            # Team 3 R5 slow-rise mark: the evening list, or a live offer only with the margin
                            margin = amp >= floor + sc.slow_extra_bpm
                            c["slow_mark"] += v.action == EVENING or (v.action == LIVE and margin)
    out = []
    for (gap, amp, reach, held), c in sorted(cells.items()):
        n = c["n"]
        out.append({"gap_s": gap, "amp_bpm": amp, "reach70_min": reach, "held_min": held, "n": n,
                    "people": len(c["people"]), "judged": n >= g["min_per_cell"] and len(c["people"]) >= g["min_people"],
                    "fast_spec": reach <= g["fast_reach_max_min"], "ramp_min": c["ramp_min"],
                    "longer_than_window": c["ramp_min"] > pre + gap / 60.0,
                    **{f"{k}_share": c[k] / n for k in ("live", "evening", "read_fast", "read_slow", "plateau",
                                                        "slow_mark")}})
    fast = [c for c in out if c["fast_spec"] and c["gap_s"] == float(cfg.shape.pre_gap_s)]
    fast_judged = [c for c in fast if c["judged"]]
    n_f = sum(c["n"] for c in fast_judged)
    kept = None if not n_f else sum(c["live_share"] * c["n"] for c in fast_judged) / n_f
    slow = [c for c in out if not c["fast_spec"] and c["judged"]]

    def slow_line(cs):
        n = sum(c["n"] for c in cs)
        return {"cells": len(cs), "n": n, "slow_mark_share": None if not n else
                sum(c["slow_mark_share"] * c["n"] for c in cs) / n}
    slow_report = {"within_window": slow_line([c for c in slow if not c["longer_than_window"]]),
                   "longer_than_the_rules_window": slow_line([c for c in slow if c["longer_than_window"]])}
    return {"cells": out, "people": len(people), "slow_rises": slow_report, "fast_kept": kept, "fast_keep_limit": g["fast_keep"],
            "fast_cells_judged": len(fast_judged), "fast_cells": len(fast),
            "judged": bool(fast) and len(fast_judged) == len(fast),
            "pass": None if not fast or len(fast_judged) < len(fast) or kept is None else kept >= g["fast_keep"]}


def r5b_step(people: dict, cfg: Config, floor: float, spec: dict | None = None, seed: int = 0) -> dict:
    """Team 3 M9 (R5b): heart rate steps up 2 to 3 h before the held window and stays up. The rise over
    the pre-level is then small, so the moment must go to the evening list (drift guard or plateau),
    never a live offer. Also checked: a drift window with under 60 good minutes never blocks by itself."""
    s = spec or R5B
    sc = replace(cfg.shape, rise_slope=True)
    held = int(s["held_min"])
    rng = np.random.default_rng(seed)
    res = {"n": 0, "people": 0, "evening": 0, "live": 0, "by_drift_guard": 0, "by_plateau": 0,
           "thin_guard_n": 0, "thin_guard_blocked": 0}
    for name, rows in people.items():
        need = max(s["step_before_min"]) + held + 2
        runs = quiet_stretches(rows, need)
        if not runs:
            continue
        res["people"] += 1
        rest = _rest_of([x for r in runs for x in r])
        for _ in range(int(s["per_person"])):
            run = runs[int(rng.integers(len(runs)))]
            i0 = int(rng.integers(0, len(run) - need + 1))
            quiet = run[i0:i0 + need]
            before = int(rng.integers(min(s["step_before_min"]), max(s["step_before_min"]) + 1))
            amp = float(rng.uniform(min(s["step_bpm"]), max(s["step_bpm"])))
            k = need - before
            rows_m = [Minute(60.0 * (i + 1), None if x is None else x + (amp if i >= k else 0.0), True)
                      for i, x in enumerate(quiet)]
            t1 = rows_m[-1].t
            v = rise_slope(rows_m, t1 - held * 60.0, t1, rest, floor, sc)
            res["n"] += 1
            res["evening"] += v.action == EVENING
            res["live"] += v.action == LIVE
            res["by_drift_guard"] += bool(getattr(v, "drift_held", False))
            res["by_plateau"] += v.onset == PLATEAU
            # thin guard: blank the drift window to under the minimum good minutes
            pre_t0 = t1 - held * 60.0 - sc.pre_gap_s - sc.pre_len_s
            keep_n = max(0, int(sc.drift_min_good_minutes) - 1)
            drift_idx = [i for i, m in enumerate(rows_m) if pre_t0 - sc.drift_s < m.t <= pre_t0]
            thin = list(rows_m)
            for i in drift_idx[:max(0, len(drift_idx) - keep_n)]:
                thin[i] = Minute(thin[i].t, None, True)
            v2 = rise_slope(thin, t1 - held * 60.0, t1, rest, floor, sc)
            res["thin_guard_n"] += 1
            res["thin_guard_blocked"] += bool(getattr(v2, "drift_held", False))
    n = res["n"]
    res["evening_share"] = None if not n else res["evening"] / n
    res["pass"] = None if not n else (res["live"] == 0 and res["thin_guard_blocked"] == 0)
    return res

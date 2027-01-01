"""Test round 1 (Team 3 doc sections 15.6 and 15.7, Phase B day 6, Jan 1).

Runs on your own laptop with your own downloads (tools/run_round1.py). Nothing is
uploaded. Every number here is Team 3's placeholder and lives in ``ROUND1_LIMITS`` or
``TUNING_GRID``, so a team can change it without touching the code.

The round has three steps, in this order:

1. **Split.** WESAD and PPG-DaLiA people are split with a fixed seed into 8 tuning
   and 7 test people per dataset. The lists go into every results file.
2. **Tune.** Every setting in ``TUNING_GRID`` (fast-rise limit 5, 10 or 15 min; a minute
   agrees with 4 or 5 of its 6 parts; skin conductance off, veto or require; slow-rise
   margin +3, +5 or +8 bpm) is replayed on the tuning people only. The choice rule:
   keep the settings that pass R3 and R6 on the tuning people, then take the one that
   removes the most look-alike openings (R4); on a tie, the one that holds back fewer
   offers. The choice is frozen: its overrides and config hash are written to
   ``frozen.json``, which you commit.
3. **Test once.** The test people, plus Test B (Stress-Predict, BIG IDEAs, ADARP), run
   with the frozen config. The harness refuses test people without a frozen config
   whose hash matches, and refuses a second test run of the same frozen config unless
   you pass --retest, which is written into the results.

What is scored (Team 3 15.7, agreed with Teams 1 and 2):

* **Five label groups** (``DEFAULT_LABEL_GROUPS``, configurable by JSON): calm rest, lab
  stress, exercise, known arousal without distress, unknown.
* **Openings** are counted once per 30 minutes (Team 3 M6): openings less than
  ``merge_openings_s`` apart are one.
* **R3** (keep stress-task openings): judged only on WESAD people whose own anxiety score
  rose after the stress task, and only on tasks with at least ``history_s`` of recording
  before them. All people are reported beside it. Stress-Predict tasks are judged with the
  same history rule. ADARP taps, nurse and exam are reported, never judged. Fail under 80%
  (70% with the skin-conductance veto). Fewer than 10 stress openings is "too few to judge",
  and every share carries a 95% interval.
* **Offer budget**: in the lab sets, openings in calm rest, exercise and known arousal
  count; driving and working (unknown) are listed, not counted. In BIG IDEAs every waking
  opening counts.
* **Look-alike report** (R4): exercise and known arousal, rules off against rules on. Fail if
  the rules remove under 30%. Lunch gets its own line, split by motion grade.
* **R6**: safety flags identical with the rules off and on, and a response or movement
  always cancels the countdown.
* **R7** (new): fail if more than 5% of the minutes the rules trust are more than 10 bpm off
  the chest ECG (PPG-DaLiA's ECG heart rate, or WESAD's chest ECG through ecg.r_peaks).
* **Other fail marks**: the test share more than 15 points below tuning; one person making
  more than half the openings means the result is also reported without them.
* **Per person and per dataset rows** for every count (Team 3 M7).

The injected rises in long-wear data (shape_round R5 and the R5 grid, Team 3 M8) are the
main test of the slope rule; round 1 runs them on BIG IDEAs and ADARP.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .. import __version__
from ..config import Config
from .loaders import Recording

GROUPS = ("calm_rest", "lab_stress", "exercise", "known_arousal", "unknown")
BUDGET_GROUPS = ("calm_rest", "exercise", "known_arousal")
LOOKALIKE_GROUPS = ("exercise", "known_arousal")

# Team 3 15.7 with Team 2's sensing doc 17 and Team 1's answer on amusement, driving and lunch.
DEFAULT_LABEL_GROUPS = {
    "WESAD": {"baseline": "calm_rest", "meditation": "calm_rest", "stress": "lab_stress",
              "amusement": "known_arousal"},
    "PPG-DaLiA": {"sitting": "calm_rest", "walking": "exercise", "stairs": "exercise", "cycling": "exercise",
                  "table_soccer": "exercise", "lunch": "known_arousal", "driving": "unknown", "working": "unknown"},
    "Stress-Predict": {"rest": "calm_rest", "stress_task": "lab_stress"},
}

TUNING_GRID = {
    "shape.fast_rise_s": [300.0, 600.0, 900.0],
    "pulse_quality.minute_min_pass": [4, 5],
    "shape.eda_mode": ["off", "veto", "require"],
    "shape.slow_extra_bpm": [3.0, 5.0, 8.0],
}

ROUND1_LIMITS = {
    "_note": "Team 3 doc 15.6 and 15.7 (Jan 1): round 1 fail marks, all placeholders",
    "n_tune": 8, "split_seed": 20270101, "split_datasets": ["WESAD", "PPG-DaLiA"],
    "merge_openings_s": 1800.0, "history_s": 3600.0,
    "R3_keep": 0.8, "R3_keep_veto": 0.7, "min_openings": 10, "test_drop_points": 15.0,
    "R4_remove": 0.3, "R7_off_bpm": 10.0, "R7_max_share": 0.05, "one_person_share": 0.5,
    "judge_r3": ["WESAD", "Stress-Predict"], "report_only": ["nurse", "exam", "ADARP-taps", "MMASH"],
    "wesad_stai_reverse_items": [1, 4, 6],
}


# ---------------------------------------------------------------- label groups and the split
def load_groups(path: str | Path | None = None) -> dict:
    if path is None:
        return DEFAULT_LABEL_GROUPS
    raw = json.loads(Path(path).read_text())
    return {k: v for k, v in raw.items() if not k.startswith("_")}


def group_of(dataset: str, condition: str | None, groups: dict) -> str:
    if condition is None:
        return "unknown"
    return groups.get(dataset, {}).get(condition, "unknown")


def split_people(recs: list[Recording], lim: dict | None = None) -> dict:
    """Fixed-seed split of each split dataset into tuning and test people."""
    lim = lim or ROUND1_LIMITS
    out = {}
    by: dict = {}
    for r in recs:
        by.setdefault(r.dataset, set()).add(r.subject)
    for ds, subs in sorted(by.items()):
        subs = sorted(subs)
        if ds not in lim["split_datasets"]:
            out[ds] = {"tune": [], "test": subs}
            continue
        order = np.random.default_rng(int(lim["split_seed"])).permutation(len(subs))
        picked = [subs[i] for i in order]
        n = min(int(lim["n_tune"]), len(subs) // 2 + len(subs) % 2)
        out[ds] = {"tune": sorted(picked[:n]), "test": sorted(picked[n:])}
    return out


def pick(recs: list[Recording], split: dict, part: str) -> list[Recording]:
    return [r for r in recs if r.subject in set(split.get(r.dataset, {}).get(part, []))]


# ---------------------------------------------------------------- WESAD's own anxiety score
def wesad_stai(quest_csv: str | Path, reverse_items=(1, 4, 6)) -> dict | None:
    """WESAD's six-item STAI after the baseline and after the stress task (TSST).

    The quest file lists the conditions in their order (# ORDER) and one # STAI row per
    condition in that order, reading periods left out. Items are scored 1 to 4; the calm
    items (developers' reading of the WESAD readme: 1 at ease, 4 relaxed, 6 pleasant) are
    reversed so a higher score means more anxious. Team 1 to check the item order.
    """
    rows = []
    with open(quest_csv, newline="") as fh:
        for r in csv.reader(fh, delimiter=";"):
            if r and r[0].strip():
                rows.append([c.strip() for c in r])
    order = next((r[1:] for r in rows if r[0].upper() == "# ORDER"), None)
    stai = [r[1:] for r in rows if r[0].upper() == "# STAI"]
    if not order or not stai:
        return None
    conds = [c for c in order if c and "read" not in c.lower()]

    def score(vals):
        nums = []
        for v in vals:
            try:
                nums.append(float(v))
            except ValueError:
                pass
        nums = nums[:6]
        if len(nums) < 6:
            return None
        return float(sum((5.0 - x) if i + 1 in set(reverse_items) else x for i, x in enumerate(nums)))

    scores = {c: score(stai[i]) for i, c in enumerate(conds) if i < len(stai)}
    base = next((v for c, v in scores.items() if c.lower().startswith("base")), None)
    tsst = next((v for c, v in scores.items() if c.upper().startswith("TSST")), None)
    if base is None or tsst is None:
        return None
    return {"baseline": base, "tsst": tsst, "rose": tsst > base}


def wesad_anxiety(root: str | Path, subjects, reverse_items=(1, 4, 6)) -> dict:
    root = Path(root)
    out = {}
    for s in subjects:
        hits = sorted(root.rglob(f"{s}_quest.csv"))
        out[s] = wesad_stai(hits[0], reverse_items) if hits else None
    return out


# ---------------------------------------------------------------- statistics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, c - h), 3), round(min(1.0, c + h), 3))


# ---------------------------------------------------------------- one replay scored
def openings(rows: list, merge_s: float) -> list[dict]:
    """Opening onsets, counted once per merge_s (Team 3 M6)."""
    out, last = [], None
    for r in rows:
        if r.get("two_check"):
            if last is None or r["t"] - last >= merge_s:
                out.append(r)
            last = r["t"]
    return out


def tasks(rec: Recording, groups: dict) -> list[tuple[float, float]]:
    return [(a, b) for a, b, c in rec.segments if group_of(rec.dataset, c, groups) == "lab_stress"]


def countdown_respects_movement(rows: list) -> dict:
    """R6 second part: a response or movement always cancels the countdown in replay."""
    active, bad, seen = False, 0, 0
    for r in rows:
        cmds = r.get("commands", [])
        if "start_countdown" in cmds:
            active, seen = True, seen + 1
            continue
        if not active:
            continue
        if "stop_countdown" in cmds or "call_emergency" in cmds or "show_call_button" in cmds:
            active = False
            continue
        if r.get("motion") != "still":
            bad += 1
            active = False
    return {"countdowns": seen, "moved_without_cancel": bad, "pass": bad == 0}


def r7_minutes(rec: Recording, rows: list, off_bpm: float) -> dict:
    """R7: minutes the rules trust (the minute agrees, good or fair signal) against the chest ECG."""
    ref_t = ref_hr = None
    if rec.hr_ref is not None:
        ref_t, ref_hr = np.asarray(rec.hr_ref[0], float), np.asarray(rec.hr_ref[1], float)
    elif rec.ecg is not None and len(rec.ecg):
        from .ecg import r_peaks
        pk = r_peaks(rec.ecg, rec.ecg_fs)
        if len(pk) > 2:
            rr = np.diff(pk)
            ok = (rr > 0.3) & (rr < 2.0)
            ref_t, ref_hr = pk[1:][ok], 60.0 / rr[ok]
    if ref_t is None or not len(ref_t):
        return {"trusted_minutes": 0, "off_minutes": 0, "share": None, "reference": None}
    by: dict = {}
    for r in rows:
        by.setdefault(int(r["t"] // 60.0), []).append(r)
    trusted = off = 0
    for m, rs in by.items():
        if not any(x.get("minute_agrees") is True for x in rs):
            continue
        hrs = [x["hr"] for x in rs if x.get("hr") is not None and x.get("grade") in ("good", "fair")]
        if not hrs:
            continue
        sel = (ref_t >= 60.0 * m) & (ref_t < 60.0 * (m + 1))
        if not sel.any():
            continue
        trusted += 1
        off += abs(float(np.median(hrs)) - float(np.median(ref_hr[sel]))) > off_bpm
    return {"trusted_minutes": trusted, "off_minutes": off, "share": None if not trusted else off / trusted,
            "reference": "dataset ECG heart rate" if rec.hr_ref is not None else "chest ECG R-peaks"}


def score(rec: Recording, off_rows: list, on_rows: list, groups: dict, lim: dict, judged: bool) -> dict:
    """One person's row (Team 3 M7)."""
    merge = float(lim["merge_openings_s"])
    row = {"dataset": rec.dataset, "subject": rec.subject, "judged_r3": judged, "notes": list(rec.notes[:5])}
    for name, rows in (("off", off_rows), ("on", on_rows)):
        ops = openings(rows, merge)
        row[f"open_{name}"] = {g: sum(1 for o in ops if group_of(rec.dataset, o.get("condition"), groups) == g)
                               for g in GROUPS}
        row[f"lunch_{name}"] = {}
        for o in ops:
            if o.get("condition") == "lunch":
                row[f"lunch_{name}"][o.get("motion")] = row[f"lunch_{name}"].get(o.get("motion"), 0) + 1
        row[f"waking_open_{name}"] = sum(1 for o in ops if not o.get("asleep"))
        row[f"held_{name}"] = sum(1 for r in rows if r.get("shape") in ("evening", "unknown"))
    hist = float(lim["history_s"])
    ts = tasks(rec, groups)
    row["tasks"] = len(ts)
    row["tasks_with_history"] = sum(1 for a, _ in ts if a >= hist)

    def caught(rows, a, b):
        return any(r.get("two_check") and a <= r["t"] <= b for r in rows)
    judged_tasks = [(a, b) for a, b in ts if a >= hist] if judged else []
    row["r3_judged"] = {"tasks": len(judged_tasks), "caught_off": sum(caught(off_rows, a, b) for a, b in judged_tasks),
                        "caught_on": sum(caught(on_rows, a, b) for a, b in judged_tasks)}
    row["r3_all"] = {"tasks": len(ts), "caught_off": sum(caught(off_rows, a, b) for a, b in ts),
                     "caught_on": sum(caught(on_rows, a, b) for a, b in ts)}
    # judged people, every task: the history rule is there for the slope rule's 3 h look-back, so
    # R3 counted without the slope rule (Team 3 15.8 point 1) needs no history
    jt = ts if judged else []
    row["r3_no_history"] = {"tasks": len(jt), "caught_off": sum(caught(off_rows, a, b) for a, b in jt),
                            "caught_on": sum(caught(on_rows, a, b) for a, b in jt)}
    s_off = [(round(r["t"], 1), tuple(sorted(r["flags"]))) for r in off_rows if r.get("flags")]
    s_on = [(round(r["t"], 1), tuple(sorted(r["flags"]))) for r in on_rows if r.get("flags")]
    row["safety_identical"] = s_off == s_on
    row["countdown"] = countdown_respects_movement(on_rows)
    row["r7"] = r7_minutes(rec, on_rows, float(lim["R7_off_bpm"]))
    return row


# ---------------------------------------------------------------- summing and judging
def _sum_rows(rows: list) -> dict:
    t = {"people": len(rows), "open_off": {g: 0 for g in GROUPS}, "open_on": {g: 0 for g in GROUPS},
         "lunch_off": {}, "lunch_on": {}, "waking_open_on": 0, "held_on": 0,
         "r3_judged": {"tasks": 0, "caught_off": 0, "caught_on": 0},
         "r3_all": {"tasks": 0, "caught_off": 0, "caught_on": 0},
         "r3_no_history": {"tasks": 0, "caught_off": 0, "caught_on": 0},
         "safety_identical": True, "countdown_moved_without_cancel": 0,
         "r7": {"trusted_minutes": 0, "off_minutes": 0}}
    for r in rows:
        for g in GROUPS:
            t["open_off"][g] += r["open_off"][g]
            t["open_on"][g] += r["open_on"][g]
        for k in ("lunch_off", "lunch_on"):
            for m, v in r[k].items():
                t[k][m] = t[k].get(m, 0) + v
        t["waking_open_on"] += r["waking_open_on"]
        t["held_on"] += r["held_on"]
        for k in ("r3_judged", "r3_all", "r3_no_history"):
            for kk in t[k]:
                t[k][kk] += r.get(k, {}).get(kk, 0)
        t["safety_identical"] &= r["safety_identical"]
        t["countdown_moved_without_cancel"] += r["countdown"]["moved_without_cancel"]
        t["r7"]["trusted_minutes"] += r["r7"]["trusted_minutes"]
        t["r7"]["off_minutes"] += r["r7"]["off_minutes"]
    return t


def judge(rows: list, lim: dict, veto: bool, long_wear_sets=("BIG-IDEAs",), r3_key: str = "r3_judged",
          r3_not_judged: bool = False) -> dict:
    """Round 1 fail marks for one set of people (tuning, test, or one dataset).

    r3_not_judged (Team 3 15.8 point 4): the frozen settings were chosen with --allow-unjudged-r3, so
    R3 is reported "not judged", never passed, whatever the counts."""
    t = _sum_rows(rows)
    out = {"people": t["people"]}
    j = t[r3_key]
    keep_limit = lim["R3_keep_veto"] if veto else lim["R3_keep"]
    kept = None if j["caught_off"] == 0 else j["caught_on"] / j["caught_off"]
    too_few = j["caught_off"] < int(lim["min_openings"])
    out["R3"] = {"judged_tasks": j["tasks"], "openings_off": j["caught_off"], "kept_on": j["caught_on"],
                 "kept_share": kept, "interval_95": wilson(j["caught_on"], j["caught_off"]),
                 "limit": keep_limit, "too_few_to_judge": too_few,
                 "pass": None if (kept is None or too_few or r3_not_judged) else kept >= keep_limit,
                 "all_people": t["r3_all"], "without_history_rule": t["r3_no_history"]}
    if r3_not_judged:
        out["R3"]["status"] = "not judged (settings chosen with --allow-unjudged-r3)"
    off_l = sum(t["open_off"][g] for g in LOOKALIKE_GROUPS)
    on_l = sum(t["open_on"][g] for g in LOOKALIKE_GROUPS)
    removed = None if off_l == 0 else (off_l - on_l) / off_l
    out["R4"] = {"lookalike_off": off_l, "lookalike_on": on_l, "removed": removed,
                 "interval_95": None if not off_l else wilson(off_l - on_l, off_l),
                 "limit": lim["R4_remove"], "too_few_to_judge": off_l < int(lim["min_openings"]),
                 "pass": None if (removed is None or off_l < int(lim["min_openings"])) else removed >= lim["R4_remove"],
                 "by_group_off": {g: t["open_off"][g] for g in LOOKALIKE_GROUPS},
                 "by_group_on": {g: t["open_on"][g] for g in LOOKALIKE_GROUPS},
                 "lunch_by_motion_off": t["lunch_off"], "lunch_by_motion_on": t["lunch_on"]}
    budget = sum(t["open_on"][g] for g in BUDGET_GROUPS)
    out["offer_budget"] = {"counted": budget, "by_group": {g: t["open_on"][g] for g in BUDGET_GROUPS},
                           "listed_not_counted": {"unknown": t["open_on"]["unknown"]},
                           "long_wear_waking_openings": sum(r["waking_open_on"] for r in rows
                                                            if r["dataset"] in long_wear_sets)}
    out["R6"] = {"safety_identical": t["safety_identical"],
                 "countdown_moved_without_cancel": t["countdown_moved_without_cancel"],
                 "pass": t["safety_identical"] and t["countdown_moved_without_cancel"] == 0}
    r7 = t["r7"]
    share = None if not r7["trusted_minutes"] else r7["off_minutes"] / r7["trusted_minutes"]
    out["R7"] = {**r7, "share_off": share, "limit": lim["R7_max_share"], "off_bpm": lim["R7_off_bpm"],
                 "pass": None if share is None else share <= lim["R7_max_share"]}
    out["held_back"] = t["held_on"]
    # one person making more than half the openings: report with and without them
    tot = {r["subject"]: sum(r["open_on"].values()) for r in rows}
    all_open = sum(tot.values())
    if all_open and max(tot.values()) > lim["one_person_share"] * all_open:
        top = max(tot, key=tot.get)
        out["one_person"] = {"subject": top, "share": tot[top] / all_open,
                             "without_them": judge([r for r in rows if r["subject"] != top], lim, veto, long_wear_sets)}
    return out


def test_vs_tuning(test: dict, tune: dict, lim: dict) -> dict:
    """Fail if the test share is more than test_drop_points below tuning (R3 and R4)."""
    out = {}
    for k, f in (("R3", "kept_share"), ("R4", "removed")):
        a, b = tune.get(k, {}).get(f), test.get(k, {}).get(f)
        if a is None or b is None:
            out[k] = {"tuning": a, "test": b, "pass": None}
        else:
            drop = 100.0 * (a - b)
            out[k] = {"tuning": a, "test": b, "drop_points": drop, "pass": drop <= lim["test_drop_points"]}
    return out


# ---------------------------------------------------------------- the grid
def with_overrides(cfg: Config, overrides: dict) -> Config:
    """Apply {"section.field": value} overrides to a frozen config."""
    for key, v in overrides.items():
        sec, fld = key.split(".", 1)
        cfg = replace(cfg, **{sec: replace(getattr(cfg, sec), **{fld: v})})
    return cfg


def rules_on(cfg: Config) -> Config:
    return replace(cfg, shape=replace(cfg.shape, rise_slope=True, two_signal=True))


def slope_off(cfg: Config) -> Config:
    """Team 3 15.8 point 1: the two-signal roll-up and skin-conductance mode judged without the slope rule."""
    return replace(cfg, shape=replace(cfg.shape, rise_slope=False, two_signal=True))


def rules_off(cfg: Config) -> Config:
    return replace(cfg, shape=replace(cfg.shape, rise_slope=False, two_signal=False, eda_mode="off"))


def grid(g: dict | None = None) -> list[dict]:
    g = g or TUNING_GRID
    keys = list(g)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(g[k] for k in keys))]


def choose(candidates: list[dict]) -> dict | None:
    """Team 3 15.6 choice rule: pass R3 and R6 on tuning, then remove the most look-alikes;
    on a tie, hold back fewer offers. A candidate whose R3 is too few to judge cannot pass."""
    ok = [c for c in candidates if c["judge"]["R3"]["pass"] is True and c["judge"]["R6"]["pass"]]
    if not ok:
        return None
    return sorted(ok, key=lambda c: (-(c["judge"]["R4"]["removed"] or 0.0), c["judge"]["held_back"]))[0]


def replay_pair(rec: Recording, cfg: Config, off_cache: dict | None = None, on_fn=None):
    from .runner import replay
    key = (rec.dataset, rec.subject)
    if off_cache is not None and key in off_cache:
        off = off_cache[key]
    else:
        off = replay(rec, rules_off(cfg))["rows"]
        if off_cache is not None:
            off_cache[key] = off
    on = replay(rec, (on_fn or rules_on)(cfg))["rows"]
    return off, on


def is_judged(rec: Recording, anxiety: dict, lim: dict) -> bool:
    if rec.dataset not in lim["judge_r3"]:
        return False
    if rec.dataset == "WESAD":
        a = anxiety.get(rec.subject)
        return bool(a and a.get("rose"))
    return True


def run_people(recs: list[Recording], cfg: Config, groups: dict, lim: dict, anxiety: dict,
               off_cache: dict | None = None, progress=None, on_fn=None) -> list[dict]:
    rows = []
    for rec in recs:
        off, on = replay_pair(rec, cfg, off_cache, on_fn)
        rows.append(score(rec, off, on, groups, lim, is_judged(rec, anxiety, lim)))
        if progress:
            progress(rec)
    return rows


GROUP_A = ("pulse_quality.minute_min_pass", "shape.eda_mode")
GROUP_B = ("shape.fast_rise_s", "shape.slow_extra_bpm")


def _sub(g: dict, keys) -> dict:
    return {k: v for k, v in g.items() if k in keys}


def spec_defaults(base: Config, keys) -> dict:
    out = {}
    for k in keys:
        sec, fld = k.split(".", 1)
        out[k] = getattr(getattr(base, sec), fld)
    return out


def tune_unjudged_r3(recs: list[Recording], base: Config, groups: dict, lim: dict, anxiety: dict,
                     g: dict, cache: dict, rise_grid: dict | None = None, progress=None) -> dict:
    """Team 3 15.8: the choice when R3 is too few to judge and --allow-unjudged-r3 is passed.

    1. Two-signal roll-up and skin-conductance mode: chosen on R3 counted without the slope rule
       (every stress task of the judged people, no history rule). Among settings that pass R3 and R6,
       the one that keeps the most stress openings; on a tie, the one that removes more look-alikes.
    2. Slope settings: chosen on the injected-rise grid (M8) in the tuning people's quiet minutes;
       at least 90% of fast rises must keep their live offer. Among passing settings, the one that
       removes the most look-alikes (R4, rules on).
    3. A group that cannot be judged keeps the spec defaults, never the most-removals setting.
    """
    from .shape_round import R5_GRID, r5_grid
    rise_grid = rise_grid or R5_GRID
    floor = float(base.two_check.gate_min_rise_bpm)
    out = {"procedure": "Team 3 15.8", "group_a": {}, "group_b": {}}
    # group A
    a_cands = []
    for ov in grid(_sub(g, GROUP_A)):
        cfg = with_overrides(base, ov)
        rows = run_people(recs, cfg, groups, lim, anxiety, cache, on_fn=slope_off)
        j = judge(rows, lim, veto=ov.get("shape.eda_mode") == "veto", r3_key="r3_no_history")
        a_cands.append({"overrides": ov, "judge": j})
        if progress:
            progress({"group_a": ov})
    ok = [c for c in a_cands if c["judge"]["R3"]["pass"] is True and c["judge"]["R6"]["pass"]]
    if ok:
        best = sorted(ok, key=lambda c: (-(c["judge"]["R3"]["kept_share"] or 0.0), -(c["judge"]["R4"]["removed"] or 0.0)))[0]
        a_choice, a_why = best["overrides"], "passes R3 (without the slope rule) and R6; keeps the most stress openings"
    else:
        a_choice = spec_defaults(base, _sub(g, GROUP_A))
        judged = any(not c["judge"]["R3"]["too_few_to_judge"] for c in a_cands)
        a_why = ("no setting passed R3 without the slope rule; spec defaults kept" if judged
                 else "R3 too few to judge even without the slope rule; spec defaults kept")
    out["group_a"] = {"candidates": a_cands, "choice": a_choice, "why": a_why}
    # group B
    people_off = {f"{r.dataset}/{r.subject}": cache[(r.dataset, r.subject)] for r in recs if (r.dataset, r.subject) in cache}
    grids, b_cands = {}, []
    for ov in grid(_sub(g, GROUP_B)):
        cfg = with_overrides(base, {**a_choice, **ov})
        key = cfg.shape.fast_rise_s
        if key not in grids:
            grids[key] = r5_grid(people_off, cfg, floor, rise_grid)
        rg = grids[key]
        rows = run_people(recs, cfg, groups, lim, anxiety, cache)
        j = judge(rows, lim, veto=cfg.shape.eda_mode == "veto")
        b_cands.append({"overrides": ov, "rise_grid": {k: rg[k] for k in ("fast_kept", "fast_cells_judged", "fast_cells",
                                                                          "judged", "pass")}, "judge": j})
        if progress:
            progress({"group_b": ov})
    ok = [c for c in b_cands if c["rise_grid"]["pass"] is True and c["judge"]["R6"]["pass"]]
    if ok:
        best = sorted(ok, key=lambda c: (-(c["judge"]["R4"]["removed"] or 0.0), c["judge"]["held_back"]))[0]
        b_choice, b_why = best["overrides"], "keeps at least 90% of injected fast rises; removes the most look-alikes"
    else:
        b_choice = spec_defaults(base, _sub(g, GROUP_B))
        judged = any(c["rise_grid"]["judged"] for c in b_cands)
        b_why = ("no slope setting kept 90% of injected fast rises; spec defaults kept" if judged
                 else "the injected-rise grid could not be judged (too few quiet minutes or people); spec defaults kept")
    out["group_b"] = {"candidates": b_cands, "choice": b_choice, "why": b_why,
                      "rise_grids": {str(k): v for k, v in grids.items()}}
    out["choice"] = {**a_choice, **b_choice}
    return out


def tune(recs: list[Recording], base: Config, groups: dict, lim: dict, anxiety: dict,
         g: dict | None = None, progress=None, allow_unjudged_r3: bool = False, rise_grid: dict | None = None) -> dict:
    g = g or TUNING_GRID
    cache: dict = {}
    cands = []
    for ov in grid(g):
        cfg = with_overrides(base, ov)
        rows = run_people(recs, cfg, groups, lim, anxiety, cache)
        cands.append({"overrides": ov, "judge": judge(rows, lim, veto=ov.get("shape.eda_mode") == "veto"),
                      "people": rows})
        if progress:
            progress(ov)
    best = choose(cands)
    if best is not None:
        return {"candidates": cands, "choice": best["overrides"], "r3_unjudged_choice": False,
                "why": "passes R3 and R6 on the tuning people and removes the most look-alike openings"}
    r3_unjudged = all(c["judge"]["R3"]["too_few_to_judge"] for c in cands)
    if not (allow_unjudged_r3 and r3_unjudged):
        why = "no setting passed R3 and R6 on the tuning people; nothing frozen"
        if r3_unjudged:
            why += (". R3 was too few to judge for every setting (the history rule may leave too few WESAD stress "
                    "tasks): see TESTING.md, or pass --allow-unjudged-r3")
        return {"candidates": cands, "choice": None, "r3_unjudged_choice": False, "why": why}
    fb = tune_unjudged_r3(recs, base, groups, lim, anxiety, g, cache, rise_grid, progress)
    return {"candidates": cands, "choice": fb["choice"], "r3_unjudged_choice": True, "fallback": fb,
            "why": "R3 too few to judge; chosen by Team 3 15.8 (--allow-unjudged-r3). Two-signal settings: "
                   + fb["group_a"]["why"] + ". Slope settings: " + fb["group_b"]["why"] + "."}


# ---------------------------------------------------------------- freeze, then test once
def config_hash(cfg: Config) -> str:
    from .runner import config_hash as h
    return h(cfg)


def freeze(path: str | Path, base: Config, overrides: dict, split: dict, lim: dict, groups: dict,
           r3_unjudged_choice: bool = False) -> dict:
    cfg = with_overrides(base, overrides)
    rec = {"model_version": __version__, "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "overrides": overrides, "config_hash": config_hash(cfg), "split": split, "limits": lim,
           "label_groups": groups, "r3_unjudged_choice": r3_unjudged_choice, "tested_at": None}
    Path(path).write_text(json.dumps(rec, indent=2, default=str))
    return rec


class NotFrozen(RuntimeError):
    pass


def load_frozen(path: str | Path, base: Config | None = None, retest: bool = False) -> tuple[dict, Config]:
    """The frozen config for the test people. Refuses a missing file, a changed config, or a
    second test run (unless retest, which the results record)."""
    p = Path(path)
    if not p.exists():
        raise NotFrozen(f"{p} not found: run the tuning step first; test people never run without a frozen config")
    rec = json.loads(p.read_text())
    cfg = with_overrides(base or Config(), rec["overrides"])
    if config_hash(cfg) != rec["config_hash"]:
        raise NotFrozen(f"config hash {config_hash(cfg)} differs from the frozen {rec['config_hash']}: the model "
                        "or its defaults changed since tuning, so the test would not use the tuned config")
    if rec.get("tested_at") and not retest:
        raise NotFrozen(f"this frozen config was already tested at {rec['tested_at']}; the test runs once. "
                        "Pass --retest to run it again (the results will say it is a retest)")
    return rec, cfg


def mark_tested(path: str | Path) -> None:
    p = Path(path)
    rec = json.loads(p.read_text())
    rec["tested_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    p.write_text(json.dumps(rec, indent=2, default=str))


def by_dataset(rows: list, lim: dict, veto: bool, r3_not_judged: bool = False) -> dict:
    out: dict = {}
    for ds in sorted({r["dataset"] for r in rows}):
        out[ds] = judge([r for r in rows if r["dataset"] == ds], lim, veto, r3_not_judged=r3_not_judged)
    return out


def rise_checks(people_off: dict, cfg: Config, rise_grid: dict | None = None, r5b: dict | None = None) -> dict:
    """Team 3 M8 and M9 on the frozen settings: the injected-rise grid and the R5b step check."""
    from .shape_round import r5_grid, r5b_step
    floor = float(cfg.two_check.gate_min_rise_bpm)
    return {"M8_rise_grid": r5_grid(people_off, cfg, floor, rise_grid),
            "M9_R5b_step": r5b_step(people_off, cfg, floor, r5b)}


def header(cfg: Config) -> dict:
    return {"model_version": __version__, "config_hash": config_hash(cfg), "config": asdict(cfg)}

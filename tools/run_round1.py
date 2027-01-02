"""Test round 1 on your own laptop (Team 3 doc 15.6 and 15.7, Phase B day 6, Jan 1).

Uses the same datasets.json as tools/run_lab_round.py (see tools/datasets.example.json);
add "stress_predict" if you have it. Nothing is uploaded.

1. Check what will run and roughly how long:

       python tools/run_round1.py datasets.json --check

2. Tune on the tuning people only (8 per WESAD and PPG-DaLiA, fixed seed). This writes
   results/round1/split.json, tuning.json and frozen.json. Then commit frozen.json, so the
   frozen config is on record before any test person is run:

       python tools/run_round1.py datasets.json --stage tune
       git add results/round1/frozen.json && git commit -m "Round 1: frozen config"

3. Test once: the 7 test people per dataset and Test B (Stress-Predict, BIG IDEAs,
   ADARP), with the frozen config. It refuses to run without frozen.json, with a changed
   config, or a second time (unless --retest, which the results record):

       python tools/run_round1.py datasets.json --stage test

   results/round1/test.json has every count per person and per dataset; summary.md puts
   the fail marks side by side.

Options: --out DIR (default results/round1); --groups FILE (a JSON label-group mapping,
default Team 3 15.7's); --limits FILE (JSON fail marks, default round1.ROUND1_LIMITS);
--preset both|one_a_day|one_a_week (default both, Team 3 15.9: the daily and weekly gate
presets run as two separate runs, each with its own tuning, frozen settings and results, in
DIR/one_a_day and DIR/one_a_week; R1 is judged on the daily run, R2 on the weekly run, and
the rest is reported for both side by side in DIR/summary.md, with no pick between them;
pass one name to rerun that run alone); --small-grid (one setting per knob, to check the pipeline end to end quickly);
--allow-unjudged-r3 (if R3 is too few to judge on the tuning people, Team 3 15.8's
procedure: two-signal settings chosen on R3 without the slope rule, slope settings on the
injected-rise grid, spec defaults where neither can be judged; R3 is then reported not
judged, and frozen.json and the results say so).

A pass means ready for the pilot, not that the device detects panic (Team 3 11.4).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from closed_loop import __version__  # noqa: E402
from closed_loop.config import Config  # noqa: E402
from closed_loop.presets import GATE_PRESETS, apply_preset, get_preset  # noqa: E402
from closed_loop.harness import round1, runner  # noqa: E402
from closed_loop.harness.quality_ecg import quality_vs_ecg  # noqa: E402
from closed_loop.harness.shape_round import shape_round  # noqa: E402
from run_lab_round import SECONDS_PER_DATA_HOUR, _hms, load, read_plan  # noqa: E402

SPLIT_SETS = ("wesad", "dalia")
TEST_B = ("stress_predict", "big_ideas", "adarp")
LONG_WEAR_SETS = ("big_ideas", "adarp")
REPORT_ONLY = ("nurse", "exam")


def _load(plan, names):
    out = {}
    for item in plan:
        if item["name"] in names:
            try:
                out[item["name"]] = (item, load(item))
            except Exception as e:  # one bad folder doesn't stop the rest
                print(f"- {item['name']}: cannot load ({e})")
    return out


def summary_md(tune: dict | None, test: dict | None, split: dict, frozen: dict | None, rises: dict | None = None,
               qe: dict | None = None) -> str:
    L = [f"# Test round 1", "", f"Model {__version__}.", ""]
    L.append("Split (fixed seed): " + "; ".join(f"{ds}: tune {len(v['tune'])}, test {len(v['test'])}"
                                              for ds, v in split.items()))
    if frozen:
        L += ["", f"Frozen config {frozen['config_hash']} with {json.dumps(frozen['overrides'])}."]
        if frozen.get("r3_unjudged_choice"):
            L += ["", "Chosen with --allow-unjudged-r3 (Team 3 15.8): R3 is reported as not judged, never passed."]
    for name, j in (("Tuning", tune), ("Test", test)):
        if not j:
            continue
        L += ["", f"## {name}", "", "| set | people | R1 counted openings | R3 kept (judged) | R4 look-alikes removed | "
              "R6 | R7 off share | exercise coverage | hyperventilation openings off / on |",
              "|---|---|---|---|---|---|---|---|---|"]
        for ds, v in j.items():
            r3, r4, r7 = v["R3"], v["R4"], v["R7"]
            r3s = ("not judged" if r3.get("status") else "too few to judge" if r3["too_few_to_judge"]
                   else f"{r3['kept_share']:.0%} ({r3['kept_on']} of {r3['openings_off']}) {r3['interval_95']}")
            r4s = ("too few to judge" if r4["too_few_to_judge"]
                   else f"{r4['removed']:.0%} ({r4['lookalike_off'] - r4['lookalike_on']} of {r4['lookalike_off']}) {r4['interval_95']}")
            r7s = "no ECG" if r7["share_off"] is None else \
                f"{r7['share_off']:.1%} of {r7['trusted_minutes']} min ({r7.get('status') or ('pass' if r7['pass'] else 'FAIL')})"
            ex = r7.get("exercise_coverage")
            exs = "no exercise" if ex is None else f"{ex:.0%} of {r7['coverage']['exercise']['minutes']} min"
            r1 = v.get("R1_lab") or {}
            r1s = "long wear" if not r1.get("people") else \
                f"{r1['counted_openings']} in {r1['hours']:g} h ({'pass' if r1['pass'] else 'FAIL'})"
            hv = v.get("hyperventilation") or {}
            hvs = f"{hv.get('openings_off', 0)} / {hv.get('openings_on', 0)}" if ds == "Stress-Predict" else "-"
            L.append(f"| {ds} | {v['people']} | {r1s} | {r3s} | {r4s} | {'pass' if v['R6']['pass'] else 'FAIL'} | {r7s} | "
                     f"{exs} | {hvs} |")
    if rises:
        m8, m9 = rises["M8_rise_grid"], rises["M9_R5b_step"]
        f8 = "not judged" if m8["pass"] is None else f"{m8['fast_kept']:.0%} of fast rises kept ({'pass' if m8['pass'] else 'FAIL'})"
        if m8["pass"] is not None:
            f8 += (f", {m8['fast_cells_judged']} fast cells from {m8['people']} people; slow-rise mark "
                   f"{'not judged' if m8.get('slow_pass') is None else 'pass' if m8['slow_pass'] else 'FAIL'}"
                   f" ({len(m8.get('slow_cells_failing') or [])} of {m8.get('slow_cells_judged', 0)} slow cells under "
                   f"{m8.get('slow_mark_limit', 0.95):.0%})")
        f9 = ("not judged (needs about an hour of quiet minutes after 2 h of awake minutes)" if m9["pass"] is None else
              f"{m9['live']} of {m9['n']} step rises from {m9['people']} people got a live offer "
              f"({'pass' if m9['pass'] else 'FAIL'})")
        L += ["", f"Injected-rise grid (M8): {f8}. Step check (M9): {f9}."]
    if qe and qe["all"]["parts"]:
        pct = lambda v: "none" if v is None else f"{v:.0%}"
        L += ["", f"Quality steps against the chest ECG (report only, {qe['all']['parts']} parts of 10 s, "
              f"off means more than {qe['all']['off_bpm']:g} bpm from the ECG):", "",
              "| step on its own | kept | off among kept | dropped | off among dropped |", "|---|---|---|---|---|"]
        for st, o in qe["all"]["steps"].items():
            L.append(f"| {st.replace('_', ' ')} | {o['kept']} | {pct(o['kept_off_share'])} | {o['dropped']} | "
                     f"{pct(o['dropped_off_share'])} |")
    L += ["", "R3 is judged only on WESAD people whose own anxiety score rose after the stress task, and only on tasks "
          "with an hour of recording before them; the all-people counts are in the JSON. Fewer than 10 openings is too "
          "few to judge. R1 here is the lab people's counted openings (calm rest, exercise, known arousal): any one fails. "
          "The first 5 min after each stress or exercise segment are recovery, listed and not counted. Coverage is the "
          "share of minutes in a label group where the rules trust the rate; an R7 pass with under 50% exercise "
          "coverage reads pass, low coverage. A pass means ready for the pilot, not that the device detects panic."]
    return "\n".join(L) + "\n"


PRESET_RUNS = {"one_a_day": "R1", "one_a_week": "R2"}   # Team 3 15.9 and 14.4: which run judges which mark


def _replace_opt(args: list, opt: str, value: str) -> list:
    out, skip = [], False
    for i, x in enumerate(args):
        if skip:
            skip = False
            continue
        if x == opt:
            skip = True
            continue
        if x.startswith(opt + "="):
            continue
        out.append(x)
    return out + [opt, value]


def _cell(j: dict | None, mark: str) -> str:
    if not j:
        return "not run"
    v = j.get(mark) or {}
    if mark == "R3":
        if v.get("status"):
            return f"not judged ({v['kept_on']} of {v['openings_off']} openings, {v['judged_tasks']} tasks)"
        if v.get("too_few_to_judge"):
            return f"too few to judge ({v['openings_off']} openings)"
        return f"{v['kept_share']:.0%} ({v['kept_on']} of {v['openings_off']} openings, {j['people']} people)"
    if mark == "R4":
        if v.get("too_few_to_judge"):
            return f"too few to judge ({v['lookalike_off']} openings)"
        return f"{v['removed']:.0%} ({v['lookalike_off'] - v['lookalike_on']} of {v['lookalike_off']} openings)"
    if mark == "R6":
        return "pass" if v.get("pass") else "FAIL"
    if mark == "R7":
        if v.get("share_off") is None:
            return "no ECG"
        ex = v.get("exercise_coverage")
        cov = "" if ex is None else f", exercise coverage {ex:.0%}"
        return f"{v['share_off']:.1%} of {v['trusted_minutes']} min ({v.get('status') or ('pass' if v['pass'] else 'FAIL')}{cov})"
    if mark == "offers":
        return f"{j['offer_budget']['counted']} ({j['people']} people)"
    if mark == "caught":
        # Team 3 16.5 N7: stress tasks caught with the rules on, out of all judged tasks
        r3 = j["R3"]
        n = r3["judged_tasks"]
        return "no judged tasks" if not n else f"{r3['kept_on'] / n:.0%} ({r3['kept_on']} of {n} judged tasks)"
    if mark == "hyperventilation":
        h = j.get("hyperventilation") or {}
        return f"{h.get('openings_off', 0)} off, {h.get('openings_on', 0)} on"
    return "?"


def _per16(test: dict | None) -> str:
    """Team 3 16.5 N7: counted openings per 16 waking hours on the long-wear test people."""
    if not test:
        return "not run"
    k = h = 0.0
    for ds, res in test.get("shape_round_long_wear", {}).items():
        if ds == "report_only":
            continue
        for r in res:
            v = r.get("R1") or r.get("R2") or {}
            k += v.get("openings_outside_stress", 0)
            h += v.get("waking_hours", 0.0)
    if not h:
        return "no long-wear waking hours"
    return f"{k / h * 16.0:.2f} ({int(k)} openings in {h:.0f} waking h, 95% {round1.poisson_interval(int(k), h, 16.0)})"


def _r12(test: dict | None, mark: str) -> str:
    """R1 from the daily run (lab people, then the long-wear rate per 16 waking hours, Team 3 16.2 N2),
    R2 from the weekly run's long-wear shape round."""
    if not test:
        return "not run"
    parts = []
    if mark == "R1":
        lab = (test.get("all") or {}).get("R1_lab") or {}
        if lab.get("people"):
            parts.append(f"lab people: {lab['counted_openings']} counted openings in {lab['people']} people "
                         f"({'pass' if lab['pass'] else 'FAIL'})")
    for ds, res in test.get("shape_round_long_wear", {}).items():
        if ds == "report_only":
            continue
        for r in res:
            v = r.get(mark)
            if v:
                if mark == "R1":
                    rate, ci = v.get("per_16_waking_hours"), v.get("interval_95")
                    st = "not judged" if v.get("pass") is None else ("pass" if v["pass"] else "FAIL")
                    how = "no waking hours" if rate is None else f"{rate:.2f} per 16 waking h, 95% {ci}"
                    parts.append(f"{ds}: {v['openings_outside_stress']} in {v['waking_hours']} waking h, {how} ({st})")
                    continue
                extra = "" if v.get("enough_hours") else f", {v['waking_hours']} of {v['full_pass_needs_hours']} h"
                parts.append(f"{ds}: {v['openings_outside_stress']} outside stress ({'pass' if v['pass'] else 'FAIL'}{extra})")
    return "; ".join(parts) or "no long-wear recordings"


def side_by_side(out: Path) -> str:
    """Team 3 15.9: both runs side by side, R1 on the daily run and R2 on the weekly run, no recommendation."""
    runs = {}
    for name in PRESET_RUNS:
        d = out / name
        runs[name] = {k: json.loads((d / f).read_text()) if (d / f).exists() else None
                      for k, f in (("test", "test.json"), ("frozen", "frozen.json"))}
    L = ["# Test round 1: daily and weekly runs", "", f"Model {__version__}.", "",
         "Two separate runs, each with its own tuning, frozen settings and results (Team 3 15.9). "
         "R1 is judged on the daily run and R2 on the weekly run; everything else is shown for both. "
         "Which of the two to use is bennu's choice, so this page makes no recommendation.", "",
         "| | " + " | ".join(GATE_PRESETS[n]["label"] for n in PRESET_RUNS) + " |",
         "|---|" + "---|" * len(PRESET_RUNS)]
    row = lambda label, f: L.append(f"| {label} | " + " | ".join(f(n, runs[n]) for n in PRESET_RUNS) + " |")
    row("frozen config", lambda n, r: r["frozen"]["config_hash"] if r["frozen"] else "not frozen")
    row("R1 (daily run only)", lambda n, r: _r12(r["test"], "R1") if PRESET_RUNS[n] == "R1" else "judged on the daily run")
    row("R2 (weekly run only)", lambda n, r: _r12(r["test"], "R2") if PRESET_RUNS[n] == "R2" else "judged on the weekly run")
    for label, mark in (("R3 stress openings kept", "R3"), ("R4 look-alikes removed", "R4"), ("R6 safety", "R6"),
                        ("R7 off share", "R7"), ("offers counted", "offers"),
                        ("stress tasks caught with the rules on, of all judged tasks", "caught"),
                        ("hyperventilation task openings (own line)", "hyperventilation")):
        row(label, lambda n, r, m=mark: _cell(r["test"] and r["test"]["all"], m))
    row("counted openings per 16 waking hours (long wear)", lambda n, r: _per16(r["test"]))

    def rises(n, r, k):
        t = r["test"]
        if not t:
            return "not run"
        m = t["rise_checks"][k]
        if m["pass"] is None:
            return "not judged"
        who = f"{m.get('people', 0)} people, {m.get('n', sum(c.get('n', 0) for c in m.get('cells', [])))} rises"
        return ("pass" if m["pass"] else "FAIL") + f" ({who})"
    row("M8 injected rises", lambda n, r: rises(n, r, "M8_rise_grid"))
    row("M9 step check", lambda n, r: rises(n, r, "M9_R5b_step"))

    def longer(n, r):
        t = r["test"]
        if not t:
            return "not run"
        v = t["rise_checks"]["M8_rise_grid"].get("slow_rises", {}).get("longer_than_the_rules_window", {})
        return "none judged" if not v.get("n") else f"{v['slow_mark_share']:.0%} slow-rise mark ({v['n']} rises)"
    row("climbs longer than the rule's window", longer)
    row("round complete (M9 judged)", lambda n, r: "not run" if not r["test"] else ("yes" if r["test"]["round_complete"] else "no"))
    L += ["", "Each run's own summary is in its folder. A pass means ready for the pilot, not that the device detects panic."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--stage", choices=("tune", "test"))
    ap.add_argument("--out", type=Path, default=Path("results/round1"))
    ap.add_argument("--groups", type=Path)
    ap.add_argument("--limits", type=Path)
    ap.add_argument("--small-grid", action="store_true")
    ap.add_argument("--retest", action="store_true")
    ap.add_argument("--preset", choices=["both"] + sorted(GATE_PRESETS), default="both",
                    help="gate preset run (default both: daily and weekly as two separate runs, Team 3 15.9)")
    ap.add_argument("--allow-unjudged-r3", action="store_true",
                    help="if R3 is too few to judge on the tuning people, use Team 3 15.8's procedure (recorded)")
    a = ap.parse_args(argv)
    if a.preset == "both" and a.stage:
        codes = []
        for name in PRESET_RUNS:
            print(f"== {name} run ({GATE_PRESETS[name]['label']})", flush=True)
            sub = list(argv if argv is not None else sys.argv[1:])
            sub = _replace_opt(_replace_opt(sub, "--preset", name), "--out", str(a.out / name))
            codes.append(main(sub))
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "summary.md").write_text(side_by_side(a.out))
        print(f"side-by-side summary written to {a.out / 'summary.md'}")
        return max(codes)

    plan = read_plan(a.plan)
    lim = json.loads(a.limits.read_text()) if a.limits else round1.ROUND1_LIMITS
    groups = round1.load_groups(a.groups)
    g = {k: v[:1] for k, v in round1.TUNING_GRID.items()} if a.small_grid else round1.TUNING_GRID
    n_grid = len(round1.grid(g))
    a.out.mkdir(parents=True, exist_ok=True)

    split_sets = _load(plan, SPLIT_SETS)
    recs = [r for _, rs in split_sets.values() for r in rs]
    # Team 3 16.2 N4: the long-wear sets are split by person with the same seed
    long_sets = {} if a.check else _load(plan, LONG_WEAR_SETS)
    long_recs = [r for _, rs in long_sets.values() for r in rs]
    split = round1.split_people(recs + long_recs, lim)
    wesad_item = split_sets.get("wesad", (None, []))[0]
    anxiety = {} if wesad_item is None else round1.wesad_anxiety(
        wesad_item["path"], [r.subject for r in split_sets["wesad"][1]], lim["wesad_stai_reverse_items"])

    if a.check:
        tune_people = round1.pick(recs, split, "tune")
        hrs = sum(r.duration_s for r in tune_people) / 3600.0
        print(f"tuning: {len(tune_people)} people, {hrs:.1f} h, {n_grid} settings: about "
              f"{_hms(hrs * SECONDS_PER_DATA_HOUR * (n_grid + 1))}")
        print(f"WESAD people whose own anxiety score rose after the stress task: "
              f"{sum(1 for v in anxiety.values() if v and v['rose'])} of {len(anxiety)}")
        for item, rs in _load(plan, TEST_B + REPORT_ONLY).values():
            h = sum(r.duration_s for r in rs) / 3600.0
            extra = 5 if item["name"] in LONG_WEAR_SETS else 2
            print(f"test B {item['name']}: {len(rs)} recordings, {h:.1f} h, about {_hms(h * SECONDS_PER_DATA_HOUR * extra)}")
        return 0

    (a.out / "split.json").write_text(json.dumps({"split": split, "seed": lim["split_seed"],
                                                  "wesad_anxiety": anxiety}, indent=2, default=str))
    base = Config() if a.preset == "both" else apply_preset(Config(), get_preset(a.preset))
    if a.stage == "tune":
        people = round1.pick(recs, split, "tune")
        t0 = time.time()
        rise_people = None
        if a.allow_unjudged_r3:
            # the slope settings' injected-rise check runs on the long-wear tuning halves (Team 3 16.2 N4)
            lw = round1.pick(long_recs, split, "tune")
            rise_people = {f"{r.dataset}/{r.subject}": runner.replay(r, round1.rules_off(base))["rows"] for r in lw} or None
            print(f"  long-wear tuning people for the rise check: {len(lw)}", flush=True)
        res = round1.tune(people, base, groups, lim, anxiety, g,
                          progress=lambda ov: print(f"  setting {json.dumps(ov)} done ({_hms(time.time() - t0)})", flush=True),
                          allow_unjudged_r3=a.allow_unjudged_r3, rise_people=rise_people)
        (a.out / "tuning.json").write_text(json.dumps(res, indent=2, default=str))
        if res["choice"] is None:
            print(res["why"])
            return 1
        fz = round1.freeze(a.out / "frozen.json", base, res["choice"], split, lim, groups, res["r3_unjudged_choice"])
        if res["r3_unjudged_choice"]:
            print(res["why"])
        best = next((c for c in res["candidates"] if c["overrides"] == res["choice"]), None)
        if best is not None:
            (a.out / "summary.md").write_text(summary_md(round1.by_dataset(best["people"], lim, False,
                                                                           res["r3_unjudged_choice"]), None, split, fz))
        print(f"frozen {fz['config_hash']}: {json.dumps(res['choice'])}")
        print(f"now commit it: git add {a.out / 'frozen.json'} && git commit -m \"Round 1: frozen config\"")
        return 0

    if a.stage == "test":
        try:
            fz, cfg = round1.load_frozen(a.out / "frozen.json", base, a.retest)
        except round1.NotFrozen as e:
            print(e)
            return 2
        split = fz["split"]
        people = round1.pick(recs, split, "test")
        veto = cfg.shape.eda_mode == "veto"
        nj = bool(fz.get("r3_unjudged_choice"))
        off_rows: dict = {}
        rows = round1.run_people(people, cfg, groups, lim, anxiety, off_rows,
                                 progress=lambda r: print(f"  {r.dataset} {r.subject} done", flush=True))
        shape = {}
        loaded = {**_load(plan, tuple(n for n in TEST_B + REPORT_ONLY if n not in LONG_WEAR_SETS)), **long_sets}
        for name, (item, rs) in loaded.items():
            if name in LONG_WEAR_SETS:
                # test halves only (Team 3 16.2 N4): the tuning halves chose the slope settings
                rs = round1.pick(rs, split, "test") if any(r.dataset in split for r in rs) else rs
                # this run's own preset only: R1 is read from the daily run, R2 from the weekly run
                shape[name] = shape_round(rs, cfg, {a.preset: get_preset(a.preset)}, runner.DEFAULT_LIMITS)
            if name not in REPORT_ONLY:
                rows += round1.run_people(rs, cfg, groups, lim, anxiety, off_rows)
            else:
                shape.setdefault("report_only", {})[name] = round1.by_dataset(
                    round1.run_people(rs, cfg, groups, lim, anxiety), lim, veto)
            print(f"  test B {name} done", flush=True)
        test = round1.by_dataset(rows, lim, veto, nj)
        # Team 3 M8 and M9 on the frozen settings: every test person and Test B recording with quiet minutes
        rises = round1.rise_checks({f"{k[0]}/{k[1]}": v for k, v in off_rows.items()
                                    if k[0] in ("BIG-IDEAS", "ADARP")} or
                                   {f"{k[0]}/{k[1]}": v for k, v in off_rows.items()}, cfg)
        print("  rise grid (M8) and step check (M9) done", flush=True)
        # Team 2 sensing doc 17: each quality step on its own against the chest ECG, report only
        qe = quality_vs_ecg([r for r in people if r.dataset in ("WESAD", "PPG-DaLiA")], cfg, lim["R7_off_bpm"])
        print("  quality steps against the ECG done", flush=True)
        tuning = json.loads((a.out / "tuning.json").read_text()) if (a.out / "tuning.json").exists() else None
        vs = None
        best = None if not tuning else next((c for c in tuning["candidates"] if c["overrides"] == fz["overrides"]), None)
        if best is not None:
            tune_j = round1.judge(best["people"], lim, veto, r3_not_judged=nj)
            test_j = round1.judge([r for r in rows if r["dataset"] in ("WESAD", "PPG-DaLiA")], lim, veto, r3_not_judged=nj)
            vs = round1.test_vs_tuning(test_j, tune_j, lim)
        out = {"header": round1.header(cfg), "preset": a.preset, "judges": PRESET_RUNS.get(a.preset), "frozen": fz, "retest": bool(fz.get("tested_at")),
               "allow_unjudged_r3": nj, "by_dataset": test, "all": round1.judge(rows, lim, veto, r3_not_judged=nj),
               "test_vs_tuning": vs, "rise_checks": rises, "quality_vs_ecg": qe, "shape_round_long_wear": shape, "people": rows,
               "round_complete": rises["M9_R5b_step"]["pass"] is not None,
               "round_complete_note": ("round 1 is complete only with the M9 step check judged (Team 3 15.8); "
                                       "it needs about an hour of quiet minutes after 2 h of awake minutes, so "
                                       "BIG IDEAs or ADARP test people"),
               "rise_checks_people": ("long-wear test people" if any(k[0] in ("BIG-IDEAS", "ADARP") for k in off_rows)
                                      else "every test person (no long-wear recordings)")}
        (a.out / "test.json").write_text(json.dumps(out, indent=2, default=str))
        round1.mark_tested(a.out / "frozen.json")
        (a.out / "summary.md").write_text(summary_md(None, test, split, fz, rises, qe))
        print(f"round 1 test written to {a.out / 'test.json'} and {a.out / 'summary.md'}")
        return 0

    ap.error("pass --check or --stage tune|test")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

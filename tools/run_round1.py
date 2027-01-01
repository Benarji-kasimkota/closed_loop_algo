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
--preset one_a_day|one_a_week (a gate preset for every replay; pass the same one to both
stages, or the test refuses the changed config); --small-grid (one setting per knob, to check the pipeline end to end quickly);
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


def summary_md(tune: dict | None, test: dict | None, split: dict, frozen: dict | None, rises: dict | None = None) -> str:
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
        L += ["", f"## {name}", "", "| set | R3 kept (judged) | R4 look-alikes removed | R6 | R7 off share | offers counted |",
              "|---|---|---|---|---|---|"]
        for ds, v in j.items():
            r3, r4, r7 = v["R3"], v["R4"], v["R7"]
            r3s = ("not judged" if r3.get("status") else "too few to judge" if r3["too_few_to_judge"]
                   else f"{r3['kept_share']:.0%} {r3['interval_95']}")
            r4s = "too few to judge" if r4["too_few_to_judge"] else f"{r4['removed']:.0%} {r4['interval_95']}"
            r7s = "no ECG" if r7["share_off"] is None else f"{r7['share_off']:.1%} ({'pass' if r7['pass'] else 'FAIL'})"
            L.append(f"| {ds} | {r3s} | {r4s} | {'pass' if v['R6']['pass'] else 'FAIL'} | {r7s} | "
                     f"{v['offer_budget']['counted']} |")
    if rises:
        m8, m9 = rises["M8_rise_grid"], rises["M9_R5b_step"]
        f8 = "not judged" if m8["pass"] is None else f"{m8['fast_kept']:.0%} of fast rises kept ({'pass' if m8['pass'] else 'FAIL'})"
        f9 = "not judged (needs about 3 h of quiet minutes)" if m9["pass"] is None else \
            f"{m9['live']} of {m9['n']} step rises got a live offer ({'pass' if m9['pass'] else 'FAIL'})"
        L += ["", f"Injected-rise grid (M8): {f8}. Step check (M9): {f9}."]
    L += ["", "R3 is judged only on WESAD people whose own anxiety score rose after the stress task, and only on tasks "
          "with an hour of recording before them; the all-people counts are in the JSON. Fewer than 10 openings is too "
          "few to judge. A pass means ready for the pilot, not that the device detects panic."]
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
    ap.add_argument("--preset", choices=sorted(GATE_PRESETS),
                    help="gate preset for every replay (default: none, the model's own defaults, gate floor 0 bpm)")
    ap.add_argument("--allow-unjudged-r3", action="store_true",
                    help="if R3 is too few to judge on the tuning people, use Team 3 15.8's procedure (recorded)")
    a = ap.parse_args(argv)

    plan = read_plan(a.plan)
    lim = json.loads(a.limits.read_text()) if a.limits else round1.ROUND1_LIMITS
    groups = round1.load_groups(a.groups)
    g = {k: v[:1] for k, v in round1.TUNING_GRID.items()} if a.small_grid else round1.TUNING_GRID
    n_grid = len(round1.grid(g))
    a.out.mkdir(parents=True, exist_ok=True)

    split_sets = _load(plan, SPLIT_SETS)
    recs = [r for _, rs in split_sets.values() for r in rs]
    split = round1.split_people(recs, lim)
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
    base = Config() if not a.preset else apply_preset(Config(), get_preset(a.preset))
    if a.stage == "tune":
        people = round1.pick(recs, split, "tune")
        t0 = time.time()
        res = round1.tune(people, base, groups, lim, anxiety, g,
                          progress=lambda ov: print(f"  setting {json.dumps(ov)} done ({_hms(time.time() - t0)})", flush=True),
                          allow_unjudged_r3=a.allow_unjudged_r3)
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
        for name, (item, rs) in _load(plan, TEST_B + REPORT_ONLY).items():
            if name in LONG_WEAR_SETS:
                shape[name] = shape_round(rs, cfg, None, runner.DEFAULT_LIMITS)
            if name not in REPORT_ONLY:
                rows += round1.run_people(rs, cfg, groups, lim, anxiety, off_rows)
            else:
                shape.setdefault("report_only", {})[name] = round1.by_dataset(
                    round1.run_people(rs, cfg, groups, lim, anxiety), lim, veto)
            print(f"  test B {name} done", flush=True)
        test = round1.by_dataset(rows, lim, veto, nj)
        # Team 3 M8 and M9 on the frozen settings: every test person and Test B recording with quiet minutes
        rises = round1.rise_checks({f"{k[0]}/{k[1]}": v for k, v in off_rows.items()}, cfg)
        print("  rise grid (M8) and step check (M9) done", flush=True)
        tuning = json.loads((a.out / "tuning.json").read_text()) if (a.out / "tuning.json").exists() else None
        vs = None
        best = None if not tuning else next((c for c in tuning["candidates"] if c["overrides"] == fz["overrides"]), None)
        if best is not None:
            tune_j = round1.judge(best["people"], lim, veto, r3_not_judged=nj)
            test_j = round1.judge([r for r in rows if r["dataset"] in ("WESAD", "PPG-DaLiA")], lim, veto, r3_not_judged=nj)
            vs = round1.test_vs_tuning(test_j, tune_j, lim)
        out = {"header": round1.header(cfg), "frozen": fz, "retest": bool(fz.get("tested_at")),
               "allow_unjudged_r3": nj, "by_dataset": test, "all": round1.judge(rows, lim, veto, r3_not_judged=nj),
               "test_vs_tuning": vs, "rise_checks": rises, "shape_round_long_wear": shape, "people": rows,
               "round_complete": rises["M9_R5b_step"]["pass"] is not None,
               "round_complete_note": ("round 1 is complete only with the M9 step check judged (Team 3 15.8); "
                                       "it needs recordings with about 3 h of quiet minutes, so BIG IDEAs or ADARP")}
        (a.out / "test.json").write_text(json.dumps(out, indent=2, default=str))
        round1.mark_tested(a.out / "frozen.json")
        (a.out / "summary.md").write_text(summary_md(None, test, split, fz, rises))
        print(f"round 1 test written to {a.out / 'test.json'} and {a.out / 'summary.md'}")
        return 0

    ap.error("pass --check or --stage tune|test")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

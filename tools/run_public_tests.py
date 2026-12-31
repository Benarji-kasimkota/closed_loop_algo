"""Run Team 3's public-data tests on datasets you have downloaded yourself.

Usage (from the repo root, with the package installed: pip install -e .):

    python tools/run_public_tests.py --wesad PATH/TO/WESAD --dalia PATH/TO/PPG_FieldStudy --out results

PATH/TO/WESAD holds S2/S2.pkl ... (the UCI download unzipped); PATH/TO/PPG_FieldStudy
holds S1/S1.pkl ... . --e4 takes one or more Empatica E4 export folders. --quick skips
T7 (signal loss), which replays each recording three more times.

Any dataset with a loader registered in closed_loop.harness.loaders.LOADERS can be named
with --dataset NAME PATH (repeatable), for example

    python tools/run_public_tests.py --dataset e4_sessions PATH/TO/ROOT --utc-offset -5

--utc-offset is passed to loaders that take one (the wearers' fixed offset from UTC, in
hours). A recording with a known local clock that lasts 10 days or more runs as long-wear:
no baseline seed, and only waking hours after offers become possible count toward the
336-hour proof target. --list shows the registered loaders.

Before anything runs, the script writes the frozen header (model version, config hash,
pass limits) to OUT/<run>/pass_limits.json, as Team 3 11.4 asks. Results go to
results.json (every row) and summary.md (per dataset, person and condition).
Check each dataset's licence before use (Team 3 11.4).
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path

from closed_loop.config import Config
from closed_loop.presets import GATE_PRESETS, apply_preset, get_preset, load_presets
from closed_loop.harness import loaders, runner


def load_named(name: str, path: Path, utc_offset_h: float | None = None) -> list:
    """Run a registered loader. Folder-of-pickle datasets get one call per pickle."""
    if name not in loaders.LOADERS:
        raise SystemExit(f"no loader named {name!r}; known: {', '.join(sorted(loaders.LOADERS))}")
    fn = loaders.LOADERS[name]
    if name in ("wesad", "dalia"):
        return [fn(p) for p in find_pickles(path)]
    kwargs = {}
    if utc_offset_h is not None and "utc_offset_h" in inspect.signature(fn).parameters:
        kwargs["utc_offset_h"] = utc_offset_h
    got = fn(path, **kwargs)
    return list(got) if isinstance(got, (list, tuple)) else [got]


def find_pickles(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("S*.pkl") if p.stem == p.parent.name or p.parent == root)


def summary_md(res: dict) -> str:
    h = res["header"]
    lines = [f"# Public-data test run", "", f"Model {h['model_version']}, config {h['config_hash']}.",
             f"Shortcut: {h['shortcut']}.", ""]
    by_test: dict = {}
    for r in res["results"]:
        by_test.setdefault(r["test"], []).append(r)
    if "T4_presets" in by_test:
        lines += presets_md(by_test.pop("T4_presets"))
        by_test.pop("T4_episodes", None)
    if "T11_shape" in by_test:
        lines += shape_md(by_test.pop("T11_shape"))
    for test in sorted(by_test, key=lambda t: (len(t), t)):
        rows = by_test[test]
        lines.append(f"## {test}")
        keys = [k for k in rows[0] if k not in ("test", "shortcut", "reference", "pyppg")]
        for r in rows[1:]:
            keys += [k for k in r if k not in keys and k not in ("test", "shortcut", "reference", "pyppg")]
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "---|" * len(keys))
        for r in rows:
            vals = []
            for k in keys:
                v = r.get(k, "")
                vals.append(f"{v:.2f}" if isinstance(v, float) else str(v))
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")
    lines.append("## Pass checks")
    lines.append("```")
    lines.append(json.dumps(res["pass"], indent=2, default=str))
    lines.append("```")
    lines.append("")
    lines.append("A pass means ready for the pilot, not that the device detects panic (Team 3 11.4).")
    return "\n".join(lines)


def shape_md(rows: list) -> list[str]:
    """Team 3's shape round (T11): one block per preset, the pass marks first."""
    out = ["## T11 shape rules (Team 3 sec 14: rise-slope and two-signal)", ""]
    for r in rows:
        o = r["openings"]
        out.append(f"### {r['preset']} ({r['recordings']} recordings)")
        out.append(f"- Openings in the stress task: off {o['off']['during']}, on {o['on']['during']}, "
                   f"veto {o['veto']['during']}; outside it: off {o['off']['outside']}, on {o['on']['outside']}")
        r12 = r.get("R1") or r.get("R2")
        k12 = "R1" if r.get("R1") else "R2"
        extra = "" if k12 == "R1" else f" ({r12['waking_hours']} of {r12.get('full_pass_needs_hours')} waking hours)"
        out.append(f"- {k12}: {r12['openings_outside_stress']} outside the stress task, pass {r12['pass']}{extra}")
        out.append(f"- R3: kept {_f(r['R3']['kept_on'])} (veto {_f(r['R3']['kept_veto'])}), pass {r['R3']['pass']}")
        out.append(f"- R4: removed {_f(r['R4']['removed'])} of {r['R4']['outside_openings_off']}, pass {r['R4']['pass']}")
        for gap, g in r["R5"].items():
            sh = g["pass_share"]
            out.append(f"- R5 (pre-level gap {int(gap) // 60} min, {g['quiet_stretches']} quiet stretches): "
                       f"fast {_f(sh['fast'])}, slow {_f(sh['slow'])}, late jump {_f(sh['late_jump'])}; "
                       f"slow read as slow {g['by_kind']['slow'].get('read_slow', 0)} of {g['by_kind']['slow'].get('n', 0)}")
        out.append(f"- R6: safety identical {r['R6']['safety_identical']}")
        u = r["unknown_4_vs_5"]
        if u.get("unknown_share_4_of_6") is not None:
            out.append(f"- Unknown stress-task minutes: 5 of 6 {_f(u['unknown_share_5_of_6'])}, "
                       f"4 of 6 {_f(u['unknown_share_4_of_6'])}; keep 5 of 6: {u['keep_5_of_6']}")
        cb = ", ".join(f"{k} {v['caught_on']}/{v['stress_tasks']}" for k, v in r["catch_by_onset"].items() if v["stress_tasks"])
        if cb:
            out.append(f"- Stress tasks still caught with the rules on, by onset: {cb}")
        out.append("")
    return out


def _f(v, nd=2):
    return "" if v is None else f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def presets_md(rows: list) -> list[str]:
    lines = ["## Gate presets (T4_presets)", "",
             "Offers outside labelled stress per waking week, before any weekly cap, and labelled "
             "episodes with no offer. Settings are placeholders until Team 3 reports.", "",
             "| preset | target a week | waking h | offers | offers a waking week | upper 95% a week | "
             "shows under target | hours needed | missed / countable episodes | gate never opened | people |",
             "|" + "---|" * 11]
    for r in rows:
        lines.append(f"| {r['preset']} | {_f(r['target_offers_per_week'], 0)} | {_f(r['waking_hours'], 1)} | "
                     f"{r['gentle_offers']} | {_f(r['offers_per_waking_week'])} | {_f(r['upper95_offers_per_week'])} | "
                     f"{r['shows_under_target']} | {_f(r['hours_needed_at_zero_offers'], 0)} | "
                     f"{r['missed_episodes']} / {r['countable_episodes']} | {r['missed_gate_never_opened']} | {r['people']} |")
    lines.append("")
    for r in rows:
        lines.append(f"- **{r['preset']}:** " + ", ".join(f"{k} = {v}" for k, v in r["settings"].items()))
    lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wesad", type=Path)
    ap.add_argument("--dalia", type=Path)
    ap.add_argument("--e4", type=Path, nargs="*", default=[])
    ap.add_argument("--dataset", nargs=2, action="append", default=[], metavar=("NAME", "PATH"),
                    help="a registered loader and its path; repeatable")
    ap.add_argument("--utc-offset", type=float, help="wearers' offset from UTC in hours, for loaders that take one")
    ap.add_argument("--list", action="store_true", help="list the registered loaders and stop")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--limits", type=Path, help="JSON pass limits (default: Team 3 placeholders)")
    ap.add_argument("--subjects", nargs="*", help="only these subject ids, e.g. S2 S3")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-presets", action="store_true",
                    help="skip the gate-preset report (it replays each recording once more for 1 a day)")
    ap.add_argument("--presets-file", type=Path,
                    help="JSON gate presets (same shape as closed_loop.presets.GATE_PRESETS); replaces built-ins of the same name")
    ap.add_argument("--gate-preset", help="run the main tests with this preset applied, e.g. one_a_day")
    ap.add_argument("--shape", action="store_true", help="also run Team 3's shape round (T11, R1-R6)")
    a = ap.parse_args()
    if a.list:
        for name, fn in sorted(loaders.LOADERS.items()):
            print(f"{name}: {(fn.__doc__ or '').strip().splitlines()[0] if fn.__doc__ else ''}")
        return

    presets = None if a.no_presets else (load_presets(a.presets_file) if a.presets_file else GATE_PRESETS)
    cfg = Config()
    if a.gate_preset:
        cfg = apply_preset(cfg, get_preset(a.gate_preset, presets or GATE_PRESETS))
    limits = json.loads(a.limits.read_text()) if a.limits else runner.DEFAULT_LIMITS
    run_dir = a.out / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "pass_limits.json").write_text(json.dumps(runner.frozen_header(cfg, limits), indent=2))
    print(f"frozen header written to {run_dir / 'pass_limits.json'}")

    recs = []
    if a.wesad:
        recs += [loaders.load_wesad(p) for p in find_pickles(a.wesad)]
    if a.dalia:
        recs += [loaders.load_dalia(p) for p in find_pickles(a.dalia)]
    recs += [loaders.load_e4_folder(p) for p in a.e4]
    for name, path in a.dataset:
        recs += load_named(name, Path(path), a.utc_offset)
    if a.subjects:
        recs = [r for r in recs if r.subject in set(a.subjects)]
    if not recs:
        raise SystemExit("no recordings found")
    print(f"{len(recs)} recordings: " + ", ".join(f"{r.dataset}/{r.subject}" for r in recs))

    res = runner.run_all(recs, cfg, limits, quick=a.quick, presets=presets, shape=a.shape)
    (run_dir / "results.json").write_text(json.dumps(res, indent=2, default=str))
    (run_dir / "summary.md").write_text(summary_md(res))
    print(f"results in {run_dir}")
    print(json.dumps(res["pass"], indent=2, default=str))


if __name__ == "__main__":
    main()

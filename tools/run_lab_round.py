"""One lab round on every public dataset you have downloaded, on your own laptop.

Phase B day 5 (Dec 31). This wraps tools/run_public_tests.py so a whole round runs from
one file of paths, one dataset at a time, and can be stopped and picked up again.

1. Copy tools/datasets.example.json to datasets.json (anywhere) and fill in the folders
   you have. Leave out, or set "enabled": false, any you don't have.
2. Check it: lists each dataset's recordings and hours, and roughly how long it will run.
   Nothing is replayed.

       python tools/run_lab_round.py datasets.json --check

3. Run it:

       python tools/run_lab_round.py datasets.json --out results

   Each dataset goes to results/<run>/<dataset>/ (pass_limits.json, results.json,
   summary.md), and results/<run>/round.md puts the datasets side by side. If the run
   stops (laptop sleep, Ctrl+C), start it again with --resume results/<run>: datasets
   that finished are skipped.

Options: --only NAME ... runs some datasets; --quick skips T7 (signal loss);
--no-presets skips the side-by-side gate presets (each preset replays every recording
once more); --gate-preset NAME runs the main tests with one preset; --no-shape skips
Team 3's shape round (T11, R1-R6: three more replays per preset, plus one).

Everything runs on your machine; nothing is uploaded. Check each dataset's licence
before use (Team 3 11.4). A pass means ready for the pilot, not that the device detects
panic. Synthetic tests (pytest) do not need any of this.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from closed_loop import __version__  # noqa: E402
from closed_loop.config import Config  # noqa: E402
from closed_loop.harness import loaders, runner  # noqa: E402
from closed_loop.presets import GATE_PRESETS, apply_preset, get_preset, load_presets  # noqa: E402
from run_public_tests import load_named, summary_md  # noqa: E402

# about 23 ms per 10 s replay step on the developers' computer (TESTING.md): ~200 s per person-day
SECONDS_PER_DATA_HOUR = 0.023 * 360.0
KNOWN = ("wesad", "dalia", "adarp", "nurse", "big_ideas", "exam", "e4_sessions", "e4")


def read_plan(path: Path) -> list[dict]:
    raw = json.loads(Path(path).read_text())
    items = raw.get("datasets", raw) if isinstance(raw, dict) else raw
    plan = []
    for d in items:
        if not isinstance(d, dict) or str(d.get("name", "")).startswith("_"):
            continue
        name = d.get("name")
        if name not in loaders.LOADERS:
            raise SystemExit(f"{path}: no loader named {name!r}; known: {', '.join(sorted(loaders.LOADERS))}")
        if not d.get("enabled", True):
            continue
        if not d.get("path"):
            raise SystemExit(f"{path}: dataset {name!r} has no path")
        plan.append({"name": name, "path": Path(d["path"]).expanduser(), "utc_offset_h": d.get("utc_offset_h"),
                     "subjects": d.get("subjects")})
    if not plan:
        raise SystemExit(f"{path}: no enabled datasets")
    return plan


def load(item: dict) -> list:
    if not item["path"].exists():
        raise FileNotFoundError(f"folder not found: {item['path']}")
    recs = load_named(item["name"], item["path"], item["utc_offset_h"])
    if item["subjects"]:
        recs = [r for r in recs if r.subject in set(item["subjects"])]
    return recs


def estimate_s(hours: float, presets: int, quick: bool, long_wear: bool, shape: bool = False) -> float:
    replays = 1 + presets + (0 if quick or long_wear else 3) + ((3 * max(1, presets) + 1) if shape else 0)
    return hours * SECONDS_PER_DATA_HOUR * replays


def _hms(s: float) -> str:
    h, m = divmod(int(round(s / 60.0)), 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def check(plan: list[dict], presets: int, quick: bool, shape: bool = False) -> int:
    total, bad = 0.0, 0
    for item in plan:
        try:
            recs = load(item)
        except Exception as e:  # report and go on, so one bad folder doesn't hide the rest
            bad += 1
            print(f"- {item['name']}: cannot load ({e})")
            continue
        hours = sum(r.duration_s for r in recs) / 3600.0
        lw = sum(1 for r in recs if runner.is_long_wear(r))
        est = sum(estimate_s(r.duration_s / 3600.0, presets, quick, runner.is_long_wear(r), shape) for r in recs)
        total += est
        notes = sorted({n for r in recs for n in r.notes})
        print(f"- {item['name']}: {len(recs)} recordings, {hours:.1f} h of data"
              + (f" ({lw} long-wear)" if lw else "") + f", about {_hms(est)}")
        for n in notes[:5]:
            print(f"    note: {n}")
    print(f"Whole round: about {_hms(total)} (a rough guess from the developers' computer).")
    return bad


def _checks(p: dict) -> str:
    if not p:
        return ""
    parts = [f"T2 missed {len(p.get('T2_missed', []))}", f"T5 errors {len(p.get('T5_errors', []))}",
             f"T10 countdowns {len(p.get('T10_countdowns', []))}"]
    proof = p.get("T4_proof")
    if proof:
        parts.append(f"under 1 a week shown: {proof.get('shows_under_1_per_week')}")
    for name, v in (p.get("T4_presets") or {}).items():
        parts.append(f"{name}: {v.get('offers_per_waking_week')} offers a waking week, "
                     f"missed {v.get('missed_episodes')} of {v.get('countable_episodes')}")
    for name, v in (p.get("T11_shape") or {}).items():
        marks = []
        for k in ("R1", "R2", "R3", "R4", "R6"):
            if v.get(k) is not None:
                marks.append(f"{k} {v[k].get('pass')}")
        parts.append(f"shape {name}: " + ", ".join(marks))
    return "; ".join(parts)


def round_md(run_dir: Path, done: dict) -> str:
    lines = [f"# Lab round {run_dir.name}", "", f"Model {__version__}.", "",
             "| dataset | recordings | data hours | minutes to run | checks | status |", "|---|---|---|---|---|---|"]
    for name, d in done.items():
        lines.append(f"| {name} | {d.get('recordings', '')} | {d.get('hours', 0):.1f} | "
                     f"{d.get('seconds', 0) / 60:.0f} | {_checks(d.get('pass') or {})} | {d['status']} |")
    lines += ["", "T2 missed, T5 errors and T10 countdowns should all be 0. Each dataset's full summary is in its "
              "own folder. A pass means ready for the pilot, not that the device detects panic (Team 3 11.4)."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path, help="JSON file of dataset names and folders (see tools/datasets.example.json)")
    ap.add_argument("--check", action="store_true", help="load and list the datasets, estimate the time, run nothing")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--resume", type=Path, help="an earlier run folder; finished datasets are skipped")
    ap.add_argument("--only", nargs="*", help="only these dataset names")
    ap.add_argument("--limits", type=Path, help="JSON pass limits (default: Team 3 placeholders)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-presets", action="store_true")
    ap.add_argument("--presets-file", type=Path)
    ap.add_argument("--gate-preset")
    ap.add_argument("--no-shape", action="store_true", help="skip Team 3's shape round (T11, R1-R6)")
    a = ap.parse_args(argv)

    plan = read_plan(a.plan)
    if a.only:
        plan = [p for p in plan if p["name"] in set(a.only)]
    presets = None if a.no_presets else (load_presets(a.presets_file) if a.presets_file else GATE_PRESETS)
    n_presets = len(presets or {})
    if a.check:
        return 1 if check(plan, n_presets, a.quick, not a.no_shape) else 0

    cfg = Config()
    if a.gate_preset:
        cfg = apply_preset(cfg, get_preset(a.gate_preset, presets or GATE_PRESETS))
    limits = json.loads(a.limits.read_text()) if a.limits else runner.DEFAULT_LIMITS
    run_dir = a.resume or (a.out / time.strftime("%Y%m%d-%H%M%S"))
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "round.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": {}}
    header = runner.frozen_header(cfg, limits)
    if state.get("config_hash") not in (None, header["config_hash"]):
        raise SystemExit(f"{run_dir} was run with config {state['config_hash']}; this run is {header['config_hash']}. "
                         "Start a new run instead of resuming, so the round uses one config.")
    state["config_hash"] = header["config_hash"]
    (run_dir / "pass_limits.json").write_text(json.dumps(header, indent=2))

    failed = 0
    for item in plan:
        name = item["name"]
        if state["done"].get(name, {}).get("status") == "done":
            print(f"{name}: already done, skipped")
            continue
        out = run_dir / name
        out.mkdir(exist_ok=True)
        t0 = time.time()
        print(f"{name}: loading {item['path']}", flush=True)
        try:
            recs = load(item)
            if not recs:
                raise RuntimeError("no recordings found")
            hours = sum(r.duration_s for r in recs) / 3600.0
            print(f"{name}: {len(recs)} recordings, {hours:.1f} h; about "
                  f"{_hms(sum(estimate_s(r.duration_s / 3600.0, n_presets, a.quick, runner.is_long_wear(r), not a.no_shape) for r in recs))}",
                  flush=True)
            res = runner.run_all(recs, cfg, limits, quick=a.quick, presets=presets, shape=not a.no_shape)
            (out / "pass_limits.json").write_text(json.dumps(res["header"], indent=2, default=str))
            (out / "results.json").write_text(json.dumps(res, indent=2, default=str))
            (out / "summary.md").write_text(summary_md(res))
            state["done"][name] = {"status": "done", "recordings": len(recs), "hours": hours,
                                   "seconds": time.time() - t0, "pass": res["pass"]}
            print(f"{name}: done in {_hms(time.time() - t0)}", flush=True)
        except KeyboardInterrupt:
            print(f"\nstopped; pick up again with --resume {run_dir}")
            state_path.write_text(json.dumps(state, indent=2, default=str))
            (run_dir / "round.md").write_text(round_md(run_dir, state["done"]))
            return 130
        except Exception as e:
            failed += 1
            (out / "error.txt").write_text(traceback.format_exc())
            state["done"][name] = {"status": f"failed: {e}", "seconds": time.time() - t0}
            print(f"{name}: failed ({e}); details in {out / 'error.txt'}", flush=True)
        state_path.write_text(json.dumps(state, indent=2, default=str))
        (run_dir / "round.md").write_text(round_md(run_dir, state["done"]))
    print(f"round summary: {run_dir / 'round.md'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""tools/run_lab_round.py (Phase B day 5): one round over every dataset, resumable.

Synthetic only: a fake WESAD session in a temporary folder."""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_lab_round as R  # noqa: E402

from test_harness import make_session  # noqa: E402


@pytest.fixture(scope="module")
def wesad_root(tmp_path_factory):
    rng = np.random.default_rng(1)
    beats, ppg, acc, labels, ecg = make_session(rng, [(300, 66, 1, "still"), (240, 98, 2, "still")])
    n4 = int(len(ppg) / 64 * 4)
    d = {"subject": "S98",
         "signal": {"wrist": {"BVP": ppg[:, None], "ACC": np.round(acc * 64).astype(np.int8),
                              "EDA": np.full((n4, 1), 2.0), "TEMP": np.full((n4, 1), 33.0)},
                    "chest": {"ECG": ecg[:, None]}},
         "label": labels.astype(np.int64)}
    root = tmp_path_factory.mktemp("WESAD")
    (root / "S98").mkdir()
    with open(root / "S98" / "S98.pkl", "wb") as fh:
        pickle.dump(d, fh, protocol=2)
    return root


def plan(tmp_path, root, extra=()):
    p = tmp_path / "datasets.json"
    p.write_text(json.dumps({"_note": "test", "datasets": [{"name": "wesad", "path": str(root)}, *extra]}))
    return p


def test_example_plan_reads_and_skips_disabled_entries():
    ex = Path(R.__file__).with_name("datasets.example.json")
    names = [d["name"] for d in R.read_plan(ex)]
    assert names == ["wesad", "dalia"]


def test_unknown_dataset_is_refused(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps([{"name": "nope", "path": "x"}]))
    with pytest.raises(SystemExit):
        R.read_plan(p)


def test_check_lists_and_runs_nothing(tmp_path, wesad_root, capsys):
    p = plan(tmp_path, wesad_root, [{"name": "dalia", "path": str(tmp_path / "missing")}])
    assert R.main([str(p), "--check", "--no-presets"]) == 1  # the missing folder is reported
    out = capsys.readouterr().out
    assert "wesad: 1 recordings" in out and "dalia: cannot load" in out and "Whole round" in out
    assert not (tmp_path / "results").exists()


def test_round_runs_writes_each_dataset_and_resumes(tmp_path, wesad_root, capsys):
    p = plan(tmp_path, wesad_root, [{"name": "dalia", "path": str(tmp_path / "missing")}])
    out = tmp_path / "results"
    assert R.main([str(p), "--out", str(out), "--quick", "--no-presets"]) == 1  # dalia failed
    run = next(out.iterdir())
    assert (run / "wesad" / "results.json").exists() and (run / "wesad" / "summary.md").exists()
    assert (run / "dalia" / "error.txt").exists()
    state = json.loads((run / "round.json").read_text())
    assert state["done"]["wesad"]["status"] == "done" and state["done"]["dalia"]["status"].startswith("failed")
    assert "T2 missed" in (run / "round.md").read_text()
    capsys.readouterr()
    R.main([str(p), "--resume", str(run), "--quick", "--no-presets", "--only", "wesad"])
    assert "already done, skipped" in capsys.readouterr().out


def test_resume_with_another_config_is_refused(tmp_path, wesad_root):
    p = plan(tmp_path, wesad_root)
    out = tmp_path / "r"
    R.main([str(p), "--out", str(out), "--quick", "--no-presets"])
    run = next(out.iterdir())
    with pytest.raises(SystemExit):
        R.main([str(p), "--resume", str(run), "--quick", "--no-presets", "--gate-preset", "one_a_day"])

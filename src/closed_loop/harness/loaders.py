"""Loaders for public wearable datasets, into one Recording format.

* WESAD (Schmidt 2018) and PPG-DaLiA (Reiss 2019): one pickle per subject,
  written by Python 2, so it is read with latin1 encoding. The pickle is read
  with a restricted unpickler that only builds numpy arrays, dicts, lists and
  plain values, so a tampered file cannot run code.
* Empatica E4 CSV exports (used by many datasets, e.g. Hongn 2025): one
  folder with BVP.csv, ACC.csv, EDA.csv, TEMP.csv. First row = start time
  (unix s), second row = sample rate, then values.

Units: E4 accelerometer values are in 1/64 g and are converted to g here.
"""

from __future__ import annotations

import csv
import io
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

E4_ACC_PER_G = 64.0

WESAD_LABELS = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
DALIA_ACTIVITY = {1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling", 5: "driving",
                  6: "lunch", 7: "walking", 8: "working"}
EXERCISE = {"stairs", "table_soccer", "cycling", "walking"}  # PPG-DaLiA activities counted as exercise for T5
REST = {"baseline", "sitting", "meditation"}


@dataclass
class Recording:
    dataset: str
    subject: str
    bvp: np.ndarray
    bvp_fs: float
    acc: np.ndarray  # (n, 3) in g
    acc_fs: float
    eda: np.ndarray | None = None
    eda_fs: float = 4.0
    temp: np.ndarray | None = None
    temp_fs: float = 4.0
    ecg: np.ndarray | None = None
    ecg_fs: float = 700.0
    segments: list = field(default_factory=list)  # (t0_s, t1_s, condition) from recording start
    hr_ref: tuple | None = None  # (times_s, bpm) reference HR, if the dataset gives one
    start_unix: float | None = None

    @property
    def duration_s(self) -> float:
        return len(self.bvp) / self.bvp_fs

    def condition_at(self, t: float) -> str | None:
        for t0, t1, c in self.segments:
            if t0 <= t < t1:
                return c
        return None


class _SafeUnpickler(pickle.Unpickler):
    ALLOWED = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
        ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"),
        ("__builtin__", "dict"), ("__builtin__", "list"), ("__builtin__", "tuple"),
        ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"),
        ("__builtin__", "object"), ("builtins", "object"),
        ("_codecs", "encode"),  # bytes in protocol-2 pickles written by Python 3; turns text into bytes only
    }

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to load {module}.{name} from a dataset file")


def safe_load_pickle(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        return _SafeUnpickler(io.BufferedReader(fh), encoding="latin1").load()


def _segments_from_labels(labels: np.ndarray, fs: float, names: dict) -> list:
    labels = np.asarray(labels).astype(int).ravel()
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            name = names.get(int(labels[start]))
            if name is not None:
                out.append((start / fs, i / fs, name))
            start = i
    return out


def _wrist(d: dict) -> dict:
    sig = d["signal"]
    return sig["wrist"]


def load_wesad(path: str | Path) -> Recording:
    d = safe_load_pickle(path)
    w = _wrist(d)
    ecg = np.asarray(d["signal"]["chest"]["ECG"], dtype=float).ravel()
    segs = _segments_from_labels(d["label"], 700.0, WESAD_LABELS)
    return Recording("WESAD", str(d.get("subject", Path(path).stem)),
                     np.asarray(w["BVP"], dtype=float).ravel(), 64.0,
                     np.asarray(w["ACC"], dtype=float) / E4_ACC_PER_G, 32.0,
                     np.asarray(w["EDA"], dtype=float).ravel(), 4.0,
                     np.asarray(w["TEMP"], dtype=float).ravel(), 4.0,
                     ecg, 700.0, segs)


def load_dalia(path: str | Path) -> Recording:
    d = safe_load_pickle(path)
    w = _wrist(d)
    chest = d["signal"].get("chest", {})
    ecg = np.asarray(chest["ECG"], dtype=float).ravel() if "ECG" in chest else None
    segs = _segments_from_labels(d["activity"], 4.0, DALIA_ACTIVITY)
    hr = np.asarray(d["label"], dtype=float).ravel()  # ECG HR over 8 s windows, 2 s shift
    hr_t = 8.0 + 2.0 * np.arange(len(hr))  # window end times (s)
    return Recording("PPG-DaLiA", str(d.get("subject", Path(path).stem)),
                     np.asarray(w["BVP"], dtype=float).ravel(), 64.0,
                     np.asarray(w["ACC"], dtype=float) / E4_ACC_PER_G, 32.0,
                     np.asarray(w["EDA"], dtype=float).ravel() if "EDA" in w else None, 4.0,
                     np.asarray(w["TEMP"], dtype=float).ravel() if "TEMP" in w else None, 4.0,
                     ecg, 700.0, segs, (hr_t, hr))


def _read_e4_csv(path: Path) -> tuple[float, float, np.ndarray]:
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    start = float(rows[0][0])
    fs = float(rows[1][0])
    vals = np.asarray([[float(v) for v in r] for r in rows[2:] if r], dtype=float)
    return start, fs, vals


def load_e4_folder(folder: str | Path, dataset: str = "E4", subject: str | None = None,
                   segments: list | None = None) -> Recording:
    """An Empatica E4 export. `segments` (t0, t1, condition) in seconds from BVP start, if known."""
    folder = Path(folder)
    b0, bfs, bvp = _read_e4_csv(folder / "BVP.csv")
    a0, afs, acc = _read_e4_csv(folder / "ACC.csv")
    eda = temp = None
    efs = tfs = 4.0
    if (folder / "EDA.csv").exists():
        e0, efs, eda = _read_e4_csv(folder / "EDA.csv")
        eda = eda.ravel()
    if (folder / "TEMP.csv").exists():
        t0, tfs, temp = _read_e4_csv(folder / "TEMP.csv")
        temp = temp.ravel()
    # align ACC to BVP start
    skip = int(round((b0 - a0) * afs))
    acc = acc[skip:] if skip > 0 else acc
    return Recording(dataset, subject or folder.name, bvp.ravel(), bfs, acc / E4_ACC_PER_G, afs,
                     eda, efs, temp, tfs, None, 700.0, list(segments or []), None, b0)

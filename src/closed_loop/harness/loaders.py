"""Loaders for public wearable datasets, into one Recording format.

* WESAD (Schmidt 2018) and PPG-DaLiA (Reiss 2019): one pickle per subject,
  written by Python 2, so it is read with latin1 encoding. The pickle is read
  with a restricted unpickler that only builds numpy arrays, dicts, lists and
  plain values, so a tampered file cannot run code.
* Empatica E4 CSV exports (used by many datasets, e.g. Hongn 2025): one
  folder with BVP.csv, ACC.csv, EDA.csv, TEMP.csv. First row = start time
  (unix s), second row = sample rate, then values.

Units: E4 accelerometer values are in 1/64 g and are converted to g here.

Long-wear recordings (days of free living, Phase B day 3) need three more things
than a lab session, and a Recording can carry them:

* `local_start_s`: the wearer's local clock at the first sample, in seconds since
  local midnight. With it, the harness gives the model the real hour of day and
  real day boundaries, so the 7 days and 7 nights the baseline needs can be met
  for real instead of seeded.
* `sleep`: (t0, t1) spans in seconds from the start, from the dataset's own sleep
  labels or sleep diary. Windows inside them are passed to the model as asleep.
* gaps: sessions recorded on separate days are joined by `stitch()`, with NaN
  over the gaps; windows that touch a gap are skipped, never filled in.

`LOADERS` maps a dataset name to its loader, so a new dataset plugs into the
harness and the command line (`--dataset NAME PATH`) with one `@register` line.
"""

from __future__ import annotations

import csv
import io
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

E4_ACC_PER_G = 64.0

WESAD_LABELS = {1: "baseline", 2: "stress", 3: "amusement", 4: "meditation"}
DALIA_ACTIVITY = {1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling", 5: "driving",
                  6: "lunch", 7: "walking", 8: "working"}
EXERCISE = {"stairs", "table_soccer", "cycling", "walking"}  # PPG-DaLiA activities counted as exercise for T5
REST = {"baseline", "sitting", "meditation"}
# event kinds that mean the person was stressed, so an offer there is not clearly unneeded
STRESS_EVENTS = {"button_press", "confirmed_stress", "exam"}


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
    local_start_s: float | None = None  # seconds since local midnight at the first sample; None = unknown
    sleep: list = field(default_factory=list)  # (t0_s, t1_s) asleep, from the dataset's labels or diary
    notes: list = field(default_factory=list)  # what the loader could not tell, e.g. "no sleep labels"
    events: list = field(default_factory=list)  # (t0_s, t1_s, kind): labelled stress, e.g. a button press

    def stress_event_at(self, t: float, margin_s: float = 0.0) -> bool:
        return any(t0 - margin_s <= t < t1 + margin_s for t0, t1, k in self.events if k in STRESS_EVENTS)

    def event_class(self, t: float, margin_s: float) -> str | None:
        """Team 2 14 (Dec 30): "during" a marked stress event, "near" one (within margin_s),
        "rejected" (within margin_s of any other marked event, e.g. one a nurse rejected),
        or None: far from every marked event, the only place an offer counts as a false alarm."""
        if self.stress_event_at(t):
            return "during"
        if self.stress_event_at(t, margin_s):
            return "near"
        if any(t0 - margin_s <= t < t1 + margin_s for t0, t1, k in self.events if k not in STRESS_EVENTS):
            return "rejected"
        return None

    @property
    def duration_s(self) -> float:
        return len(self.bvp) / self.bvp_fs

    @property
    def days(self) -> float:
        return self.duration_s / 86400.0

    def asleep_at(self, t: float) -> bool:
        return any(t0 <= t < t1 for t0, t1 in self.sleep)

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


# ---------------------------------------------------------------- registry
LOADERS: dict[str, Callable[..., "Recording | list[Recording]"]] = {}


def register(name: str):
    """Register a loader under a dataset name, for the harness and the command line."""
    def deco(fn):
        LOADERS[name] = fn
        return fn
    return deco


register("wesad")(load_wesad)
register("dalia")(load_dalia)
register("e4")(load_e4_folder)


def local_seconds(start_unix: float, utc_offset_h: float) -> float:
    """Seconds since local midnight at a unix time, for a fixed UTC offset."""
    return float((start_unix + utc_offset_h * 3600.0) % 86400.0)


def stitch(recs: list[Recording], max_gap_s: float = 3 * 86400.0) -> Recording:
    """Join one person's sessions, in time order, into one Recording with NaN over the gaps.

    All sessions must come from one dataset and person, share sample rates and have
    `start_unix`. A gap longer than `max_gap_s` is refused (it would make a huge mostly
    empty array, and a baseline across it would be stale anyway). Segment, sleep and
    reference-HR times are moved to the joined clock.
    """
    if not recs:
        raise ValueError("nothing to stitch")
    recs = sorted(recs, key=lambda r: r.start_unix if r.start_unix is not None else float("nan"))
    first = recs[0]
    for r in recs:
        if r.start_unix is None:
            raise ValueError(f"{r.dataset}/{r.subject}: session has no start time, cannot place it")
        if (r.dataset, r.subject) != (first.dataset, first.subject):
            raise ValueError("stitch joins one person's sessions only")
        for k in ("bvp_fs", "acc_fs", "eda_fs", "temp_fs"):
            if getattr(r, k) != getattr(first, k):
                raise ValueError(f"{r.subject}: {k} differs between sessions")
    t0 = first.start_unix
    end = max(r.start_unix - t0 + r.duration_s for r in recs)
    prev_end = 0.0
    for r in recs:
        gap = r.start_unix - t0 - prev_end
        if gap > max_gap_s:
            raise ValueError(f"{first.subject}: gap of {gap / 86400:.1f} days between sessions is over the limit")
        prev_end = max(prev_end, r.start_unix - t0 + r.duration_s)

    def join(attr, fs_attr, cols=None):
        if any(getattr(r, attr) is None for r in recs):
            return None
        fs = getattr(first, fs_attr)
        n = int(round(end * fs))
        shape = (n,) if cols is None else (n, cols)
        out = np.full(shape, np.nan)
        for r in recs:
            x = np.asarray(getattr(r, attr), dtype=float)
            i = int(round((r.start_unix - t0) * fs))
            m = min(len(x), n - i)
            if m > 0:
                out[i:i + m] = x[:m]
        return out

    def moved(r, spans):
        o = r.start_unix - t0
        return [(a + o, b + o, *rest) for a, b, *rest in spans]

    hr_ref = None
    if all(r.hr_ref is not None for r in recs):
        hr_ref = (np.concatenate([np.asarray(r.hr_ref[0]) + (r.start_unix - t0) for r in recs]),
                  np.concatenate([np.asarray(r.hr_ref[1]) for r in recs]))
    return Recording(first.dataset, first.subject,
                     join("bvp", "bvp_fs"), first.bvp_fs, join("acc", "acc_fs", 3), first.acc_fs,
                     join("eda", "eda_fs"), first.eda_fs, join("temp", "temp_fs"), first.temp_fs,
                     None, first.ecg_fs,  # chest ECG is not joined: long-wear sets are wrist-only
                     [s for r in recs for s in moved(r, r.segments)], hr_ref, t0,
                     first.local_start_s,
                     [tuple(s) for r in recs for s in moved(r, r.sleep)],
                     sorted({n for r in recs for n in r.notes}),
                     [tuple(s) for r in recs for s in moved(r, r.events)])


@register("e4_sessions")
def load_e4_sessions(root: str | Path, dataset: str = "E4-long", utc_offset_h: float | None = None,
                     max_gap_s: float = 3 * 86400.0) -> list[Recording]:
    """Many free-living datasets ship each person's days as separate E4 exports:
    ROOT/<person>/<session>/BVP.csv, ACC.csv, ... . Each person's sessions are stitched in
    time order. With `utc_offset_h` (the wearers' fixed offset from UTC) the local clock
    is set, so the harness can run the recording as long-wear; without it the clock is
    unknown and the recording is run like a lab session. Sleep labels are not part of an
    E4 export, so none are set; the dataset's own loader should add them where it has them.
    """
    root = Path(root)
    out = []
    for person in sorted(p for p in root.iterdir() if p.is_dir()):
        sessions = sorted(s for s in person.iterdir() if (s / "BVP.csv").exists())
        if (person / "BVP.csv").exists():
            sessions = [person] + sessions
        if not sessions:
            continue
        recs = [load_e4_folder(s, dataset=dataset, subject=person.name) for s in sessions]
        rec = stitch(recs, max_gap_s=max_gap_s) if len(recs) > 1 else recs[0]
        if utc_offset_h is not None and rec.start_unix is not None:
            rec.local_start_s = local_seconds(rec.start_unix, utc_offset_h)
        else:
            rec.notes.append("local clock unknown: run as a lab session")
        rec.notes.append("no sleep labels in an E4 export")
        out.append(rec)
    return out

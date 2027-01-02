"""Loaders for Team 2's long-wear wrist datasets (Team 2 sensing doc, section 13, Dec 29).

All four use the Empatica E4 (BVP 64 Hz, EDA 4 Hz, skin temperature 4 Hz, accelerometer
32 Hz). Each loader reads files you have downloaded yourself; no data lives in this repo.
Check each dataset's licence before use:

* ADARP (Zenodo 6640290, Sah et al. 2022): CC BY 4.0.
* Nurse stress (Dryad 10.5061/dryad.5hqbzkh6f, Hosseini et al. 2022): CC0 (Team 2, Dec 30,
  correcting Dec 29's "no licence shown"). Still read from your own download only; this
  repo keeps no copies.
* BIG IDEAS Lab Glycemic Variability (PhysioNet): Open Data Commons Attribution 1.0.
* Wearable Exam Stress (PhysioNet): Open Data Commons Attribution 1.0.

What each loader does:

* reads every E4 session for a person (a folder or a .zip of the E4 CSVs), joins the
  sessions in time order with gaps left empty (`loaders.stitch`), and resamples to the
  model's rates when a file's rate differs;
* sets the local clock where the dataset says where it was recorded, so a long recording
  runs as long-wear (real baseline, no seed);
* marks labelled stress (`Recording.events`): button presses, nurse-confirmed stress
  episodes, exams; nurse-rejected episodes are kept as "confirmed_calm". The harness scores
  an offer inside a marked stress event, within an hour of one, within an hour of a rejected
  episode, or far from all of them; only far offers count as unneeded (Team 2 14, Dec 30).

Layouts checked on Dec 29, 2026 from each dataset's page; where a page did not say, the
loader looks for the usual E4 files anywhere under the folder you give and says so in
`Recording.notes`. ADARP's page and paper don't describe the inside of its zip, so that
loader assumes standard E4 exports (BVP.csv, ACC.csv, ..., tags.csv) and needs checking on
the first real run.

Sleep: none of these four ships sleep labels. `guess_sleep` marks long night stretches
with almost no movement as asleep (Team 2 13: "night hours with near-zero movement"); it
is a rough rule, marked in the notes, not a sleep stager.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .loaders import E4_ACC_PER_G, Recording, local_seconds, register, stitch

MODEL_BVP_FS = 64.0
MODEL_ACC_FS = 32.0
E4_FILES = ("BVP.csv", "ACC.csv", "EDA.csv", "TEMP.csv")
G = 9.80665


# ---------------------------------------------------------------- E4 sessions
def _e4_source(path: Path):
    """Yield (name, opener) for an E4 session folder or zip. Zip members are read by their
    base name only, never extracted, so a path inside the zip cannot write anywhere."""
    if path.is_dir():
        for name in E4_FILES + ("tags.csv",):
            p = path / name
            if p.exists():
                yield name, (lambda p=p: open(p, newline=""))
    elif path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        members = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        for name in E4_FILES + ("tags.csv",):
            if name in members:
                yield name, (lambda m=members[name]: io.TextIOWrapper(zf.open(m), newline=""))


def _read_e4(fh) -> tuple[float, float, np.ndarray]:
    rows = [r for r in csv.reader(fh) if r]
    if len(rows) < 2:
        return 0.0, 0.0, np.zeros((0,))
    start = float(rows[0][0])
    fs = float(rows[1][0])
    vals = np.asarray([[float(v) for v in r] for r in rows[2:]], dtype=float)
    return start, fs, vals


def acc_to_g(acc: np.ndarray) -> tuple[np.ndarray, str]:
    """E4 exports store 1/64 g; some datasets say m/s^2. Decide from the median magnitude
    (at rest about 64, 9.8 or 1) rather than trusting the page."""
    if acc.size == 0:
        return acc, "empty"
    mag = float(np.nanmedian(np.linalg.norm(acc, axis=1)))
    if mag > 30.0:
        return acc / E4_ACC_PER_G, "1/64 g"
    if mag > 4.0:
        return acc / G, "m/s^2"
    return acc, "g"


def resample(x: np.ndarray, fs: float, target: float) -> np.ndarray:
    """Linear resampling to the model's rate (Team 2 13: resample to the model's rates)."""
    if fs == target or len(x) == 0:
        return x
    n = int(round(len(x) * target / fs))
    t_new = np.arange(n) / target
    t_old = np.arange(len(x)) / fs
    if x.ndim == 1:
        return np.interp(t_new, t_old, x)
    return np.stack([np.interp(t_new, t_old, x[:, k]) for k in range(x.shape[1])], axis=1)


def read_e4_session(path: str | Path, dataset: str, subject: str) -> tuple[Recording | None, list[float], list[str]]:
    """One E4 session (folder or zip). Returns (recording or None, tag times unix s, notes)."""
    path = Path(path)
    files = dict(_e4_source(path))
    notes: list[str] = []
    if "BVP.csv" not in files or "ACC.csv" not in files:
        return None, [], [f"{path.name}: no BVP.csv or ACC.csv, skipped"]
    with files["BVP.csv"]() as fh:
        b0, bfs, bvp = _read_e4(fh)
    with files["ACC.csv"]() as fh:
        a0, afs, acc = _read_e4(fh)
    if bvp.size == 0 or acc.size == 0 or bfs <= 0 or afs <= 0:
        return None, [], [f"{path.name}: empty BVP or ACC, skipped"]
    acc, unit = acc_to_g(acc.reshape(-1, 3))
    notes.append(f"accelerometer read as {unit}")
    skip = int(round((b0 - a0) * afs))
    acc = acc[skip:] if skip > 0 else acc
    bvp = resample(bvp.ravel(), bfs, MODEL_BVP_FS)
    acc = resample(acc, afs, MODEL_ACC_FS)
    if bfs != MODEL_BVP_FS or afs != MODEL_ACC_FS:
        notes.append(f"resampled BVP {bfs:g} Hz and accelerometer {afs:g} Hz to the model's rates")
    eda = temp = None
    efs = tfs = 4.0
    if "EDA.csv" in files:
        with files["EDA.csv"]() as fh:
            e0, efs, e = _read_e4(fh)
        eda = e.ravel() if e.size and efs > 0 else None
    if "TEMP.csv" in files:
        with files["TEMP.csv"]() as fh:
            t0, tfs, t = _read_e4(fh)
        temp = t.ravel() if t.size and tfs > 0 else None
    tags: list[float] = []
    if "tags.csv" in files:
        with files["tags.csv"]() as fh:
            for r in csv.reader(fh):
                if r and r[0].strip():
                    try:
                        tags.append(float(r[0]))
                    except ValueError:
                        pass
    rec = Recording(dataset, subject, bvp, MODEL_BVP_FS, acc, MODEL_ACC_FS, eda, efs or 4.0, temp, tfs or 4.0,
                    start_unix=b0)
    return rec, tags, notes


def _sessions_under(person: Path) -> list[Path]:
    """Every E4 session folder or zip under a person's folder, at any depth."""
    out = []
    if (person / "BVP.csv").exists():
        out.append(person)
    for p in sorted(person.rglob("*")):
        if p.is_dir() and (p / "BVP.csv").exists() and p != person:
            out.append(p)
        elif p.is_file() and p.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(p) as zf:
                    if any(Path(m).name == "BVP.csv" for m in zf.namelist()):
                        out.append(p)
            except zipfile.BadZipFile:
                pass
    return out


def _person_recording(person: Path, dataset: str, subject: str, tz_hours: float | None,
                      max_gap_s: float) -> tuple[Recording | None, list[float]]:
    recs, tags, notes = [], [], []
    for s in _sessions_under(person):
        r, t, n = read_e4_session(s, dataset, subject)
        notes += n
        tags += t
        if r is not None:
            recs.append(r)
    if not recs:
        return None, []
    rec = stitch(recs, max_gap_s=max_gap_s) if len(recs) > 1 else recs[0]
    rec.notes = sorted(set(rec.notes) | set(notes))
    if tz_hours is not None:
        rec.local_start_s = local_seconds(rec.start_unix, tz_hours)
    else:
        rec.notes.append("local clock unknown: run as a lab session")
    return rec, tags


def guess_sleep(rec: Recording, night=(22.0, 8.0), still_g: float = 0.01, min_s: float = 3 * 3600.0) -> list:
    """Mark night stretches of at least `min_s` with almost no movement as asleep.

    A rough rule (Team 2 13), only used where the dataset has no sleep labels and the
    local clock is known. Works on 60 s blocks of accelerometer SD.
    """
    if rec.local_start_s is None:
        return []
    blk = int(60 * rec.acc_fs)
    n = len(rec.acc) // blk
    if n == 0:
        return []
    a = np.linalg.norm(rec.acc[: n * blk], axis=1).reshape(n, blk)
    sd = np.nanstd(a, axis=1)
    hour = ((rec.local_start_s + np.arange(n) * 60.0) % 86400.0) / 3600.0
    is_night = (hour >= night[0]) | (hour < night[1])
    calm = is_night & np.isfinite(sd) & (sd < still_g)
    spans, i = [], 0
    while i < n:
        if calm[i]:
            j = i
            while j < n and calm[j]:
                j += 1
            if (j - i) * 60.0 >= min_s:
                spans.append((i * 60.0, j * 60.0))
            i = j
        else:
            i += 1
    return spans


def _finish(rec: Recording, sleep_rule: bool) -> Recording:
    if sleep_rule and not rec.sleep and rec.local_start_s is not None:
        rec.sleep = guess_sleep(rec)
        rec.notes.append("sleep guessed from still night hours (no sleep labels in this dataset)")
    return rec


# ---------------------------------------------------------------- ADARP
@register("adarp")
def load_adarp(root: str | Path, utc_offset_h: float | None = None, press_window_s: float = 1800.0,
               max_gap_s: float = 3 * 86400.0, sleep_rule: bool = True) -> list[Recording]:
    """ADARP: one folder per person under ROOT (the unzipped "Sensor Data.zip"), E4 sessions
    inside. Each tags.csv button press ("more stressed, overwhelmed, or anxious than usual")
    marks an event from `press_window_s` before the press to the press: the person pressed
    after they noticed it. The recording site's time zone is not given on the dataset page,
    so pass `utc_offset_h` to run it as long-wear."""
    root = Path(root)
    out = []
    for person in sorted(p for p in root.iterdir() if p.is_dir()):
        rec, tags = _person_recording(person, "ADARP", person.name, utc_offset_h, max_gap_s)
        if rec is None:
            continue
        rec.events = sorted((t - rec.start_unix - press_window_s, t - rec.start_unix, "button_press") for t in set(tags))
        rec.notes.append("layout assumed to be standard E4 exports; check on the first run")
        out.append(_finish(rec, sleep_rule))
    return out


# ---------------------------------------------------------------- nurse stress
NURSE_UTC_OFFSET_H = -6.0  # the paper: Central Standard Time, six hours behind GMT


def _survey_rows(path: Path) -> list[dict]:
    """SurveyResults.xlsx (needs openpyxl: pip install closed-loop-algo[datasets]) or a CSV
    export with the same headers. One row per survey answer."""
    if path.suffix.lower() == ".csv":
        with open(path, newline="") as fh:
            return list(csv.DictReader(fh))
    try:
        import openpyxl
    except ImportError as e:
        raise SystemExit("reading SurveyResults.xlsx needs openpyxl (pip install openpyxl), "
                         "or save it as CSV and pass that") from e
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = []
    for ws in wb.worksheets:
        it = ws.iter_rows(values_only=True)
        head = [str(h).strip() if h is not None else "" for h in next(it, [])]
        for r in it:
            if any(v is not None for v in r):
                d = dict(zip(head, r))
                d.setdefault("ID", ws.title)
                rows.append(d)
    return rows


def _clock(v) -> timedelta | None:
    if v is None or v == "":
        return None
    if isinstance(v, timedelta):
        return v
    if hasattr(v, "hour"):
        return timedelta(hours=v.hour, minutes=v.minute, seconds=getattr(v, "second", 0))
    m = re.match(r"\s*(\d{1,2}):(\d{2})(?::(\d{2}))?", str(v))
    return None if not m else timedelta(hours=int(m[1]), minutes=int(m[2]), seconds=int(m[3] or 0))


def _date(v):
    if v is None or v == "":
        return None
    if hasattr(v, "year"):
        return datetime(v.year, v.month, v.day)
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y-%m-%d %H:%M:%S", "%m/%d/%y"):
        try:
            return datetime.strptime(str(v).strip(), fmt)
        except ValueError:
            continue
    return None


def nurse_events(rows: list[dict], subject: str, start_unix: float, utc_offset_h: float = NURSE_UTC_OFFSET_H) -> list:
    """Survey rows to events. Stress level 1 or 2 = confirmed stress; 0 = the nurse said not
    stressed (kept as a 'confirmed_calm' span, never excluded); 'na' or blank = not confirmed."""
    tz = timezone(timedelta(hours=utc_offset_h))
    out = []
    for r in rows:
        if str(r.get("ID", "")).strip() != subject:
            continue
        level = str(r.get("Stress level", "")).strip().lower()
        day, t0, t1 = _date(r.get("date") or r.get("Date")), _clock(r.get("Start time")), _clock(r.get("End time"))
        if day is None or t0 is None or t1 is None or level in ("", "na", "none", "nan"):
            continue
        if t1 <= t0:
            t1 += timedelta(days=1)
        a = (day + t0).replace(tzinfo=tz).timestamp() - start_unix
        b = (day + t1).replace(tzinfo=tz).timestamp() - start_unix
        try:
            lv = float(level)
        except ValueError:
            continue
        out.append((a, b, "confirmed_stress" if lv >= 1 else "confirmed_calm"))
    return sorted(out)


@register("nurse")
def load_nurse(root: str | Path, survey: str | Path | None = None, utc_offset_h: float = NURSE_UTC_OFFSET_H,
               max_gap_s: float = 3 * 86400.0, sleep_rule: bool = True) -> list[Recording]:
    """Nurse stress (Hosseini 2022): ROOT/<nurse id>/ with that nurse's E4 sessions (folders
    or zips), and SurveyResults.xlsx (or a CSV export) at ROOT or passed as `survey`.
    CC0 (Team 2, Dec 30); still read from your own download only, with no copies in the repo.
    Episodes the nurse rejected (stress level 0) stay as their own group, "confirmed_calm":
    Team 2 14 calls them the closest thing to known false alarms."""
    root = Path(root)
    survey = Path(survey) if survey else next((p for p in (root / "SurveyResults.xlsx", root / "SurveyResults.csv")
                                                if p.exists()), None)
    rows = _survey_rows(survey) if survey else []
    out = []
    for person in sorted(p for p in root.iterdir() if p.is_dir()):
        rec, _ = _person_recording(person, "Nurse", person.name, utc_offset_h, max_gap_s)
        if rec is None:
            continue
        rec.events = nurse_events(rows, person.name, rec.start_unix, utc_offset_h)
        if not rows:
            rec.notes.append("no survey file: stress events not marked")
        rec.notes.append("CC0; read from the local download only, no copies in the repo")
        out.append(_finish(rec, sleep_rule))
    return out


# ---------------------------------------------------------------- BIG IDEAS
def _read_timestamp_csv(path: Path, cols: int, chunk: int = 1_000_000) -> tuple[np.ndarray, np.ndarray]:
    """BIG IDEAS files: header 'Timestamp', then values ('Value' or X, Y, Z). Timestamps are
    datetime text; they are read as local wall-clock time (the data is date-shifted).
    Read in chunks, so a 50-million-row file never holds all its text at once."""
    t_parts, v_parts = [], []
    times, vals = [], []

    def flush():
        if times:
            t_parts.append(np.array(times, dtype="datetime64[us]").astype("int64") / 1e6)  # wall clock, as if UTC
            v_parts.append(np.asarray(vals, dtype=float))
            times.clear(); vals.clear()

    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        next(rd, None)
        for r in rd:
            if len(r) < 1 + cols or not r[0]:
                continue
            times.append(r[0].strip().replace("T", " "))
            vals.append([float(v) for v in r[1:1 + cols]])
            if len(times) >= chunk:
                flush()
    flush()
    if not t_parts:
        return np.zeros(0), np.zeros((0, cols))
    return np.concatenate(t_parts), np.concatenate(v_parts)


def _grid(t: np.ndarray, x: np.ndarray, t0: float, fs: float, n: int) -> np.ndarray:
    """Place samples on a regular grid by their own times; samples in gaps stay NaN."""
    shape = (n,) if x.ndim == 1 or x.shape[1] == 1 else (n, x.shape[1])
    out = np.full(shape, np.nan)
    i = np.round((t - t0) * fs).astype(np.int64)
    ok = (i >= 0) & (i < n)
    out[i[ok]] = x[ok] if out.ndim == 2 else x[ok].ravel()
    return out


BIG_IDEAS_VERSION = "1.1.3"  # Team 2 14 (Dec 30): the PhysioNet version to expect


@register("big_ideas")
def load_big_ideas(root: str | Path, sleep_rule: bool = True, max_days: float = 12.0) -> list[Recording]:
    """BIG IDEAS Lab Glycemic Variability: ROOT/001 ... ROOT/016, each with ACC.csv, BVP.csv,
    EDA.csv, TEMP.csv ('Timestamp', 'Value' or X, Y, Z). No stress labels, so no events.
    Timestamps are date-shifted for privacy; the time of day is read as local time, which
    the dataset page does not confirm. Large: BVP alone is about 50 million rows a person.
    Team 2 expects version 1.1.3; a folder whose path names another version gets a note."""
    root = Path(root)
    out = []
    m = re.search(r"(\d+\.\d+\.\d+)", str(root.resolve()))
    version_note = None
    if m is None:
        version_note = f"version not in the folder name; Team 2 expects {BIG_IDEAS_VERSION}"
    elif m.group(1) != BIG_IDEAS_VERSION:
        version_note = f"folder says version {m.group(1)}; Team 2 expects {BIG_IDEAS_VERSION}"
    for person in sorted(p for p in root.iterdir() if p.is_dir() and (p / "BVP.csv").exists()):
        tb, bvp = _read_timestamp_csv(person / "BVP.csv", 1)
        ta, acc = _read_timestamp_csv(person / "ACC.csv", 3)
        if len(tb) == 0 or len(ta) == 0:
            continue
        t0 = float(min(tb[0], ta[0]))
        end = float(min(max(tb[-1], ta[-1]), t0 + max_days * 86400.0))
        dur = end - t0
        acc, unit = acc_to_g(acc)
        rec = Recording("BIG-IDEAS", person.name,
                        _grid(tb, bvp, t0, MODEL_BVP_FS, int(dur * MODEL_BVP_FS)), MODEL_BVP_FS,
                        _grid(ta, acc, t0, MODEL_ACC_FS, int(dur * MODEL_ACC_FS)), MODEL_ACC_FS,
                        start_unix=t0)
        for name, fs in (("EDA.csv", 4.0), ("TEMP.csv", 4.0)):
            if (person / name).exists():
                t, v = _read_timestamp_csv(person / name, 1)
                g = _grid(t, v, t0, fs, int(dur * fs))
                if name == "EDA.csv":
                    rec.eda, rec.eda_fs = g, fs
                else:
                    rec.temp, rec.temp_fs = g, fs
        rec.local_start_s = float(t0 % 86400.0)
        rec.notes += [f"accelerometer read as {unit}", "time of day read as local; dates are shifted",
                      "no stress labels: every offer counts as unneeded"]
        if version_note:
            rec.notes.append(version_note)
        out.append(_finish(rec, sleep_rule))
    return out


# ---------------------------------------------------------------- exam stress
EXAM_TZ_NOTE = "US Central time (CST or CDT by date); the fixed offset at each session start is used"


def _central_offset(unix: float) -> float:
    try:
        from zoneinfo import ZoneInfo
        return datetime.fromtimestamp(unix, ZoneInfo("America/Chicago")).utcoffset().total_seconds() / 3600.0
    except Exception:
        return -6.0


@register("exam")
def load_exam(root: str | Path) -> list[Recording]:
    """Wearable Exam Stress: ROOT/S1 ... ROOT/S10 (ROOT is the dataset's data folder), each
    with Final, Midterm 1 and Midterm 2 (or midterm_1, midterm_2) E4 folders. Each session
    is its own short lab-like recording, all of it marked as an exam event (stress)."""
    root = Path(root)
    out = []
    for person in sorted(p for p in root.iterdir() if p.is_dir() and re.match(r"S\d+$", p.name)):
        for sess in sorted(p for p in person.iterdir() if p.is_dir() and (p / "BVP.csv").exists()):
            rec, tags, notes = read_e4_session(sess, "Exam", f"{person.name}-{sess.name.replace(' ', '_')}")
            if rec is None:
                continue
            rec.local_start_s = local_seconds(rec.start_unix, _central_offset(rec.start_unix))
            rec.segments = [(0.0, rec.duration_s, "exam")]
            rec.events = [(0.0, rec.duration_s, "exam")]
            rec.notes = notes + [EXAM_TZ_NOTE, "short sessions: run as lab sessions with the seed"]
            out.append(rec)
    return out


# ---------------------------------------------------------------- Stress-Predict (Team 3 15.6, Jan 1)
STRESS_PREDICT_NOTE = ("task windows read from the tags file as start/end pairs in time order (Stroop, interview, "
                       "hyperventilation); check against the dataset's readme on the first run")
STRESS_PREDICT_TASKS = ("stroop", "interview", "hyperventilation")  # Team 2 17.3 and Team 3 16.4, Jan 2


def _stress_predict_tags(folder: Path, subject: str) -> list[float]:
    for name in (f"tags_{subject}.csv", f"{subject}_tags.csv", "tags.csv"):
        for p in [folder / name, *folder.rglob(name)]:
            if p.exists():
                out = []
                with open(p, newline="") as fh:
                    for r in csv.reader(fh):
                        for v in r:
                            try:
                                out.append(float(v))
                            except ValueError:
                                pass
                return sorted(out)
    return []


@register("stress_predict")
def load_stress_predict(root: str | Path, utc_offset_h: float | None = None) -> list[Recording]:
    """Stress-Predict (Iqbal et al. 2022): one E4 folder per person (S01, S02, ...) with a tags
    file that marks the stress tasks (Stroop, interview, hyperventilation) with rest between.

    Team 3 15.6 uses it for R3. If a person's folder has no accelerometer file, the
    accelerometer is filled with a still wrist (1 g on one axis) and the notes say so: motion
    rules are then not tested on this person.
    """
    root = Path(root)
    out = []
    people = sorted(p for p in root.rglob("S[0-9]*") if p.is_dir() and (p / "BVP.csv").exists())
    for person in people:
        subject = person.name
        files = dict(_e4_source(person))
        notes = [STRESS_PREDICT_NOTE]
        with files["BVP.csv"]() as fh:
            b0, bfs, bvp = _read_e4(fh)
        if bvp.size == 0 or bfs <= 0:
            continue
        bvp = resample(bvp.ravel(), bfs, MODEL_BVP_FS)
        n_acc = int(len(bvp) / MODEL_BVP_FS * MODEL_ACC_FS)
        if "ACC.csv" in files:
            with files["ACC.csv"]() as fh:
                a0, afs, acc = _read_e4(fh)
            acc, unit = acc_to_g(acc.reshape(-1, 3))
            skip = int(round((b0 - a0) * afs))
            acc = resample(acc[skip:] if skip > 0 else acc, afs, MODEL_ACC_FS)
            notes.append(f"accelerometer read as {unit}")
        else:
            acc = np.tile([0.0, 0.0, 1.0], (n_acc, 1))
            notes.append("no accelerometer: filled with a still wrist, so motion rules are not tested here")
        eda = temp = None
        efs = tfs = 4.0
        if "EDA.csv" in files:
            with files["EDA.csv"]() as fh:
                _, efs, e = _read_e4(fh)
            eda = e.ravel() if e.size and efs > 0 else None
        if "TEMP.csv" in files:
            with files["TEMP.csv"]() as fh:
                _, tfs, t = _read_e4(fh)
            temp = t.ravel() if t.size and tfs > 0 else None
        tags = [t - b0 for t in _stress_predict_tags(person, subject)]
        segs = []
        # Team 2 sensing 17.3 (Jan 2): the protocol has three tasks (Stroop, interview,
        # hyperventilation), so six presses. Pair them only when there are exactly six: a missed
        # or extra press would shift every task after it, so with any other count no task is labelled.
        if len(tags) == len(STRESS_PREDICT_TASKS) * 2:
            for i, name in enumerate(STRESS_PREDICT_TASKS):
                a, b = tags[2 * i], tags[2 * i + 1]
                if b > a:
                    segs.append((a, b, name))
        elif tags:
            notes.append(f"expected {len(STRESS_PREDICT_TASKS) * 2} tag presses, found {len(tags)}: "
                         "tasks not labelled, the whole recording is unlabelled")
        dur = len(bvp) / MODEL_BVP_FS
        rest, prev = [], 0.0
        for a, b, _ in segs:
            if a > prev:
                rest.append((prev, a, "rest"))
            prev = b
        if segs and prev < dur:
            rest.append((prev, dur, "rest"))
        if not tags:
            notes.append("no tags found: the whole recording is unlabelled")
        rec = Recording("Stress-Predict", subject, bvp, MODEL_BVP_FS, acc, MODEL_ACC_FS, eda, efs or 4.0,
                        temp, tfs or 4.0, segments=sorted(segs + rest), start_unix=b0, notes=notes)
        if utc_offset_h is not None:
            rec.local_start_s = local_seconds(b0, utc_offset_h)
        out.append(rec)
    return out

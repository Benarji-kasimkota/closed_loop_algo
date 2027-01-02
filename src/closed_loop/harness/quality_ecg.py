"""Team 2's chest-ECG comparison of each quality step on its own (sensing doc 17, open since Day 5).

Each 10 s part that the pulse-quality steps graded is compared with the chest ECG heart rate over
the same 10 seconds. For every step alone (pulse likeness, beat rate against spectral rate,
the accelerometer's motion level, the old signal-to-noise check) and for the combined grade, it
counts the parts the step would keep and the share of those more than ``off_bpm`` from the ECG,
and the same for the parts it would drop. A step that separates well keeps few off parts and
drops many. This is a report only: it changes no grade and no threshold, and its numbers are for
Team 2 to read, not pass marks.

A part is read only once per time (overlapping windows grade the same seconds several times;
the first window that graded a part counts). A part with no beat rate or no ECG beats is skipped.
"""

from __future__ import annotations

import numpy as np

from ..config import Config
from .loaders import Recording

STEPS = ("likeness", "rate_agreement", "accelerometer_still", "old_snr", "combined_grade")
OLD_SNR_DB = -3.0  # the PR 7 placeholder, now logged only (Team 2 17.1 item 5)


def ecg_hr(rec: Recording):
    """(times, heart rate) from the dataset's ECG heart rate or the chest ECG's R-peaks, else None."""
    if rec.hr_ref is not None:
        return np.asarray(rec.hr_ref[0], float), np.asarray(rec.hr_ref[1], float)
    if rec.ecg is not None and len(rec.ecg):
        from .ecg import r_peaks
        pk = r_peaks(rec.ecg, rec.ecg_fs)
        if len(pk) > 2:
            rr = np.diff(pk)
            ok = (rr > 0.3) & (rr < 2.0)
            return pk[1:][ok], 60.0 / rr[ok]
    return None


def step_keeps(p: dict, snr: float | None, cfg: Config) -> dict:
    """What each step on its own would say about one part: True keeps it, False drops it, None can't tell."""
    pq = cfg.pulse_quality
    lk = p.get("likeness")
    return {"likeness": None if lk is None else lk >= pq.poor_below,
            "rate_agreement": p.get("agree"),
            "accelerometer_still": p.get("motion") == "still",
            "old_snr": None if snr is None else snr >= OLD_SNR_DB,
            "combined_grade": p.get("grade") in ("good", "fair")}


def compare(rows: list, ref, cfg: Config, off_bpm: float = 10.0) -> dict:
    """Counts per step from replay rows made with parts=True."""
    out = {s: {"kept": 0, "kept_off": 0, "dropped": 0, "dropped_off": 0, "cant_tell": 0} for s in STEPS}
    if ref is None:
        return {"reference": None, "parts": 0, "steps": out}
    ref_t, ref_hr = ref
    seen: set = set()
    n = 0
    for r in rows:
        snrs = r.get("snr_parts") or []
        for i, p in enumerate(r.get("parts") or []):
            t0, t1 = p["t_start"] + p["t0"], p["t_start"] + p["t1"]
            key = round(t0, 1)
            if key in seen or p.get("beat_hr") is None:
                continue
            sel = (ref_t >= t0) & (ref_t < t1)
            if sel.sum() < 2:
                continue
            seen.add(key)
            n += 1
            off = abs(float(p["beat_hr"]) - float(np.median(ref_hr[sel]))) > off_bpm
            snr = snrs[i] if i < len(snrs) else None
            for s, keep in step_keeps(p, snr, cfg).items():
                o = out[s]
                if keep is None:
                    o["cant_tell"] += 1
                elif keep:
                    o["kept"] += 1
                    o["kept_off"] += off
                else:
                    o["dropped"] += 1
                    o["dropped_off"] += off
    for o in out.values():
        o["kept_off_share"] = None if not o["kept"] else o["kept_off"] / o["kept"]
        o["dropped_off_share"] = None if not o["dropped"] else o["dropped_off"] / o["dropped"]
    return {"reference": "ECG", "parts": n, "off_bpm": off_bpm, "steps": out}


def add(total: dict | None, one: dict) -> dict:
    """Sum per-recording results."""
    if total is None:
        total = {"reference": None, "parts": 0, "off_bpm": one.get("off_bpm"),
                 "steps": {s: {"kept": 0, "kept_off": 0, "dropped": 0, "dropped_off": 0, "cant_tell": 0} for s in STEPS}}
    if one["reference"] is None:
        return total
    total["reference"] = "ECG"
    total["parts"] += one["parts"]
    for s, o in one["steps"].items():
        for k in ("kept", "kept_off", "dropped", "dropped_off", "cant_tell"):
            total["steps"][s][k] += o[k]
    for o in total["steps"].values():
        o["kept_off_share"] = None if not o["kept"] else o["kept_off"] / o["kept"]
        o["dropped_off_share"] = None if not o["dropped"] else o["dropped_off"] / o["dropped"]
    return total


def quality_vs_ecg(recordings: list, cfg: Config, off_bpm: float = 10.0) -> dict:
    """Replay each recording with the part records kept and compare each step with its ECG."""
    from .runner import replay
    total = None
    by_rec = {}
    for rec in recordings:
        ref = ecg_hr(rec)
        if ref is None:
            continue
        one = compare(replay(rec, cfg, parts=True)["rows"], ref, cfg, off_bpm)
        by_rec[f"{rec.dataset}/{rec.subject}"] = {"parts": one["parts"],
                                                 "kept_off_share": {s: v["kept_off_share"] for s, v in one["steps"].items()}}
        total = add(total, one)
    return {"all": total or add(None, {"reference": None}), "by_recording": by_rec,
            "note": "report only (Team 2 sensing doc 17): no grade or threshold changes; parts are 10 s"}

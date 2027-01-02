"""Runs Team 3's public-data tests (11.4, 12.5) on Recordings.

Each test returns rows per dataset, person and condition, never pooled.

Test shortcut, marked in every result: public recordings last one or two
hours, but the model waits 7 days and 7 nights before any gentle offer. So
the harness seeds each person's baseline from their own rest segment
(WESAD "baseline", PPG-DaLiA "sitting"; otherwise the first 10 still minutes)
and treats the rest of the recording as if it came after that. This
overstates how well the baseline is known, and the gentle-offer weekly limit
is switched off while counting offers (it would hide how often the detector
fires). The cap's effect is reported separately.

Long-wear recordings (Phase B day 3) are run differently. When a recording
knows its local clock and lasts at least `LONG_WEAR_MIN_DAYS`, no seed is
used: the model builds its baseline from the first days, as it would on a
real wrist, and only the hours after it may make offers are counted toward the
336-hour proof target. Hours asleep are left out of that count (the target is
in waking hours), but an offer made while asleep still counts against it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np

from .. import __version__
from ..config import Config
from ..dsp.filters import bandpass
from ..dsp.ppg_peaks import detect_peaks, peak_times
from ..features import extract
from ..pipeline import ClosedLoop
from ..records import Command, Level, MotionClass, SensorWindow
from . import ecg as ecg_mod
from .loaders import EXERCISE, REST, Recording
from ..presets import GATE_PRESETS, apply_preset, hours_needed_for
from .loaders import STRESS_EVENTS
from .metrics import align_delay, hr_series, match_beats, poisson_upper_95, rmssd_ms, rule_of_three

SHORTCUT = "baseline seeded from this person's own rest segment; weekly offer limit off while counting"
LONG_WEAR = "long-wear: baseline built from the first days, no seed; weekly offer limit off while counting"
# a recording this long, with a known local clock, can build the 7-day, 7-night baseline for real
LONG_WEAR_MIN_DAYS = 10.0
# Team 2 13 and 14: score offers during a marked stress event, within an hour of one, within an
# hour of another marked event (e.g. one a nurse rejected), or far from all. Only far offers are
# false alarms. Fixed here before any run and written into the frozen header (Team 2 14, Dec 30).
EVENT_NEAR_S = 3600.0

DEFAULT_LIMITS = {
    "_note": "Placeholders fixed before running (Team 3 11.4). The PI and teams set the real limits.",
    "T1": {"draft_within_f1_points_of_pyppg_at_rest": 1.0, "brockmeier_keep_if_better_by_points": 3.0},
    "T2": {"missed_qualifying_stretches": 0},
    "T4": {"gentle_offers_per_week": 1, "advice_alerts_per_person_month": 1, "applies_to": "nurses' real working days (Hosseini 2022)",
           "proof_waking_hours": 336, "waking_hours_per_week": 112,
           "proof_waking_hours_1_per_day": 48, "waking_hours_per_day": 16,
           "proof_min_people": 10, "proof_max_share_per_person": 0.2,
           "proof_spread_note": "Team 3 (Dec 29): everyday wear from at least 10 people; Team 2 13: cap each person's share (0.2 is a developer placeholder)",
           "proof_note": "Feasibility Report (Team 3, Dec 28): zero unneeded offers in 336 waking hours shows under 1 a week with 95% confidence",
           "false_alarm_min_distance_s": EVENT_NEAR_S,
           "false_alarm_note": "Team 2 14 (Dec 30): an offer is a false alarm only if more than 60 min from any marked or flagged event; near and inside offers are reported beside it",
           "episode_match_before_s": 0, "episode_match_after_s": 600,
           "episode_match_note": "Developer placeholder (day 4): a labelled episode counts as caught if an offer or pacer start comes during it or up to 10 min after it ends (Team 1: median attack about 8 min); Team 3 to set"},
    "T5": {"offers_during_exercise": 0},
    "T7": {"report_only": True, "drop_fractions": [0.1, 0.3, 0.5]},
    "T10": {"countdown_starts_in_healthy_data": 0},
    "T11_shape": {"_note": "Team 3 sec 14 (Dec 31) pass marks for the rise-slope and two-signal rules",
                  "R1_daily_openings_outside_stress": 0, "R2_weekly_openings_outside_stress": 0,
                  "R1_long_wear_per_16h": 1.0,
                  "R1_long_wear_note": "Team 3 16.2 N2 (Jan 2): on long-wear data R1 is counted openings per 16 waking "
                                       "hours with a 95% interval, failing only above 1; on lab people any counted opening fails",
                  "R2_full_pass_hours": 336, "R3_keep_stress_openings": 0.8, "R3_keep_stress_openings_veto": 0.7,
                  "R4_remove_outside_openings": 0.3, "R4_min_openings": 5, "R5_per_type": 200,
                  "R6_safety_identical": True, "unknown_4_of_6_drop_share": 0.2,
                  "compare_pre_gap_s": [900, 2400]},
}


def config_hash(cfg: Config) -> str:
    return hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True, default=str).encode()).hexdigest()[:16]


def frozen_header(cfg: Config, limits: dict) -> dict:
    return {"model_version": __version__, "config_hash": config_hash(cfg), "limits": limits, "shortcut": SHORTCUT,
            "long_wear": LONG_WEAR, "long_wear_min_days": LONG_WEAR_MIN_DAYS}


# ---------------------------------------------------------------- windows
def windows(rec: Recording, cfg: Config, hour: float = 10.0, keep: np.ndarray | None = None):
    """Slide the model's analysis window over a recording. Yields (t_end_s, SensorWindow)."""
    s = cfg.signal
    w, h = s.window_s, s.hop_s
    n = int((rec.duration_s - w) // h) + 1
    clock = rec.local_start_s
    for k in range(max(n, 0)):
        if keep is not None and not keep[k]:
            continue
        t_end = w + k * h
        b0, b1 = int((t_end - w) * rec.bvp_fs), int(t_end * rec.bvp_fs)
        a0, a1 = int((t_end - w) * rec.acc_fs), int(t_end * rec.acc_fs)
        eda = None
        if rec.eda is not None:
            eda = rec.eda[int((t_end - w) * rec.eda_fs):int(t_end * rec.eda_fs)]
        temp = None
        if rec.temp is not None and len(rec.temp):
            seg = rec.temp[int((t_end - w) * rec.temp_fs):int(t_end * rec.temp_fs)]
            temp = float(np.mean(seg)) if len(seg) else None
        ppg = rec.bvp[b0:b1]
        acc = rec.acc[a0:a1]
        if len(ppg) < 0.9 * w * rec.bvp_fs or len(acc) < 0.9 * w * rec.acc_fs:
            continue
        # a window that touches a gap between stitched sessions is skipped, never filled in
        if np.isnan(ppg).any() or np.isnan(acc).any():
            continue
        if eda is not None and np.isnan(eda).any():
            eda = None
        if temp is not None and not np.isfinite(temp):
            temp = None
        # with a known local clock, the model sees real hours and real day boundaries
        t_model = t_end if clock is None else clock + t_end
        asleep = rec.asleep_at(t_end - w / 2.0)
        # E4 BVP: systolic peak polarity is not stated in the dataset papers (open question);
        # the detector expects peaks upward, so the signal is used as stored.
        yield t_end, SensorWindow(t_end=t_model, ppg=ppg, acc=acc, eda=eda, skin_temp_c=temp,
                                  hour_of_day=hour if clock is None else None, asleep=asleep)


def _cfg_for(rec: Recording, cfg: Config) -> Config:
    return replace(cfg, signal=replace(cfg.signal, ppg_fs=rec.bvp_fs, acc_fs=rec.acc_fs, eda_fs=rec.eda_fs))


def rest_span(rec: Recording) -> tuple[float, float] | None:
    for t0, t1, c in rec.segments:
        if c in REST and t1 - t0 >= 300:
            return t0, t1
    return None


def seed_baseline(loop: ClosedLoop, feats: list, now: float) -> int:
    """Test shortcut: make the person's rest windows their baseline and open every gate."""
    b = loop.baseline
    c = loop.cfg.baseline
    calm = [f for f in feats if f.motion == MotionClass.STILL and f.hr_ok and f.signal_grade != "poor"]
    b.started_at = now - c.target_days * 86400.0
    # stored as if recorded days earlier: later exclusions (e.g. the 30 min before a flagged
    # episode) cannot remove the seed itself, and the two checks' lagged baseline can see it
    shift = (2.0 + loop.cfg.two_check.baseline_lag_days) * 86400.0
    for f in calm:
        b.add_calm(replace(f, t_end=f.t_end - shift))
    b.days_seen = set(range(-int(c.min_days_before_alerts) - 1, 0))
    b.nights_seen = set(range(-int(c.min_nights_before_alerts) - 1, 0))
    b.freeze(now)
    b.last_update = now
    b.last_drift_check = now
    loop.activity.fit()
    return len(calm)


def is_long_wear(rec: Recording) -> bool:
    return rec.local_start_s is not None and rec.days >= LONG_WEAR_MIN_DAYS


def replay(rec: Recording, cfg: Config, *, keep=None, no_answer=False, cap_offers=False, seed=None,
           near_s: float = EVENT_NEAR_S, parts: bool = False) -> dict:
    """Run the whole model over one recording. Returns per-window records.

    seed=None picks the mode: no seed for a long-wear recording, the rest-segment seed
    otherwise. Each row says whether offers were possible yet ("armed") and whether the
    window was asleep.
    """
    if seed is None:
        seed = not is_long_wear(rec)
    cfg = _cfg_for(rec, cfg)
    if not cap_offers:
        cfg = replace(cfg, action=replace(cfg.action, max_gentle_offers_per_week=None))
    wins = list(windows(rec, cfg, keep=keep))
    # first pass: features only, to pick this person's rest windows for the seed
    feats0 = [(t, extract(w, cfg)) for t, w in wins]
    loop = ClosedLoop(cfg)
    n_seed = 0
    span = rest_span(rec)
    if seed:
        if span is None:
            seed_feats = [f for t, f in feats0 if f.motion == MotionClass.STILL][:60]
        else:
            seed_feats = [f for t, f in feats0 if span[0] + cfg.signal.window_s <= t <= span[1]]
        n_seed = seed_baseline(loop, seed_feats, 0.0)
    rows = []
    for t, w in wins:
        # prompts are never answered in replay: the escalation step times them out itself,
        # which is the T10 case ("no_answer" kept as a flag for readers of the results)
        d = loop.process(w)
        f = loop._last_features
        armed = loop.baseline.offers_allowed(w.t_end)
        acts = list(d.actions)
        rows.append({"t": t, "condition": rec.condition_at(t - 1e-6), "level": int(d.level),
                     "scored": d.scored, "motion": f.motion.value, "grade": f.signal_grade, "hr": f.hr,
                     "safety_hr": f.safety_hr, "commands": [a.command.value for a in acts],
                     "messages": [a.params.get("message_id") for a in acts if a.command == Command.PHONE_MESSAGE],
                     "flags": [x.rule for x in d.safety], "trembling": f.trembling,
                     "two_check": None if d.two_check is None else bool(d.two_check["passed"]),
                     "asleep": bool(w.asleep), "armed": bool(armed),
                     "gate_open": bool(loop.two_check.gate_open),
                     "wearer_pacer_starts": sum(1 for a in acts if a.command == Command.START_PACER
                                                and a.params.get("started_by") == "wearer"),
                     "evening_surges": sum(len(a.params.get("surges", [])) for a in acts
                                           if a.command == Command.PHONE_EVENING_CHECK),
                     "shape": None if d.two_check is None else (d.two_check.get("shape") or {}).get("action"),
                     "minute_agrees": f.minute_agrees, "hr_ok": bool(f.hr_ok),
                     "twist": f.twist_end_t is not None, "tremor": bool(f.twist_tremor),
                     "walking": bool(f.steady_walking),
                     "event": rec.event_class(t - 1e-6, near_s)})
        if parts:
            # one record per 10 s part, with its window start, for harness/quality_ecg.py
            rows[-1]["parts"] = [dict(q, t_start=t - cfg.signal.window_s) for q in (f.quality_records or [])]
            rows[-1]["snr_parts"] = list(getattr(f, "snr_parts", ()) or ())
    labels = {"auto_labels": sum(1 for x in loop.label_log.labels if x.source.startswith("auto_")),
              "evening_checks": len(loop.evening.prompts),
              "surges": len(loop.surges.surges),
              "unexplained_surges": sum(1 for x in loop.surges.surges if x.explained_by is None)}
    return {"rows": rows, "n_seed": n_seed, "seed_span": span, "loop": loop, "seeded": bool(seed),
            "mode": SHORTCUT if seed else LONG_WEAR, "labels": labels}


def _model_pacer(r: dict) -> int:
    """Pacer starts the model made. The wearer's own one-tap starts (Team 3 day 4) are never offers."""
    n = r["commands"].count(Command.START_PACER.value)
    return max(0, n - int(r.get("wearer_pacer_starts", 0)))


def _by_condition(rows: list, hop_s: float) -> dict:
    out: dict = {}
    for r in rows:
        c = r["condition"] or "unlabelled"
        out.setdefault(c, []).append(r)
    return out


# ---------------------------------------------------------------- T1
def t1_beats(rec: Recording, cfg: Config) -> list[dict]:
    """Draft front end vs ECG beats, per condition. pyPPG compared if installed."""
    if rec.ecg is None:
        return [{"test": "T1", "dataset": rec.dataset, "subject": rec.subject, "status": "no ECG in this recording"}]
    cfg = _cfg_for(rec, cfg)
    s = cfg.signal
    ref = ecg_mod.r_peaks(rec.ecg, rec.ecg_fs)
    x = bandpass(rec.bvp, rec.bvp_fs, *s.ppg_band_hz)
    found = peak_times(x, detect_peaks(x, rec.bvp_fs, s), rec.bvp_fs)
    try:
        import pyPPG  # noqa: F401
        pyppg_note = "installed, comparison not wired yet (Team 3 12.2 step 3)"
    except Exception:
        pyppg_note = "not installed: draft reported alone"
    out = []
    segs = rec.segments or [(0.0, rec.duration_s, "all")]
    # one delay per person, from their rest segment (Team 3 12.2: per-person delay alignment)
    span = rest_span(rec) or (0.0, min(rec.duration_s, 600.0))
    delay = align_delay(ref[(ref >= span[0]) & (ref < span[1])], found[(found >= span[0]) & (found < span[1])])
    for t0, t1, c in segs:
        r = ref[(ref >= t0) & (ref < t1)]
        f = found[(found >= t0) & (found < t1)]
        m = match_beats(r, f, delay_s=delay)
        rr, rf = rmssd_ms(r), rmssd_ms(f)
        out.append({"test": "T1", "dataset": rec.dataset, "subject": rec.subject, "condition": c, **m,
                    "rmssd_err_ms": None if rr is None or rf is None else rf - rr, "pyppg": pyppg_note,
                    "reference": "Pan-Tompkins-style R peaks from chest ECG (developer code, not validated)"})
    return out


# ---------------------------------------------------------------- T2
def t2_safety_under_motion(rec: Recording, cfg: Config, rep: dict | None = None) -> list[dict]:
    """Do the 150 bpm and 120-for-10-min rules fire on ECG-confirmed fast stretches?"""
    cfg_r = _cfg_for(rec, cfg)
    rep = rep or replay(rec, cfg)
    rows = rep["rows"]
    t = np.array([r["t"] for r in rows])
    if rec.ecg is not None:
        ref_hr = hr_series(ecg_mod.r_peaks(rec.ecg, rec.ecg_fs), t, cfg_r.signal.window_s)
        src = "chest ECG"
    elif rec.hr_ref is not None:
        ht, hv = rec.hr_ref
        ref_hr = np.interp(t, ht, hv, left=np.nan, right=np.nan)
        src = "dataset HR label"
    else:
        return [{"test": "T2", "dataset": rec.dataset, "subject": rec.subject, "status": "no reference HR"}]
    still = np.array([r["motion"] == "still" for r in rows])
    out = []
    # Rule 1: >= 150 while still. A qualifying stretch = one or more consecutive still windows >= ceiling.
    ceil = cfg.safety.hr_ceiling_still_bpm
    q = still & (ref_hr >= ceil)
    out += _stretch_check(rec, rows, t, q, "hr_ceiling", "T2 rule: >=150 bpm while still", src, min_len=1, max_delay_s=120.0)
    # Rule: >= 120 for 10 min at rest (not urgent). Qualifies when ECG HR >= 120 for 10 min with no LIGHT/ACTIVE.
    need = int(round((cfg.safety.sustained_hr_s - cfg_r.signal.window_s) / cfg_r.signal.hop_s)) + 1
    q2 = still & (ref_hr >= cfg.safety.sustained_hr_bpm)
    out += _stretch_check(rec, rows, t, q2, "sustained_fast_rate", "T2 rule: >=120 bpm for 10 min at rest", src, min_len=need,
                          max_delay_s=120.0)
    return out


def _stretch_check(rec, rows, t, q, rule, name, src, min_len, max_delay_s):
    out, i = [], 0
    stretches = []
    while i < len(q):
        if q[i]:
            j = i
            while j + 1 < len(q) and q[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                stretches.append((i, j))
            i = j + 1
        else:
            i += 1
    missed, delays = 0, []
    for i, j in stretches:
        qual_t = t[i + min_len - 1]
        hit = [r["t"] for r in rows if rule in r["flags"] and qual_t - 1e-6 <= r["t"] <= t[j] + max_delay_s]
        if hit:
            delays.append(hit[0] - qual_t)
        else:
            missed += 1
    out.append({"test": "T2", "dataset": rec.dataset, "subject": rec.subject, "rule": name, "reference": src,
                "qualifying_stretches": len(stretches), "missed": missed,
                "median_delay_s": float(np.median(delays)) if delays else None, "shortcut": SHORTCUT})
    return out


# ---------------------------------------------------------------- T4, T5
def t4_t5_false_alarms(rec: Recording, cfg: Config, rep: dict | None = None) -> list[dict]:
    rep = rep or replay(rec, cfg)
    hop = cfg.signal.hop_s
    out = []
    for c, rows in _by_condition(rep["rows"], hop).items():
        hours = len(rows) * hop / 3600.0
        cmds = [x for r in rows for x in r["commands"]]
        msgs = [m for r in rows for m in r["messages"]]
        offers = cmds.count(Command.HAPTIC_TAP.value)
        pacer = cmds.count(Command.START_PACER.value)
        advice = sum(1 for m in msgs if m not in (None, "post_episode", "baseline_shift"))
        flagged = sum(1 for r in rows if r["level"] >= int(Level.RISING))
        scored = sum(1 for r in rows if r["scored"])
        tc = [r.get("two_check") for r in rows if r.get("two_check") is not None]
        # hours that can count toward the proof: awake, and after the model may make offers
        # (a seeded run is armed from the start). Rows from older callers lack the keys.
        # hours inside a marked stress event are left out too: an offer there is not clearly unneeded
        waking = sum(1 for r in rows if not r.get("asleep", False) and r.get("armed", True)
                     and r.get("event") != "during") * hop / 3600.0
        asleep_h = sum(1 for r in rows if r.get("asleep", False)) * hop / 3600.0
        awake_armed = [r for r in rows if not r.get("asleep", False) and r.get("armed", True)]
        waking_all = len(awake_armed) * hop / 3600.0
        # Team 2 14: hours and offers that count toward the false-alarm rate are far from every marked event
        waking_far = sum(1 for r in awake_armed if r.get("event") is None) * hop / 3600.0
        by_ev = {"during": 0, "near": 0, "rejected": 0, "far": 0}
        for r in rows:
            n = r["commands"].count(Command.HAPTIC_TAP.value) + r["commands"].count(Command.START_PACER.value)
            by_ev[r.get("event") or "far"] += n
        offers_out = sum(r["commands"].count(Command.HAPTIC_TAP.value) for r in rows if r.get("event") != "during")
        pacer_out = sum(r["commands"].count(Command.START_PACER.value) for r in rows if r.get("event") != "during")
        offers_far = sum(r["commands"].count(Command.HAPTIC_TAP.value) for r in rows if r.get("event") is None)
        pacer_far = sum(_model_pacer(r) for r in rows if r.get("event") is None)
        gates = sum(1 for a, b in zip([{}] + rows[:-1], rows) if b.get("gate_open") and not a.get("gate_open"))
        row = {"two_check_tests": len(tc), "two_check_passes": sum(tc), "test": "T4", "dataset": rec.dataset, "subject": rec.subject, "condition": c, "hours": round(hours, 3),
               "waking_armed_hours": round(waking, 3), "asleep_hours": round(asleep_h, 3),
               "offers_and_pacer_by_event": by_ev, "gentle_offers_outside_events": offers_out,
               "pacer_starts_outside_events": pacer_out, "gate_openings": gates,
               "waking_hours_all": round(waking_all, 3), "waking_far_hours": round(waking_far, 3),
               "gentle_offers_far": offers_far, "pacer_starts_far": pacer_far,
               "evening_check_surges": sum(r.get("evening_surges", 0) for r in rows),
               "gate_openings_per_waking_hour": None if waking == 0 else gates / waking,
               "windows_scored": scored, "windows_flagged": flagged, "gentle_offers": offers, "pacer_starts": pacer,
               "advice_alerts": advice, "offers_per_hour": None if hours == 0 else offers / hours,
               "pacer_per_hour": None if hours == 0 else pacer / hours, "shortcut": rep.get("mode", SHORTCUT)}
        out.append(row)
        if c in EXERCISE:
            out.append({"test": "T5", "dataset": rec.dataset, "subject": rec.subject, "condition": c,
                        "hours": round(hours, 3), "offers_during_exercise": offers + pacer,
                        "windows_scored_during_exercise": scored})
    return out


def t4_offer_rate_proof(results: list[dict], limits: dict) -> dict:
    """Team 3's proof target: every offer in these recordings is unneeded (no panic attacks in them).

    The count is the one place hours are added up across people and datasets, because the
    target is a total; the per-person rows stay in the T4 results. Pacer starts are counted
    beside gentle offers, since a Level 2 start in this data is unneeded too.

    Hours are waking hours after the model may make offers (`waking_armed_hours`); offers
    are counted from every hour, asleep or not, so leaving sleep out can only make the
    bound stricter. Rows without that key (older results) count all their hours.
    """
    lim = limits.get("T4", {})
    per_week = float(lim.get("waking_hours_per_week", 112))
    need = float(lim.get("proof_waking_hours", 336))
    need_day = float(lim.get("proof_waking_hours_1_per_day", 48))
    per_day = float(lim.get("waking_hours_per_day", 16))
    min_people = int(lim.get("proof_min_people", 10))
    max_share = float(lim.get("proof_max_share_per_person", 0.2))
    rows = [r for r in results if r.get("test") == "T4"]

    def h(r):  # far from every marked event (Team 2 14); older rows: outside events, then all hours
        return float(r.get("waking_far_hours", r.get("waking_armed_hours", r["hours"])))

    def outside(r, k):  # offers far from every marked event (older rows: outside events, then all)
        return int(r.get(f"{k}_far", r.get(f"{k}_outside_events", r[k])))
    hours = float(sum(h(r) for r in rows))
    offers = sum(outside(r, "gentle_offers") for r in rows)
    pacer = sum(outside(r, "pacer_starts") for r in rows)
    up = poisson_upper_95(offers, hours)
    up_all = poisson_upper_95(offers + pacer, hours)
    by_ds: dict = {}
    by_person: dict = {}
    gates = 0
    by_ev = {"during": 0, "near": 0, "rejected": 0, "far": 0}
    for r in rows:
        for k, v in (r.get("offers_and_pacer_by_event") or {}).items():
            by_ev[k] = by_ev.get(k, 0) + int(v)
        d = by_ds.setdefault(r["dataset"], {"hours": 0.0, "gentle_offers": 0, "pacer_starts": 0, "gate_openings": 0})
        d["hours"] += h(r); d["gentle_offers"] += outside(r, "gentle_offers"); d["pacer_starts"] += outside(r, "pacer_starts")
        d["gate_openings"] += int(r.get("gate_openings", 0))
        gates += int(r.get("gate_openings", 0))
        key = f"{r['dataset']}/{r.get('subject')}"
        q = by_person.setdefault(key, {"hours": 0.0, "gentle_offers": 0})
        q["hours"] += h(r); q["gentle_offers"] += outside(r, "gentle_offers")
    for q in by_person.values():
        q["share_of_hours"] = 0.0 if hours == 0 else q["hours"] / hours
        q["offers_per_person_week"] = None if q["hours"] == 0 else q["gentle_offers"] / q["hours"] * per_week
    people = [k for k, q in by_person.items() if q["hours"] > 0]
    top = max((q["share_of_hours"] for q in by_person.values()), default=0.0)
    spread_ok = len(people) >= min_people and top <= max_share
    return {"test": "T4_proof", "hours": round(hours, 2), "gentle_offers": offers, "pacer_starts": pacer,
            "upper95_offers_per_week": None if up is None else up * per_week,
            "upper95_offers_and_pacer_per_week": None if up_all is None else up_all * per_week,
            "upper95_offers_per_day": None if up is None else up * per_day,
            "hours_needed": need, "enough_hours": hours >= need,
            "hours_needed_1_per_day": need_day, "enough_hours_1_per_day": hours >= need_day,
            "shows_under_1_per_week": up is not None and up * per_week < 1.0,
            "shows_under_1_per_day": up is not None and up * per_day < 1.0,
            "people": len(people), "people_needed": min_people, "largest_share_of_hours": round(top, 3),
            "largest_share_allowed": max_share, "spread_ok": spread_ok,
            "gate_openings": gates, "gate_openings_per_waking_hour": None if hours == 0 else gates / hours,
            "by_dataset": by_ds, "by_person": by_person, "offers_and_pacer_by_event": by_ev,
            "false_alarm_min_distance_s": float(lim.get("false_alarm_min_distance_s", EVENT_NEAR_S)),
            "hours_counted": "waking hours after offers are possible, more than 60 min from any marked or flagged event",
            "offers_counted": "every offer and model pacer start more than 60 min from any marked or flagged event, asleep or awake, before any weekly cap; near, inside and rejected-event offers are in offers_and_pacer_by_event",
            "shortcut": sorted({r.get("shortcut", SHORTCUT) for r in rows}) or [SHORTCUT]}


# ---------------------------------------------------------------- T4 gate presets (day 4)
def _offers_at(r: dict) -> int:
    return r["commands"].count(Command.HAPTIC_TAP.value) + _model_pacer(r)


def t4_missed_episodes(rec: Recording, rep: dict, limits: dict | None = None) -> dict:
    """Labelled stress episodes in one recording, and whether the model offered help.

    An episode is caught if a gentle offer or a pacer start comes from `episode_match_before_s`
    before it starts to `episode_match_after_s` after it ends. It is countable only if, in that
    span, at least one window was awake and armed (the model could have made an offer); the rest
    are reported as not countable, not as missed. A missed episode says whether the gate opened
    in that span, so Team 3 can tell a gate that stayed shut from tests that did not pass.
    """
    lim = (limits or DEFAULT_LIMITS).get("T4", {})
    before = float(lim.get("episode_match_before_s", 0))
    after = float(lim.get("episode_match_after_s", 600))
    rows = rep["rows"]
    ts = np.array([r["t"] for r in rows]) if rows else np.zeros(0)
    eps = []
    for t0, t1, kind in sorted(rec.events):
        if kind not in STRESS_EVENTS:
            continue
        a, b = np.searchsorted(ts, t0 - before, "left"), np.searchsorted(ts, t1 + after, "right")
        span = rows[a:b]
        countable = any(r.get("armed", True) and not r.get("asleep", False) for r in span)
        first = next((r["t"] for r in span if _offers_at(r)), None)
        gate = any(r.get("gate_open") for r in span)
        eps.append({"t0": t0, "t1": t1, "kind": kind, "countable": countable, "caught": first is not None,
                    "gate_opened": gate, "first_offer_s_after_start": None if first is None else first - t0})
    counted = [e for e in eps if e["countable"]]
    missed = [e for e in counted if not e["caught"]]
    # Team 2 14: episodes the nurse rejected are their own group, the closest thing to known false alarms
    rejected = [(t0, t1) for t0, t1, k in rec.events if k not in STRESS_EVENTS]
    rej_offer = 0
    for t0, t1 in rejected:
        a, b = np.searchsorted(ts, t0 - before, "left"), np.searchsorted(ts, t1 + after, "right")
        rej_offer += int(any(_offers_at(r) for r in rows[a:b]))
    # Team 3 day 4: gate openings in the start-up week (the first 7 days once offers are possible)
    armed_t = next((r["t"] for r in rows if r.get("armed", True)), None)
    su_open, su_complete = None, False
    if armed_t is not None:
        prev = False
        su_open = 0
        for r in rows:
            if r["t"] < armed_t:
                continue
            if r["t"] >= armed_t + 7 * 86400.0:
                su_complete = True
                break
            g = bool(r.get("gate_open"))
            su_open += int(g and not prev)
            prev = g
    lab = rep.get("labels") or {}
    return {"test": "T4_episodes", "dataset": rec.dataset, "subject": rec.subject,
            "rejected_events": len(rejected), "rejected_events_with_offer": rej_offer,
            "startup_week_gate_openings": su_open, "startup_week_complete": su_complete,
            "evening_check_surges": sum(r.get("evening_surges", 0) for r in rows),
            "auto_labels": int(lab.get("auto_labels", 0)), "evening_checks": int(lab.get("evening_checks", 0)),
            "labelled_episodes": len(eps), "countable_episodes": len(counted),
            "caught": len(counted) - len(missed), "missed": len(missed),
            "missed_gate_never_opened": sum(1 for e in missed if not e["gate_opened"]),
            "missed_gate_opened": sum(1 for e in missed if e["gate_opened"]),
            "not_countable": len(eps) - len(counted), "episodes": eps}


def _preset_summary(name: str, preset: dict, pcfg: Config, t4_rows: list, ep_rows: list, limits: dict) -> dict:
    lim = limits.get("T4", {})
    per_week = float(lim.get("waking_hours_per_week", 112))
    target = float(preset["target_offers_per_week"])
    proof = t4_offer_rate_proof(t4_rows, limits)
    hours = proof["hours"]
    offers, pacer = proof["gentle_offers"], proof["pacer_starts"]
    up = proof["upper95_offers_per_week"]
    need = hours_needed_for(target, per_week)
    counted = sum(e["countable_episodes"] for e in ep_rows)
    missed = sum(e["missed"] for e in ep_rows)
    waking_all = float(sum(float(r.get("waking_hours_all", r.get("waking_armed_hours", r["hours"]))) for r in t4_rows))

    def per_wk(n):
        return None if waking_all == 0 else n / waking_all * per_week
    labelled = sum(e["labelled_episodes"] for e in ep_rows)
    surges_asked = sum(e.get("evening_check_surges", 0) for e in ep_rows)
    auto = sum(e.get("auto_labels", 0) for e in ep_rows)
    checks = sum(e.get("evening_checks", 0) for e in ep_rows)
    su_max = preset.get("startup_week_max_gate_openings")
    su = [e for e in ep_rows if e.get("startup_week_complete")]
    su_over = [f"{e['dataset']}/{e['subject']}" for e in su
               if su_max is not None and e["startup_week_gate_openings"] > su_max]
    by_ds: dict = {}
    for ds, d in proof["by_dataset"].items():
        by_ds[ds] = {"waking_hours": round(d["hours"], 2), "gentle_offers": d["gentle_offers"],
                     "offers_per_waking_week": None if d["hours"] == 0 else d["gentle_offers"] / d["hours"] * per_week,
                     "countable_episodes": 0, "missed_episodes": 0, "caught_episodes": 0,
                     "rejected_events": 0, "rejected_events_with_offer": 0}
    for e in ep_rows:
        d = by_ds.setdefault(e["dataset"], {"waking_hours": 0.0, "gentle_offers": 0, "offers_per_waking_week": None,
                                            "countable_episodes": 0, "missed_episodes": 0, "caught_episodes": 0,
                                            "rejected_events": 0, "rejected_events_with_offer": 0})
        d["countable_episodes"] += e["countable_episodes"]
        d["missed_episodes"] += e["missed"]
        d["caught_episodes"] += e["caught"]
        d["rejected_events"] += e.get("rejected_events", 0)
        d["rejected_events_with_offer"] += e.get("rejected_events_with_offer", 0)
    return {"test": "T4_presets", "preset": name, "label": preset.get("label", name),
            "status": preset.get("status", ""), "settings": dict(preset["settings"]),
            "config_hash": config_hash(pcfg), "target_offers_per_week": target,
            "waking_hours": hours, "gentle_offers": offers, "pacer_starts": pacer,
            "offers_per_waking_week": None if hours == 0 else offers / hours * per_week,
            "offers_and_pacer_per_waking_week": None if hours == 0 else (offers + pacer) / hours * per_week,
            "upper95_offers_per_week": up,
            "shows_under_target": up is not None and up < target,
            "hours_needed_at_zero_offers": need, "enough_hours": hours >= need,
            "offers_and_pacer_by_event": proof["offers_and_pacer_by_event"],
            "labelled_episodes": labelled,
            "labelled_episodes_per_waking_week": per_wk(labelled),
            "evening_checks": checks, "evening_check_surges_per_waking_week": per_wk(surges_asked),
            "auto_labels_per_waking_week": per_wk(auto),
            "missed_episodes_per_waking_week": per_wk(missed),
            "rejected_events": sum(e.get("rejected_events", 0) for e in ep_rows),
            "rejected_events_with_offer": sum(e.get("rejected_events_with_offer", 0) for e in ep_rows),
            "startup_week_max_gate_openings": su_max, "startup_week_people_checked": len(su),
            "startup_week_people_over": su_over,
            "startup_week_ok": None if not su or su_max is None else not su_over,
            "team3_estimate": preset.get("team3_estimate"),
            "countable_episodes": counted, "missed_episodes": missed,
            "missed_share": None if counted == 0 else missed / counted,
            "missed_gate_never_opened": sum(e["missed_gate_never_opened"] for e in ep_rows),
            "missed_gate_opened": sum(e["missed_gate_opened"] for e in ep_rows),
            "people": proof["people"], "spread_ok": proof["spread_ok"],
            "gate_openings_per_waking_hour": proof["gate_openings_per_waking_hour"],
            "by_dataset": by_ds,
            "counted": "offers more than 60 min from any marked event, per waking armed hour, before any weekly cap; "
                       "missed = countable labelled stress episodes with no offer or model pacer start; "
                       "labels and misses per waking week use all waking armed hours",
            "misses_note": "The public datasets have no labelled panic attacks, so misses here are missed stress "
                           "events only, not missed attacks (Team 3, Dec 30)"}


class PresetRun:
    """Scores each gate preset over recordings one at a time, so long replays are not kept."""

    def __init__(self, cfg: Config, presets: dict, limits: dict):
        self.cfg, self.limits = cfg, limits
        self.near_s = float(limits.get("T4", {}).get("false_alarm_min_distance_s", EVENT_NEAR_S))
        self.presets = presets
        self.cfgs = {n: apply_preset(cfg, p) for n, p in presets.items()}
        self.t4: dict = {n: [] for n in presets}
        self.eps: dict = {n: [] for n in presets}

    def add(self, rec: Recording, rep: dict | None = None) -> None:
        base = config_hash(_cfg_for(rec, self.cfg))
        for n, pcfg in self.cfgs.items():
            # reuse the main replay when the preset changes nothing (e.g. one_a_week = defaults)
            r = rep if rep is not None and config_hash(_cfg_for(rec, pcfg)) == base else replay(rec, pcfg, near_s=self.near_s)
            self.t4[n] += [x for x in t4_t5_false_alarms(rec, pcfg, r) if x["test"] == "T4"]
            e = t4_missed_episodes(rec, r, self.limits)
            e["preset"] = n
            self.eps[n].append(e)

    def results(self) -> list[dict]:
        out = [_preset_summary(n, self.presets[n], self.cfgs[n], self.t4[n], self.eps[n], self.limits)
               for n in self.presets]
        for n in self.presets:
            out += self.eps[n]
        return out


def t4_presets(recordings: list[Recording], cfg: Config | None = None, presets: dict | None = None,
               limits: dict | None = None) -> list[dict]:
    """Offers per waking week and missed labelled episodes for each gate preset."""
    run = PresetRun(cfg or Config(), GATE_PRESETS if presets is None else presets, limits or DEFAULT_LIMITS)
    for rec in recordings:
        run.add(rec)
    return run.results()


# ---------------------------------------------------------------- T7
def t7_signal_loss(rec: Recording, cfg: Config, seed: int = 0) -> list[dict]:
    full = replay(rec, cfg)
    base_flags = sum(len(r["flags"]) for r in full["rows"])
    base_t2 = t2_safety_under_motion(rec, cfg, full)
    out = []
    n = len(full["rows"]) + 10
    for frac in DEFAULT_LIMITS["T7"]["drop_fractions"]:
        rng = np.random.default_rng(seed)
        keep = rng.random(n) >= frac
        rep = replay(rec, cfg, keep=keep)
        t2 = t2_safety_under_motion(rec, cfg, rep)
        out.append({"test": "T7", "dataset": rec.dataset, "subject": rec.subject, "dropped": frac,
                    "safety_flags_full": base_flags, "safety_flags_left": sum(len(r["flags"]) for r in rep["rows"]),
                    "t2_missed_full": [r["missed"] for r in base_t2 if "missed" in r],
                    "t2_missed_left": [r["missed"] for r in t2 if "missed" in r]})
    return out


# ---------------------------------------------------------------- T10
def t10_auto_call(rec: Recording, cfg: Config, rep: dict | None = None) -> list[dict]:
    """Prompts are never answered. Count countdown starts in healthy data (pass = zero).

    Replay never answers a prompt, so the main replay can be reused (`rep`); that matters
    for multi-day recordings, where each replay takes minutes.
    """
    rep = rep or replay(rec, cfg, no_answer=True)
    hop = cfg.signal.hop_s
    starts = sum(r["commands"].count(Command.START_COUNTDOWN.value) for r in rep["rows"])
    calls = sum(r["commands"].count(Command.CALL_EMERGENCY.value) for r in rep["rows"])
    checkins = sum(r["commands"].count(Command.PHONE_CHECK_IN.value) for r in rep["rows"])
    hours = len(rep["rows"]) * hop / 3600.0
    return [{"test": "T10", "dataset": rec.dataset, "subject": rec.subject, "hours": round(hours, 3),
             "check_in_prompts": checkins, "countdown_starts": starts, "emergency_calls": calls,
             "auto_call_setting": cfg.escalation.auto_call, "upper_bound_per_hour_if_zero": rule_of_three(starts, hours),
             "shortcut": rep.get("mode", SHORTCUT)}]


NOT_RUNNABLE = [
    {"test": "T3", "status": "needs MIMIC PERform AF (CC BY 4.0) and Bacevičius 2024 (access request, bennu's call)"},
    {"test": "T6", "status": "needs GalaxyPPG and HEART-Watch (second and third watch)"},
    {"test": "T8", "status": "needs the Brockmeier variant (not built: the paper file was not shared) and MIMIC PERform AF"},
    {"test": "T9", "status": "needs multi-day data (Bacevičius, nurses); the synthetic multi-day check is in tests/test_v02_rules.py"},
]


def run_all(recordings: list[Recording], cfg: Config | None = None, limits: dict | None = None, quick: bool = False,
            presets: dict | None = None, shape: bool = False) -> dict:
    """presets: gate presets to score side by side (T4_presets); None skips them.
    shape: also run Team 3's shape round (T11, R1-R6) for each preset (or the main config)."""
    cfg = cfg or Config()
    limits = limits or DEFAULT_LIMITS
    res = {"header": frozen_header(cfg, limits), "results": []}
    pr = None
    if presets:
        pr = PresetRun(cfg, presets, limits)
        res["header"]["gate_presets"] = {n: {"config_hash": config_hash(c), **presets[n]} for n, c in pr.cfgs.items()}
    near = float(limits.get("T4", {}).get("false_alarm_min_distance_s", EVENT_NEAR_S))
    res["header"]["false_alarm_min_distance_s"] = near
    sr = None
    if shape:
        from .shape_round import ShapeRun
        sr = ShapeRun(cfg, presets or {"main": {}}, limits)
    for rec in recordings:
        rep = replay(rec, cfg, near_s=near)
        if pr is not None:
            pr.add(rec, rep)
        if sr is not None:
            sr.add(rec)
        res["results"] += t1_beats(rec, cfg)
        res["results"] += t2_safety_under_motion(rec, cfg, rep)
        res["results"] += t4_t5_false_alarms(rec, cfg, rep)
        res["results"] += t10_auto_call(rec, cfg, rep)
        if is_long_wear(rec):
            # T7 replays three more times; on days of data that is slow and adds little,
            # since the lab recordings already test signal loss
            res["results"].append({"test": "T7", "dataset": rec.dataset, "subject": rec.subject,
                                   "status": "skipped for long-wear recordings (run on the lab sessions)"})
        elif not quick:
            res["results"] += t7_signal_loss(rec, cfg)
    res["results"].append(t4_offer_rate_proof(res["results"], limits))
    if pr is not None:
        res["results"] += pr.results()
    if sr is not None:
        res["results"] += sr.results()
    res["results"] += NOT_RUNNABLE
    res["pass"] = judge(res["results"], limits)
    return res


def judge(results: list[dict], limits: dict) -> dict:
    """Checks the limits that can be checked on this data. Never pooled: one verdict per row."""
    verdict = {"T2_missed": [], "T5_errors": [], "T10_countdowns": []}
    for r in results:
        if r.get("test") == "T2" and r.get("missed"):
            verdict["T2_missed"].append((r["dataset"], r["subject"], r["rule"], r["missed"]))
        if r.get("test") == "T5" and r.get("offers_during_exercise"):
            verdict["T5_errors"].append((r["dataset"], r["subject"], r["condition"], r["offers_during_exercise"]))
        if r.get("test") == "T10" and r.get("countdown_starts"):
            verdict["T10_countdowns"].append((r["dataset"], r["subject"], r["countdown_starts"]))
        if r.get("test") == "T4_proof":
            verdict["T4_proof"] = {"hours": r["hours"], "hours_needed": r["hours_needed"], "gentle_offers": r["gentle_offers"],
                                   "upper95_offers_per_week": r["upper95_offers_per_week"],
                                   "shows_under_1_per_week": r["shows_under_1_per_week"],
                                   "shows_under_1_per_day": r["shows_under_1_per_day"],
                                   "people": r["people"], "spread_ok": r["spread_ok"],
                                   "gate_openings_per_waking_hour": r["gate_openings_per_waking_hour"]}
        if r.get("test") == "T4_presets":
            verdict.setdefault("T4_presets", {})[r["preset"]] = {
                "target_offers_per_week": r["target_offers_per_week"], "waking_hours": r["waking_hours"],
                "offers_per_waking_week": r["offers_per_waking_week"],
                "upper95_offers_per_week": r["upper95_offers_per_week"], "shows_under_target": r["shows_under_target"],
                "enough_hours": r["enough_hours"], "missed_episodes": r["missed_episodes"],
                "countable_episodes": r["countable_episodes"], "startup_week_ok": r["startup_week_ok"],
                "labelled_episodes_per_waking_week": r["labelled_episodes_per_waking_week"]}
        if r.get("test") == "T11_shape":
            verdict.setdefault("T11_shape", {})[r["preset"]] = {k: r[k] for k in ("R1", "R2", "R3", "R4", "R5", "R6", "unknown_4_vs_5")}
    verdict["note"] = ("T1 and T4 are reported, not judged here: T1 needs pyPPG, T4's limit applies to the nurses' data. "
                       "T4_proof shows whether the recordings are long enough to show under 1 unneeded offer a week.")
    return verdict

# Testing

## What exists now: scaffolding on synthetic data

Run: `python3 -m pip install -e . pytest` once, then `python3 -m pytest -q`.

All test data is made up by `tests/synthetic.py`. Nothing comes from real people.

| File | What it checks |
|---|---|
| `tests/test_signal.py` | Beat detection finds the right heart rate, peak interpolation, motion classes, beat quality rejects fake beats, beat-shape template (now checked from 60 to 170 bpm, and still rejecting a wrong shape), breathing rate, EDA parts, raw windows through the whole pipeline |
| `tests/test_config.py` | Every parameter has a status and a source; the safety numbers are marked needs-review |
| `tests/test_messages.py` | No wearer message uses "panic", "just", "harmless" or "deep breath"; urgent messages mention emergency help; the pacer opens with breathing, not heart rate; each red-flag question asks one thing |
| `tests/test_drift.py` | The drift test stays quiet on the same distribution and fires on a real shift |
| `tests/test_closed_loop.py` | Scenarios: calm stays normal; a fast surge at rest starts the pacer and asks the red-flag question; a surge without an RMSSD drop still reaches Level 2 when breathing agrees; a heart-rate rise alone does not; a slow build gives Level 1 only; cardio is not judged and is followed by a lockout; a coffee-sized rise stays below Level 2; heat context logs Level 1 quietly; "I'm fine" answers raise the Level 1 bar; the wearer can stop the pacer |
| `tests/test_safety.py` | The heart-rate ceiling works before a baseline exists, ignores exercise, does not depend on beat quality, and fires on a fast irregular rhythm in raw signal but not on a normal one; red-flag questions come one at a time, any symptom yes gives the get-help message, a first episode alone follows the clinician setting, a joined answer is refused; known heart disease always gets the help message; not settling after 10 minutes; irregular beats on a still wrist, not while moving; answers can't silence safety; the four-week load rule |

| `tests/test_escalation.py` | The emergency step: no call after one session; settled ends it; "not better" gives a second session, contact offer and call button; two missed prompts message the contact and keep prompting; a hard sign plus a still minute starts the countdown; no automatic call unless turned on; cancel works; movement resets the still minute; no prompts while asleep; button presses are logged; every emergency setting is needs-review |
| `tests/test_v02_rules.py` | 120 bpm for 10 min at rest gives calm advice; trembling can't trip the ceiling alone; gentle then firm not-settling advice; offers wait 7 days and 7 nights; poor windows stay out of the baseline; drift pauses offers 7 days then relearns; exercise and the 90 min after stay out; HRV alone doesn't confirm Level 2; output is "unexplained arousal" with a confidence; poor signal is unknown; trembling delays Level 2; one gentle offer a week; label tap after an episode; panic-history defaults; slow resting HR rise gives one weekly note |
| `tests/test_grade.py` | Signal grade on raw synthetic signals: clean still is good; trembling is marked, not rejected; a pulse locked to the arm swing is poor; running is never good |
| `tests/test_two_checks.py` | Team 3's two checks: calm data runs no test; a new rise held 5 min at rest passes both; a rise that didn't just start fails the short check; a rise usual for this person fails the long check; baseline inside the 3-day lag is not used; the gate needs rest and awake; poor windows left out; alpha from the offer budget; the result says when alpha is out of reach; Kernel Landmarks runs but is weak with five readings; retests wait 10 min; in the pipeline a short rise is logged only, an offer comes when the checks agree later, off gives the v0.2 behaviour, Level 2 is not held back |
| `tests/test_harness.py` | Harness on synthetic files written in the datasets' own formats: WESAD loader and units, the safe unpickler refuses code, the ECG reference, beat matching with the wrist delay, all runnable tests end to end, the E4 folder loader, T2 fires on a fast still stretch |

These tests show the code does what the design says. They say nothing about how well it works on people.

## Public-data harness (v0.2, Team 3 sections 11.4 and 12.5)

Download the datasets yourself and check each licence first. Then, from the repo root:

```
python tools/run_public_tests.py --wesad PATH/TO/WESAD --dalia PATH/TO/PPG_FieldStudy --out results
```

The script writes the frozen header (model version, config hash, pass limits) before running anything, then `results.json` and `summary.md`. Results are per dataset, person and condition, never pooled.

| Test | Runs now on | Notes |
|---|---|---|
| T1 beat detection | WESAD and PPG-DaLiA chest ECG | Draft detector against R peaks from a plain Pan-Tompkins-style detector; one wrist delay per person from the rest segment; F1, beat-interval error, RMSSD error. pyPPG compared once installed |
| T2 safety rules under motion | Same | Qualifying stretches from ECG heart rate (150 or more while still; 120 or more for 10 min at rest); misses and delay |
| T4 false alarms | Same, by condition | Gentle offers, pacer starts and advice alerts per hour. The weekly offer limit is off while counting |
| T4 proof target | All of the above | Zero unneeded offers in 336 waking hours shows under 1 a week with 95% confidence (Team 3, Hanley and Lippman-Hand 1983). Every offer in these recordings is unneeded. The public datasets give roughly 70 hours, so they can't show it yet; the result says how far short they are |
| T5 motion gate | PPG-DaLiA activities | Any offer during stairs, table soccer, cycling or walking is an error |
| T7 signal loss | Same | 10%, 30%, 50% of windows removed; safety flags and T2 misses compared |
| T10 automatic call | Same | Prompts are never answered; countdown starts must be zero; rule of three gives the upper bound |
| T3, T6, T8, T9 | Not yet | Need MIMIC PERform AF and Bacevičius (T3, T8), GalaxyPPG and HEART-Watch (T6), multi-day data (T9; a synthetic version is in `tests/test_v02_rules.py`) |

Shortcut: public recordings last hours, so each person's baseline is seeded from their own rest segment (WESAD baseline, PPG-DaLiA sitting). This overstates how well the baseline is known.

What a pass can show and what it can't: see Team 3 11.4. A pass means ready for the pilot, not that the device detects panic.

## What comes next: the researchers' rigorous test plan

The PI's plan: after the research and the test dataset are complete, the researchers decide together how many people, how many episodes, how long each recording, and which conditions a rigorous test must include. The developers then run the model against that plan, and researchers and developers review the results together.

Metrics the developers suggest the plan reports (for the researchers to accept, change or replace):

- Level 2 sensitivity on labelled episodes
- False Level 1 and Level 2 alerts per wearer per day, split by cause (exercise, coffee, heat, sleep, talking)
- Time from episode onset to Level 2
- Safety layer misses: must be zero on every planted safety case (ceiling, irregular rhythm, not settling)
- Pacer outcome: change in heart rate and breathing in the 5 minutes after it starts

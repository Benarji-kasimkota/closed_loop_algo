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

### Long-wear datasets (Dec 29, Team 2 section 13)

All four are Empatica E4 exports (BVP 64 Hz, EDA 4 Hz, skin temperature, accelerometer 32 Hz): one wristband model, and unusual groups (students in recovery, nurses in the pandemic, people with high glucose, students in exams). A pass on them says nothing yet about other devices or everyday people. Nothing from them is in this repo: download each yourself and point the tool at the folder.

```
python tools/run_public_tests.py --dataset adarp PATH/TO/ADARP --utc-offset -6 --out results
python tools/run_public_tests.py --dataset nurse PATH/TO/Stress_dataset --out results
python tools/run_public_tests.py --dataset big_ideas PATH/TO/big-ideas-glycemic --out results
python tools/run_public_tests.py --dataset exam PATH/TO/wearable-exam-stress/data --out results
```

| Loader | Layout it reads | Clock | Stress events | Sleep |
|---|---|---|---|---|
| `adarp` (Zenodo, CC BY 4.0) | ROOT/person/... E4 folders or zips, at any depth. **Assumed**: the zip's layout couldn't be checked from here; the first run says what it found | `--utc-offset` (none given: runs as lab sessions) | Each button press marks the 30 min before it (`press_window_s`) | Guessed: still, between 10 PM and 8 AM, 3 h or more |
| `nurse` (Dryad, no licence shown: local use only, never commit or share copies) | ROOT/ID/... E4 folders or zips, and SurveyResults.xlsx or .csv | US Central standard time (UTC-6) | Survey stress level 1 or 2 marks "confirmed stress"; level 0 "confirmed calm" (counted as ordinary hours) | Guessed, as above |
| `big_ideas` (PhysioNet, attribution) | ROOT/001 ... ROOT/016, each with Timestamp CSVs | The files' own wall clock (dates are shifted for privacy; the time zone isn't stated) | None: no stress labels | Guessed, as above |
| `exam` (PhysioNet) | ROOT/S1/Midterm 1 ... E4 folders | US Central (CST/CDT) | The whole session is marked "exam" | None (daytime, about 3 h) |

The accelerometer unit (1/64 g, m/s² or g) is read from the data and noted on each recording. Samples are resampled to the model's rates (64 Hz pulse, 32 Hz accelerometer). Sessions of one person are joined on one clock, with the gaps left empty; windows that touch a gap are skipped.

How offers are scored on these recordings (Team 2 13, Team 3 Dec 29):

- Each offer is counted as during a marked stress event, within an hour of one, or far from any. Offers during an event are reported but not counted as unneeded, and those hours are left out of the proof target.
- Offers are counted before any weekly cap: the cap is off while counting, since it would hide unneeded offers and hold back real ones.
- Gate openings per waking hour are reported per person and in total, since Team 3 expects the gate, not the long check, to decide how often the two-check method offers. The gate's settings (`two_check.gate_hr_z`, `gate_share`, `short_window_s`) are in the config.
- The proof row reports both targets: 336 waking hours with zero unneeded offers shows under 1 a week; 48 waking hours (three 16-hour days) shows under 1 a day. It also needs at least 10 people, with no one person over a fifth of the hours (a developer placeholder).

### Gate presets and false alarms (Dec 30, Teams 2 and 3)

- **False alarm**: an offer more than 60 minutes from any marked or flagged event (`T4.false_alarm_min_distance_s`, fixed before any run). Offers inside an event, within 60 minutes of one, or inside an event the nurse rejected are reported beside the count, not in it. The rejected nurse-stress events are their own group, the closest thing the public data has to known false alarms.
- **Wearer starts** of the pacer are left out of every offer count.
- **Presets report** (`T4_presets`, first in the summary): for each preset, unneeded offers per waking week with an upper 95% bound, whether that shows under the target, the hours needed to prove it, labelled stress episodes and missed episodes (with no offer or model pacer start from the episode's start to 10 minutes after it) per waking week, evening-check surges and automatic labels per waking week, rejected events with an offer, and gate openings in each person's start-up week (the first 7 days once offers are possible) against the preset's limit. Results are split by dataset; Exam Stress checks that offers appear under real stress and is not a false-alarm source.
- **Misses are stress-event misses only.** The public datasets have no labelled panic attacks; real misses need the pilot (about 100 attacks).
- BIG IDEAS is expected at version 1.1.3; a note is added when the folder name shows another version. The nurse dataset's licence is CC0, still read only from your own download.
- `--no-presets` skips the presets; `--presets-file` loads your own; `--gate-preset` runs the main tests with one preset. Each preset adds one replay, so a run with both takes about 3 times as long.

Runtime: replay takes about 23 ms per 10-second step on this computer, so about 200 seconds per person-day; ADARP alone is roughly 2 to 3 hours.

What a pass can show and what it can't: see Team 3 11.4. A pass means ready for the pilot, not that the device detects panic.

## One round on every dataset (Phase B day 5, Dec 31)

`tools/run_lab_round.py` runs the harness on every dataset listed in one JSON file, one dataset at a time, on your own laptop. Copy `tools/datasets.example.json`, fill in the folders you have, then:

```
python tools/run_lab_round.py datasets.json --check
python tools/run_lab_round.py datasets.json --out results
```

`--check` loads each dataset and prints its recordings, hours and a rough run time, without replaying anything. A run writes `results/<run>/<dataset>/` (pass limits, results, summary) and `results/<run>/round.md`, which puts the datasets side by side. A dataset that fails to load is recorded with its error and the rest go on. If the run stops, `--resume results/<run>` skips the datasets that finished; it refuses to resume with a different config, so one round uses one config. The time estimate uses the developers' computer (about 23 ms per 10 s step) and counts one replay per preset and three more for T7 on lab sessions.

## Shape round (T11, Team 3 sec 14, Dec 31)

`tools/run_lab_round.py` runs it by default (`--no-shape` skips it); `tools/run_public_tests.py` runs it with `--shape`. For each gate preset every recording is replayed with the rules off, on, and on with skin conductance as a veto, plus one replay of the first preset with 4-of-6 minutes. That is 3 more replays per preset plus 1, so `--check` estimates the time with it.

| Mark | What it checks | Pass (Team 3 placeholders) |
|---|---|---|
| R1 | openings outside the stress task, daily preset, rules on | 0 |
| R2 | the same, weekly preset | 0, and a full pass needs 336 waking hours of long-wear |
| R3 | stress-task openings kept with the rules on (with the veto) | 80% (70%) |
| R4 | openings outside the stress task removed | 30%, if at least 5 with the rules off |
| R5 | injected rises (fast, slow, late jump) in the recording's own quiet minutes | every fast and late jump keeps its offer; no slow rise gets a live offer without the margin; at the old 15 min and the new 40 min pre-level gaps |
| R6 | safety flags, rules off against on | identical |

Also reported: stress tasks still caught with the rules on, by onset type, and the share of stress-task minutes marked unknown with 5 of 6 against 4 of 6 (keep 5 of 6 unless it drops more than 20% of stress-task openings, Team 3 14.3). Results go in `results.json` as `T11_shape` rows and in `summary.md`.

## Test round 1 (Phase B day 6, Jan 1; Team 3 doc 15.6 and 15.7)

`tools/run_round1.py` runs round 1 on your own laptop, from the same datasets.json as above (add `stress_predict` if you have it). It has three steps, and the order matters:

```
python tools/run_round1.py datasets.json --check
python tools/run_round1.py datasets.json --stage tune
git add results/round1/frozen.json && git commit -m "Round 1: frozen config"
python tools/run_round1.py datasets.json --stage test
```

1. **Split.** WESAD and PPG-DaLiA people are split with a fixed seed into 8 tuning and 7 test people each; `split.json` lists them.
2. **Tune** on the tuning people only, over 54 settings: fast-rise limit 5, 10 or 15 min; a minute agrees with 4 or 5 of its 6 parts; skin conductance off, veto or require; slow-rise margin +3, +5 or +8 bpm. The choice: pass R3 and R6, then remove the most look-alike openings; on a tie, hold back fewer offers. The choice is written to `frozen.json` with its config hash; commit it before testing.
3. **Test once** on the test people and Test B (Stress-Predict, BIG IDEAs, ADARP; nurse and exam reported only). It refuses to run without `frozen.json`, with a changed config, or a second time unless `--retest`, which the results record.

| Mark | What it checks | Fail mark (Team 3 placeholders) |
|---|---|---|
| R3 | stress-task openings kept with the rules on, only for WESAD people whose own anxiety score rose after the stress task and tasks with 1 h of recording before them; Stress-Predict the same way | under 80% (70% with the veto); under 10 openings is too few to judge |
| R4 | look-alike openings (exercise, known arousal) removed; lunch on its own line by motion grade | under 30% |
| R6 | safety flags identical rules off and on, and movement always cancels a countdown | any difference |
| R7 | minutes the rules trust that are over 10 bpm off the chest ECG | over 5% |
| test vs tuning | the test share against the tuning share, R3 and R4 | more than 15 points below |

The five label groups (calm rest, lab stress, exercise, known arousal, unknown) are in `round1.DEFAULT_LABEL_GROUPS`; `--groups file.json` changes them. The fail marks are in `round1.ROUND1_LIMITS`; `--limits file.json` changes them. Openings less than 30 minutes apart count once. Offers are counted in calm rest, exercise and known arousal; driving and working are listed, not counted. Every share has a 95% interval, every count has a row per person and per dataset, and when one person makes more than half the openings the result is also given without them. `summary.md` puts the marks side by side; `test.json` has everything.

Two things to know before the first run:
- WESAD's stress task often starts less than an hour into the recording, so the 1-hour history rule may leave too few judged stress openings, and then no setting passes R3 and nothing is frozen. The harness says so. Team 3 can change `history_s` in a limits file, or you can pass `--allow-unjudged-r3`, which follows Team 3's procedure (doc sec 15.8): the two-signal roll-up and skin-conductance mode are chosen on R3 counted without the slope rule (every stress task of the judged people, no history rule); the slope settings are chosen on the injected-rise grid (at least 90% of fast rises kept, then the most look-alikes removed); a group that can't be judged keeps the spec defaults, never the most-removals setting. R3 is then reported "not judged", never passed, and `frozen.json` and the results say the flag was used.
- Both gate presets run by default (Team 3 15.9), as two separate runs, each with its own tuning, frozen settings and results, in `results/round1/one_a_day` and `results/round1/one_a_week`. R1 (openings outside stress on long-wear) is judged on the daily run and R2 on the weekly run; everything else is reported for both, side by side in `results/round1/summary.md`, with no pick between them, since one a day or one a week is bennu's choice. Commit both `frozen.json` files before the test. `--preset one_a_day` or `--preset one_a_week` reruns one run alone.

Two more checks from Team 3 (15.7 and 15.8):
- **Injected-rise grid (M8):** rises of +12, +20 and +30 bpm that reach 70% in 2, 5, 10, 20 or 40 minutes and are held 5, 8 or 15 minutes, 20 per recording per cell, in each person's own quiet minutes, at the 15 and 40 minute gaps. A cell is judged with at least 200 rises from at least 10 people. The ramp is never cut (Team 3 15.9): each stretch holds 10 quiet minutes, the whole ramp and the held window, or the pre-level, the longest gap and the held window if that is longer, so the 40-minute climbs need about 80 quiet minutes, which lab recordings often lack and BIG IDEAs and ADARP have. When a ramp starts before the pre-level, the pre-level sits on its foot; those cells are scored with the usual slow-rise mark (the evening list, or a live offer only with the extra margin) and reported on their own line as "longer than the rule's window". Fast rises (70% within 10 minutes) pass at 90% kept. It chooses the slope settings under the flag, and runs again on the frozen settings in the test stage.
- **Step check (M9, R5b):** heart rate steps up 10 to 20 bpm 2 to 3 hours before and stays up; none may get a live offer. Also checked: a drift window with under 60 good minutes never blocks by itself. It runs in the test stage on the frozen settings and needs about 3 hours of quiet minutes, so in practice BIG IDEAs or ADARP. Round 1 is complete only when it has been judged (`round_complete` in `test.json`).
- **Quality steps against the chest ECG (Team 2, sensing doc 17, report only):** in the test stage each 10 s part of the WESAD and PPG-DaLiA test people is compared with the ECG heart rate over the same 10 seconds. For each step on its own (pulse likeness, beat rate against spectral rate, the accelerometer saying still, the old -3 dB signal-to-noise check) and for the combined grade, it counts the parts the step would keep and drop and the share of each more than 10 bpm off the ECG. It changes no grade or threshold; `quality_vs_ecg` in `test.json` and a table in each run's `summary.md` hold the counts for Team 2.
- The WESAD anxiety score reverses items 1, 4 and 6 (at ease, relaxed, pleasant). That is the developers' reading of the readme; Team 1 to check.

### Round 1 changes from the day 7 review (Jan 2; Team 3 doc 16.2 to 16.4, sensing doc 17.3)
- **R1 on the lab people too (N2).** R1 now has two lines. On the lab people (WESAD, PPG-DaLiA, Stress-Predict test people) it counts openings outside the stress and look-alike times, per person, with the people who had any, and fails above `R1_lab_max_openings` (0). On the long-wear sets (BIG IDEAs and ADARP, now split into tuning and test halves like the lab sets) it is the counted openings per 16 waking hours with a 95% Poisson interval, failing above `R1_long_wear_per_16h` (1.0). The shape round's daily R1 is reported the same way.
- **Fallback rules (N3, N4).** When R3 can't be judged, the two-signal and skin-conductance group is chosen by: pass R3 and R6, then the most look-alikes removed, then the fewest offers held back. The slope group keeps the spec defaults when the injected-rise grid can't be judged or the defaults pass it; otherwise it takes the smallest wider fast-rise limit that passes, and never a tighter one. With long-wear tuning people the grid runs on them, since lab recordings are too short for the long climbs.
- **M8 (N5).** The rise sizes are now +2, +8 and +18 bpm above each person's own floor (their quiet-minute level plus the offer margin), so each cell tests the same distance from the line. Slow rises must go to the evening list or past the margin at least 95% of the time (`slow_mark_min`); the grid passes only if fast and slow both pass.
- **M9 (N6).** The step now sits so that only the last hour before it needs quiet minutes; the 2 hours before that need only awake minutes. `needs_minutes` in the result says how much each part needs.
- **New lines (N7 and the labels).** The side-by-side table adds the stress tasks caught with the rules on, the hyperventilation task on its own line, and the counted openings per 16 waking hours. Stress-Predict is paired only when it has its six tag presses (three tasks: Stroop, interview, hyperventilation); with any other count the recording is noted and its tasks are not labelled. Hyperventilation is listed, not counted, because it is a body effect and not a stress test. The 5 minutes after a stress task or exercise are "recovery": listed, not counted.
- **R6 response rule (Team 1 and Team 2).** A countdown is cancelled only by a counted response: a screen touch, a double wrist twist after the prompt, or steady walking. R6 now counts responses without a cancel, cancels without a response, and movement that was not a response.
- **R7 coverage (Team 2 17.3 item 3).** Beside R7 the minutes and trusted minutes per group, and the share of exercise minutes the rules trust; below `R7_exercise_coverage_min` (50%) R7 reads "pass, low coverage", since the arm-rhythm check may throw away good walking.

### Quality-check tests (Team 2 sensing doc 17.3, Jan 2)
`tests/test_quality_fixes.py` has one synthetic test for each of the twelve 17.1 fixes that had none: running before a template gives no good and no fair part; a moving part is never good; 10% clipping and a tenth-size pulse are poor, 1% clipping and half size stay good; the both-rates check catches running that the beat-rate check misses; HRV needs a 60-second run of good parts; every record carries the accelerometer's strongest rhythm. Three day 7 changes, each a needs-review setting: before a template, a moving part is poor, not fair (`cold_start_moving`); the template is learned only after 60 beats from at least 3 separate 10 s still parts, each part counted once even though windows overlap (`cold_start_min_beats`, `cold_start_min_parts`); the usual pulse size is the median over the last 24 h of still, good parts, and a pulse under 25% of it is poor (`usual_size_span_s`, `usual_size_from`, `low_amplitude_frac`).

## Chest-strap ECG reference (Pan-Tompkins inputs, Dec 31)

When the pilot adds a chest-strap ECG as the reference for wrist beats, Teams 2 and 3 recommend a modern detector (NeuroKit's, the UNSW detector or Pan-Tompkins++) rather than plain Pan-Tompkins, which scores under 80% F1 on noisy ECG. The harness's own ECG reference for WESAD is unchanged. The new beat rules (lockout, second hump, second look, signal-to-noise) are tested on synthetic data only (`tests/test_pan_tompkins.py`).

## What comes next: the researchers' rigorous test plan

The PI's plan: after the research and the test dataset are complete, the researchers decide together how many people, how many episodes, how long each recording, and which conditions a rigorous test must include. The developers then run the model against that plan, and researchers and developers review the results together.

Metrics the developers suggest the plan reports (for the researchers to accept, change or replace):

- Level 2 sensitivity on labelled episodes
- False Level 1 and Level 2 alerts per wearer per day, split by cause (exercise, coffee, heat, sleep, talking)
- Time from episode onset to Level 2
- Safety layer misses: must be zero on every planted safety case (ceiling, irregular rhythm, not settling)
- Pacer outcome: change in heart rate and breathing in the 5 minutes after it starts

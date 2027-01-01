# closed_loop_algo

Detection-and-action algorithm for a wrist wearable that notices rising stress and panic-like arousal and answers with a gentle haptic breathing pacer.

This repository belongs to the stress-wearable research lab. The model is drafted by the developer team from the research teams' findings and is reviewed and tested by researchers and developers together.

**Status: research draft v0.2. Not a medical device. Tested on synthetic data only; a public-data test harness is included but has not been run on the real datasets yet.** Every threshold is a starting point, and every safety number is a placeholder that a clinician must review.

## Layout

```
src/closed_loop/
  config.py          every parameter, with its status and source (PROVENANCE)
  records.py         data records passed between layers
  dsp/               filters, PPG beats, motion and trembling, beat quality, signal grade, beat-shape template, breathing, EDA,
                     pulse quality records (day 5)
  features.py        one feature record per 60 s window
  baseline.py        the wearer's own calm baseline by time of day; z scores
  drift.py           Kernel Landmarks two-sample test for weekly baseline drift
  expected_state.py  heart rate explained by movement ("additional heart rate")
  detector.py        levels 0 / 1 / 2 with hysteresis and gates
  safety.py          heart-first safety rules that run on every window
  escalation.py      the emergency step after a breathing session (check-in, contact, call button, countdown)
  trends.py          weekly notes on slow resting HR and HRV changes (never alerts)
  two_checks.py      Team 3's two checks (just changed? unusual for this person?) before a gentle offer
  actions.py         haptic tap and breathing pacer
  recovery.py        watching the cue while it runs, and the 30-minute recovery log after it
  presets.py         Team 3's two gate presets (1 unneeded offer a week, 1 a day) and Team 2's breathing cue v0.1
  adaptive.py        Pan-Tompkins ideas: two running levels per person, the look-back and the per-person gate report;
                     day 5: which labels move the levels (LevelRules)
  shape_rules.py     Team 3's rise-slope and two-signal rules (day 5, off by default)
  labels.py          one label format, automatic labels, the evening check and progress toward 10 labels
  personalize.py     three-step personalizing: baseline, personal model once it beats generic, panic weighting later
  messages.py        every word the wearer sees
  classifier.py      label store and the hard rules a personal model must keep
  pipeline.py        ClosedLoop: wires it all together
  harness/           public-data test harness (Team 3 test plan): loaders, ECG reference, scoring, tests, shape round (T11),
                     test round 1 (round1.py, day 6)
tools/
  run_public_tests.py  runs the harness on datasets you downloaded
  run_lab_round.py     one resumable round over every dataset listed in a JSON file (datasets.example.json)
  run_round1.py        test round 1: split, tune, freeze, test once (docs/TESTING.md)
  parameter_table.py   writes docs/PARAMETERS.md
docs/
  DESIGN.md          design spec, each choice traced to a team finding or paper
  PARAMETERS.md      generated table of every parameter
  OPEN_QUESTIONS.md  questions for the research teams
  TESTING.md         what the tests cover and what the real test plan needs
tests/               pytest suite on synthetic signals and feature streams
```

## Run the tests

```
python3 -m pip install -e . pytest
python3 -m pytest -q
```

## Use

```python
from closed_loop import ClosedLoop, Config
loop = ClosedLoop(Config())
decision = loop.process(window)   # window: records.SensorWindow, 60 s of raw signals
decision.level, decision.actions, decision.safety, decision.reasons
```

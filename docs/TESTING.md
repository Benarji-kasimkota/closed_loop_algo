# Testing

## What exists now: scaffolding on synthetic data

Run: `python3 -m pip install -e . pytest` once, then `python3 -m pytest -q`.

All test data is made up by `tests/synthetic.py`. Nothing comes from real people.

| File | What it checks |
|---|---|
| `tests/test_signal.py` | Beat detection finds the right heart rate, peak interpolation, motion classes, beat quality rejects fake beats, beat-shape template, breathing rate, EDA parts |
| `tests/test_config.py` | Every parameter has a status and a source; the safety numbers are marked needs-review |
| `tests/test_messages.py` | No wearer message uses "panic", "just", "harmless" or "deep breath"; urgent messages mention emergency help |
| `tests/test_drift.py` | The drift test stays quiet on the same distribution and fires on a real shift |
| `tests/test_closed_loop.py` | Scenarios: calm stays normal; a fast surge at rest starts the pacer and asks the red-flag question; a surge without an RMSSD drop still reaches Level 2 when breathing agrees; a heart-rate rise alone does not; a slow build gives Level 1 only; cardio is not judged and is followed by a lockout; a coffee-sized rise stays below Level 2; heat context logs Level 1 quietly; "I'm fine" answers raise the Level 1 bar; the wearer can stop the pacer |
| `tests/test_safety.py` | The heart-rate ceiling works before a baseline exists and ignores exercise; known heart disease always gets the help message; a yes to the red-flag question gives the get-help message; not settling after 10 minutes; irregular beats on a still wrist, not while moving; answers can't silence safety; the four-week load rule |

These tests show the code does what the design says. They say nothing about how well it works on people.

## What comes next: the researchers' rigorous test plan

The PI's plan: after the research and the test dataset are complete, the researchers decide together how many people, how many episodes, how long each recording, and which conditions a rigorous test must include. The developers then run the model against that plan, and researchers and developers review the results together.

Metrics the developers suggest the plan reports (for the researchers to accept, change or replace):

- Level 2 sensitivity on labelled episodes
- False Level 1 and Level 2 alerts per wearer per day, split by cause (exercise, coffee, heat, sleep, talking)
- Time from episode onset to Level 2
- Safety layer misses: must be zero on every planted safety case (ceiling, irregular rhythm, not settling)
- Pacer outcome: change in heart rate and breathing in the 5 minutes after it starts

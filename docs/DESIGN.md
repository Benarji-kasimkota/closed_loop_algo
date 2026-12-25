# Design spec: closed-loop panic detection, draft v0.1

Status: first draft by the developer team, written on Dec 25, 2026 from the research teams' Day 1 findings. The research teams are still in their four-day plan (Day 2 cross-team review is today, the combined report and the sample-size discussion come later), and no test dataset exists yet. Every number in this draft is a starting point that the researchers will change. Nothing here has been tested on real people. This is not a medical device.

## 1. What the model does

The wearer wears a wrist device with a pulse sensor (PPG), an accelerometer, a skin conductance sensor (EDA) and a skin temperature sensor. Every 10 seconds the model looks at the last 60 seconds and decides one of three levels:

| Level | Meaning | What the wearer feels |
|---|---|---|
| 0 Normal | Nothing unusual for this person at this time of day | Nothing |
| 1 Rising | Arousal is climbing above their own calm baseline | One gentle tap and an offer to breathe on the phone (or silent logging, if the researchers choose that) |
| 2 High | A fast, sustained heart-rate surge at rest that movement does not explain, with one more body signal agreeing | The haptic breathing pacer starts at once, and the phone asks the red-flag safety question |

Next to the detector, a separate safety layer runs on every window. It never says "panic", it can always override the detector's message, and it keeps running while the baseline is still being learned.

## 2. Pipeline

```
raw PPG, accelerometer, EDA, skin temp
  -> dsp/        filters, beat detection, motion class, beat quality, breathing rate, EDA parts
  -> features    one Features record per 60 s window (HR, ln RMSSD, breathing, EDA, temp, quality)
  -> safety      heart-first rules on every window (runs first, always)
  -> baseline    the wearer's own calm values by time of day; z scores
  -> expected    how much heart rate the current movement explains
  -> detector    levels 0, 1, 2 with hysteresis and gates
  -> actions     haptic tap, breathing pacer, phone check-in
  -> classifier  stub: a personal model trained later on the wearer's own answers
```

Code map: `src/closed_loop/` with one module per box above. `pipeline.ClosedLoop` wires them together. Every number lives in `config.py`, and every number carries a status and a source in `config.PROVENANCE` (table in `docs/PARAMETERS.md`).

## 3. Where each choice comes from

"T1", "T2", "T3" are Team 1 (Psychology), Team 2 (Sensing and touch therapy) and Team 3 (Algorithm). "PI" is the lab's principal investigator. Section numbers refer to each team's review doc.

### Signals

| Choice in the code | Why | Source |
|---|---|---|
| Use pulse rate and pulse-rate variability from wrist PPG, and compare them only to the wearer's own PPG baseline, never to chest-ECG norms | Wrist PPG gives pulse-rate variability, which differs from ECG heart-rate variability, so absolute cut-offs from ECG studies don't transfer | T3 review; Kantrowitz 2025 (cited by T3) |
| Beat detection by Elgendi's two moving averages on a 0.5-8 Hz band | Simple, published, works at 64 Hz | Elgendi 2013 (T3 6.1) |
| Parabolic interpolation of each peak | 64 Hz gives 15.6 ms steps, too coarse for RMSSD | T3 section 7 |
| Beat quality: 300-2000 ms intervals, within 20% of neighbours, beat shape correlation at least 0.9 to the wearer's template; RMSSD only if 80% of beats pass | Motion and bad contact make fake beats that look like low HRV | T3 6.2 |
| Beat-shape template learned by matching pursuit and K-SVD on the wearer's own calm beats | The PI asked to use Dr. Austin Brockmeier's "Learning Recurrent Waveforms"; T3 found it fits PPG beats well. Here it scores beat shape only, not detection | Brockmeier and Principe 2016; T3 review; PI, Dec 24 |
| Motion classes still / light / active from the accelerometer's 5 s spread, plus a rhythm check for walking and running | Movement is the main cause of a high heart rate that is not stress, and it ruins PPG | T3 6.1; T2 four-input doc |
| Breathing rate taken from the pulse signal, still wrist only | T1 found that heart-rate change paired with breathing change is a better panic sign than HRV alone. PPG breathing estimates are not validated on this device, so it is marked needs-review | T1 Day 1; Charlton 2017 (T3) |
| Skin conductance (EDA level and responses) as the "conductors" input | T2 found sweat sodium and potassium too weak and slow for this job and suggested EDA and skin temperature instead. Sweat Na/K is kept only as optional context, never for detection | T2 four-input doc; Nyein 2021, Baker 2017, Gao 2016 (T2) |
| Skin temperature and sweat activity as heat context only | Heat raises heart rate and sweat; it can soften Level 1 to logging, but never blocks Level 2 or safety | T1 confounds; T2 |

### Baseline (the PI's "about one month of routine")

| Choice | Why | Source |
|---|---|---|
| Target 28 days, alerts allowed after 7 days | The PI's central idea asks for about a month. T3 suggests a week is enough to start, with the rest improving it | PI, Dec 24; T3 6.3 |
| Separate baselines for four parts of the day and for sleep | Heart rate and HRV follow the day's rhythm | T3 6.3 |
| Median and MAD (scaled by 1.4826) instead of mean and SD; signed so higher always means more aroused | Robust to the odd bad window | T3 6.3 |
| Only calm, still, good-quality windows enter the baseline, and none within an hour of a stress episode | Otherwise the baseline learns the stress it should detect | T3 6.3 |
| Weekly drift check with Kernel Landmarks, then rebuild the baseline only if the change is real | Lives change (new medicine, fitness, a move). T3 proposed this use of the Kernel Landmarks paper; it is unproven on heart data, so drift only triggers a message and a rebuild, never a detection | Karahan, Riaz, Brockmeier (T3 Day 1); the PI's paper library |

The drift test's permutation p-value and landmark count are developer choices, flagged for T3.

### Telling panic from exercise, coffee and heat

| Choice | Why | Source |
|---|---|---|
| Active movement is never judged, and starts a 10-minute lockout that ends early once heart rate is back near baseline | After cardio, heart rate stays high while the wrist is still. That looks like panic | T3 6.4; T1 confounds |
| "Additional heart rate": expected HR from recent movement is learned per person and subtracted before Level 2 | Light movement still raises HR. Level 2 asks how far HR is above what the movement explains | van de Ven 2024 (T3) |
| Level 2 needs a fast onset (from near baseline to the surge within 2 minutes), a still wrist and 60 s sustained | Panic peaks within minutes. Coffee and slow worry rise slowly | T3 6.3; T1 (DSM-5 onset) |
| Logging coffee never suppresses an alert | Caffeine can trigger real panic in people prone to it, so "had coffee" cannot rule panic out | T1 confounds |

### Detector levels (changed from Team 3's draft, please review)

T3's draft asked for an RMSSD drop of z at least 3 for Level 2. T1's Day 1 work found HF HRV can rise in people who panic (Seier 1997) and wrote: "Don't require an HF or RMSSD drop to flag panic. Combine HR rise without movement, breathing rate change and skin conductance."

So Level 2 here needs the heart-rate surge (25 bpm above what movement explains, fast onset, still, 60 s) plus any one of: RMSSD drop, breathing rate up, or skin conductance up. That signal has to hold across the 60 s, judged by its median z of at least 2, because one noisy window should not tip the decision. The synthetic tests check that a heart-rate rise with nothing else agreeing stays below Level 2.

Level 1 uses T3's stress score: the mean of the signed z values for movement-corrected HR, ln RMSSD, breathing rate and EDA level, with equal weights, entering at 2.0 in two of the last three windows and leaving when it stays under 1.0 for three windows. Every "I'm fine" answer starts a 15-minute quiet time, and three in a week raise the Level 1 bar by 0.25, up to 3.0 (T3 6.4).

### Safety layer (heart first)

All of this is T3 6.7, written as T3's own guesses for T1 and a clinician to review. Every number is a configurable placeholder marked needs-review.

| Rule | What happens |
|---|---|
| The model never says "panic" to the wearer | Message tests fail on words like panic, just, harmless or deep breath |
| HR at least 150 bpm on a still wrist | Urgent message to check how they feel and get help if unwell. Runs even before the baseline exists |
| At Level 2 | The phone asks the red-flag question (chest pain or pressure, trouble breathing, feeling faint, or a first episode like this). Whether to add more red flags, such as weakness on one side, is a question for Team 1 and a clinician. Any yes gives the get-help message. Wearers who report known heart disease always get the help message at Level 2 |
| Not settling 10 minutes after the pacer starts | Suggest getting help |
| More than 10% irregular beats over 2 minutes on a still wrist | Suggest a doctor's check. Wrist PPG is not a rhythm test, and the message says so |
| Four weeks of high flagged time | Gentle suggestion to talk to someone |

The detector and the wearer's answers cannot silence these rules. Nothing is ever sent to another person automatically.

This follows the paper on panic mimicking emergencies in the PI's library (Fieraru 2026): no single symptom or normal test reliably separates panic from a heart attack, a blood clot, an arrhythmia or a stroke, so the device must never tell anyone their symptoms are "just panic".

### Action layer

| Choice | Why | Source |
|---|---|---|
| Haptic pacer at 6 breaths a minute, 4 s in and 6 s out, for at least 5 minutes | Slow breathing near 6 a minute with a longer out-breath | You 2021 (T2); Fincham 2023 meta-analysis; BoostMeUp, PIV pacer, Calm Commute |
| Optional "step down" mode that starts near the wearer's current breathing and slows by 1 a minute | Jumping straight to 6 can be hard mid-surge; T3 asked T1 about this | T3 open question; Miri 2020 |
| Recovery judged on heart rate, not on the pacer's timer | The pacer stops when they settle or when the wearer stops it | T3 6.5 |
| The wearer can always stop the pacer | Control stays with them | T2 |
| Level 1 can be set to silent logging | Alerts themselves can raise anxiety | Ehlers 1988 (T1) |

### Personal classifier (stub)

After at least 20 of the wearer's own answers ("stressed", "fine", "exercising"), a small personal model (tree models are the plan) could replace the hand-set Level 1 score. The stub stores labels and refuses to fit until the researchers set the label count and the validation plan.

## 4. What is not in this draft

- No real data, no dataset loaders. All tests use synthetic signals or synthetic feature streams.
- No trained weights, no tuned thresholds.
- No firmware, phone app or radio code. Actions are returned as commands for an app to carry out.
- No claim of accuracy. The test plan with sample sizes belongs to the researchers' Day 3 discussion (`docs/TESTING.md`).

## 5. Open questions

See `docs/OPEN_QUESTIONS.md`.

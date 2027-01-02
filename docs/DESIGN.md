# Design spec: closed-loop panic detection, draft v0.1

Status: first draft by the developer team, written on Dec 25, 2026 from the research teams' Day 1 findings. The research teams are still in their four-day plan (Day 2 cross-team review is today, the combined report and the sample-size discussion come later), and no test dataset exists yet. Every number in this draft is a starting point that the researchers will change. Nothing here has been tested on real people. This is not a medical device.

## 1. What the model does

The wearer wears a wrist device with a pulse sensor (PPG), an accelerometer, a skin conductance sensor (EDA) and a skin temperature sensor. Every 10 seconds the model looks at the last 60 seconds and decides one of three levels:

| Level | Meaning | What the wearer feels |
|---|---|---|
| 0 Normal | Nothing unusual for this person at this time of day | Nothing |
| 1 Rising | Arousal is climbing above their own calm baseline | One gentle tap and an offer to breathe on the phone (or silent logging, if the researchers choose that) |
| 2 High | A fast, sustained heart-rate surge at rest that movement does not explain, with one more body signal agreeing | The haptic breathing pacer starts at once, and the phone asks the red-flag safety questions, one at a time |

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
| HR at least 150 bpm on a still wrist | Urgent get-help message. Runs even before the baseline exists. It reads its own safety heart rate (pulse count and spectral rate, whichever is higher), which no beat-quality rule can switch off, so a fast irregular rhythm cannot hide from it (Day 2 review) |
| At Level 2 | The phone asks separate questions, one at a time: chest pain or pressure, trouble breathing, feeling faint, then whether this is a first episode (Day 2 review). Any symptom yes gives the get-help message. A first episode with no symptom follows `safety.first_episode_alone`, kept at the emergency message until a clinician decides. Whether to add more red flags, such as weakness on one side, is a question for Team 1 and a clinician. Wearers who report known heart disease always get the help message at Level 2 |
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

## 4. Changes after the Day 2 cross-team review (Dec 25)

Teams 1 and 3 read this draft's code (read-only) and asked for four fixes. All four are in v0.1.1:

| Problem they found | Fix | Tests |
|---|---|---|
| The beat-quality filter can switch off the 150 bpm ceiling, because a fast irregular rhythm fails the neighbour rule on many beats and the ceiling needed a quality-passed heart rate (Team 1) | `features.safety_hr` from `dsp/safety_rate.py`: the higher of the pulse-count rate and the spectral rate, with no beat-quality rules. The ceiling reads it | `test_fast_irregular_rhythm_on_raw_signal_still_reaches_the_ceiling`, `test_ceiling_does_not_depend_on_beat_quality`, `test_normal_resting_rhythm_does_not_trip_the_ceiling` |
| The pacer's opening message led with heart rate, the kind of feedback that raised anxiety in panic disorder (Team 1, Ehlers 1988) | Team 1's wording: "Let's breathe slowly together. Follow the gentle pulses on your wrist." Heart-rate wording stays in safety messages | `test_pacer_opening_leads_with_breathing_not_heart_rate` |
| The red-flag message joined four questions into one yes (Team 1) | Separate questions, asked one at a time, symptoms first; first episode alone is a clinician-set option | `test_red_flag_questions_are_asked_one_at_a_time`, `test_any_symptom_yes_means_get_help_now`, `test_first_episode_alone_follows_the_clinician_setting`, `test_a_joined_red_flag_answer_is_refused` |
| A fixed 0.75 s beat template overlaps the next beat above 80 bpm (Team 2, adopted by Team 3) | Atoms learned at 0.8 of the wearer's calm beat interval; each beat is compared only from a quarter of its own interval before the peak to half after, so the window shrinks with heart rate | `test_beat_template_follows_heart_rate` (60 to 170 bpm), `test_scaled_template_still_rejects_a_wrong_shape` |

On synthetic pulses the old fixed template passed 6% of beats at 120 bpm; the new window passes all of them at 60 to 170 bpm. Stretching the whole beat to the template was tried first and did worse.

Still to do from Team 3's updated protocol (next round, not in this change): the 120 bpm for 10 minutes line and the sudden-jump rule beside the 150 bpm ceiling; a firmer medical-help step at about 30 minutes; irregular beats judged over repeated windows and paused while the pacer runs; heart-rate-only scoring for about 90 minutes after exercise; step-down pacer and silent Level 1 by default for people with a panic disorder history; logging a sudden fall in accepted beats; telling trembling from walking; dropping readings while the vibration motor runs; accelerometer at 25 Hz or more.

## 5. Model v0.2 (Dec 28, Phase C round 1)

Built from the Feasibility Report and the Phase B day 1 and day 2 findings. Every new number is a configurable placeholder with its source in `config.PROVENANCE`; every safety and emergency number is marked needs-review.

### 5.1 Signal grade (Team 2 sensing doc, section 12)
- Each 60 s window is graded in 10 s parts: good, fair or poor (`dsp/grade.py`). A part is poor when the pulse rate matches the arm rhythm (sensor sliding), when more than 1 in 10 beats is marked, when it has under 5 s of clean beats, or when the pulse shape doesn't match the wearer's own recent clean pulses. Above the movement level a part is fair at best.
- A poor window is unknown: never scored as calm or as an attack, and never added to the baseline.
- HR comes only from clean beats in usable parts. HRV needs the whole 60 s, at least 80% clean beats and no movement-limited part, or it reads unknown. Breathing rate is used only on a still wrist with a good grade.
- Beat intervals accepted from 0.27 to 2.0 s; neighbour limit 30% (person-specific later).
- Trembling (3 to 8 Hz, little slow movement) is marked, not rejected. A trembling window counts as still for the safety rules but can't trip the 150 bpm ceiling alone: a still reading a minute earlier must agree. Level 2 needs one extra minute when the run holds trembling.
- The motion gate now uses the spread of the whole acceleration vector, not its magnitude. The magnitude barely moves when the wrist shakes or turns sideways, so v0.1 could call a trembling wrist still.

### 5.2 Safety advice (Phase A; `safety.py`)
- 120 bpm or more at rest for 10 minutes: calm advice to check in with a doctor (not urgent).
- Not settling: gentle advice at 10 minutes, firmer medical-help advice at 30 minutes.
- Irregular beats: at least 30 minutes at rest, judged on 60 s readings that don't overlap, paused while the pacer runs. Replaces the 10%/2 min rule, which the teams found unsupported.
- Sudden steady jump of 40 bpm within a minute to 130 or more at rest: asks the red-flag questions.
- The 150 bpm ceiling is unchanged apart from the trembling check.

### 5.3 Emergency step (bennu, Dec 27; Team 1 day 6 design and Team 3 15.7, Jan 1; `escalation.py`)
Two different questions, asked apart: "do you feel better?" (settling) and "are you there?" (responsiveness). Every number is a needs-review placeholder in `escalation.*`; a cardiologist sets the hard-sign numbers.
1. **Settling check.** When a breathing session ends and arousal is still flagged, the watch asks once: "Do you feel better now?", Yes or Not yet. Settled means "better" and heart rate at least half way back to its start.
2. **Not yet.** The screens come one at a time: one more breathing round (at most `extra_rounds_max`, 1), then a message to the trusted contact (only with consent given at setup), then an offer to call or text 988 (`offer_crisis_line`, shown only when the wearer's country at setup is the US or Canada, `crisis_line_countries`; whether to offer it is bennu's choice), then the call button for a medical emergency, shown from then on. Every press is logged.
3. **No answer to the settling check.** The watch moves to the responsiveness check: "Tap the screen, or turn your wrist back and forth, to let me know you're there", with a short animation of the twist, then a stronger vibration with sound: "Tap the screen now to let me know you're there." Only three things count as an answer (Team 2 17.3, Team 1 day 7), and lead to the not-yet screens: a touch on the screen or button (an accelerometer tap doesn't count); a double wrist twist after the device asks, two turns of at least 60 degrees in opposite directions within 3 s; or 30 s of steady walking (about 40 even steps) once heart rate no longer meets a hard sign. Other movement never counts, since most people who faint have limb jerks (Lempert 1994). An optional setup step lets the wearer try the twist once.
4. **No answer to either.** The trusted contact is told (location, heart rate with its grade, "did not answer two prompts") while heart rate is raised; while it is easing or the person is asleep, only if the wearer chose that at setup (`contact_if_no_answer_calm`). Prompts repeat every 5 minutes while awake. The watch never says "unconscious".
5. **Countdown** only with no answer, no movement for about a minute and a hard sign: 150 bpm or more at rest, under 40 bpm or 20 bpm below the wearer's resting rate held for a minute, the pulse lost after 2 minutes of good signal, or a fall of at least 30 bpm within 2 minutes that ends at least 10 bpm under the wearer's own resting rate, with both estimates agreeing for 30 seconds, while awake (Team 3 16.3, along Team 1's day 7 line; an ordinary recovery or a calming session that worked doesn't count). This sign fires after a faint, not before it. Only a counted response cancels it ("Tap the screen to cancel"); other movement neither cancels it nor restarts its stillness clock.
6. **End of the countdown:** with `escalation.auto_call` off (the default), the call button is shown loudly and the contact is told; with it on, the phone calls emergency services with a recorded message and tells the contact. Auto call stays off until the pilot, the legal question and the clinician review.
- Prompts happen only while awake; the wearer counts as asleep only after 5 minutes of sleep-like stillness, and the hard signs keep running while asleep (a faint can look like sleep). A hard sign while asleep brings the louder check.

### 5.4 Rolling baseline (Team 3 section 12.3; `baseline.py`, `trends.py`)
- Gentle offers start only after 7 days and 7 nights of usable data.
- Refreshed nightly over the last 28 days (median and spread per time-of-day bin, plus sleep).
- Left out: exercise and the 90 minutes after it, the 30 minutes before a flagged episode, pacer sessions, days marked ill.
- HR only, no HRV, for 90 minutes after exercise.
- Weekly drift check (Kernel Landmarks test). On drift: that week is held out, offers pause for 7 days, and the next 7 days become the new baseline. Raised but calm still windows are seen by the drift check, so a lasting change can't keep Level 1 on forever.
- Weekly notes, never alerts: resting HR 3 bpm above the first month for 2 weeks; HRV (7-day average, 3 good nights needed) outside 0.5 times its 60-day spread.

### 5.5 Detector output (Team 1 Phase B day 2; `detector.py`)
- Output is "unexplained arousal" with a confidence from 0 to 1, never "panic". The confidence is a mapping of the score, not a probability.
- HRV is used as a change from the person's own baseline in either direction. HRV alone can't confirm Level 2 (weakest signal, disputed direction).
- A surge in a calm context (still and awake, or the first third of the night) is weighted up.
- A minute-level change-point check is reported with each decision but doesn't change the level yet.
- After a flagged episode, one optional tap: sudden fear, dizzy or short of air, stress, exercise, something else. Labels feed the per-person model later.

### 5.6 Actions
- At most one gentle offer a week by default (`action.max_gentle_offers_per_week`, disputed: some apps use one a day).
- With a panic disorder history: step-down pacer and silent Level 1 by default.

### 5.7 Two checks before a gentle offer (Team 3, Feasibility Report Dec 28; `two_checks.py`)
Proposed by Team 3 from Bennu's description of an adapting-window method; untested. The rolling part follows Cheng et al. 2019 (Tufts), the lagged median baseline follows Miller et al. 2020 (WHOOP).
- Gate first: heart rate raised against the baseline (z of at least 2) at rest and awake, for most of the last 5 minutes. Only then do the strict tests run, and at most once every 10 minutes while the gate stays open.
- Short check: the newest 5 minutes against the 5 minutes just before (did something just change?).
- Long check: the newest 5 minutes against this person's baseline for this time of day, using only windows older than 3 days. Flagged windows never enter the baseline.
- Both are one-sided rank tests on one heart-rate reading per minute (the minute's median), so overlapping windows don't count as separate evidence. Kernel Landmarks can be chosen for the long check, but with five readings it is much weaker than the rank test (see `tests/test_two_checks.py`).
- Significance level: offers allowed a week divided by tests run a week (at least 14 assumed), never looser than 0.05. With 5 against 5 readings the smallest possible p is 1/252, so if tests become frequent enough that alpha drops below that, the short check can never pass; the result says so.
- A Level 1 rise without both checks agreeing is logged only. If they agree later in the same episode, the offer is made then. Level 2 and every safety rule are unchanged (`two_check.apply_to_level2` is off).
- `two_check.enabled = False` gives the v0.2 behaviour.

### 5.8 Public-data harness (`src/closed_loop/harness/`, `tools/run_public_tests.py`)
See `docs/TESTING.md`. Loaders register by name (`loaders.LOADERS`); the long-wear ones (ADARP, nurse stress, BIG IDEAS, exam stress) are in `harness/datasets.py`. A recording with a known local clock that lasts 10 days or more replays as long-wear: real time of day, no baseline seed, and offers only once the model allows them.

### 5.9 Phase B day 3 model changes (Teams 1 and 3, Dec 29)

Team 1:
- **Settled check** (`escalation.py`): the person's "better" tap comes first, then heart rate must be trending toward their baseline (flat or falling over the last 5 minutes, and no higher than at the session start). It does not have to be back within 10 minutes. v0.2's rule (half the rise gone) stays selectable as `escalation.settle_rule = "fraction"`.
- **Watching the cue** (`recovery.py`, `CueMonitor`): relaxation raises anxiety in about 15-53% of people. If heart rate at rest climbs 8 bpm above its level at the cue's start and holds for a minute (after a first-minute grace), the cue stops and, by default, offers something else. If arousal is still flagged, the after-session check-in follows, so the emergency step still runs.
- **Pacer defaults** (`actions.py`): pulse about 20% below resting heart rate (`pulse_bpm`), 6 breaths a minute, never worded as deep breaths, 5 minutes.
- **Recovery log** (`recovery.py`, `RecoveryLog`): for 30 minutes after each cue, one row a minute (median heart rate, median ln RMSSD, commonest motion class), and taps at the cue's end and 10 minutes on. A tap is not sent while the after-session check-in is asking, so the person gets one question at a time. The log changes no decision.
- **Personalizing in three steps** (`personalize.py`): personal baseline from day one; after about 10 labelled events, a small logistic model learns which flagged rises were arousal for this person (sudden fear, dizzy or short of air, stress) and which were not (exercise, fine). The wearer is switched to it only when it beats the generic rules on their newest 30% of labels, held out. It can only hold back a gentle offer, never a safety message or Level 2. Panic weighting starts after 20 sudden-fear or dizzy labels. Optional: feature scaling learned from unlabelled wear.

Team 3:
- **Correlated readings** (`two_checks.py`): one-minute readings shrink to an effective count n(1-r)/(1+r) from their lag-1 autocorrelation, and the short check is a one-sided Welch t-test on those counts. "spaced" (one reading every 2 minutes) and v0.2's "every_minute" rank test are selectable.
- **Top 1% of the baseline**: the long check asks how many new readings sit above the baseline's 99th percentile; p is the binomial tail with a 1% chance each, shrunk for correlation. It needs at least 100 baseline readings in that time-of-day bin.

All numbers are placeholders for the teams (docs/PARAMETERS.md).

### 5.10 Phase B day 4: gate presets, labelling and the breathing cue (Teams 1, 2 and 3, Dec 30)

Everything here is the teams' modelled, untested numbers, kept in the config.

Team 3, gate presets (`presets.py`). The config defaults are still v0.2's gate, so a preset has to be chosen (`apply_preset`, or `--gate-preset` in the runner):
- **one_a_week**: heart rate at least 20 bpm and 3 SD above resting, held in 8 of the last 10 minutes, no steps for 15 minutes before, awake. Tuned so the start-up week has no gate openings. Team 3's estimate: about 1 unneeded offer a week, catching 10-20% of attacks.
- **one_a_day**: at least 12 bpm and 2 SD above resting, 4 of 5 minutes, no steps for 10 minutes before, awake. At most 7 openings in the start-up week. Estimate: about 7 a week, catching 25-35%.
- Both keep the always-on one-tap "start pacer" button. A wearer's start is marked `started_by: "wearer"` and never counted as an offer.
- New gate settings: `two_check.gate_min_rise_bpm` (above the resting HR from the baseline; the gate stays shut until there is one), `gate_window_s` (defaults to the short window), `gate_no_steps_before_s` ("steps" = the ACTIVE motion class).
- Presets can be loaded from a JSON file; a file preset with a built-in's name replaces it.

Team 1, labelling (`labels.py`):
- **One label format**: four choices (sudden fear, stress, body, not sure), the episode's time, the answer's time, and its source (after an episode, evening check, check-in, recovery, or automatic). Older keys are accepted and stored as their new choice; the raw answer is kept. Three skippable symptom questions (heart, breath, dizzy) follow a sudden-fear tap only.
- **Automatic labels**: a heart-rate surge at rest (z 2 or more for at least a minute) with movement in the 5 minutes before or during it is labelled "body"; one mostly in sleep is marked "sleep". By default these do not train the personal model or count toward the 10 labels (`labels.auto_labels_train`).
- **Evening check**: once a day after 8 PM, one prompt with a tap for each of the day's top 3 unexplained surges. It never vibrates and is not an offer, so it does not count toward the false-alarm limit. No surges, no prompt. If the answer rate falls by more than 10 points from one week to the next, it moves to every other day.
- **Progress** toward the 10 labels the personal model needs (`ClosedLoop.label_progress`), and an adjustable vibration strength sent with every tap and pacer (`ClosedLoop.set_vibration_strength`).

Team 2, breathing cue v0.1 (`action.pacer_mode = "ramp"`, lab only; the `BREATHING_CUE_V0_1` settings): an LRA motor through a DRV2605L, streamed for smooth ramps, at the wearer's strength. It starts about 30% below the current breathing rate (10 a minute if unknown), steps down 1 a minute to 6, never below 5.5. Equal inhale and exhale with no holds; vibration rises on the inhale and falls on the exhale, with a 300 ms gap at each turn; 5 minutes; tap to stop; stops if arousal rises. `ramp_schedule` gives the minute-by-minute plan.

Team 2 also asked to pause pulse scoring while the motor runs (`action.pause_pulse_scoring_during_cue`). It is off by default because the pause also hides heart rate from the stop-if-arousal-rises check; safety rules still see the pulse either way. This is an open question.

### 5.11 Pan-Tompkins inputs (Teams 1, 2 and 3, Dec 31; `adaptive.py`, `dsp/`)

Bennu asked the teams to study the Pan-Tompkins beat detector (Pan & Tompkins 1985) from every angle and see what it could fix. Their answer: it cannot fix the main problem (attacks are rare and varied, and about half show no heart-rate rise), but several of its ideas carry over. All are modelled and untested; every cut-off is a placeholder in the config.

Team 2, beats and signal quality:
- **Beat lockout** of 273 ms (`signal.beat_lockout_ms`): of two peaks closer than that, the taller one is kept.
- **Second-hump rejection**: a peak that comes soon after a beat (under 360 ms and under 0.7 of the usual gap) and is under half its height is the pulse's second hump, not a beat. The usual gap is measured from tall peaks only.
- **Second look** for missed beats in gaps over 166% of the usual one, at half the usual height, only when the motion sensor says still and the wrist is not trembling. Recovered beats count for heart rate, never for HRV or the grade.
- **Signal-to-noise** (pulse frequency and its first harmonic against the rest of the band) as a grade input: a 10 s part under `signal.grade_min_snr_db` is poor.
- Safety reads the raw peaks, so the lockout and hump rules cannot hide a fast rhythm.
- The plain Pan-Tompkins 5-15 Hz filter strips the wrist pulse, and motion cannot be filtered out, so the detector itself is not used on PPG. For a chest-strap ECG in the pilot, use NeuroKit, the UNSW detector or Pan-Tompkins++ (see TESTING).
- **Hardware**: the MAX30102 in the low-cost parts list has red and infrared LEDs only; the MAX30101 adds green, which most wrist devices use for heart rate. Switching is bennu's call.

Team 1, per-person levels (`adaptive.TwoLevels`):
- **Two running levels** per person, in bpm above resting: ordinary surges (the wearer's "body" labels) and confirmed episodes ("sudden fear" and "stress"). Each moves 1/8 toward each new label's rise. The gate's bpm floor sits `adaptive.position` of the way from the first to the second (0.5 in the weekly preset, 0.25 in the daily one). It replaces the preset's floor only after 5 confirmed episodes, never drops under 8 bpm or 2 SD of the stable baseline's heart-rate spread, and never rises over 40 bpm.
- **Only the wearer's own labels move the levels** (Team 3): never the gate's own calls, automatic labels or "not sure".
- **Flagged surges never feed the resting baseline** (`baseline.exclude_flagged_surges`). They still go to the drift check, or a lasting shift, which keeps a surge open, could never be seen.
- **Searchback**: when the wearer reports sudden fear and no offer came in the 30 minutes before, the biggest heart-rate rise in those 30 minutes is kept as that label's example (`Label.searchback`).
- **Same-episode lockout**: after an offer, no new offer for 30 minutes (`action.offer_lockout_s`).
- **Beat gaps** outside 92-116% of the running average of the last 8 regular gaps are irregular (`quality.rr_band`). They are dropped before HRV (`quality.hrv_drop_rr_irregular`). Safety can use the same band (`safety.irregular_measure = "rr_band"`) but keeps the day-2 neighbour test by default, because on clean synthetic data the band flags about a third of gaps at 130 bpm.

Team 3, the gate in use:
- The weekly preset is the only live one. It runs the daily preset silently (`labels.shadow_gate_preset`): a silent opening adds a possible episode to the evening check, or marks the surge it overlaps, and these come first in the evening list.
- **Look-back**: when the wearer taps the pacer, reports an episode or answers a check-in, the model looks back up to 60 minutes at a lower threshold (z 1) for where the rise began, and stores it as the label's `onset_t` (and in the pacer action's `onset_t`).
- **Per-person report** (`ClosedLoop.hr_gate_report`): of the wearer's confirmed episodes, how many had a gate (live or silent) open from 10 minutes before to the label. After 5, it says whether the heart-rate gate works for that person.
- Team 3's rise-slope rule and two-signal agreement were built on day 5 (5.12).

### 5.12 Phase B day 5: pulse quality, shape rules and label rules (Teams 1, 2 and 3, Dec 31)

All modelled and untested on real data; every number is a placeholder in the config (docs/PARAMETERS.md).

Team 2, pulse quality (`dsp/pulse_quality.py`, sensing doc sec 16), where the day 4 signal-to-noise check failed on motion:
- Each 10 s part gets one **quality record**: grade, whether the two heart-rate estimates agree, motion level, the step that set the grade, and pulse likeness.
- The steps, in order: too few beats; the beat rhythm locked to the arm rhythm (accelerometer, only when not still); beat-interval heart rate against spectral heart rate (agree within the larger of 8 bpm and 10%); **likeness** of each pulse to a two-pass template of this person's recent still, good pulses (poor under 0.80, good at 0.92 or more, after Moscato 2022). The accelerometer is context, never the grade on its own.
- A **minute agrees** when at least 5 of its 6 parts pass; fewer is unknown, never disagreement (Team 3 14.3).
- The records are written for every window (`pulse_quality.enabled`) but set the grade only when `pulse_quality.use_for_grade` is on, after the public-data comparison.

Team 3, shape rules (`shape_rules.py`, Team 3 doc sec 14). Both run only after the gate has opened and the two checks have passed, never touch the safety path, and are off by default:
- **Rise-slope** (14.2): the pre-level is the median of 10 minutes ending 40 minutes before the held window (Team 3's fix of Dec 31; the first 15 minutes read long ramps as fast). The gap must be at least the 40-minute per-person cap, and the model refuses a setting that breaks this. Rise time is from 20% to 70% of the rise. A **drift guard** sends the opening to the evening list when the 2 h ending where the pre-level starts sat over 6 bpm above resting; that window never contains the ramp, and with under 60 good minutes it has no vote. A pre-level with under 6 good minutes takes the slow-rise path below. With the 10-minute held window the look-back is about 3 h. A rise of 10 minutes or less, or a **late jump** (the last 3 minutes carry half the rise or more), keeps the normal rules. A slower rise gets a live offer only if every held minute clears the gate by 5 bpm more; otherwise it goes to the evening list. After 3 days with a confirmed episode, the limit becomes 1.5 times the person's slowest confirmed rise, capped at 40 minutes. Rise times of confirmed episodes and near-misses are logged for the pilot.
- **Two signals** (14.1): Part A needs 80% of held minutes to agree (Team 2's minute); otherwise the opening is unknown and gets no offer. Part B (skin conductance) is off, or a veto or a requirement; missing or poor skin conductance never blocks.
- Precedence: unknown, then evening list, then live. An opening sent to the evening list joins the evening check as a possible episode.

Team 1, labels (Team 1 review, day 5 Inputs, settled by Team 3 14.5):
- Five choices in a fixed order: "Panic or sudden fear", "Stress or worry", "Something physical", "Nothing I noticed", "Don't remember". Old "not sure" answers become "don't remember".
- The **evening check** shows at most 3 moments, one screen each, with only a time and a length: never a heart rate, a score, a guess or where the moment came from, so near-misses look exactly like offered moments. No prompt when nothing is listed.
- The **live tap** asks "When did it start?" first. The wearer's start time is matched against the rises of the last 30 minutes; when two rises fit, the label is kept as a record only. A panic tap offers the pacer at once and leaves the three symptom questions (fast build-up, which of 13 symptoms, strength 0-10) to the evening. Chest pain, trouble breathing or choking tapped shows the 9-1-1 line.
- Each label records its category, live tap or evening, hours of delay, the wearer's start time, the symptom answers, a low-confidence flag (under 1 s a screen) and an episode id (a live tap and an evening moment within 30 minutes are one episode).
- **Which labels move the levels** (`adaptive.LevelRules`): the episode level moves only on a full-symptom panic label (fast build-up and at least 4 symptoms); limited-symptom answers are kept but move nothing. The ordinary level learns from "something physical" and "nothing I noticed" only once their day closes with no panic label. "Stress or worry" and "don't remember" move nothing. A live tap moves a level 1/8, an evening answer 1/16; answers over 36 h late, low-confidence ones, repeats of the same episode and two-candidate matches move nothing; each level moves at most once a day. The per-person threshold and report count days with a confirmed episode, not episodes.

The shape round (`harness/shape_round.py`, T11) replays each preset with the rules off, on and on with the veto, and scores Team 3's pass marks R1-R6, catch rate by onset type and 4-of-6 against 5-of-6 minutes (docs/TESTING.md).

### 5.13 Phase B day 6: cross-team review of PR 8 (Teams 1, 2 and 3, Jan 1)

All still untested on real data; every number is a placeholder in the config (docs/PARAMETERS.md).
- **Team 3, rule fixes (doc sec 15):** rise time now starts at the last minute at or below 20% of the rise (M1); the drift guard uses the median (M2); Part A counts a missing minute as not agreeing (M3); Part B compares the held window with the pre-level stretch and uses still minutes only (M4); the late jump compares 2-minute medians (M5); a rise under 5 bpm is a plateau and takes the slow-rise path; the per-person limit never goes below 10 minutes.
- **Team 2, quality-check fixes (sensing doc sec 17.1):** no good grade before a template is learned from still beats; moving parts are fair at most; good needs the two heart-rate estimates within 5 bpm; a contact and clipping check; the accelerometer's strongest rhythm is recorded for every part.
- **Team 1, wording and labels:** fainting added to the symptoms that show the 9-1-1 line, the safety line reworded, label merging, the breathing offer after a live tap, and a full-symptom episode that built up slowly now counts as confirmed (its weight is still open between Teams 1 and 3).
- **Emergency step:** rebuilt as section 5.3 describes.
- **Test round 1** (`harness/round1.py`, `tools/run_round1.py`): split, tune, freeze, test once, with Team 3's injected-rise grid (M8), step check (M9) and their procedure for an R3 that can't be judged (15.8) (docs/TESTING.md).

### 5.14 Phase B day 7: cross-team review of PR 9 (Teams 1, 2 and 3, Jan 2)

All still untested on real data; every new number is a needs-review setting (docs/PARAMETERS.md).
- **Emergency step (Team 1 and Team 2):** section 5.3 as rewritten: only a touch, a prompted double twist or steady walking counts as an answer; asleep only after 5 minutes of stillness with the hard signs still on; the fast-fall sign needs to end 10 bpm below resting with both estimates agreeing for 30 s; 988 only in the US and Canada.
- **Rise points (Team 3 16.2 N1):** both rise points are read on a 3-minute running median, so noisy minutes no longer make a slow rise read fast.
- **Quality check (Team 2 17.3):** before a template is learned, a part that isn't still is poor; the template needs 60 beats from 3 separate still parts, each counted once; the usual pulse size is a 24 h median of still, good parts, with a 25% floor. A report compares each quality step with the chest ECG (`harness/quality_ecg.py`); it changes no grade.
- **Round 1 (Team 3 16.2 to 16.4):** R1 on the lab people and per 16 waking hours on long wear, the fallback rules for an R3 that can't be judged, M8 relative to each person's floor with a slow mark, M9 needing only an hour of quiet minutes, coverage beside R7, and the Stress-Predict and hyperventilation label lines (docs/TESTING.md).

## 6. What is not in this draft

- No real data in the repo. The harness loads public datasets that you download yourself.
- No trained weights, no tuned thresholds. No learned model until it passes on a second device (Team 2).
- No Brockmeier waveform variant yet: the paper file hasn't been shared, and Team 3 keeps it only if it beats an open-source detector (T1).
- No firmware, phone app or radio code. Actions are returned as commands for an app to carry out, including the emergency commands.
- No claim of accuracy. A public-data pass means ready for the pilot, not that the device detects panic.

## 7. Open questions

See `docs/OPEN_QUESTIONS.md`.

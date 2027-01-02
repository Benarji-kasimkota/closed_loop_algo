# Open questions for the research teams

Updated Dec 26 after the Day 2 cross-team review. Answered questions are marked, with the answer.

The developer team needs these answered before v0.2. Each question names the config field it would change.

## Team 1 (Psychology)

1. Level 2 now needs the heart-rate surge plus any one of RMSSD drop, faster breathing or higher skin conductance. Is "any one" right, or should it be two of three? (`detector.l2_corroborate_z`, detector logic)
2. Is a 25 bpm rise above what movement explains, reached within 2 minutes and held for 60 s, a fair shape for a panic surge? What onset profile should we use? (`detector.l2_hr_rise_bpm`, `l2_onset_s`, `l2_sustain_s`)
3. ~~Should Level 1 be silent logging by default?~~ Answered Day 2: let the wearer choose at setup; silent by default for people with a panic disorder history. Not yet in code. (`action.level1_silent`)
4. ~~Step-down pacer or straight to 6 a minute?~~ Answered Day 2: step down by default, cue "slow and gentle". Not yet the default in code. (`action.pacer_mode`)
5. Please review the wording of every wearer message in `src/closed_loop/messages.py`.

## Team 2 (Sensing and touch therapy)

1. ~~Can the device sample PPG at 128 Hz?~~ Answered Day 2: not needed; 64 Hz with interpolation is enough, 128 Hz optional. The accelerometer must run at 25 Hz or more. (`signal.ppg_fs`)
2. Are the still / active accelerometer cut-offs (0.02 g and 0.10 g spread per 5 s) sensible for the wrist you have in mind? (`signal.motion_still_sd_g`, `motion_active_sd_g`)
3. Is PPG-derived breathing rate good enough on a still wrist, or does the device need another breathing source?
4. Skin temperature is used only as heat context. Is a 2 z rise in skin temperature with sweating the right heat test? (`detector.heat_skin_temp_z`)

## Team 3 (Algorithm)

1. ~~Level 2 no longer requires an RMSSD drop.~~ Agreed Day 2 by Teams 1 and 3.
2. The Kernel Landmarks drift check uses a permutation p-value of 0.01 with 200 permutations and up to 64 landmarks. Are those settings right for weekly heart data? (`baseline.drift_alpha`, `drift.py`)
3. Beat-shape template: now scaled to each beat (DESIGN.md section 4). Please check the window shares (a quarter before the peak, half after) on real PPG. (`signal.waveform_window_pre_frac`, `waveform_window_post_frac`)
4. Is 7 days enough before alerts, with the 28-day baseline filling in after? (`baseline.min_days_before_alerts`)

## Principal investigator

1. Is a 28-day baseline the right reading of "about one month of routine"?
2. The repository is public. Should it stay public while the work is a draft?
3. When you share your own algorithm and the Brockmeier recurrent-waveforms paper, the developer team will compare them with this draft.

## Clinician (through Team 1)

Every safety number is a guess and needs a clinician's review before any use with people (`safety.*`). After Day 2, three need a ruling first:

1. Whether a first-ever episode with no other red flag needs emergency care or a prompt medical check (`safety.first_episode_alone`, kept at emergency for now).
2. The 120 bpm for 10 minutes line that Team 3 added beside the 150 bpm ceiling (not yet in code).
3. The 10% irregular-beat cut-off (`safety.irregular_beat_frac`).

Also to review: the 10-minute not-settling rule and the 30-minute firmer step, the red-flag question list, and the four-week load rule.


## v0.2 questions (Dec 28)

### For the PI (bennu)
1. Gentle offers: one a week (Team 3's limit, the current default) or one a day (Sense2Stop)? (`action.max_gentle_offers_per_week`)
2. Automatic emergency call: stays off (`escalation.auto_call = False`) until a lawyer checks the Illinois automatic-dialer rule and a clinician reviews the hard signs. Who should we ask?
3. Trusted contact: the model only messages a contact the wearer agreed to at setup (`UserProfile.trusted_contact_consented`). Does the contact also need to agree?
4. The repository is still public.

### For Team 1 (Psychology)
1. Settled = says better and HR at least half way back to baseline (`escalation.settle_toward_baseline_frac`). Is half right?
2. After two missed prompts the watch keeps prompting every minute with no end. Should it stop after some time, and what then?
3. HRV alone can no longer confirm Level 2 (`detector.l2_hrv_alone_corroborates`). Agree?
4. Calm-context weight 1.2 and the first third of the night are placeholders (`detector.calm_context_weight`, `early_night_share`).
5. Please review the new wording: check-in prompts, second session, contact messages, countdown, label tap.

### For Team 2 (Sensing)
1. Trembling band: Team 2 says 3 to 8 Hz, Team 3 said 4 to 12 Hz. The code uses 3 to 8 (`signal.tremor_band_hz`).
2. The motion gate now uses the spread of the whole acceleration vector. The 0.02 g and 0.10 g cut-offs came from magnitude spread; please recheck them on a real wrist.
3. Rhythm lock tolerance of 6 bpm against the arm rhythm and its double (`signal.rhythm_lock_tol_bpm`).
4. Empatica E4 BVP polarity: the harness uses the signal as stored and expects pulse peaks upward. Please confirm for WESAD and PPG-DaLiA.

### For Team 3 (Algorithm)
1. Raised-but-calm still windows now feed the weekly drift check and the relearn, so a lasting change can be seen. Is that acceptable, given it could also learn a slow-building episode as normal?
2. The 120-for-10-minutes rule counts when 90% of rated windows are at or above 120 (`safety.sustained_share_above`), so one noisy reading doesn't cancel it.
3. Sudden-jump numbers (40 bpm within 60 s to at least 130, beat spread under 4%) are developer placeholders.
4. The harness seeds each person's baseline from their own rest segment, because public recordings last hours, not weeks. Is that an acceptable shortcut for T4, or should T4 run only on the multi-day nurses' data?
5. The ECG reference for T1 is a plain Pan-Tompkins-style detector written by the developers. Should we use NeuroKit2 or annotated beats instead?


## Two-check questions (Dec 28, follow-up to v0.2)

### For the PI (bennu)
1. The check's alpha uses `two_check.offers_per_week_for_alpha` (1 a week now). It should match your choice of one gentle offer a week or one a day.
2. If you can find the paper, figure or talk where you saw the adapting-window method and its 95%, Team 3 can check this version against it.

### For Team 3 (Algorithm)
1. Gate: heart rate z of at least 2 at rest for 80% of the last 5 minutes (`two_check.gate_hr_z`, `gate_share`, `short_window_s`). These are developer guesses.
2. Baseline lag of 3 days (`two_check.baseline_lag_days`). Miller et al. 2020 used nights 7 to 21 back. Which do you want?
3. Kernel Landmarks with 5 minute readings could not confirm a 16 bpm rise at alpha 0.05 in our synthetic test, while the rank test could. Keep the rank test as default?
4. The short check's smallest possible p with 5 against 5 readings is 1/252. If the gate fires more than about 250 times a week per allowed offer, the short check can never pass. Is a longer short window acceptable?
5. Level 2 still starts the pacer without the two checks (`two_check.apply_to_level2`). Should the checks hold Level 2 back too?
6. The public datasets give roughly 70 waking hours in total (WESAD and PPG-DaLiA), well short of the 336 hours needed to show under 1 unneeded offer a week. Which longer non-panic recordings should we add?

### For Team 1 (Psychology)
1. Requiring a new rise held for 5 minutes delays every gentle offer by at least 5 minutes, and attacks often peak within 10. Is that delay acceptable for a gentle offer?
2. The gate ignores sleep. Should early-night surges (first third of the night) also be tested?

## Long-wear dataset questions (Dec 29)

### For Team 2 (Sensing)
1. ADARP's zip layout couldn't be checked from here. The loader looks for E4 files at any depth under each person's folder; the first real run will say what it found.
2. BIG IDEAS doesn't state a time zone, and its dates are shifted. The loader uses the files' own wall clock for time of day. Is that right?
3. Sleep is guessed from stillness between 10 PM and 8 AM (3 h or more), because none of these datasets labels sleep. Is there a better rule, or a dataset with sleep labels?
4. ADARP button presses mark the 30 minutes before each press as stress. Is 30 minutes the right span?

### For Team 3 (Algorithm)
1. The proof needs at least 10 people with no one over a fifth of the hours. The fifth is a developer placeholder: what share do you want?
2. Hours inside marked stress events are left out of the proof, and offers within an hour of one are reported separately but still counted as unneeded. Is that the split you want?

### For the PI (bennu)
1. All four datasets come from one wristband model (Empatica E4) and unusual groups, so a pass on them is a first check, not proof for everyday wearers.
2. The nurse dataset shows no licence. The loader reads it from your own download only; no copies go in the repo.

## Day 3 model questions (Dec 29)

### For Team 1 (Psychology)
1. Cue monitor: 8 bpm above the cue's start, held for 1 minute, after a 1-minute grace. Team 1 also found people feel calmer before heart rate drops, so heart rate may lag. Is heart rate the right signal, or should EDA or a tap decide?
2. "Switch" offers naming a few things they can see. Is that the right alternative, or should the cue simply stop?
3. Settled: is "flat or falling over 5 minutes and no higher than at the start" the trend you meant?
4. Personal model: "something else" labels are left out as unclear. Should they count as not arousal?
5. When is "later" for panic weighting? The draft uses 20 sudden-fear or dizzy labels.

### For Team 3 (Algorithm)
1. The effective-count correction estimates r from 10 readings, which is noisy; r is clipped to 0-0.95. Would you rather estimate r once per person from their baseline?
2. The top-1% long check needs at least 100 baseline readings per time-of-day bin. Is a smaller bin count acceptable early on, or should it fall back to the rank test?
3. Do the new defaults (autocorrelation and top 1%) change your estimate of 2-50 unneeded offers a waking week? The public-data run on bennu's laptop will give counts.

## Day 4 questions (Dec 30)

### For Team 1 (Psychology)
1. Wording: your day 4 list says "panic or fear", but your earlier rule kept "panic" out of what the wearer reads. The draft shows "A sudden wave of fear" and stores it as sudden_fear. Which wording do you want?
2. Should automatic "body" labels train the personal model or count toward the 10? The draft says no for both.
3. "Answers drop by more than about 10%" is read as 10 percentage points, week on week, once a week has at least 3 evening checks. Did you mean that, or 10% of the earlier rate?
4. An evening check with no unexplained surges sends nothing. Should it still send a short "anything today?" tap?

### For Team 2 (Sensing and touch therapy)
1. Pausing pulse scoring while the motor runs also hides heart rate from the cue monitor, so "stop if arousal rises" cannot see a rise. The pause is off by default and on in the cue preset. Should the monitor use EDA or a tap while the motor runs, or should the motor pause briefly for a pulse reading?
2. The 60-minute window counts from the edges of each marked event. Should a flagged-but-rejected event block the 60 minutes around it too? The draft says yes.

### For Team 3 (Algorithm)
1. "Start-up week" is read as the first 7 days once offers are possible (after the 7-day baseline), since the gate cannot open before that. Did you mean the wearer's first week instead?
2. "Steps" is read as the ACTIVE motion class. Should light movement count too?
3. A missed episode is one with no offer or model pacer start from its start to 10 minutes after it. Is that the window you want?
4. Should one preset become the default once bennu chooses, or stay opt-in?

## Pan-Tompkins questions (Dec 31)

### For Team 1 (Psychology)
1. On clean synthetic data the 92-116% band marks about 8-9% of beat gaps irregular at 60-90 bpm and about a third at 130 bpm, mostly breathing-related changes. Dropping them before HRV may bias RMSSD downward, since breathing is part of what RMSSD measures. Keep the drop, widen the band, or drop only gaps that fail both the band and the neighbour test?
2. For the same reason safety keeps the neighbour test by default. Should the band replace it after the pilot?
3. Which labels count as "ordinary surges" for the lower level? The draft uses the wearer's "body" labels only. Should "not sure" count?
4. The threshold sits halfway (weekly) or a quarter of the way (daily) from ordinary to episode level. Pan-Tompkins used a quarter. Which do you want per preset?
5. Searchback keeps the biggest rise in the 30 minutes before a report. Should it also need the rise to be above some floor, so a calm 30 minutes keeps nothing?

### For Team 2 (Sensing and touch therapy)
1. Signal-to-noise does not separate motion from stillness on synthetic data: arm swing scores 12-16 dB and running 6-7 dB against 3-5.5 dB for still windows, because the pulse estimate locks onto the arm rhythm. The threshold is a permissive -3 dB placeholder. Should it be tuned on PPG-DaLiA, or measured against the motion sensor's rhythm instead of the pulse?
2. Second look found no beats in any synthetic still window. Is it worth keeping before the real-data run shows how often wrist beats are missed?

### For Team 3 (Algorithm)
1. A silent opening that overlaps an unexplained surge within 10 minutes marks that surge rather than adding a new one. Is that the merge you want?
2. "Gate opened" for the per-person report means a live or silent opening from 10 minutes before the label to the label. Is that window right?
3. The rise-slope rule and two-signal agreement are left for replay testing. Which should come first?

## Day 5 questions (Dec 31)

### For Team 1 (Psychology)
1. The first choice now says "Panic or sudden fear", as your day 5 wording asks. Day 4's test said no label should name panic. The new test only checks that no heart rate, score or guess reaches the wearer. Please confirm the change.
2. Passive context (rises after steps) counting toward the ordinary level: your day 5 Inputs count it, but Team 3 said on Dec 31 that only the wearer's labels move the levels. It is off (`adaptive.ordinary_from_auto`). Which do you want?
3. "Nothing I noticed" now teaches the ordinary level once its day closes with no panic label. Is that what you meant, or should only "something physical" count?
4. A day's ordinary answers wait 36 h before they count, so a late panic answer can still cancel them. Is 36 h right?

### For Team 2 (Sensing and touch therapy)
1. The quality records are written but do not set the grade until the PPG-DaLiA and WESAD comparison (each step alone, the accelerometer alone, the old SNR check). The comparison against the chest ECG is now built as a report in round 1's test stage (Jan 2, `harness/quality_ecg.py`); it changes no grade. Still for Team 2: once the counts are in, which steps should set the grade?
2. On synthetic arm swing, at least half the parts are graded poor. Synthetic motion is simple; real wrist motion will be harder.

### For Team 3 (Algorithm)
1. **Pre-level gap.** Answered by Team 3 (sec 14.2, Dec 31): the gap is now 40 minutes, at least the per-person cap, and the shape round reports 15 and 40 minutes side by side.
2. **Drift guard window.** Answered by Team 3 (sec 14.2, Dec 31): the 2 h window now ends where the pre-level starts, has no vote with under 60 good minutes, and a pre-level with under 6 good minutes takes the slow-rise path instead of blocking. In the shape round's injected rises the stretch has no 2 h of history before the pre-level, so the drift guard has no vote there.
3. **Per-person limit** is taken literally: 1.5 times the slowest confirmed rise after 3 days, capped at 40 minutes, with no floor, so a person whose episodes all rose in 3 minutes gets a 4.5 min limit. Is a floor (for example the 10 min default) wanted?
4. With the base 5 min held window (the presets use 10), a 3 min late jump is more than half the window, so it is sometimes read as a slow rise. Should the late-jump test use the minutes before the jump instead of the held median?

## Day 6 (Jan 1)

### Answers recorded (Team 1)
- Keep "Panic or sudden fear" as the first choice.
- "Nothing I noticed" teaches the ordinary level once its day closes with no panic label.
- 36 h before a day's ordinary answers count is right.
- Automatic labels never move the levels (`adaptive.ordinary_from_auto` stays off).
- Still open between Team 1 and Team 3: the weight of a "slow building" answer (`slow_building_weight`).

### For bennu and the clinicians (emergency step)
1. Automatic 9-1-1 call against a call-back from a monitoring centre. Auto call is off until the pilot.
2. 988 is US only; what to offer outside the US.
3. The hard-sign numbers (150 bpm, under 40 or 20 below resting, pulse lost, a 30 bpm fall in 2 min) are placeholders for a cardiologist to set.

### For Team 1 (Psychology)
1. The WESAD anxiety score reverses items 1, 4 and 6 (at ease, relaxed, pleasant). Is that the right item order?

### For Team 3 (Algorithm)
1. **R3 with too few stress tasks.** Answered by Team 3 (sec 15.8, Jan 1): `--allow-unjudged-r3` now follows their procedure (docs/TESTING.md).
2. **M8 and M9.** Built: the injected-rise grid runs in tuning under the flag and again on the frozen settings; the step check runs on the frozen settings.
3. ~~Which gate preset should round 1 replay with?~~ Answered (Team 3 15.9, Jan 1): both, as two separate runs with their own tuning and frozen settings; R1 on the daily run, R2 on the weekly run, the rest side by side with no recommendation. Built.
4. ~~Should the 40-minute climbs use a longer stretch?~~ Answered (Team 3 15.9, Jan 1): yes, the whole ramp, the held window and 10 quiet minutes before the ramp (about 80 minutes), never cut; scored with the usual slow-rise mark and reported as "longer than the rule's window". Built.

## Day 7 (Jan 2)

### For bennu and the clinicians
1. The fast-fall sign (30 bpm in 2 min, ending 10 bpm below resting, 30 s of agreement, awake) and the other hard-sign numbers are placeholders for a cardiologist.
2. The twist (two to four turns of 60 degrees within 3 s, steady 1 s before and after) is a proposal until bench-tested with volunteers.

### For Team 2 (Sensing and touch therapy)
1. **Clipping** is read from each part's own highest and lowest samples, not the sensor's limits. Once the board is chosen, should it use the sensor's full-scale values (17.3 item 5)?
2. **Motion levels** are fixed numbers with no per-person quiet level, and the rhythm-lock share rule is still to tune on PPG-DaLiA (17.1, still open).
3. **Twist details not built:** the twist starting at least 0.3 s after the prompt, most of the turning being about the forearm, and no further turn over 15 degrees afterwards. The built rule is stricter on the last (roll range within 10 degrees for 1 s). Build them, or leave them to the bench test?
4. **"Separate" still parts** is read as three different 10 s parts. If it should mean three stretches with other parts between them, it needs a setting.
5. **Long-wear openings by motion class.** Lunch is split by motion grade; long-wear openings are not yet. Wanted for round 1?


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

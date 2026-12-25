# Open questions for the research teams

The developer team needs these answered before v0.2. Each question names the config field it would change.

## Team 1 (Psychology)

1. Level 2 now needs the heart-rate surge plus any one of RMSSD drop, faster breathing or higher skin conductance. Is "any one" right, or should it be two of three? (`detector.l2_corroborate_z`, detector logic)
2. Is a 25 bpm rise above what movement explains, reached within 2 minutes and held for 60 s, a fair shape for a panic surge? What onset profile should we use? (`detector.l2_hr_rise_bpm`, `l2_onset_s`, `l2_sustain_s`)
3. Should Level 1 be silent logging by default, since alerts can raise anxiety (Ehlers 1988)? (`action.level1_silent`)
4. Should the pacer start near the wearer's current breathing and step down, or go straight to 6 a minute? (`action.pacer_mode`)
5. Please review the wording of every wearer message in `src/closed_loop/messages.py`.

## Team 2 (Sensing and touch therapy)

1. Can the device sample PPG at 128 Hz? 64 Hz gives 15.6 ms beat steps, which is coarse for RMSSD. (`signal.ppg_fs`)
2. Are the still / active accelerometer cut-offs (0.02 g and 0.10 g spread per 5 s) sensible for the wrist you have in mind? (`signal.motion_still_sd_g`, `motion_active_sd_g`)
3. Is PPG-derived breathing rate good enough on a still wrist, or does the device need another breathing source?
4. Skin temperature is used only as heat context. Is a 2 z rise in skin temperature with sweating the right heat test? (`detector.heat_skin_temp_z`)

## Team 3 (Algorithm)

1. Please review the change from your draft: Level 2 no longer requires z(ln RMSSD) of at least 3 (reason in `docs/DESIGN.md`, section "Detector levels").
2. The Kernel Landmarks drift check uses a permutation p-value of 0.01 with 200 permutations and up to 64 landmarks. Are those settings right for weekly heart data? (`baseline.drift_alpha`, `drift.py`)
3. Beat-shape template: two atoms of 0.75 s learned from the first calm windows. Enough? (`signal.waveform_atoms`, `waveform_atom_s`)
4. Is 7 days enough before alerts, with the 28-day baseline filling in after? (`baseline.min_days_before_alerts`)

## Principal investigator

1. Is a 28-day baseline the right reading of "about one month of routine"?
2. The repository is public. Should it stay public while the work is a draft?
3. When you share your own algorithm and the Brockmeier recurrent-waveforms paper, the developer team will compare them with this draft.

## Clinician (through Team 1)

Every safety number is Team 3's own guess and needs a clinician's review before any use with people: the 150 bpm ceiling, the 10-minute not-settling rule, the 10% irregular beats over 2 minutes, the red-flag question list, and the four-week load rule (`safety.*`).

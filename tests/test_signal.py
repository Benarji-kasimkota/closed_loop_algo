import numpy as np

from closed_loop.config import Config
from closed_loop.dsp import motion, quality
from closed_loop.dsp.filters import bandpass
from closed_loop.dsp.ppg_peaks import detect_peaks, peak_times
from closed_loop.dsp.respiration import breathing_rate
from closed_loop.dsp.waveforms import WaveformModel
from closed_loop.features import extract
from closed_loop.records import MotionClass
from synthetic import PPG_FS, beat_times, ppg_from_beats, pulse_shape, raw_window

CFG = Config()


def _match(true_t, found_t, tol=0.08):
    hits = sum(np.any(np.abs(found_t - t) < tol) for t in true_t)
    return hits / len(true_t), len(found_t)


def test_elgendi_finds_beats_on_clean_ppg():
    rng = np.random.default_rng(0)
    beats = beat_times(60, 70, rng=rng)
    x = bandpass(ppg_from_beats(60, beats, rng=rng), PPG_FS, *CFG.signal.ppg_band_hz)
    peaks = detect_peaks(x, PPG_FS, CFG.signal)
    found = peak_times(x, peaks, PPG_FS) - 0.2  # template systolic peak is 0.2 s after beat onset
    sens, n_found = _match(beats[1:-1], found)
    assert sens >= 0.98
    assert abs(n_found - len(beats)) <= 2


def test_heart_rate_estimate_close_to_truth():
    for hr in (55, 75, 110):
        f = extract(raw_window(60.0, hr=hr, seed=hr), CFG)
        assert f.hr is not None and abs(f.hr - hr) < 3, (hr, f.hr)
        assert f.hrv_ok


def test_rmssd_tracks_injected_variability():
    low = extract(raw_window(60.0, hr=70, rmssd_ms=15, seed=1), CFG).ln_rmssd
    high = extract(raw_window(60.0, hr=70, rmssd_ms=70, seed=1), CFG).ln_rmssd
    assert high > low


def test_motion_gate_classes():
    assert motion.classify(raw_window(60.0, motion="still").acc, CFG.signal)[0] == MotionClass.STILL
    assert motion.classify(raw_window(60.0, motion="run").acc, CFG.signal)[0] == MotionClass.ACTIVE
    assert motion.is_rhythmic(raw_window(60.0, motion="run").acc, CFG.signal)


def test_active_window_gives_no_hrv():
    f = extract(raw_window(60.0, hr=140, motion="run"), CFG)
    assert f.motion == MotionClass.ACTIVE
    assert f.ln_rmssd is None and not f.hrv_ok


def test_irregular_beats_are_counted_not_hidden():
    regular = extract(raw_window(60.0, hr=70, seed=4), CFG)
    irregular = extract(raw_window(60.0, hr=70, irregular_frac=0.3, seed=4), CFG)
    assert irregular.irregular_frac > regular.irregular_frac
    assert irregular.irregular_frac > CFG.safety.irregular_beat_frac


def test_quality_rejects_impossible_intervals():
    times = np.array([0, 0.8, 1.6, 1.7, 2.5, 3.3, 4.1, 4.9, 5.7])
    bq = quality.assess(times, CFG.quality)
    assert not bq.accepted[2]  # 100 ms interval


def test_waveform_model_learns_the_pulse_and_scores_beats():
    rng = np.random.default_rng(5)
    beats = beat_times(60, 70, rng=rng)
    x = bandpass(ppg_from_beats(60, beats, rng=rng), PPG_FS, *CFG.signal.ppg_band_hz)
    peaks = detect_peaks(x, PPG_FS, CFG.signal)
    model = WaveformModel(atom_len=48, n_atoms=2).fit(x, peaks)
    dec = model.decompose(x)
    assert dec.explained > 0.8
    corr = model.shape_correlation(x, peaks)
    assert np.median(corr) > 0.9
    noisy = x + np.random.default_rng(6).normal(0, 0.5, len(x))
    corr_noisy = model.shape_correlation(noisy, peaks)
    assert np.median(corr_noisy) < np.median(corr)


def test_breathing_rate_from_ppg_at_rest():
    for br in (8, 15):
        rng = np.random.default_rng(br)
        beats = beat_times(60, 65, rmssd_ms=10, breath_bpm=br, rsa_ms=60, rng=rng)
        x = bandpass(ppg_from_beats(60, beats, breath_bpm=br, rng=rng), PPG_FS, *CFG.signal.ppg_band_hz)
        peaks = detect_peaks(x, PPG_FS, CFG.signal)
        t = peak_times(x, peaks, PPG_FS)
        bq = quality.assess(t, CFG.quality)
        est = breathing_rate(t, x[peaks], bq.accepted)
        assert est is not None and abs(est - br) <= 2.5, (br, est)


def test_raw_windows_flow_through_the_whole_pipeline():
    from closed_loop import ClosedLoop
    from synthetic import raw_window

    loop = ClosedLoop()
    for i in range(6):
        loop.process(raw_window(60.0 + 10 * i, seed=i))
    f = loop._last_features
    assert abs(f.hr - 65.0) < 4
    assert f.hrv_ok and f.motion.name == "STILL"
    assert loop.template is not None  # beat-shape template learned from the first calm window
    run = loop.process(raw_window(200.0, hr=150, motion="run", seed=9))
    assert not run.scored


def test_beat_template_follows_heart_rate():
    """Team 2 Day 2: a fixed 0.75 s template overlaps the next beat above 80 bpm."""
    from closed_loop import ClosedLoop
    from closed_loop.dsp.filters import bandpass
    from closed_loop.dsp.ppg_peaks import detect_peaks
    from synthetic import raw_window

    cfg = Config()
    loop = ClosedLoop(cfg)
    loop.process(raw_window(60.0, hr=60, seed=1))
    tpl = loop.template
    assert tpl is not None and tpl.window_post_frac == cfg.signal.waveform_window_post_frac
    for hr in (60, 100, 140, 170):
        w = raw_window(60.0, hr=hr, seed=2)
        x = bandpass(w.ppg, cfg.signal.ppg_fs, *cfg.signal.ppg_band_hz)
        corr = tpl.shape_correlation(x, detect_peaks(x, cfg.signal.ppg_fs, cfg.signal))
        assert np.mean(corr >= cfg.quality.template_min_corr) >= 0.9, (hr, np.median(corr))


def test_scaled_template_still_rejects_a_wrong_shape():
    from closed_loop import ClosedLoop
    from synthetic import raw_window

    cfg = Config()
    loop = ClosedLoop(cfg)
    loop.process(raw_window(60.0, hr=60, seed=1))
    tpl = loop.template
    rng = np.random.default_rng(5)
    x = bandpass(rng.normal(0, 1, 64 * 60), cfg.signal.ppg_fs, *cfg.signal.ppg_band_hz)
    peaks = detect_peaks(x, cfg.signal.ppg_fs, cfg.signal)
    corr = tpl.shape_correlation(x, peaks)
    assert np.mean(corr >= cfg.quality.template_min_corr) < 0.5

"""Learned recurrent waveforms for PPG, after Brockmeier and Principe 2016
("Learning recurrent waveforms within EEGs", IEEE TBME 63(1):43-54).

The paper models a recording as a sum of a few learned waveforms, each fired
at sparse times with a non-negative amplitude, plus white noise:

    x(t) = e(t) + sum_k sum_j a_kj * d_k(t - tau_kj)

Learning alternates greedy matching pursuit (find firings with the waveforms
fixed) and a per-waveform SVD update (a time-series K-SVD).

How this lab uses it (Team 3 section 7, our inference, not the paper's claim,
since the paper studies EEG only):
  * learn 1 to 3 pulse atoms per person from calm data,
  * the waveform sum is a cleaned PPG,
  * how well each beat is explained is a beat-quality score.

Known gaps left open on purpose (Team 3 section 7):
  * motion artefacts are not white noise, so on a moving wrist arm-swing can
    be learned as a false pulse atom; this draft only learns from still windows,
  * pulse shape may change with posture and arousal (untested), so a rest
    template may misfit during an episode; we allow 2 atoms with free
    amplitude and report correlation rather than demanding a fixed shape,
  * matching pursuit is heavy; learning belongs on the phone or overnight,
    and the watch runs only the cheap correlation in shape_correlation().

Beat length (Day 2 review, Team 2 point 5, adopted by Team 3): a fixed 0.75 s
template overlaps the next beat above 80 bpm. Atoms are now learned at a set
share of the wearer's calm beat interval, and shape_correlation() compares
only the part of the atom that fits inside each beat: from a quarter of that
beat's own interval before its peak to half of it after. The window therefore
shrinks as the heart speeds up and never reaches into the next or previous
pulse. (Stretching the whole beat to the atom was tried first and was worse:
the pulse upstroke keeps its timing as heart rate rises; mainly the tail
shortens. Developer choice on synthetic pulses; Team 3 to review on real PPG.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Firing:
    atom: int
    start: int
    amplitude: float


@dataclass
class Decomposition:
    firings: list[Firing]
    reconstruction: np.ndarray
    residual: np.ndarray

    @property
    def explained(self) -> float:
        total = float(np.sum((self.reconstruction + self.residual) ** 2))
        if total <= 0:
            return 0.0
        return 1.0 - float(np.sum(self.residual**2)) / total


@dataclass
class WaveformModel:
    atom_len: int
    n_atoms: int = 2
    window_pre_frac: float | None = None  # compare from this share of the beat interval before the peak
    window_post_frac: float | None = None  # ... to this share after it (None: whole atom, fixed length)
    atoms: np.ndarray = field(default=None)  # shape (n_atoms, atom_len), unit norm

    @property
    def fitted(self) -> bool:
        return self.atoms is not None

    # ---- matching pursuit -------------------------------------------------
    def decompose(self, x: np.ndarray, max_firings: int | None = None, stop_frac: float = 0.2) -> Decomposition:
        """Greedy matching pursuit with non-negative amplitudes."""
        if not self.fitted:
            raise RuntimeError("WaveformModel has no atoms yet; call fit() first")
        x = np.asarray(x, dtype=float)
        L = self.atom_len
        r = x.copy()
        recon = np.zeros_like(x)
        firings: list[Firing] = []
        if len(x) < L:
            return Decomposition(firings, recon, r)
        if max_firings is None:
            max_firings = 2 * len(x) // L + 1
        first_peak = None
        for _ in range(max_firings):
            best = (-np.inf, 0, 0)
            for k in range(self.n_atoms):
                c = np.correlate(r, self.atoms[k], mode="valid")
                t = int(np.argmax(c))
                if c[t] > best[0]:
                    best = (float(c[t]), k, t)
            amp, k, t = best
            if first_peak is None:
                first_peak = amp
            if amp <= 0 or amp < stop_frac * first_peak:
                break
            contribution = amp * self.atoms[k]
            r[t : t + L] -= contribution
            recon[t : t + L] += contribution
            firings.append(Firing(k, t, amp))
        return Decomposition(firings, recon, r)

    # ---- learning ---------------------------------------------------------
    def fit(self, x: np.ndarray, peaks: np.ndarray, n_iter: int = 5) -> "WaveformModel":
        """Learn atoms from a clean (still) PPG segment with known peak indices."""
        x = np.asarray(x, dtype=float)
        L = self.atom_len
        pre = L // 3
        segs = [x[p - pre : p - pre + L] for p in peaks if p - pre >= 0 and p - pre + L <= len(x)]
        if len(segs) < self.n_atoms + 2:
            raise ValueError("not enough beats to learn waveforms")
        segs = np.asarray(segs)
        # initialise: mean beat, then leading principal directions of the beats
        mean = segs.mean(axis=0)
        _, _, vt = np.linalg.svd(segs - mean, full_matrices=False)
        init = [mean] + [mean + 0.5 * np.linalg.norm(mean) * vt[i] for i in range(self.n_atoms - 1)]
        self.atoms = np.asarray([a / (np.linalg.norm(a) or 1.0) for a in init])

        for _ in range(n_iter):
            dec = self.decompose(x)
            r = dec.residual
            for k in range(self.n_atoms):
                fk = [f for f in dec.firings if f.atom == k]
                if len(fk) < 2:
                    continue
                cols = np.stack([r[f.start : f.start + L] + f.amplitude * self.atoms[k] for f in fk], axis=1)
                u, s, vt = np.linalg.svd(cols, full_matrices=False)
                d = u[:, 0]
                amps = s[0] * vt[0]
                if np.sum(amps) < 0:
                    d, amps = -d, -amps
                for f, a_new in zip(fk, amps):
                    r[f.start : f.start + L] += f.amplitude * self.atoms[k] - max(a_new, 0.0) * d
                self.atoms[k] = d / (np.linalg.norm(d) or 1.0)
        return self

    # ---- cheap per-beat check for the watch -------------------------------
    def shape_correlation(self, x: np.ndarray, peaks: np.ndarray) -> np.ndarray:
        """Best Pearson correlation of each beat with any atom, aligned on the atom's peak.

        Returned per interval (the beat that ends it), matching quality.assess().
        """
        x = np.asarray(x, dtype=float)
        L = self.atom_len
        out = []
        offsets = [int(np.argmax(a)) for a in self.atoms]
        scaled = self.window_pre_frac is not None and self.window_post_frac is not None
        for i in range(1, len(peaks)):
            p = int(peaks[i])
            ibi = int(peaks[i] - peaks[i - 1])  # this beat's own length
            best = -1.0
            for a, off in zip(self.atoms, offsets):
                if scaled:
                    pre = min(off, int(round(self.window_pre_frac * ibi)))
                    post = min(L - off, int(round(self.window_post_frac * ibi)))
                else:
                    pre, post = off, L - off
                if pre + post < 6 or p - pre < 0 or p + post > len(x):
                    continue
                seg = x[p - pre : p + post]
                if np.std(seg) == 0:
                    continue
                best = max(best, float(np.corrcoef(seg, a[off - pre : off + post])[0, 1]))
            out.append(best if best > -1.0 else 1.0)  # edge beats: no evidence against
        return np.asarray(out)

"""Step 4 - beat segmentation and feature extraction.

Every annotated beat is cut into a fixed 234-sample window
(-0.25 s ... +0.40 s around the R peak, 360 Hz) and described by three
complementary feature blocks:

    rhythm      RR-interval statistics (captures timing / irregularity)
    morphology  amplitude, width and shape descriptors of the QRS-T complex
    spectral    1-40 Hz band powers, spectral centroid and entropy (Welch PSD)
    wavelet     db4 4-level discrete wavelet energies (time-frequency summary)

``FEATURE_SETS`` defines the three feature subsets used in the ablation study.
"""
from __future__ import annotations

import numpy as np
import pywt
from scipy import signal as sps
from scipy.stats import kurtosis, skew

from src.config import BEAT_LEN, FS, POST_R, PRE_R

N_PRE = int(round(PRE_R * FS))
N_POST = int(round(POST_R * FS))
RAW_POINTS = 24          # resampled template length for the "raw morphology" block
WAVELET = "db4"
WAVELET_LEVEL = 4


# --------------------------------------------------------------------------- #
# segmentation
# --------------------------------------------------------------------------- #
def segment_beats(x: np.ndarray, peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cut fixed-length windows around R peaks.

    Returns ``(beats, valid_mask)`` where beats has shape
    ``(n_valid, BEAT_LEN)``. Peaks too close to the record edges are dropped.
    """
    lo_ok = peaks - N_PRE >= 0
    hi_ok = peaks + N_POST <= len(x)
    keep = peaks[lo_ok & hi_ok]
    idx = keep[:, None] + np.arange(-N_PRE, N_POST)[None, :]
    return x[idx], np.flatnonzero(lo_ok & hi_ok)


# --------------------------------------------------------------------------- #
# rhythm
# --------------------------------------------------------------------------- #
RHYTHM_NAMES = ["rr_prev", "rr_next", "rr_local_med", "rr_local_std",
                "rr_ratio_prev", "rr_ratio_next", "rr_diff", "rr_prev2"]


def rhythm_features(peaks: np.ndarray, fs: float = FS) -> np.ndarray:
    """RR-interval descriptors for every peak (NaN-safe, shape (n, 8))."""
    rr = np.diff(peaks) / fs
    n = len(peaks)
    out = np.zeros((n, len(RHYTHM_NAMES)), dtype=np.float64)
    for i in range(n):
        prev = rr[i - 1] if i >= 1 else np.nan
        prev2 = rr[i - 2] if i >= 2 else np.nan
        nxt = rr[i] if i < len(rr) else np.nan
        lo = max(0, i - 5)
        hi = min(len(rr), i + 5)
        local = rr[lo:hi] if hi > lo else np.array([np.nan])
        med = np.nanmedian(local)
        std = np.nanstd(local)
        out[i] = [
            prev, nxt, med, std,
            prev / med if med and not np.isnan(prev) else np.nan,
            nxt / med if med and not np.isnan(nxt) else np.nan,
            (prev - nxt) if not (np.isnan(prev) or np.isnan(nxt)) else np.nan,
            prev2,
        ]
    return out


# --------------------------------------------------------------------------- #
# morphology (time domain)
# --------------------------------------------------------------------------- #
MORPH_NAMES = ["max", "min", "ptp", "mean_abs", "rms", "energy", "area",
               "skew", "kurt", "zero_cross", "qrs_width", "r_amp", "s_amp",
               "q_amp", "qrs_ratio"]


def morphology_features(beat: np.ndarray, fs: float = FS) -> np.ndarray:
    """Amplitude / shape descriptors of one segmented beat."""
    b = beat - np.median(beat[:10])
    mx, mn = float(b.max()), float(b.min())
    ptp = mx - mn
    absb = np.abs(b)
    mean_abs = float(absb.mean())
    rms = float(np.sqrt(np.mean(b ** 2)))
    energy = float(np.sum(b ** 2))
    area = float(np.trapezoid(b) / fs)

    # QRS width: samples above 30 % of the peak-to-peak amplitude around R
    thr = 0.3 * ptp
    above = np.flatnonzero(absb >= thr)
    if len(above):
        # keep the contiguous run containing the R peak position
        groups = np.split(above, np.flatnonzero(np.diff(above) > 1) + 1)
        g = max(groups, key=len)
        width = len(g) / fs
    else:
        width = 0.0

    r_idx = int(np.argmax(b))
    s_idx = int(np.argmin(b))
    r_amp = float(b[r_idx])
    s_amp = float(b[s_idx])
    q_amp = float(b[: max(r_idx - 3, 1)].min()) if r_idx > 3 else 0.0
    qrs_ratio = abs(r_amp) / (abs(s_amp) + 1e-9)

    return np.array([
        mx, mn, ptp, mean_abs, rms, energy, area,
        float(skew(b)), float(kurtosis(b)),
        float(np.sum(np.diff(np.signbit(b)) != 0)),
        width, r_amp, s_amp, q_amp, qrs_ratio,
    ], dtype=np.float64)


# --------------------------------------------------------------------------- #
# spectral
# --------------------------------------------------------------------------- #
SPECTRAL_NAMES = ["p_1_5", "p_5_15", "p_15_40", "rel_1_5", "rel_5_15",
                  "rel_15_40", "centroid", "entropy", "dom_freq", "hf_lf"]


def spectral_features(beat: np.ndarray, fs: float = FS) -> np.ndarray:
    """Welch PSD descriptors of one beat."""
    nper = min(128, len(beat))
    f, pxx = sps.welch(beat, fs=fs, nperseg=nper, noverlap=nper // 2)
    pxx = pxx + 1e-12
    total = pxx.sum()

    def band_power(lo, hi):
        m = (f >= lo) & (f < hi)
        return float(pxx[m].sum()) if m.any() else 0.0

    p15, p515, p1540 = band_power(1, 5), band_power(5, 15), band_power(15, 40)
    centroid = float(np.sum(f * pxx) / total)
    pn = pxx / total
    entropy = float(-np.sum(pn * np.log2(pn)))
    dom = float(f[int(np.argmax(pxx))])
    hf_lf = p1540 / (p15 + 1e-9)

    return np.array([p15, p515, p1540, p15 / total, p515 / total, p1540 / total,
                     centroid, entropy, dom, hf_lf], dtype=np.float64)


# --------------------------------------------------------------------------- #
# wavelet
# --------------------------------------------------------------------------- #
def wavelet_energies(beat: np.ndarray) -> np.ndarray:
    """Relative db4 wavelet energy in 5 sub-bands (a4, d4, d3, d2, d1)."""
    coeffs = pywt.wavedec(beat, WAVELET, level=WAVELET_LEVEL)
    energies = np.array([float(np.sum(c ** 2)) for c in coeffs])
    total = energies.sum() + 1e-12
    return np.concatenate([energies / total, np.sqrt(energies / total)])


WAVELET_NAMES = ([f"wav_rel_{i}" for i in range(WAVELET_LEVEL + 1)] +
                 [f"wav_sqrtrel_{i}" for i in range(WAVELET_LEVEL + 1)])

RAW_NAMES = [f"raw_{i}" for i in range(RAW_POINTS)]

HAND_NAMES = ["rr:" + n for n in RHYTHM_NAMES] + \
             ["morph:" + n for n in MORPH_NAMES] + \
             ["spec:" + n for n in SPECTRAL_NAMES] + \
             ["wav:" + n for n in WAVELET_NAMES]


def raw_template(beat: np.ndarray) -> np.ndarray:
    """Amplitude-normalised, resampled beat template (RAW_POINTS values)."""
    t = np.linspace(0, len(beat) - 1, RAW_POINTS)
    y = np.interp(t, np.arange(len(beat)), beat)
    y = (y - y.mean()) / (np.std(y) + 1e-9)
    return y


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
FEATURE_SETS = {
    "rhythm": (0, 8),                       # columns of the handcrafted block
    "rhythm+morphology": (0, 23),
    "handcrafted": (0, len(HAND_NAMES)),
    "handcrafted+raw": (0, len(HAND_NAMES) + RAW_POINTS),
}


def build_feature_matrix(beats: np.ndarray, peaks: np.ndarray,
                         feature_set: str = "handcrafted") -> tuple[np.ndarray, list[str]]:
    """Assemble the (n_beats, n_features) matrix for one record."""
    rhythm = rhythm_features(peaks)
    morph = np.vstack([morphology_features(b) for b in beats])
    spec = np.vstack([spectral_features(b) for b in beats])
    wav = np.vstack([wavelet_energies(b) for b in beats])
    hand = np.hstack([rhythm, morph, spec, wav])
    raw = np.vstack([raw_template(b) for b in beats])
    full = np.hstack([hand, raw])

    lo, hi = FEATURE_SETS[feature_set]
    names = HAND_NAMES + RAW_NAMES
    X = full[:, lo:hi]
    # impute the NaNs produced by the first beats of a record (no history)
    col_med = np.nanmedian(X, axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    bad = ~np.isfinite(X)
    if bad.any():
        rows, cols = np.where(bad)
        X = np.array(X, dtype=np.float64, copy=True)
        X[rows, cols] = col_med[cols]
    return X, names[lo:hi]

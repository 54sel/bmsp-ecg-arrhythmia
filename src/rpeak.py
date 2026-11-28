"""Step 3 - QRS detection with a from-scratch Pan-Tompkins detector.

The five classic stages are implemented explicitly so that each one can be
inspected in the report:

    1. 5-15 Hz band-pass          (maximises QRS energy, suppresses P/T waves)
    2. five-point derivative      (emphasises the steep QRS slope)
    3. squaring                   (all-positive, non-linear amplification)
    4. 150 ms moving-window integration (one smooth bump per QRS)
    5. adaptive dual-threshold peak selection with RR-based search-back

A final local-refinement stage snaps every detected integration peak onto the
nearest true R peak of the 0.5-40 Hz conditioned signal.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sps

from src.config import FS, PT_INTEGRATION_WIN
from src.preprocess import bandpass, pt_bandpass


def _derivative(x: np.ndarray) -> np.ndarray:
    """Five-point derivative, as in Pan & Tompkins (1985)."""
    y = np.zeros_like(x)
    y[2:-2] = (1 / 8.0) * (-x[0:-4] - 2 * x[1:-3] + 2 * x[3:-1] + x[4:])
    return y


def _moving_window_integration(x: np.ndarray, win: int) -> np.ndarray:
    kernel = np.ones(win) / win
    return np.convolve(x, kernel, mode="same")


def pan_tompkins(x: np.ndarray, fs: float = FS,
                 integration_win: float = PT_INTEGRATION_WIN) -> tuple[np.ndarray, dict]:
    """Detect R peaks.

    Returns
    -------
    peaks : int array
        Sample indices of detected R peaks (in the original time base).
    stages : dict
        Intermediate signals, useful for figures / debugging.
    """
    x = np.asarray(x, dtype=np.float64)

    # 1) band-pass 5-15 Hz
    bp = pt_bandpass(x, fs)

    # 2) derivative
    dv = _derivative(bp)

    # 3) squaring
    sq = dv ** 2

    # 4) moving-window integration
    win = max(1, int(round(integration_win * fs)))
    integ = _moving_window_integration(sq, win)

    # 5) adaptive thresholding -------------------------------------------------
    peaks = _adaptive_peak_selection(integ, fs)

    # refinement: snap to the local |R| maximum of the 0.5-40 Hz signal
    cond = bandpass(x, 0.5, 40.0, fs=fs)
    refined = []
    half = int(0.05 * fs)
    for p in peaks:
        lo, hi = max(0, p - half), min(len(cond), p + half + 1)
        refined.append(lo + int(np.argmax(np.abs(cond[lo:hi]))))
    refined = np.unique(np.asarray(refined, dtype=int))

    stages = {"bandpass": bp, "derivative": dv, "squared": sq, "integrated": integ}
    return refined, stages


def _adaptive_peak_selection(integ: np.ndarray, fs: float) -> np.ndarray:
    """Pan-Tompkins adaptive dual threshold with RR search-back."""
    # candidate local maxima, respecting the 200 ms physiological refractory period
    min_dist = int(0.20 * fs)
    cand, _ = sps.find_peaks(integ, distance=min_dist)
    if len(cand) == 0:
        return np.array([], dtype=int)

    init_win = int(2 * fs)                      # learn thresholds from first 2 s
    init = cand[cand < init_win]
    if len(init) == 0:
        init = cand[:5]
    spki = float(np.max(integ[init])) if len(init) else float(np.max(integ))
    npki = float(np.mean(integ[init])) if len(init) else 0.0

    peaks: list[int] = []
    rr_avg: float | None = None
    rr_recent: list[float] = []

    for c in cand:
        thr1 = npki + 0.25 * (spki - npki)
        thr2 = 0.5 * thr1
        val = integ[c]

        if val > thr1:                                    # signal peak
            is_qrs = True
            if peaks:
                rr = (c - peaks[-1]) / fs
                if rr_avg is None:
                    rr_avg = rr
                # T-wave rejection: too soon AND too small
                if rr < 0.36 * rr_avg and val < 0.5 * integ[peaks[-1]]:
                    is_qrs = False
            if is_qrs:
                peaks.append(int(c))
                spki = 0.125 * val + 0.875 * spki
                if len(peaks) > 1:
                    rr = (peaks[-1] - peaks[-2]) / fs
                    rr_recent.append(rr)
                    rr_recent = rr_recent[-8:]
                    rr_avg = float(np.mean(rr_recent))

        elif val > thr2 and peaks:                        # candidate -> search back
            rr = (c - peaks[-1]) / fs
            if rr_avg is not None and rr > 1.66 * rr_avg:
                peaks.append(int(c))
                spki = 0.25 * val + 0.75 * spki
            else:
                npki = 0.125 * val + 0.875 * npki

        else:                                             # noise peak
            npki = 0.125 * val + 0.875 * npki

    return np.asarray(sorted(set(peaks)), dtype=int)


def evaluate_detection(detected: np.ndarray, reference: np.ndarray,
                       fs: float = FS, tol: float = 0.15) -> dict:
    """Match detections to reference R peaks within +/-tol seconds.

    A detection is a true positive when its nearest reference R peak lies
    within the tolerance window; unmatched detections are false positives and
    unmatched reference peaks are false negatives.
    """
    detected = np.asarray(detected, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if len(detected) == 0 or len(reference) == 0:
        return {"tp": 0, "fp": len(detected), "fn": len(reference),
                "se": 0.0, "ppv": 0.0, "f1": 0.0, "mean_abs_err_ms": float("nan")}

    tol_s = tol * fs
    used = np.zeros(len(reference), dtype=bool)
    tp = 0
    errors = []
    for d in detected:
        j = int(np.argmin(np.abs(reference - d)))
        if abs(reference[j] - d) <= tol_s and not used[j]:
            used[j] = True
            tp += 1
            errors.append(abs(reference[j] - d) / fs * 1000.0)
    fp = len(detected) - tp
    fn = len(reference) - tp
    se = tp / (tp + fn) if tp + fn else 0.0
    ppv = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * se * ppv / (se + ppv) if se + ppv else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "se": se, "ppv": ppv, "f1": f1,
            "mean_abs_err_ms": float(np.mean(errors)) if errors else float("nan")}

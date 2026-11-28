"""Step 2 - signal preprocessing.

* load a WFDB record and pick the primary (MLII) lead,
* remove baseline wander and high-frequency noise with a 0.5-40 Hz
  zero-phase Butterworth band-pass filter (AAMI EC57 recommendation),
* provide the narrow 5-15 Hz band used inside the Pan-Tompkins detector.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import wfdb
from scipy import signal as sps

from src.config import BAND, DATA_RAW, FILTER_ORDER, FS, PT_BAND


@dataclass
class EcgRecord:
    name: str
    signal: np.ndarray          # (n_samples,) raw primary lead, mV
    fs: float
    lead_name: str
    sig_len: int


def _pick_lead(rec: wfdb.Record) -> int:
    """Return index of MLII (preferred) or lead 0."""
    names = [n.upper() for n in rec.sig_name]
    for i, n in enumerate(names):
        if "MLII" in n:
            return i
    return 0


def load_record(name: str) -> EcgRecord:
    rec = wfdb.rdrecord(str(DATA_RAW / name))
    idx = _pick_lead(rec)
    sig = np.asarray(rec.p_signal[:, idx], dtype=np.float64)
    # PhysioNet stores 0 for missing samples in a few records; interpolate
    if np.isnan(sig).any():
        bad = np.isnan(sig)
        good = np.flatnonzero(~bad)
        sig[bad] = np.interp(np.flatnonzero(bad), good, sig[good])
    return EcgRecord(name=name, signal=sig, fs=float(rec.fs),
                     lead_name=rec.sig_name[idx], sig_len=len(sig))


def bandpass(x: np.ndarray, low: float, high: float,
             fs: float = FS, order: int = FILTER_ORDER) -> np.ndarray:
    """Zero-phase Butterworth band-pass (filtfilt -> no phase shift)."""
    nyq = fs / 2.0
    b, a = sps.butter(order, [low / nyq, high / nyq], btype="bandpass")
    return sps.filtfilt(b, a, x)


def preprocess(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """AAMI-style conditioning: 0.5-40 Hz zero-phase band-pass."""
    return bandpass(x, BAND[0], BAND[1], fs=fs)


def pt_bandpass(x: np.ndarray, fs: float = FS) -> np.ndarray:
    """5-15 Hz band used by the Pan-Tompkins QRS enhancer."""
    return bandpass(x, PT_BAND[0], PT_BAND[1], fs=fs, order=2)


def zscore(x: np.ndarray) -> np.ndarray:
    std = x.std()
    return (x - x.mean()) / (std if std > 0 else 1.0)

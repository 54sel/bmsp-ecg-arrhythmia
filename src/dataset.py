"""Step 5 - build the beat-level dataset (segmentation + labels + features).

For every record of the split we
    1. load the primary lead and run the 0.5-40 Hz conditioning filter,
    2. detect QRS complexes with the Pan-Tompkins detector and score it
       against the cardiologist annotations,
    3. read the reference annotations, project them onto the five AAMI
       super-classes (N, S, V, F, Q) and drop paced / non-beat symbols,
    4. segment one 234-sample window per annotated beat and extract features.

The result is cached as ``data/interim/beats_<split>_<feature_set>.npz`` so
that model training never re-runs the (slower) signal-processing stage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import wfdb

from src.config import (AAMI_MAP, DATA_INT, DATA_RAW, DS1, DS2, EVAL_CLASSES, FS,
                        INCLUDE_Q)
from src.features import build_feature_matrix, segment_beats
from src.preprocess import load_record, preprocess
from src.rpeak import evaluate_detection, pan_tompkins


def read_annotations(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (sample indices, AAMI labels) for the beat annotations.

    Paced / unclassifiable beats (super-class Q) are dropped unless
    ``config.INCLUDE_Q`` is set; see the note in ``config.py``.
    """
    ann = wfdb.rdann(str(DATA_RAW / name), "atr")
    keep, labels = [], []
    for s, sym in zip(ann.sample, ann.symbol):
        if sym in AAMI_MAP:
            lab = AAMI_MAP[sym]
            if not INCLUDE_Q and lab not in EVAL_CLASSES:
                continue
            keep.append(s)
            labels.append(lab)
    return np.asarray(keep, dtype=int), np.asarray(labels)


def process_record(name: str, feature_set: str = "handcrafted",
                   detect: bool = True) -> dict:
    rec = load_record(name)
    x = rec.signal
    cond = preprocess(x, fs=rec.fs)

    ref_peaks, labels = read_annotations(name)
    det_metrics = {"se": np.nan, "ppv": np.nan, "f1": np.nan,
                   "mean_abs_err_ms": np.nan, "tp": 0, "fp": 0, "fn": 0}
    if detect:
        det, _ = pan_tompkins(x, fs=rec.fs)
        det_metrics = evaluate_detection(det, ref_peaks, fs=rec.fs)
        det_metrics["n_detected"] = len(det)
        det_metrics["n_reference"] = len(ref_peaks)

    beats, valid = segment_beats(cond, ref_peaks)
    peaks = ref_peaks[valid]
    y = labels[valid]

    X, feat_names = build_feature_matrix(beats, peaks, feature_set)
    return {"X": X, "y": y, "record": np.array([name] * len(y)),
            "peaks": peaks, "detection": det_metrics,
            "feature_names": feat_names, "n_beats": len(y)}


def build_split(split: str = "ds1", feature_set: str = "handcrafted") -> dict:
    records = DS1 if split.lower() == "ds1" else DS2
    Xs, ys, recs, det_rows = [], [], [], []
    feat_names: list[str] = []
    for i, name in enumerate(records, 1):
        out = process_record(name, feature_set)
        Xs.append(out["X"])
        ys.append(out["y"])
        recs.append(out["record"])
        feat_names = out["feature_names"]
        row = {"record": name, "n_beats": out["n_beats"], **out["detection"]}
        det_rows.append(row)
        print(f"[{split}] {i:2d}/{len(records)} record {name}: "
              f"{out['n_beats']:5d} beats, Se={row['se']:.3f}, PPV={row['ppv']:.3f}")

    data = {"X": np.vstack(Xs), "y": np.concatenate(ys),
            "record": np.concatenate(recs),
            "feature_names": np.array(feat_names)}
    np.savez_compressed(DATA_INT / f"beats_{split}_{feature_set}.npz", **data)
    det = pd.DataFrame(det_rows)
    det.to_csv(DATA_INT / f"detection_{split}.csv", index=False)
    print(f"  -> {data['X'].shape[0]} beats, {data['X'].shape[1]} features "
          f"saved to beats_{split}_{feature_set}.npz")
    return data


def count_all_symbols() -> dict:
    """Count beats of *every* AAMI super-class (including the excluded Q class).

    Written to results/metrics/class_counts.json and used by the report tables.
    """
    import json

    from src.config import AAMI_CLASSES, METRICS

    out: dict[str, dict[str, int]] = {}
    for split, records in (("DS1", DS1), ("DS2", DS2)):
        cnt = {c: 0 for c in AAMI_CLASSES}
        for name in records:
            ann = wfdb.rdann(str(DATA_RAW / name), "atr")
            for sym in ann.symbol:
                if sym in AAMI_MAP:
                    cnt[AAMI_MAP[sym]] += 1
        out[split] = cnt
    with open(METRICS / "class_counts.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("  class counts:", out)
    return out


def load_split(split: str = "ds1", feature_set: str = "handcrafted"):
    path = DATA_INT / f"beats_{split}_{feature_set}.npz"
    if not path.exists():
        build_split(split, feature_set)
    d = np.load(path, allow_pickle=True)
    return d["X"], d["y"], d["record"], list(d["feature_names"])


if __name__ == "__main__":
    import sys

    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    fs_ = sys.argv[2] if len(sys.argv) > 2 else "handcrafted"
    if which in ("ds1", "both"):
        build_split("ds1", fs_)
    if which in ("ds2", "both"):
        build_split("ds2", fs_)

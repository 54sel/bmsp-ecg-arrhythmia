"""Step 7 - top-level experiment driver.

Stages (each caches its artefacts so they can be re-run independently):

    data        build beat datasets for DS1 / DS2 (features: handcrafted+raw)
    detect      summarise Pan-Tompkins detection accuracy per record
    main        train all classifiers on DS1, test on DS2 (5-class AAMI)
    ablation    feature-set ablation with the two strongest models
    binary      ventricular-ectopic vs. rest (clinically motivated task)
    cv          grouped 5-fold cross-validation on the DS1 patients
    curve       learning curve DS1 -> DS2

Run everything with::

    python -m src.run_pipeline all
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_INT, EVAL_CLASSES, METRICS, RANDOM_STATE
from src.dataset import build_split, count_all_symbols, load_split
from src.features import FEATURE_SETS
from src.modeling import (build_models, compute_metrics, run_binary_experiment,
                          run_main_experiment)

FEATURE_SET_ORDER = ["rhythm", "rhythm+morphology", "handcrafted", "handcrafted+raw"]


# --------------------------------------------------------------------------- #
def stage_data() -> None:
    for split in ("ds1", "ds2"):
        if not (DATA_INT / f"beats_{split}_handcrafted+raw.npz").exists():
            build_split(split, "handcrafted+raw")
    count_all_symbols()


def stage_detect() -> dict:
    frames = []
    for split in ("ds1", "ds2"):
        p = DATA_INT / f"detection_{split}.csv"
        if p.exists():
            df = pd.read_csv(p)
            df["split"] = split.upper()
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # pooled detection statistics (micro over matched beats)
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    summary = {
        "n_records": int(len(df)),
        "n_reference_r": float(df.n_reference.sum()),
        "tp": float(tp), "fp": float(fp), "fn": float(fn),
        "se_pooled": float(tp / (tp + fn)),
        "ppv_pooled": float(tp / (tp + fp)),
        "f1_pooled": float(2 * tp / (2 * tp + fp + fn)),
        "se_mean": float(df.se.mean()), "se_std": float(df.se.std()),
        "ppv_mean": float(df.ppv.mean()), "ppv_std": float(df.ppv.std()),
        "err_mean_ms": float(df.mean_abs_err_ms.mean()),
        "err_std_ms": float(df.mean_abs_err_ms.std()),
        "worst_records": df.nsmallest(5, "f1")[["record", "se", "ppv", "f1"]].to_dict("records"),
    }
    with open(METRICS / "detection_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "worst_records"}, indent=2))
    return summary


def _load(fs_: str):
    Xtr, ytr, rtr, names = load_split("ds1", fs_)
    Xte, yte, rte, _ = load_split("ds2", fs_)
    return Xtr, ytr, rtr, Xte, yte, rte, names


def stage_main() -> None:
    Xtr, ytr, _, Xte, yte, _, _ = _load("handcrafted+raw")
    print(f"train {Xtr.shape}  test {Xte.shape}")
    print("train class counts:", dict(zip(*np.unique(ytr, return_counts=True))))
    print("test  class counts:", dict(zip(*np.unique(yte, return_counts=True))))
    run_main_experiment(Xtr, ytr, Xte, yte, tag="main")


def stage_ablation() -> dict:
    Xtr, ytr, _, Xte, yte, _, names = _load("handcrafted+raw")
    res = {}
    models = {
        "Random forest": lambda: RandomForestClassifier(
            n_estimators=400, min_samples_leaf=2, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE),
        "Logistic regression": lambda: Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
    }
    for fs_ in FEATURE_SET_ORDER:
        lo, hi = FEATURE_SETS[fs_]
        Xa, Xb = Xtr[:, lo:hi], Xte[:, lo:hi]
        res[fs_] = {"n_features": int(hi - lo), "models": {}}
        for mname, factory in models.items():
            m = factory()
            m.fit(Xa, ytr)
            met = compute_metrics(yte, m.predict(Xb))
            res[fs_]["models"][mname] = {
                "accuracy": met["accuracy"], "macro_f1": met["macro_f1"],
                "weighted_f1": met["weighted_f1"],
                "per_class_f1": {k: v["f1"] for k, v in met["per_class"].items()},
            }
            print(f"  ablation {fs_:20s} {mname:20s} macroF1={met['macro_f1']:.4f}")
    with open(METRICS / "ablation.json", "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    return res


def stage_binary() -> None:
    Xtr, ytr, _, Xte, yte, _, _ = _load("handcrafted+raw")
    for pos in ("V", "S"):
        out = run_binary_experiment(Xtr, ytr, Xte, yte, positive=pos)
        for k, v in out.items():
            print(f"  {pos}-vs-rest {k:22s} macroF1={v['macro_f1']:.4f} "
                  f"recall({pos})={v['per_class'][pos]['recall']:.4f}")


def stage_cv() -> dict:
    Xtr, ytr, rtr, _, _, _, _ = _load("handcrafted+raw")
    gkf = GroupKFold(n_splits=5)
    fold_metrics = []
    for i, (tr, te) in enumerate(gkf.split(Xtr, ytr, groups=rtr), 1):
        m = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                   class_weight="balanced",
                                   n_jobs=-1, random_state=RANDOM_STATE)
        m.fit(Xtr[tr], ytr[tr])
        pred = m.predict(Xtr[te])
        met = compute_metrics(ytr[te], pred)
        fold_metrics.append({"fold": i, "accuracy": met["accuracy"],
                             "macro_f1": met["macro_f1"],
                             "weighted_f1": met["weighted_f1"]})
        print(f"  CV fold {i}: macroF1={met['macro_f1']:.4f} acc={met['accuracy']:.4f}")
    arr = pd.DataFrame(fold_metrics)
    summary = {
        "folds": fold_metrics,
        "macro_f1_mean": float(arr.macro_f1.mean()), "macro_f1_std": float(arr.macro_f1.std()),
        "accuracy_mean": float(arr.accuracy.mean()), "accuracy_std": float(arr.accuracy.std()),
        "weighted_f1_mean": float(arr.weighted_f1.mean()),
    }
    with open(METRICS / "cv.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"  CV macro-F1 = {summary['macro_f1_mean']:.4f} +/- {summary['macro_f1_std']:.4f}")
    return summary


def stage_curve() -> dict:
    """Learning curve: how much DS1 data is needed to generalise to DS2?"""
    Xtr, ytr, rtr, Xte, yte, _, _ = _load("handcrafted+raw")
    rng = np.random.default_rng(RANDOM_STATE)
    fracs = [0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0]
    out = []
    order = rng.permutation(len(ytr))
    Xs, ys = Xtr[order], ytr[order]
    for f in fracs:
        n = int(len(ys) * f)
        m = RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                                   class_weight="balanced",
                                   n_jobs=-1, random_state=RANDOM_STATE)
        m.fit(Xs[:n], ys[:n])
        met = compute_metrics(yte, m.predict(Xte))
        out.append({"fraction": f, "n_train": n,
                    "macro_f1": met["macro_f1"], "accuracy": met["accuracy"],
                    "per_class_f1": {c: met["per_class"].get(c, {}).get("f1", 0.0)
                                     for c in EVAL_CLASSES}})
        print(f"  curve {f:.2f} (n={n:6d}) macroF1={met['macro_f1']:.4f}")
    with open(METRICS / "learning_curve.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return {"points": out}


def stage_leakage() -> dict:
    """Beat-wise (intra-patient) split, for comparison with the inter-patient protocol.

    Both halves of the database are pooled and split at random with stratification,
    which is the setup used by most published 'MIT-BIH accuracy' numbers. Beats of
    the same patient then appear on both sides, and the score measures how well the
    model memorises patients rather than how well it generalises.
    """
    import json

    from sklearn.model_selection import train_test_split

    X1, y1, _, _ = load_split("ds1", "handcrafted+raw")
    X2, y2, _, _ = load_split("ds2", "handcrafted+raw")
    X = np.vstack([X1, X2])
    y = np.concatenate([y1, y2])
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=y,
                                      random_state=RANDOM_STATE)
    m = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                               class_weight="balanced", n_jobs=-1,
                               random_state=RANDOM_STATE)
    m.fit(Xa, ya)
    met = compute_metrics(yb, m.predict(Xb))
    out = {"n_train": int(len(ya)), "n_test": int(len(yb)),
           "accuracy": met["accuracy"], "macro_f1": met["macro_f1"],
           "weighted_f1": met["weighted_f1"],
           "per_class_f1": {k: v["f1"] for k, v in met["per_class"].items()}}
    with open(METRICS / "leakage.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"  beat-wise split: acc={out['accuracy']:.4f} macroF1={out['macro_f1']:.4f}")
    return out


def stage_extras() -> None:
    """Feature importance + 2-D embedding used by the figures."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    Xtr, ytr, _, Xte, yte, _, names = _load("handcrafted+raw")
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                class_weight="balanced",
                                n_jobs=-1, random_state=RANDOM_STATE)
    rf.fit(Xtr, ytr)
    imp = np.argsort(rf.feature_importances_)[::-1]
    top = [{"feature": names[i], "importance": float(rf.feature_importances_[i])}
           for i in imp[:30]]
    with open(METRICS / "feature_importance.json", "w", encoding="utf-8") as fh:
        json.dump(top, fh, indent=2)

    # 2-D embedding of the *test* patients
    rng = np.random.default_rng(RANDOM_STATE)
    idx = []
    for c in EVAL_CLASSES:
        ci = np.flatnonzero(yte == c)
        if len(ci) == 0:
            continue
        idx.append(rng.choice(ci, size=min(len(ci), 1200), replace=False))
    idx = np.concatenate(idx)
    Xs = StandardScaler().fit_transform(Xte[idx])
    emb = TSNE(n_components=2, perplexity=35, init="pca", random_state=RANDOM_STATE,
               max_iter=700).fit_transform(Xs)
    np.savez_compressed(METRICS / "embedding.npz", emb=emb, y=yte[idx])
    print("  extras done")


STAGES = {"data": stage_data, "detect": stage_detect, "main": stage_main,
          "ablation": stage_ablation, "binary": stage_binary, "cv": stage_cv,
          "curve": stage_curve, "leakage": stage_leakage, "extras": stage_extras}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    todo = list(STAGES) if which == "all" else [which]
    for s in todo:
        print(f"\n=== stage: {s} ===")
        STAGES[s]()

"""Step 6 - classifiers, metrics and the experiment driver.

Everything here works on the *inter-patient* protocol: models are fitted on
DS1 records only and evaluated, once, on the unseen DS2 patients.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import EVAL_CLASSES, METRICS, RANDOM_STATE


def build_models(n_train: int) -> dict:
    """Candidate classifiers (all class-imbalance aware)."""
    return {
        "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": Pipeline([
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
        ]),
        "Random forest": RandomForestClassifier(
            n_estimators=400, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1,
            random_state=RANDOM_STATE),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, max_leaf_nodes=31,
            class_weight="balanced", random_state=RANDOM_STATE),
        "SVM (RBF)": Pipeline([
            ("sc", StandardScaler()),
            ("clf", SVC(C=10, gamma="scale", class_weight="balanced",
                        random_state=RANDOM_STATE)),
        ]),
    }


def compute_metrics(y_true, y_pred, labels=EVAL_CLASSES) -> dict:
    labels = [c for c in labels if c in set(np.unique(y_true)) or c in set(np.unique(y_pred))]
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "per_class": {
            c: {"precision": float(pp), "recall": float(rr), "f1": float(ff), "support": int(ss)}
            for c, pp, rr, ff, ss in zip(labels, p, r, f, s)
        },
        "labels": labels,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def fit_and_evaluate(model, X_tr, y_tr, X_te, y_te, labels=EVAL_CLASSES) -> tuple[dict, np.ndarray, float]:
    t0 = time.time()
    model.fit(X_tr, y_tr)
    fit_time = time.time() - t0
    y_pred = model.predict(X_te)
    m = compute_metrics(y_te, y_pred, labels)
    m["fit_seconds"] = round(fit_time, 1)
    return m, y_pred, fit_time


def run_main_experiment(X_tr, y_tr, X_te, y_te, tag: str = "main") -> dict:
    """Train every candidate model, keep metrics and test predictions."""
    out = {}
    preds = {}
    for name, model in build_models(len(y_tr)).items():
        m, y_pred, _ = fit_and_evaluate(model, X_tr, y_tr, X_te, y_te)
        out[name] = m
        preds[name] = y_pred
        print(f"  {name:24s} acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}  "
              f"({m['fit_seconds']}s)")
    np.savez_compressed(METRICS / f"predictions_{tag}.npz",
                        y_true=np.asarray(y_te),
                        **{f"pred__{k}": v for k, v in preds.items()})
    with open(METRICS / f"models_{tag}.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


def run_binary_experiment(X_tr, y_tr, X_te, y_te, positive: str = "V") -> dict:
    """Clinically motivated binary task: ``positive`` beat class vs. the rest."""
    yb_tr = np.where(y_tr == positive, positive, "other")
    yb_te = np.where(y_te == positive, positive, "other")
    out = {}
    for name, model in build_models(len(yb_tr)).items():
        m, _, _ = fit_and_evaluate(model, X_tr, yb_tr, X_te, yb_te,
                                   labels=[positive, "other"])
        out[name] = m
    with open(METRICS / f"models_binary_{positive}.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out

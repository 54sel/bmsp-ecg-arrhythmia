"""Step 8 - every figure used in the report.

Each function is standalone; ``python -m src.figures`` regenerates all of
them into ``results/figures``.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import wfdb
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import signal as sps
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from src.config import (CLASS_NAMES, DATA_INT, DATA_RAW, EVAL_CLASSES, FIGURES,
                        FS, METRICS)
from src.features import N_POST, N_PRE
from src.preprocess import load_record, preprocess
from src.rpeak import pan_tompkins

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10, "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.bbox": "tight", "legend.frameon": False,
})

PALETTE = {"N": "#2F6DB5", "S": "#D08A1E", "V": "#C0392B", "F": "#6C4AB6", "Q": "#7F8C8D"}
MODEL_SHORT = {
    "Baseline (majority)": "Majority",
    "Logistic regression": "LogReg",
    "Random forest": "RF",
    "Gradient boosting": "GB",
    "SVM (RBF)": "SVM",
}


def _save(fig, name: str) -> None:
    path = FIGURES / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  saved {path.name}")


def _load_metrics(fname: str) -> dict:
    with open(METRICS / fname, encoding="utf-8") as fh:
        return json.load(fh)


def _annotations(name: str):
    ann = wfdb.rdann(str(DATA_RAW / name), "atr")
    return np.asarray(ann.sample), np.asarray(ann.symbol)


# --------------------------------------------------------------------------- #
def fig_overview(record: str = "119", t0: float = 300.0, dur: float = 8.0) -> None:
    """Raw vs conditioned signal with reference and detected R peaks."""
    rec = load_record(record)
    cond = preprocess(rec.signal)
    det, _ = pan_tompkins(rec.signal)
    samp, sym = _annotations(record)

    a, b = int(t0 * FS), int((t0 + dur) * FS)
    t = np.arange(a, b) / FS
    fig, ax = plt.subplots(2, 1, figsize=(9, 4.4), sharex=True)
    ax[0].plot(t, rec.signal[a:b], color="#9AA6B2", lw=0.9, label="raw")
    ax[0].set_ylabel("amplitude (mV)")
    ax[0].set_title(f"Record {record} - raw vs 0.5-40 Hz conditioned ECG")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].plot(t, cond[a:b], color="#1F3B57", lw=1.1, label="filtered")
    ax[0].legend(loc="upper right", fontsize=8)

    ax[1].plot(t, cond[a:b], color="#1F3B57", lw=1.1)
    m_ref = (samp >= a) & (samp < b)
    ax[1].plot(samp[m_ref] / FS, cond[samp[m_ref]], "o", ms=6, mfc="none",
               mec="#C0392B", mew=1.4, label="cardiologist annotation")
    m_det = (det >= a) & (det < b)
    ax[1].plot(det[m_det] / FS, cond[det[m_det]], "v", ms=5, color="#2E8B57",
               label="Pan-Tompkins detection")
    ax[1].set_ylabel("amplitude (mV)")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(loc="upper right", fontsize=8, ncol=2)
    _save(fig, "fig01_signal_and_rpeaks.png")


def fig_pt_stages(record: str = "100", t0: float = 40.0, dur: float = 5.0) -> None:
    """The four Pan-Tompkins enhancement stages on a short strip."""
    rec = load_record(record)
    det, st = pan_tompkins(rec.signal)
    a, b = int(t0 * FS), int((t0 + dur) * FS)
    t = np.arange(a, b) / FS
    titles = ["(a) 5-15 Hz band-pass", "(b) five-point derivative",
              "(c) squaring", "(d) 150 ms moving-window integration"]
    keys = ["bandpass", "derivative", "squared", "integrated"]
    colors = ["#1F3B57", "#2E7D9A", "#B4772A", "#8E3B46"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 6.6), sharex=True)
    for ax, k, ttl, c in zip(axes, keys, titles, colors):
        ax.plot(t, st[k][a:b], color=c, lw=0.9)
        ax.set_ylabel("a.u.")
        ax.set_title(ttl, loc="left", fontsize=9.5)
        if k == "integrated":
            m = (det >= a) & (det < b)
            for d in det[m]:
                ax.axvline(d / FS, color="#C0392B", ls=":", lw=1)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(f"Pan-Tompkins QRS enhancement chain (record {record})", y=0.995)
    _save(fig, "fig02_pantompkins_stages.png")


def fig_beat_templates() -> None:
    """Mean +/- 1 SD beat morphology per AAMI class (DS1 patients)."""
    d = np.load(DATA_INT / "beats_ds1_handcrafted+raw.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    raw_cols = slice(X.shape[1] - 24, X.shape[1])
    t = np.linspace(-N_PRE / FS * 1000, N_POST / FS * 1000, 24)
    fig, axes = plt.subplots(1, len(EVAL_CLASSES), figsize=(10.2, 2.9), sharey=True)
    for ax, c in zip(axes, EVAL_CLASSES):
        idx = np.flatnonzero(y == c)
        if len(idx) == 0:
            ax.set_visible(False)
            continue
        r = X[idx][:, raw_cols]
        mu, sd = r.mean(0), r.std(0)
        scale = np.abs(mu).max()
        mu, sd = mu / scale, sd / scale
        ax.fill_between(t, mu - sd, mu + sd, color=PALETTE[c], alpha=0.20, lw=0)
        ax.plot(t, mu, color=PALETTE[c], lw=1.8)
        ax.set_title(f"{c} - {CLASS_NAMES[c]}\n(n = {len(idx):,})", fontsize=9)
        ax.set_xlabel("time from R peak (ms)")
    axes[0].set_ylabel("peak-normalised amplitude")
    fig.suptitle("Class-mean beat templates (24-point resampled)", y=1.12,
                 fontsize=10.5)
    _save(fig, "fig03_beat_templates.png")


def fig_wavelet_example() -> None:
    """db4 4-level decomposition of a normal vs a ventricular ectopic beat."""
    d = np.load(DATA_INT / "beats_ds1_handcrafted+raw.npz", allow_pickle=True)
    X, y = d["X"], d["y"]
    names = ["a4 (0-11 Hz)", "d4 (11-22 Hz)", "d3 (22-45 Hz)",
             "d2 (45-90 Hz)", "d1 (90-180 Hz)"]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 4.4))
    for col, c in enumerate(["N", "V"]):
        idx = np.flatnonzero(y == c)[5]
        beat = X[idx][-24:]
        t = np.linspace(0, 1, 64)
        sig = np.interp(t, np.linspace(0, 1, 24), beat)
        coeffs = pywt.wavedec(sig, "db4", level=4)

        ax = axes[0, col]
        ax.plot(t, sig, color=PALETTE[c], lw=1.8)
        ax.set_title(f"Class {c} ({CLASS_NAMES[c]}) - beat template", fontsize=9.5)
        ax.set_ylim(-3.2, 3.2)
        ax.set_xticks([])
        ax.set_ylabel("amplitude")

        ax = axes[1, col]
        for i, cfs in enumerate(coeffs):
            ax.plot(np.linspace(0, 1, len(cfs)),
                    cfs / (np.abs(cfs).max() + 1e-9) + i * 2.3,
                    lw=1.1, color=PALETTE[c], alpha=0.85)
            ax.text(-0.03, i * 2.3, names[i], ha="right", va="center", fontsize=7)
        ax.set_yticks([])
        ax.set_xlabel("normalised beat window")
        ax.set_ylim(-1.5, 5 * 2.3)
        ax.set_title(f"Class {c} - db4 sub-band coefficients", fontsize=9.5)
    fig.suptitle("Wavelet (db4, 4 levels) time-frequency summary of two beat classes", y=1.03)
    _save(fig, "fig04_wavelet_decomposition.png")


def fig_class_distribution() -> None:
    """Class imbalance overview: pooled counts and per-record composition."""
    d1 = np.load(DATA_INT / "beats_ds1_handcrafted+raw.npz", allow_pickle=True)
    d2 = np.load(DATA_INT / "beats_ds2_handcrafted+raw.npz", allow_pickle=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6),
                             gridspec_kw={"width_ratios": [1, 2.1]})

    counts = {c: [(d1["y"] == c).sum(), (d2["y"] == c).sum()] for c in EVAL_CLASSES}
    x = np.arange(len(EVAL_CLASSES))
    w = 0.38
    axes[0].bar(x - w / 2, [v[0] for v in counts.values()], w, label="DS1 (train)",
                color="#2F6DB5")
    axes[0].bar(x + w / 2, [v[1] for v in counts.values()], w, label="DS2 (test)",
                color="#8FB3D9")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, EVAL_CLASSES)
    axes[0].set_ylabel("number of beats (log)")
    for i, (a, b) in enumerate(counts.values()):
        axes[0].text(i - w / 2, a * 1.15, f"{a:,}", ha="center", va="bottom",
                     fontsize=6.5, rotation=90)
        axes[0].text(i + w / 2, b * 1.15, f"{b:,}", ha="center", va="bottom",
                     fontsize=6.5, rotation=90)
    axes[0].set_ylim(1e2, 3e5)
    axes[0].legend(fontsize=8)
    axes[0].set_title("AAMI super-class counts", fontsize=10)

    rec = d1["record"]
    uniq = sorted(set(rec.tolist()))
    bottom = np.zeros(len(uniq))
    for c in EVAL_CLASSES:
        vals = np.array([((rec == r) & (d1["y"] == c)).sum() for r in uniq])
        axes[1].bar(range(len(uniq)), vals, bottom=bottom, color=PALETTE[c], label=c)
        bottom += vals
    axes[1].set_xticks(range(len(uniq)), uniq, rotation=90, fontsize=7)
    axes[1].set_ylabel("beats per record")
    axes[1].set_xlabel("DS1 record")
    axes[1].legend(ncol=4, fontsize=8, loc="lower center",
                   bbox_to_anchor=(0.5, 1.15), handlelength=1.2, columnspacing=1.4)
    axes[1].set_title("Per-record class composition (DS1)", fontsize=10, pad=30)
    _save(fig, "fig05_class_distribution.png")


def fig_confusion(model: str | None = None) -> None:
    """Confusion matrices (counts and row-normalised) for the best model."""
    preds = np.load(METRICS / "predictions_main.npz", allow_pickle=True)
    y_true = preds["y_true"]
    if model is None:
        res = _load_metrics("models_main.json")
        model = max((m for m in res if m != "Baseline (majority)"),
                    key=lambda m: res[m]["macro_f1"])
    y_pred = preds[f"pred__{model}"]
    labels = [c for c in EVAL_CLASSES if (y_true == c).any()]
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            cm[i, j] = int(((y_true == a) & (y_pred == b)).sum())
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    im = axes[0].imshow(cm, cmap="Blues", norm=LogNorm(vmin=max(cm[cm > 0].min(), 1)))
    axes[0].set_title("Counts (log colour scale)", fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            axes[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7.5,
                         color="white" if cm[i, j] > cm.max() * 0.15 else "#1a1a1a")
    im2 = axes[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Row-normalised (recall on diagonal)", fontsize=10)
    for i in range(len(labels)):
        for j in range(len(labels)):
            axes[1].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                         color="white" if cmn[i, j] > 0.55 else "#1a1a1a")
    for ax in axes:
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
    fig.colorbar(im2, ax=axes, fraction=0.03, pad=0.02)
    fig.suptitle(f"Inter-patient confusion matrix on DS2 - {model}", y=1.0)
    _save(fig, "fig06_confusion_matrix.png")


def fig_model_comparison() -> None:
    """Accuracy / macro-F1 / weighted-F1 for every classifier."""
    res = _load_metrics("models_main.json")
    names = [n for n in res]
    metrics = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]
    labels = ["accuracy", "macro F1", "weighted F1", "balanced acc."]
    colors = ["#2F6DB5", "#C0392B", "#D08A1E", "#2E8B57"]
    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    for i, (m, lb, c) in enumerate(zip(metrics, labels, colors)):
        vals = [res[n][m] for n in names]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lb, color=c)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                    ha="center", fontsize=7.8, rotation=90)
    ax.set_xticks(x, [MODEL_SHORT.get(n, n) for n in names], fontsize=10)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("score", fontsize=10)
    ax.legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.set_title("AAMI four-class performance on unseen patients (DS2)", pad=26)
    _save(fig, "fig07_model_comparison.png")


def fig_per_class() -> None:
    """Per-class F1 of each classifier - where the errors actually are."""
    res = _load_metrics("models_main.json")
    models = [m for m in res if m != "Baseline (majority)"]
    classes = EVAL_CLASSES
    x = np.arange(len(classes))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(8.4, 3.5))
    cmap = plt.get_cmap("viridis")
    for i, m in enumerate(models):
        vals = [res[m]["per_class"].get(c, {}).get("f1", 0.0) for c in classes]
        ax.bar(x + (i - len(models) / 2 + 0.5) * w, vals, w,
               label=MODEL_SHORT.get(m, m), color=cmap(i / max(len(models) - 1, 1)))
    ax.set_xticks(x, [f"{c}\n{CLASS_NAMES[c].split()[0]}" for c in classes])
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.set_title("Per-class F1 on DS2 (class-weighted training)", pad=16)
    _save(fig, "fig08_per_class_f1.png")


def fig_importance() -> None:
    """Top-20 random-forest feature importances."""
    top = _load_metrics("feature_importance.json")[:20]
    names = [t["feature"].replace("morph:", "").replace("rr:", "RR ").replace("spec:", "PSD ")
             .replace("wav:", "WAV ").replace("raw_", "template#") for t in top]
    vals = [t["importance"] for t in top]
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    y = np.arange(len(top))[::-1]
    ax.barh(y, vals, color="#2F6DB5", height=0.7)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlabel("mean decrease in impurity")
    ax.set_title("Top-20 features (random forest, DS1)", fontsize=10)
    _save(fig, "fig09_feature_importance.png")


def fig_ablation() -> None:
    """Feature-set ablation."""
    res = _load_metrics("ablation.json")
    sets = list(res)
    models = list(res[sets[0]]["models"])
    x = np.arange(len(sets))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    for i, m in enumerate(models):
        vals = [res[s]["models"][m]["macro_f1"] for s in sets]
        bars = ax.bar(x + (i - 0.5) * w, vals, w,
                      label=m, color=["#2F6DB5", "#C0392B"][i % 2])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{s}\n({res[s]['n_features']} feats.)" for s in sets], fontsize=8.5)
    ax.set_ylabel("macro F1 (DS2)")
    ax.set_ylim(0, max(res[s]["models"][m]["macro_f1"] for s in sets for m in models) * 1.25)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Feature-set ablation: what information actually matters", pad=10)
    _save(fig, "fig10_ablation.png")


def fig_embedding() -> None:
    """t-SNE of the DS2 test features."""
    d = np.load(METRICS / "embedding.npz", allow_pickle=True)
    emb, y = d["emb"], d["y"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for c in EVAL_CLASSES:
        m = y == c
        if m.sum() == 0:
            continue
        ax.scatter(emb[m, 0], emb[m, 1], s=7, alpha=0.65, lw=0,
                   color=PALETTE[c], label=f"{c} ({m.sum():,})")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend(fontsize=7.5, markerscale=2, loc="best")
    ax.set_title("t-SNE of 67-D feature space (DS2 beats)", fontsize=10)
    _save(fig, "fig11_tsne.png")


def fig_learning_curve() -> None:
    pts = _load_metrics("learning_curve.json")
    n = [p["n_train"] for p in pts]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(n, [p["macro_f1"] for p in pts], "o-", color="#1F3B57", lw=2,
            label="macro F1", zorder=5)
    for c in EVAL_CLASSES:
        if "per_class_f1" not in pts[0]:
            continue
        ax.plot(n, [p["per_class_f1"][c] for p in pts], "s--", ms=3.5, lw=1.1,
                color=PALETTE[c], alpha=0.9, label=f"F1 ({c})")
    ax.set_xlabel("training beats drawn from DS1")
    ax.set_ylabel("score on DS2")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=7.5, ncol=3, loc="center", bbox_to_anchor=(0.5, 0.66))
    delta = pts[-1]["macro_f1"] - pts[0]["macro_f1"]
    ax.set_title(f"Learning curve: {pts[-1]['n_train'] / pts[0]['n_train']:.0f}x more training data "
                 f"buys {delta:+.3f} macro-F1", fontsize=9.5)
    _save(fig, "fig12_learning_curve.png")


def fig_cv() -> None:
    d = _load_metrics("cv.json")
    folds = [f["fold"] for f in d["folds"]]
    f1 = [f["macro_f1"] for f in d["folds"]]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.bar(folds, f1, color="#2F6DB5", width=0.6)
    ax.axhline(d["macro_f1_mean"], color="#C0392B", ls="--", lw=1,
               label=f"mean = {d['macro_f1_mean']:.3f}")
    ax.set_xticks(folds, [f"fold {f}" for f in folds], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro F1")
    ax.legend(fontsize=8)
    ax.set_title("Grouped 5-fold CV within DS1\n(patient-disjoint folds)", fontsize=9.5)
    _save(fig, "fig13_cross_validation.png")


def fig_detection() -> None:
    """Per-record detection F1, ranked, with the outliers annotated."""
    df = pd.concat([pd.read_csv(DATA_INT / f"detection_{s}.csv").assign(split=s.upper())
                    for s in ("ds1", "ds2")], ignore_index=True)
    df = df.sort_values("f1").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    x = np.arange(len(df))
    for split, colour in (("DS1", "#2F6DB5"), ("DS2", "#D08A1E")):
        m = df.split == split
        ax.vlines(x[m], 0.80, df.f1[m], color=colour, lw=0.8, alpha=0.35)
        ax.plot(x[m], df.f1[m], "o", ms=5, color=colour, label=f"{split} records")
    for j, (i, row) in enumerate(df.head(5).iterrows()):
        dx, ha = (9, "left") if j % 2 == 0 else (-9, "right")
        ax.annotate(row.record, (i, row.f1), xytext=(dx, -4),
                    textcoords="offset points", ha=ha, fontsize=7.5,
                    color="#333333")
    ax.set_xticks([])
    ax.set_xlabel(f"{len(df)} records, ranked by detection F1")
    ax.set_ylabel("detection F1")
    ax.set_ylim(0.80, 1.004)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Pan-Tompkins QRS detection, per record (+/-150 ms matching)",
                 fontsize=10)
    _save(fig, "fig14_detection_scatter.png")


def fig_pipeline_diagram() -> None:
    """Block diagram of the processing chain."""
    fig, ax = plt.subplots(figsize=(10, 2.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.35)
    ax.axis("off")
    boxes = [
        ("MIT-BIH\n44 records", "#E8EEF6"),
        ("Preprocess\n0.5-40 Hz BP", "#D7E3F2"),
        ("Pan-Tompkins\nQRS detection", "#C6D6EC"),
        ("Beat\nsegmentation", "#B5C9E4"),
        ("Feature\nextraction\n(67-D)", "#A4BCDC"),
        ("Classifiers\nRF / GB / SVM", "#93AFD3"),
        ("AAMI\n4-class\nevaluation", "#829FC7"),
    ]
    w, h, gap = 1.24, 0.86, 0.13
    x = 0.1
    for i, (txt, col) in enumerate(boxes):
        ax.add_patch(FancyBboxPatch((x, 0.85), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=col, ec="#4A6484", lw=1))
        ax.text(x + w / 2, 0.85 + h / 2, txt, ha="center", va="center", fontsize=8.2)
        if i < len(boxes) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.01, 0.85 + h / 2),
                                         (x + w + gap - 0.01, 0.85 + h / 2),
                                         arrowstyle="-|>", mutation_scale=10,
                                         color="#4A6484", lw=1))
        x += w + gap
    ax.text(0.1, 0.45, "Annotations (WFDB .atr) -> AAMI mapping (N / S / V / F) used as "
                       "labels; inter-patient split DS1 -> DS2",
            fontsize=8.3, color="#333333")
    ax.text(0.1, 0.18, "Robustness: rhythm / morphology / spectral / wavelet blocks, "
                       "class weighting, grouped CV, ablation, learning curve",
            fontsize=8.3, color="#333333")
    _save(fig, "fig00_pipeline.png")


ALL = [fig_pipeline_diagram, fig_overview, fig_pt_stages, fig_beat_templates,
       fig_wavelet_example, fig_class_distribution, fig_detection,
       fig_confusion, fig_model_comparison, fig_per_class, fig_importance,
       fig_ablation, fig_embedding, fig_learning_curve, fig_cv]

if __name__ == "__main__":
    for fn in ALL:
        try:
            fn()
        except Exception as exc:                      # noqa: BLE001
            print(f"  !! {fn.__name__} failed: {type(exc).__name__}: {exc}")

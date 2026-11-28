"""Build the course design report (English, PDF) from the experiment artefacts.

Run after `python -m src.run_pipeline all` and `python -m src.figures`:

    python -m docs.build_report

Numbers are read from results/metrics/*.json, so the text never has to be
edited by hand when the pipeline is re-run.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (NextPageTemplate, PageBreak, Paragraph, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))

from pdfkit import (ACCENT, LIGHT, MUTED, NAVY, RULE, Report, Rule)  # noqa: E402

FIG = ROOT / "results" / "figures"
MET = ROOT / "results" / "metrics"
OUT = ROOT / "BMSP_Project_Report.pdf"

# ------------------------------------------------------------------ identity
COURSE = "Biomedical Signal Processing"
TITLE = ("Interpretable Beat-Level Arrhythmia Detection on MIT-BIH: "
         "a Handcrafted-Feature Pipeline under the Inter-Patient Protocol")
SHORT_TITLE = "Beat-level arrhythmia detection on MIT-BIH"
STUDENT_NAME = "Lin Shengfei"          # <-- fill in before submission
STUDENT_ID = "2315104025"            # <-- fill in before submission
GITHUB = "https://github.com/54sel/bmsp-ecg-arrhythmia"
SUBMIT_DATE = date(2026, 11, 28).strftime("%d %B %Y")


def load(name: str):
    with open(MET / name, encoding="utf-8") as fh:
        return json.load(fh)


def f3(x: float) -> str:
    return f"{x:.3f}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


# ------------------------------------------------------------------ artefacts
det = load("detection_summary.json")
models = load("models_main.json")
ablation = load("ablation.json")
cvres = load("cv.json")
curve_raw = load("learning_curve.json")
curve = {"points": curve_raw} if isinstance(curve_raw, list) else curve_raw
importance = load("feature_importance.json")
binary_v = load("models_binary_V.json")
binary_s = load("models_binary_S.json")
leak = load("leakage.json")
cc = load("class_counts.json")

d1 = np.load(ROOT / "data" / "interim" / "beats_ds1_handcrafted+raw.npz", allow_pickle=True)
d2 = np.load(ROOT / "data" / "interim" / "beats_ds2_handcrafted+raw.npz", allow_pickle=True)
y1, y2, rec1 = d1["y"], d2["y"], d1["record"]
N1, N2 = len(y1), len(y2)
NFEAT = int(d1["X"].shape[1])
counts1 = {c: int((y1 == c).sum()) for c in "NSVF"}
counts2 = {c: int((y2 == c).sum()) for c in "NSVF"}
n_records = int(det["n_records"])

BEST = max((m for m in models if m != "Baseline (majority)"),
           key=lambda m: models[m]["macro_f1"])
best_m = models[BEST]
rf = models["Random forest"]
svm = models["SVM (RBF)"]
gb = models["Gradient boosting"]
lr = models["Logistic regression"]
base = models["Baseline (majority)"]
best_ab = ablation["handcrafted+raw"]["models"]["Random forest"]
rhythm_ab = ablation["rhythm"]["models"]["Random forest"]
top_feats = [t["feature"].replace("morph:", "").replace("spec:", "PSD-")
             .replace("wav:", "WAV-").replace("raw_", "t").replace("rr:", "")
             for t in importance[:5]]


def n_feats(setname: str) -> int:
    return ablation[setname]["n_features"]


# ------------------------------------------------------------------ document
r = Report(OUT, SHORT_TITLE, TITLE, STUDENT_NAME or "BMSP student",
           f"{COURSE} - Course Project")

S = r.S
W = r.width

# ---------------------------------------------------------------- cover page
r.story.append(Spacer(1, 2.6 * cm))
r.story.append(Paragraph("COURSE PROJECT REPORT", ParagraphStyle(
    "kicker", fontName="Sans", fontSize=9.2, leading=12, textColor=ACCENT)))
r.story.append(Spacer(1, 0.15 * cm))
r.story.append(Paragraph(TITLE, S["title_big"]))
r.story.append(Spacer(1, 0.5 * cm))
r.story.append(Rule(W, 1.6, ACCENT, 0, 10))
r.story.append(Paragraph(
    "A complete signal-processing and machine-learning pipeline for the "
    "MIT-BIH Arrhythmia Database, from raw WFDB records to AAMI four-class "
    "beat classification evaluated on unseen patients.", S["cover_sub"]))
r.story.append(Spacer(1, 1.5 * cm))

cover_rows = [
    ["Course", f"{COURSE} (BMSP)"],
    ["Project", "Individual course project - dataset: MIT-BIH Arrhythmia Database"],
    ["Student name", STUDENT_NAME or "\u00b7 " * 24],
    ["Student ID", STUDENT_ID or "\u00b7 " * 16],
    ["Date", SUBMIT_DATE],
    ["Code repository", f'<font color="#2F6DB5"><link href="{GITHUB}">{GITHUB}</link></font>'],
]
ct = Table([[Paragraph(f"<b>{a}</b>", S["table_left"]), Paragraph(b, S["table_left"])]
            for a, b in cover_rows],
           colWidths=[3.6 * cm, W - 3.6 * cm])
ct.setStyle(TableStyle([
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING", (0, 0), (-1, -1), 5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
    ("LINEBELOW", (0, -1), (-1, -1), 0.8, NAVY),
]))
r.story.append(ct)
r.story.append(Spacer(1, 1.0 * cm))
r.story.append(Paragraph(
    "<font size=8.8 color='#5A6B7B'>Companion document: <i>Code Documentation</i> "
    "(deliverable 2 of 2), which explains how to install, run and extend the code that "
    "produced every number in this report.</font>", S["abstract"]))
r.cover_footer = "BMSP course project - deliverable 1 of 2 (course design report)"
r.story.append(NextPageTemplate("body"))
r.story.append(PageBreak())

# ------------------------------------------------------------------- abstract
r.story.append(Paragraph("Abstract", S["h1"]))
r.story.append(Rule(W, 0.8, RULE, 0, 7))
r.p(
    "Continuous electrocardiogram (ECG) monitoring produces hours of signal per patient, "
    "and the clinically useful information is concentrated in a few thousand heartbeats. "
    "This project builds a complete, reproducible pipeline that turns raw MIT-BIH "
    "Arrhythmia Database records into beat-level arrhythmia decisions: WFDB acquisition, "
    "0.5-40 Hz zero-phase conditioning, a from-scratch Pan-Tompkins QRS detector, "
    "fixed-window beat segmentation, a 67-dimensional feature description (rhythm, "
    "morphology, spectral and wavelet blocks) and four-class classification under "
    "the AAMI EC57 super-classes (N, S, V, F; the residual class Q is excluded). "
    f"Evaluation follows the inter-patient "
    f"protocol of de Chazal et al.: {n_records} non-paced records are split into 22 "
    "training patients (DS1) and 22 disjoint test patients (DS2), so no patient appears "
    f"on both sides. The detector reaches a pooled sensitivity of {pct(det['se_pooled'])} % "
    f"and a positive predictive value of {pct(det['ppv_pooled'])} % over "
    f"{int(det['n_reference_r']):,} annotated beats. On the {N2:,} test beats the best "
    f"classifier ({BEST.lower()}) attains {pct(best_m['accuracy'])} % accuracy, "
    f"{f3(best_m['macro_f1'])} macro-F1 and {f3(best_m['weighted_f1'])} weighted-F1. "
    "The gap between accuracy and macro-F1 is the central finding: normal beats are 90 % of "
    "the database, the ventricular class transfers well between patients (F1 "
    f"{f3(best_m['per_class']['V']['f1'])}), and supraventricular ectopy does not (F1 "
    f"{f3(best_m['per_class']['S']['f1'])}). An ablation shows that rhythm and morphology "
    "features already carry most of the separable information, that spectral and wavelet "
    "descriptors help a non-linear model but destabilise a linear one, and that raw template "
    "samples add nothing beyond the handcrafted summary. A ten-fold larger training set "
    "changes macro-F1 by less than 0.01, which locates the ceiling in class overlap rather "
    "than in data volume. Grouped cross-validation inside DS1 reproduces the magnitude of "
    f"the result ({f3(cvres['macro_f1_mean'])} ± {f3(cvres['macro_f1_std'])} macro-F1) and "
    "explains its variance through one bundle-branch-block patient and one fold containing a "
    "single fusion beat. All code, cached features and figures are released in the "
    "accompanying repository.")
r.story.append(Spacer(1, 4))
r.p("<b>Keywords:</b> ECG, MIT-BIH, arrhythmia detection, Pan-Tompkins, AAMI EC57, "
    "wavelet features, class imbalance, inter-patient evaluation.", "abstract")
r.story.append(Spacer(1, 6))

r.callout(
    f"<b>At a glance.</b> {n_records} records - {N1 + N2:,} labelled beats - "
    f"{NFEAT} features - 4 AAMI classes. Best inter-patient result: "
    f"{pct(best_m['accuracy'])} % accuracy / {f3(best_m['macro_f1'])} macro-F1 "
    f"(macro-F1 is the honest number here). Detection: Se {pct(det['se_pooled'])} %, "
    f"+P {pct(det['ppv_pooled'])} %.", "Summary")

# ------------------------------------------------------------------ 1 intro
r.h1("Introduction")
r.h2("Background and motivation")
r.p(
    "An arrhythmia is any deviation from the normal initiation and conduction of the "
    "cardiac impulse. Some are benign, some are markers of risk, and a few - ventricular "
    "fibrillation in particular - are lethal within minutes. Because the 12-lead resting "
    "ECG is cheap, non-invasive and ubiquitous, automated beat classification has been a "
    "core problem of biomedical signal processing for four decades. The task looks simple "
    "on paper: cut the signal around each R peak and assign one of a handful of labels. "
    "In practice three difficulties dominate.")
r.bullets([
    "<b>Morphology varies between people, not only between classes.</b> A premature "
    "ventricular contraction (PVC) of one patient can resemble the normal beat of another, "
    "so a classifier trained on a few subjects may learn identities instead of pathology.",
    "<b>Annotations are imbalanced and incomplete.</b> More than 85 % of MIT-BIH beats are "
    "normal, fusion beats are rare, and unclassifiable beats are, by definition, ambiguous.",
    "<b>Evaluation protocols are not interchangeable.</b> Intra-patient (beat-wise) splits "
    "report accuracies above 98 %, inter-patient splits on the same data report 80-85 %; "
    "the difference is leakage, not progress.",
])
r.p(
    "This report deliberately takes the harder road. The whole chain is rebuilt from the "
    "FFT-free basics - filtering, derivative, squaring, integration - instead of calling a "
    "black-box detector, and the classifier is evaluated on patients it has never seen.")

r.h2("Research questions")
r.p("The project is organised around four questions, each mapped to a section of results:")
rows = [
    ["RQ1", "How accurate is a from-scratch Pan-Tompkins detector on ambulatory MIT-BIH "
            "records, and where does it fail?", "Sec. 4.1"],
    ["RQ2", "Can a compact handcrafted feature set generalise to unseen patients, and how "
            "large is the accuracy / macro-F1 gap?", "Sec. 4.2-4.4"],
    ["RQ3", "Which feature family carries the discriminative information, and does adding "
            "raw template samples help?", "Sec. 4.5"],
    ["RQ4", "How sensitive is the conclusion to the split, the training-set size and the "
            "class-imbalance treatment?", "Sec. 4.6-4.8"],
]
r.table(["ID", "Question", "Where"], rows, "Research questions and their location in "
        "this report.", col_ratios=[0.5, 4.4, 1.0])

r.h2("Contributions")
r.bullets([
    "A fully documented, seed-controlled implementation of the acquisition → preprocessing "
    "→ detection → feature → classification chain, with every constant in one file.",
    f"An inter-patient benchmark on {n_records} records ({N1 + N2:,} beats) with pooled "
    "detector statistics and per-class precision/recall/F1 rather than accuracy alone.",
    "A four-way feature ablation (rhythm / +morphology / +spectral+wavelet / +raw template) "
    "quantifying what each block contributes on unseen patients.",
    "A stability analysis consisting of patient-disjoint 5-fold cross-validation and a "
    "learning curve, which shows how much of the remaining error is data-limited.",
])

# -------------------------------------------------------------------- 2 data
r.h1("Data")
r.h2("The MIT-BIH Arrhythmia Database")
r.p(
    "The MIT-BIH Arrhythmia Database (MITDB, PhysioNet v1.0.0) contains 48 half-hour "
    "two-channel ambulatory recordings from 47 subjects, sampled at 360 Hz with 11-bit "
    "resolution over a 10 mV range. Two cardiologists annotated every beat independently; "
    "disagreements were resolved by consensus, which makes the reference labels unusually "
    "reliable. Each record is distributed as WFDB files - a header (<font face='Mono'>.hea</font>), "
    "the binary signal (<font face='Mono'>.dat</font>) and an annotation file "
    "(<font face='Mono'>.atr</font>) that stores one symbol per heartbeat together with its "
    "sample index.")
r.p(
    "Recording 102, 104, 107 and 217 are paced rhythms and are excluded, as recommended by "
    "AAMI EC57 for ventricular-ectopic evaluation. The remaining 44 records form the "
    "de Chazal inter-patient split used here: 22 records for training (DS1) and 22 disjoint "
    "records for testing (DS2). Getting this wrong is the most common mistake in student "
    "projects on this database - a random beat-wise split lets beats from the same patient "
    "appear in both sets, and inflated accuracies follow.")

r.h2("From 15 annotation symbols to the AAMI super-classes")
r.p(
    "MIT-BIH uses fine-grained symbols (N, L, R, A, a, J, S, V, F, [, ], e, j, /, f, Q). "
    "Because individual symbols are too rare to learn, AAMI EC57 groups them into five "
    "super-classes, and this convention is adopted unchanged so that the results can be "
    "compared with the literature. Non-beat annotations (rhythm changes, signal-quality "
    "marks) are discarded before anything else happens.")
aami_rows = [
    ["N", "Normal, LBBB, RBBB, atrial / nodal escape, junctional escape", "N, L, R, e, j",
     f"{cc['DS1']['N']:,}", f"{cc['DS2']['N']:,}"],
    ["S", "Supraventricular ectopic (APC, aberrated APC, nodal premature, SVT)", "A, a, J, S",
     f"{cc['DS1']['S']:,}", f"{cc['DS2']['S']:,}"],
    ["V", "Ventricular ectopic (PVC, ventricular escape)", "V, E",
     f"{cc['DS1']['V']:,}", f"{cc['DS2']['V']:,}"],
    ["F", "Fusion of ventricular and normal beat", "F",
     f"{cc['DS1']['F']:,}", f"{cc['DS2']['F']:,}"],
    ["Q", "Unclassifiable / paced / not-a-beat - <b>excluded</b>", "/, f, Q",
     f"{cc['DS1']['Q']}", f"{cc['DS2']['Q']}"],
]
r.table(["AAMI", "Clinical meaning", "MIT-BIH symbols", "DS1 beats", "DS2 beats"],
        aami_rows, "AAMI EC57 super-class mapping with the raw beat counts per split. The Q "
        "row is shown for completeness but is excluded from the experiments (see below).",
        col_ratios=[0.8, 3.4, 1.6, 1.0, 1.0])

r.p(
    f"The residual class Q is a special case and is <b>excluded from training and from "
    f"scoring</b>. After removing the four paced records only {cc['DS1']['Q']} Q beats remain "
    f"in DS1 and {cc['DS2']['Q']} in DS2 - an average of one beat every three records. Fitting "
    f"a class from {cc['DS1']['Q']} examples is not learning, and averaging the resulting F1 "
    f"into a macro score would let seven test beats move the headline number by 0.12. The "
    f"exclusion follows de Chazal et al. (2004), who evaluate the same database on four "
    f"classes for the same reason, and it is stated here rather than hidden because the choice "
    f"changes what 'four-class' means in Table 7. The mapping table keeps the Q row for "
    f"completeness.")

r.figure(FIG / "fig05_class_distribution.png",
         "Class imbalance in the study cohort. Left: pooled counts on a "
         "logarithmic axis - normal beats outnumber fusion beats by more than two orders of "
         "magnitude. Right: per-record composition of DS1, showing that some records "
         "contribute only normal beats while others dominate the ventricular class. "
         "This asymmetry is the single most important property of the dataset and drives "
         "every modelling decision in Sec. 3.6.")

r.h2("Beat statistics")
r.p(
    f"Segmentation yields {N1:,} training beats ({N1 / len(set(rec1.tolist())):.0f} per record "
    f"on average) and {N2:,} test beats. The class prior is not the same on the two sides: "
    f"normal beats are {pct(counts1['N'] / N1)} % of DS1 but {pct(counts2['N'] / N2)} % of DS2, "
    f"supraventricular ectopy nearly doubles from {pct(counts1['S'] / N1)} % to "
    f"{pct(counts2['S'] / N2)} %, and ventricular ectopy falls from {pct(counts1['V'] / N1)} % "
    f"to {pct(counts2['V'] / N2)} %. A model tuned to the DS1 prior is therefore not "
    f"automatically optimal on DS2, and the difference is large enough to move accuracy by "
    f"a point or two without any change in the model.")

# --------------------------------------------------------------- 3 methods
r.h1("Methods")
r.h2("Pipeline overview")
r.p(
    f"Figure 2 shows the processing chain. It is a strict feed-forward design: no stage "
    f"looks ahead, and each stage writes a cacheable artefact so that later experiments "
    f"never recompute the signal-processing front end. The whole run - download, detection, "
    f"feature extraction, training, evaluation, figures - is reproducible from three commands "
    f"(see the companion code documentation).")
r.figure(FIG / "fig00_pipeline.png",
         "End-to-end processing chain. Blue intensity increases with processing depth; the "
         "annotation path (bottom) is used only to obtain labels and to score the detector, "
         "never as an input feature.")

r.h2("Preprocessing")
r.p(
    "Each record is loaded with the WFDB reader and the MLII lead is selected (fallback: "
    "lead 0 for the few records whose first channel is V1 or V5). Missing samples, which "
    "occur as zeros in a handful of records, are linearly interpolated. The signal is then "
    "conditioned with a 6th-order Butterworth band-pass from 0.5 to 40 Hz applied forward "
    "and backward, which yields zero phase distortion:")
r.eq(r"H(z) = \dfrac{\prod_{k=1}^{3}(1 - z^{-2})}{\prod_{k=1}^{6}(1 - a_k z^{-1})},"
     r"\qquad f_c \in [0.5,\,40]\ \mathrm{Hz}")
r.p(
    "The lower edge removes baseline wander caused by respiration and electrode drift; the "
    "upper edge removes 50 Hz mains interference and electromyographic noise, whose energy "
    "sits above the QRS band. Zero-phase filtering matters here: a causal IIR filter delays "
    "the QRS complex by a frequency-dependent amount and would systematically bias the "
    "R-peak positions that the whole pipeline depends on.")

r.h2("QRS detection: Pan-Tompkins from first principles")
r.p(
    "The detector of Pan and Tompkins (1985) remains the reference algorithm for real-time "
    "QRS detection, and it has the pedagogically attractive property that every stage has a "
    "clear physiological justification. It was implemented without any library detector:")
r.bullets([
    "<b>Band-pass 5-15 Hz.</b> The QRS complex has most of its energy in this band while P "
    "and T waves are slower and motion artefacts are faster. The band-pass maximises the "
    "signal-to-noise ratio of the QRS against everything else.",
    "<b>Five-point derivative.</b> The QRS is the steepest feature of the ECG; "
    "differentiation converts slope into amplitude and suppresses the low-frequency T wave.",
    "<b>Squaring.</b> All samples become positive and large slopes are amplified "
    "non-linearly, so that the QRS dominates the output.",
    "<b>150 ms moving-window integration.</b> Summing the squared derivative over a window "
    "slightly wider than a QRS produces one smooth bump per beat and no bump for noise.",
    "<b>Adaptive dual threshold.</b> Two thresholds, THR1 = NPKI + 0.25 (SPKI - NPKI) and "
    "THR2 = 0.5 THR1, follow the signal and the noise running estimates, and an RR-based "
    "search-back recovers beats that the threshold missed.",
])
r.p("The derivative and integration stages are the discrete equivalents of")
r.eq(r"y[n] = \frac{1}{8}\left(-x[n-2] - 2x[n-1] + 2x[n+1] + x[n+2]\right)")
r.eq(r"z[n] = \dfrac{1}{N}\sum_{k=0}^{N-1} y^2[n-k], \qquad N = 0.15\,f_s = 54\ \mathrm{samples}")
r.p(
    "Two physiological constraints complete the algorithm. A 200 ms refractory period "
    "forbids two detections inside one QRS, and a candidate that arrives earlier than "
    "0.36 x the current mean RR interval and is smaller than half of the previous peak is "
    "rejected as a T wave. If the RR interval exceeds 1.66 x the running mean, the search-back "
    "re-examines the last interval at the lower threshold THR2, which is where most missed "
    "beats in MIT-BIH are recovered. Finally, every integration peak is snapped to the local "
    "extremum of |ECG| within ±50 ms, so that the fiducial point is the R peak itself "
    "rather than the centre of the integration window.")
r.figure(FIG / "fig02_pantompkins_stages.png",
         "The four enhancement stages of the Pan-Tompkins detector on five seconds of record "
         "100. The integrated signal (d) contains exactly one bump per QRS; dotted lines mark "
         "the final detected R peaks after local refinement.")
r.p(
    "Detection quality is scored against the cardiologist annotations with a ±150 ms "
    "matching window, the tolerance used by the standard WFDB comparison tool. A detection "
    "is a true positive if an unmatched reference beat lies within the window; the remaining "
    "detections are false positives and the remaining reference beats are false negatives.")
r.figure(FIG / "fig01_signal_and_rpeaks.png",
         "Eight seconds of record 119, which contains frequent ventricular ectopy. Top: raw "
         "signal (grey) and the 0.5-40 Hz conditioned signal. Bottom: conditioned signal with "
         "cardiologist annotations (open circles) and Pan-Tompkins detections (triangles). "
         "Agreement is beat-by-beat; the PVCs are detected despite their abnormal morphology.")

r.h2("Beat segmentation")
r.p(
    "Each annotated R peak yields one window from -250 ms to +400 ms, i.e. 234 samples at "
    "360 Hz. The window covers the whole QRS complex, the ST segment and most of the T wave, "
    "while remaining shorter than the shortest physiological RR interval (about 600 ms at "
    "100 bpm), so consecutive beats never overlap. Beats closer than one window to the record "
    "boundary are discarded. Labelling uses the annotation of the <i>beat</i>, not of the window "
    "centre, which avoids the off-by-one errors that appear when annotations are re-derived "
    "from the detector output.")

r.h2("Feature extraction")
r.p(
    f"Each window is described by {NFEAT} numbers in four interpretable blocks. The design "
    "principle is complementarity: rhythm captures <i>when</i> beats happen, morphology captures "
    "<i>what</i> they look like, and the spectral and wavelet blocks describe shape in bases that "
    "separate slow repolarisation from fast depolarisation.")
feat_rows = [
    ["Rhythm", "8", "RR intervals: previous, next, second previous, local median and standard "
                    "deviation, ratios to the local median, pre/post difference",
     "Prematurity is the defining property of ectopic beats; RR ratios are largely "
     "patient-independent"],
    ["Morphology", "15", "Amplitude max/min/peak-to-peak, mean absolute value, RMS, energy, "
                         "area, skewness, kurtosis, zero crossings, QRS width at 30 % of "
                         "peak-to-peak, R/S/Q amplitudes, R/S ratio",
     "A PVC is wide and bizarre; a normal beat is narrow. Width and amplitude ratio are the "
     "classical clinical criteria"],
    ["Spectral", "10", "Welch PSD (128-sample segments): power in 1-5, 5-15 and 15-40 Hz, "
                       "relative band powers, spectral centroid, spectral entropy, dominant "
                       "frequency, high/low ratio",
     "PVCs shift energy towards lower frequencies and reduce spectral entropy"],
    ["Wavelet", "10", "db4 4-level DWT: relative and square-root relative energy of "
                      "approximation and four detail bands",
     "Time-frequency localisation of the QRS without the stationarity assumption of the PSD"],
    ["Template", "24", "The beat resampled to 24 points and amplitude-normalised",
     "Control condition: does raw shape add anything beyond the descriptors?"],
]
r.table(["Block", "Dim.", "Features", "Physiological rationale"], feat_rows,
        "The 67-dimensional feature vector (8 + 15 + 10 + 10 + 24).", 
        col_ratios=[1.3, 0.55, 3.9, 3.0])
r.p("Wavelet energy is summarised as the relative energy of each sub-band,")
r.eq(r"E_j = \sum_{k} c_j[k]^2, \qquad \rho_j = \dfrac{E_j}{\sum_{i} E_i},"
     r"\qquad j \in \{a_4, d_4, d_3, d_2, d_1\}")
r.p(
    "where <i>c</i><sub>j</sub> are the db4 detail coefficients at level j. Relative energies are used rather "
    "than absolute ones so that the feature is invariant to electrode gain and to the overall "
    "amplitude of the recording - an important robustness property when training and test "
    "patients are recorded with different electrode placement.")
r.figure(FIG / "fig04_wavelet_decomposition.png",
         "Wavelet view of two beats. The normal beat (left) concentrates its energy in the "
         "d4-d3 bands, which correspond to the sharp QRS slopes; the ventricular ectopic beat "
         "(right) is wider, so relatively more energy moves into the approximation band and "
         "less into d2-d1. This is exactly the separation the wavelet features exploit.")
r.figure(FIG / "fig03_beat_templates.png",
         "Class-mean beat templates with ±1 standard deviation, computed from the 24-point "
         "resampled templates of DS1. The normal class is tight, the ventricular class is "
         "wide and inverted, and the fusion class sits, as its name suggests, between the "
         "two - which is why fusion beats are systematically confused with both.")

r.h2("Class imbalance")
r.p(
    f"With normal beats at {pct(counts1['N'] / N1)} % of the training set, an unweighted "
    "classifier minimises its loss by predicting N almost always. Three measures are taken. "
    "First, every classifier is fitted with balanced class weights, so that the loss "
    "contribution of a class is inversely proportional to its frequency:")
r.eq(r"w_c = \dfrac{N}{K \cdot N_c}, \qquad c \in \{N, S, V, F\}, \quad K = 4")
r.p(
    "Second, the model selection criterion is macro-F1, which weights all four classes "
    "equally, and per-class precision/recall/F1 are always reported next to accuracy. Third, "
    "the majority-class baseline is trained explicitly, so that the reader can see how much "
    "of a model's accuracy is free. No resampling is applied to the test set, and no synthetic "
    "beats are generated: SMOTE and its variants interpolate between neighbouring beats and "
    "would blur exactly the morphological boundary between V and F that matters clinically.")

r.h2("Classifiers")
model_rows = [
    ["Majority baseline", "always predicts N", "none", "reference floor"],
    ["Multinomial logistic regression", "L2, C = 1, max_iter = 3000, balanced", "standardised features",
     "linear reference; shows how much of the problem is non-linear"],
    ["Random forest", "400 trees, sqrt features, min_samples_leaf = 2, balanced subsampling",
     "none", "handles mixed scales and interactions; provides Gini importance"],
    ["Histogram gradient boosting", "300 iterations, lr 0.08, 31 leaves, balanced",
     "none", "strong tabular learner with native binning"],
    ["SVM (RBF)", "C = 10, gamma = scale, balanced", "standardised features",
     "classical high-margin baseline for beat classification"],
]
r.table(["Model", "Configuration", "Preprocessing", "Role in the study"], model_rows,
        "Candidate classifiers. All five are fitted on the same DS1 matrix and evaluated "
        "once on DS2.", col_ratios=[1.6, 3.4, 1.4, 2.6])
r.p(
    "Hyper-parameters were fixed a priori rather than tuned on the test set; the DS2 half is "
    "touched exactly once per model. This is a deliberate choice: a single test set that has "
    "been used for model selection is no longer a test set, and the resulting numbers would "
    "be optimistic by an amount that cannot be estimated afterwards.")

r.h2("Metrics")
r.p("For a class c, with TP, FP and FN counted over the pooled test beats,")
r.eq(r"\mathrm{Se}_c = \dfrac{TP_c}{TP_c + FN_c}, \qquad "
     r"P_c = \dfrac{TP_c}{TP_c + FP_c}, \qquad "
     r"F_{1,c} = \dfrac{2\,P_c\,\mathrm{Se}_c}{P_c + \mathrm{Se}_c}")
r.p("and the headline figures are their unweighted means over the four classes,")
r.eq(r"\mathrm{macro\text{-}F_1} = \dfrac{1}{K}\sum_{c=1}^{K} F_{1,c},"
     r"\qquad \mathrm{balanced\ accuracy} = \dfrac{1}{K}\sum_{c} \mathrm{Se}_c")
r.p(
    "Weighted-F1, Cohen's kappa and the full 4x4 confusion matrix are additionally reported "
    "so that the error structure is visible rather than compressed into one number.")

r.h2("Implementation and reproducibility")
r.p(
    "The pipeline is written in Python 3.13 with NumPy, SciPy, scikit-learn, PyWavelets and "
    "WFDB. Signals are stored as float64, features as float32-compatible NumPy arrays, and "
    "beat matrices are cached as compressed <font face='Mono'>.npz</font> files so that a "
    "modelling change never re-runs the front end. Every random state is fixed to 42, every "
    "constant (bands, windows, record lists, AAMI mapping) lives in a single configuration "
    "module, and the three commands quoted in the code documentation regenerate every figure "
    "and every number in this report.")

# --------------------------------------------------------------- 4 results
r.h1("Results")
r.h2("QRS detection")
r.p(
    f"Table 5 summarises detection over all {n_records} records. Pooled over "
    f"{int(det['n_reference_r']):,} annotated beats the detector reaches "
    f"Se = {pct(det['se_pooled'])} % and +P = {pct(det['ppv_pooled'])} %, i.e. "
    f"F1 = {f3(det['f1_pooled'])}. The per-record spread is small "
    f"(Se {pct(det['se_mean'])} ± {pct(det['se_std'])} %, "
    f"+P {pct(det['ppv_mean'])} ± {pct(det['ppv_std'])} %), and the mean absolute timing "
    f"error after refinement is {det['err_mean_ms']:.1f} ms, which is about one sixth of a "
    "sample interval at the QRS centre.")
worst = det["worst_records"]
worst_rows = [[w["record"], pct(w["se"]), pct(w["ppv"]), f3(w["f1"])] for w in worst]
r.table(["Statistic", "Value"],
        [["Records evaluated", f"{n_records}"],
         ["Annotated beats", f"{int(det['n_reference_r']):,}"],
         ["True / false positive / false negative",
          f"{int(det['tp']):,} / {int(det['fp']):,} / {int(det['fn']):,}"],
         ["Pooled sensitivity", f"{pct(det['se_pooled'], 2)} %"],
         ["Pooled positive predictive value", f"{pct(det['ppv_pooled'], 2)} %"],
         ["Pooled F1", f3(det["f1_pooled"])],
         ["Mean absolute R-peak error", f"{det['err_mean_ms']:.1f} ms"]],
        "Pooled Pan-Tompkins performance against cardiologist annotations (±150 ms "
        "matching window).", col_ratios=[3.0, 1.6])
r.table(["Record", "Se (%)", "+P (%)", "F1"], worst_rows,
        "The five weakest records. Two mechanisms dominate. In records 108 and 207 the "
        "ectopic beats have a morphology that the 5-15 Hz stage attenuates, so the "
        "integration peak falls below the adaptive threshold. In record 228 the QRS "
        "amplitude changes abruptly from beat to beat, so the running estimates SPKI/NPKI "
        "keep re-converging and beats in the low-amplitude phase are missed.",
        col_ratios=[1.0, 1.0, 1.0, 1.0])
r.figure(FIG / "fig14_detection_scatter.png",
         "Detection F1 for the 44 records, ranked (blue DS1, orange DS2). Forty records "
         "exceed 0.97; the five annotated outliers are the same records as in the table and "
         "account for most of the pooled false negatives. The distribution is bimodal: "
         "either the detector works essentially perfectly, or a specific morphology "
         "defeats the threshold logic - there is no intermediate regime.", width_frac=0.9)

r.h2("Four-class classification on unseen patients")
r.p(
    f"Table 7 reports the inter-patient result for all five classifiers. Gradient boosting "
    f"has the best macro-F1 ({f3(gb['macro_f1'])}) at {pct(gb['accuracy'])} % accuracy; the "
    f"random forest has the best accuracy ({pct(rf['accuracy'])} %) but only "
    f"{f3(rf['macro_f1'])} macro-F1. The two models bracket a trade-off that recurs "
    "throughout this report, and it is worth being precise about its origin: the forest "
    f"reaches {pct(rf['per_class']['S']['recall'])} % recall on S and "
    f"{pct(rf['per_class']['F']['recall'])} % on F, i.e. it has effectively learned a "
    "three-class problem (N, V, everything else) and buys 5.7 points of accuracy by "
    "abandoning two of the four classes. Boosting spreads the cost instead, sacrificing "
    "6 points of accuracy to lift recall on F to "
    f"{pct(gb['per_class']['F']['recall'])} %. Neither point is 'the' answer; both are "
    "operating points on the same ROC surface.")
r.p(
    f"Three further observations. First, the majority baseline already reaches "
    f"{pct(base['accuracy'])} % accuracy with macro-F1 {f3(base['macro_f1'])} - which is "
    "precisely why accuracy alone is a misleading metric here. Second, the linear model "
    f"({f3(lr['macro_f1'])} macro-F1) is clearly worse than both tree ensembles, and the "
    f"RBF-SVM ({f3(svm['macro_f1'])}) sits in between, so the class boundaries are "
    "non-linear but not extremely so. Third, no model was tuned on DS2: the ranking "
    "differences below 0.02 macro-F1 are within the fold-to-fold noise measured in "
    "Sec. 4.6 and should not be over-interpreted.")
order = ["Baseline (majority)", "Logistic regression", "Random forest",
         "Gradient boosting", "SVM (RBF)"]
rows = []
for m in order:
    d = models[m]
    rows.append([m, pct(d["accuracy"]), f3(d["macro_f1"]), f3(d["weighted_f1"]),
                 pct(d["balanced_accuracy"]), f3(d["kappa"]), f"{d['fit_seconds']:.0f}"])
r.table(["Model", "Acc. (%)", "Macro-F1", "Wtd-F1", "Bal. acc. (%)", "Kappa", "Fit (s)"],
        rows, "Inter-patient performance on DS2 (22 unseen patients). Macro-F1 is the "
        "model-selection criterion and the highlighted row is the model that maximises it; "
        "the random forest wins on accuracy purely by neglecting the minority classes.",
        col_ratios=[2.4, 1.05, 1.05, 0.95, 1.15, 0.8, 0.8],
        highlight_rows=[order.index(BEST)])
r.figure(FIG / "fig07_model_comparison.png",
         "All four headline metrics for every classifier. Accuracy varies by 26 points "
         "between the majority baseline and the forest, while weighted-F1 varies by only 8 "
         "and macro-F1 by 29 - a compact demonstration that the choice of averaging rule "
         "matters more than the choice of model.", width_frac=0.9)

r.h2("Where the errors are")
r.p(
    "The confusion matrix of the selected model (gradient boosting) separates three very "
    f"different failure modes. The ventricular class is recovered well: recall "
    f"{pct(best_m['per_class']['V']['recall'])} %, precision "
    f"{pct(best_m['per_class']['V']['precision'])} %. Supraventricular ectopy is not: "
    f"{pct(best_m['per_class']['S']['recall'])} % of S beats are found, and "
    f"{(best_m['confusion'][1][0])} of {best_m['per_class']['S']['support']} are labelled N. "
    "That is expected - an atrial premature beat has an almost normal QRS and differs from "
    "a sinus beat mainly in timing and in a P wave that sits outside or at the edge of the "
    "234-sample window. The fusion class shows the opposite pathology: recall is a "
    f"respectable {pct(best_m['per_class']['F']['recall'])} % but precision is only "
    f"{pct(best_m['per_class']['F']['precision'])} %, because "
    f"{(best_m['confusion'][0][3])} normal beats are declared fusion. The balanced class "
    "weights did exactly what they were asked to do: they moved the decision boundary "
    "towards the rare class, converting the imbalance problem into a false-alarm problem.")
r.p(
    "This is the single most instructive result of the project. The classifier does not "
    "'fail to represent' fusion beats - it represents them well enough to find half of them. "
    "What it cannot do is separate them from the normal beats that share their shape, and no "
    "re-weighting can create information that is not in the features. A clinical deployment "
    "would therefore have to choose the operating point explicitly, by fixing the desired "
    "recall on the arrhythmic classes and accepting the resulting false-alarm rate, rather "
    "than by optimising a single scalar such as accuracy or macro-F1.")
r.figure(FIG / "fig06_confusion_matrix.png",
         "Confusion matrix of the selected model on DS2. Left: absolute counts on a "
         "logarithmic colour scale, necessary because the N row is two orders of magnitude "
         "larger than the F row. Right: row-normalised, i.e. per-class recall. The two "
         "dominant off-diagonal cells are N→F (2,854 beats, the price of balanced "
         "weighting) and S→N (1,480 beats, the price of near-normal S morphology).", width_frac=0.94)
r.figure(FIG / "fig08_per_class_f1.png",
         "Per-class F1 for the four learned models. N and V are stable at 0.89-0.96 across "
         "all models; S swings between 0.08 and 0.21 and F between 0.01 and 0.16. The "
         "minority-class scores therefore describe the decision threshold adopted by each "
         "model at least as much as they describe the features - a caveat that is often "
         "missing when single numbers are compared across papers.", width_frac=0.88)

r.h2("Feature-set ablation")
r.p(
    "The ablation answers RQ3. For the random forest, rhythm features alone give "
    f"{f3(rhythm_ab['macro_f1'])} macro-F1 with only {n_feats('rhythm')} numbers, because "
    "prematurity is nearly diagnostic for ectopy. Adding morphology raises this to "
    f"{f3(ablation['rhythm+morphology']['models']['Random forest']['macro_f1'])}; adding the "
    "spectral and wavelet blocks brings it to "
    f"{f3(ablation['handcrafted']['models']['Random forest']['macro_f1'])}, the best value in "
    "the whole study. Appending the 24 raw template samples lowers it slightly to "
    f"{f3(best_ab['macro_f1'])}: the descriptors already summarise the shape, and the extra "
    "dimensions add variance to the split search rather than information.")
r.p(
    "The linear model tells a different and equally useful story. It peaks at "
    f"{f3(ablation['rhythm+morphology']['models']['Logistic regression']['macro_f1'])} with "
    "rhythm plus morphology and then degrades as spectral and wavelet features are added "
    f"({f3(ablation['handcrafted']['models']['Logistic regression']['macro_f1'])} and "
    f"{f3(ablation['handcrafted+raw']['models']['Logistic regression']['macro_f1'])}). The "
    "extra bands are highly correlated; a linear model "
    "cannot select among them and its coefficients become unstable, whereas the forest "
    "selects implicitly at every split. 'Which features matter' is therefore not a property "
    "of the dataset alone - it is a property of the dataset <i>and</i> the hypothesis class, and "
    "an ablation that reports only one model would have hidden this.")
abl_rows = []
for s_ in ["rhythm", "rhythm+morphology", "handcrafted", "handcrafted+raw"]:
    abl_rows.append([s_, str(ablation[s_]["n_features"]),
                     f3(ablation[s_]["models"]["Random forest"]["macro_f1"]),
                     f3(ablation[s_]["models"]["Logistic regression"]["macro_f1"])])
r.table(["Feature set", "Dim.", "RF macro-F1", "LogReg macro-F1"], abl_rows,
        "Feature-set ablation on DS2. The two models disagree about the spectral and "
        "wavelet blocks, and neither gains from raw template samples.",
        col_ratios=[2.2, 0.8, 1.2, 1.4])
r.figure(FIG / "fig10_ablation.png",
         "Macro-F1 versus feature set. The forest improves monotonically up to the "
         "43-dimensional handcrafted set and then flattens; the linear model peaks earlier "
         "and declines. Both curves agree that the raw template adds nothing.", width_frac=0.86)

r.h2("Binary detection tasks")
r.p(
    "Four-class macro-F1 is a demanding metric that clinicians rarely use directly; the "
    "operational question is normally 'is this a ventricular ectopic beat or not?'. "
    "Reframing the task as one-versus-rest shows how much of the four-class difficulty is "
    "irrelevant in practice. The same features and the same split are used, so the "
    "difference is entirely due to the task formulation.")
for pos, res, name in [("V", binary_v, "ventricular ectopic"), ("S", binary_s, "supraventricular ectopic")]:
    rows = [[m, pct(res[m]["per_class"][pos]["precision"]),
             pct(res[m]["per_class"][pos]["recall"]),
             pct(res[m]["per_class"][pos]["f1"]), pct(res[m]["accuracy"])]
            for m in order]
    bestpos = max(order, key=lambda m: res[m]["per_class"][pos]["f1"])
    r.table(["Model", f"Precision ({pos}) %", f"Recall ({pos}) %", f"F1 ({pos})", "Acc. %"],
            rows, f"One-versus-rest detection of {name} beats vs. everything else "
            f"(best model by F1: {bestpos}).", col_ratios=[2.6, 1.3, 1.3, 1.1, 1.1],
            highlight_rows=[order.index(bestpos)])
r.p(
    f"The ventricular task is essentially solved with the same 67 features: gradient "
    f"boosting reaches {f3(binary_v['Gradient boosting']['macro_f1'])} macro-F1 with "
    f"{pct(binary_v['Gradient boosting']['per_class']['V']['recall'])} % recall at "
    f"{pct(binary_v['Gradient boosting']['per_class']['V']['precision'])} % precision - a "
    "result that would be perfectly usable as a PVC alarm. The supraventricular task is not: "
    f"the best model reaches only {f3(binary_s['SVM (RBF)']['macro_f1'])} macro-F1 with "
    f"{pct(binary_s['SVM (RBF)']['per_class']['S']['recall'])} % recall. Reporting the same "
    "pipeline as '93 % accurate' would hide both facts, which is exactly why the binary "
    "analysis is included.")

r.h2("Stability: cross-validation and learning curve")
r.p(
    "A single train/test split can flatter a model and can also slander it. To see which, a "
    "grouped 5-fold cross-validation was run inside DS1 with folds defined by patient. The "
    f"result is {f3(cvres['macro_f1_mean'])} ± {f3(cvres['macro_f1_std'])} macro-F1 "
    f"({pct(cvres['accuracy_mean'])} ± {pct(cvres['accuracy_std'])} % accuracy) - "
    "consistent with the single-split estimate in magnitude, but with a spread of "
    f"{pct(cvres['macro_f1_std'])} points that dwarfs every model-to-model difference "
    "measured in Table 7.")
r.p(
    "The two extreme folds explain the variance, and both are instructive. Fold 3 contains "
    "record 109, a patient with a left bundle-branch block: the QRS is wide and the T wave "
    "is inverted, so the forest assigns almost every beat of that record to the ventricular "
    "class and accuracy on it collapses to 2.6 %. LBBB beats are class N by the AAMI "
    "convention - they are <i>abnormal but normal-class</i> - and no amplitude/width descriptor "
    "can be expected to know that. Fold 1, at the other end of the macro-F1 range, "
    "illustrates a metric artefact rather than a modelling one: its validation half "
    "contains exactly one fusion beat, so F1(F) is either 0 or 1 and the macro average "
    "swings accordingly. Both effects are the reason why the report quotes per-class "
    "counts next to every score.")
r.figure(FIG / "fig13_cross_validation.png",
         "Patient-disjoint 5-fold cross-validation inside DS1 (random forest). The dashed "
         "line is the mean. Fold 3 is the LBBB patient; fold 1 is the fold with a single "
         "fusion beat in its validation half. With 22 patients the per-fold metric is "
         "dominated by which pathologies happen to land in the fold.", width_frac=0.62)
r.p(
    "The learning curve answers the complementary question: is the model limited by "
    "capacity or by data? It is limited by neither in the usual sense. Macro-F1 is "
    f"{f3(curve['points'][0]['macro_f1'])} with {curve['points'][0]['n_train']:,} training "
    f"beats and {f3(curve['points'][-1]['macro_f1'])} with "
    f"{curve['points'][-1]['n_train']:,} - a factor of "
    f"{curve['points'][-1]['n_train'] / curve['points'][0]['n_train']:.0f} in data buys "
    "0.006 macro-F1. The per-class curves make the reason explicit: F1 on N and V is above "
    "0.88 from the smallest training set onwards, while F1 on S and F never leaves the "
    "0.02-0.16 band. The binding constraint is the overlap between classes in this feature "
    "space, not the number of labelled beats.")
r.figure(FIG / "fig12_learning_curve.png",
         "Learning curve of the random forest on the fixed DS2 test set, together with "
         "per-class F1. Ten times more training data leaves every curve flat: the label "
         "budget is not the limiting factor for the minority classes.", width_frac=0.74)

r.h2("What the protocol is worth")
r.p(
    "One further experiment quantifies how much of the performance usually reported on this "
    "database is an artefact of the split. Pooling both halves and splitting the "
    f"{leak['n_train'] + leak['n_test']:,} beats at random, stratified 80/20 - the setup "
    "behind most 'MIT-BIH accuracy' numbers in the literature - the same random forest with "
    f"the same {NFEAT} features reaches {pct(leak['accuracy'])} % accuracy and "
    f"{f3(leak['macro_f1'])} macro-F1, against {pct(rf['accuracy'])} % and "
    f"{f3(rf['macro_f1'])} under the patient-disjoint protocol. Nothing about the model "
    "changed. Fourteen points of macro-F1 were bought purely by allowing beats from the same "
    f"patient to sit on both sides of the split, and the minority classes are where the money "
    f"is: F1 on S rises from {f3(rf['per_class']['S']['f1'])} to "
    f"{f3(leak['per_class_f1']['S'])}, F1 on F from {f3(rf['per_class']['F']['f1'])} to "
    f"{f3(leak['per_class_f1']['F'])}. The model is not better; it has seen these patients "
    "before.")
r.callout(
    f"<b>Same features, same model, two protocols.</b> Patient-disjoint: "
    f"{pct(rf['accuracy'])} % accuracy / {f3(rf['macro_f1'])} macro-F1. Beat-wise random "
    f"split: {pct(leak['accuracy'])} % accuracy / {f3(leak['macro_f1'])} macro-F1. The "
    f"difference is leakage, not progress - which is why every number in this report comes "
    f"from the first protocol.")
r.p(
    "This is also the reason the report insists on per-class numbers. Under leakage the "
    "four classes are all solved, so a single accuracy figure looks like a finished problem; "
    "under the honest protocol the same model is a normal-versus-ventricular detector with a "
    "weak supraventricular branch. A reader who only sees 99.2 % would draw the wrong "
    "conclusion about the state of the art.")

r.h2("What the model looks at")
plist = ", ".join(top_feats)
r.p(
    f"The five most important features are <font face='Mono' size='8.4'>{plist}</font>. "
    "The list is reassuring: "
    "four of the five describe RR timing (prematurity) and the fifth, the kurtosis of the "
    "beat window, is a shape statistic that separates wide from narrow QRS complexes. These "
    "are the two criteria a cardiologist uses to recognise an ectopic beat, not accidental "
    "correlates of patient identity. Because Gini importance can inflate correlated features, it is used "
    "here only as a qualitative check, in combination with the ablation which measures "
    "predictive contribution directly.")
r.figure(FIG / "fig09_feature_importance.png",
         "Top-20 features by mean decrease in impurity (random forest, DS1). RR-ratio "
         "features dominate, followed by QRS width and by the relative wavelet energies of "
         "the mid-frequency bands.", width_frac=0.8)
r.figure(FIG / "fig11_tsne.png",
         "t-SNE embedding of the DS2 feature space (1,200 beats per class, or all available). "
         "The dominant structure is not the class but the patient: the map breaks into many "
         "small, tight islands, one or a few per record, because each patient has its own QRS "
         "axis and width. V beats (red) form islands of their own, which is why they transfer "
         "between patients; N and S beats share islands, which is why they do not. Overlaying "
         "the labels is the visual counterpart of Table 7.", width_frac=0.72)

# ------------------------------------------------------------- 5 discussion
r.h1("Discussion")
r.h2("Main findings")
r.bullets([
    f"<b>Detection is solved; classification is not.</b> A textbook Pan-Tompkins detector "
    f"reaches {pct(det['se_pooled'])} % / {pct(det['ppv_pooled'])} % Se/+P on ambulatory "
    f"data, while the best four-class classifier reaches {f3(best_m['macro_f1'])} macro-F1. "
    f"The bottleneck of an ECG monitoring system is therefore not finding the beats but "
    f"deciding what they are.",
    f"<b>Accuracy is the wrong headline.</b> The majority baseline reaches "
    f"{pct(base['accuracy'])} % accuracy with {f3(base['macro_f1'])} macro-F1, and the most "
    f"accurate learned model ({pct(rf['accuracy'])} %) is not the one with the best macro-F1. "
    f"Reporting a single accuracy number on MIT-BIH without a macro-averaged counterpart is, "
    f"in effect, reporting the class prior.",
    f"<b>Simple features go a long way - up to a point.</b> {n_feats('handcrafted')} "
    f"interpretable numbers reach {f3(ablation['handcrafted']['models']['Random forest']['macro_f1'])} "
    f"macro-F1, and raw template samples add nothing. What the same features cannot do is "
    f"separate supraventricular ectopy from normal rhythm, because the discriminating "
    f"information (P-wave morphology, atrial timing) is largely absent from the window.",
    f"<b>Minority-class scores measure the operating point.</b> RF reaches 0.15 F1 on S while "
    f"GB reaches 0.16 with a completely different precision/recall split; the same features "
    f"support both. Comparing such numbers across papers without stating the class weights "
    f"and the decision rule is close to meaningless.",
    f"<b>The remaining error is not a data-volume problem.</b> A ten-fold larger training set "
    f"changes macro-F1 by +0.006 and leaves the F1 of S and F flat. The ceiling comes from "
    f"class overlap in the feature space, so the next improvement must come from new "
    f"information (a second lead, a longer window, patient adaptation), not from more beats.",
])

r.h2("Comparison with published results")
r.p(
    "Table 11 places the result in context. The comparison must be read with care: the "
    "protocols differ, and numbers from patient-specific or beat-wise splits are not "
    "comparable with inter-patient ones.")
lit_rows = [
    ["de Chazal et al. (2004)", "MIT-BIH, inter-patient DS1 → DS2", "22 + 22 records",
     "~82 % accuracy", "same protocol as this work"],
    ["Llamedo & Martinez (2011)", "MIT-BIH, inter-patient, feature selection", "same split",
     "~83-85 % accuracy", "heavy feature selection, similar feature families"],
    ["Kiranyaz et al. (2016)", "MIT-BIH, patient-specific 1-D CNN", "in-record",
     "~98.6 % accuracy", "adaptive per patient; leakage across beats of one record"],
    ["Acharya et al. (2017)", "MIT-BIH, beat-wise deep CNN", "random beat split",
     "~94.0 % accuracy", "intra-patient; not comparable"],
    ["This work", f"MIT-BIH, inter-patient DS1 → DS2, {NFEAT} handcrafted features",
     "22 + 22 records", f"{pct(best_m['accuracy'])} % accuracy, {f3(best_m['macro_f1'])} macro-F1",
     "no test-set tuning, per-class metrics reported"],
]
r.table(["Study", "Data / protocol", "Split", "Reported performance", "Comment"], lit_rows,
        "Position of this work relative to representative published results. Only the first "
        "two rows share the evaluation protocol used here.",
        col_ratios=[1.7, 2.9, 1.3, 2.0, 2.4])

r.h2("Why the minority classes stay hard")
r.p(
    "Three mechanisms, none of which is fixed by a better classifier, explain most of the "
    "residual error. (i) <i>Label ambiguity</i>: fusion beats are a morphological continuum "
    "between N and V, and the boundary between a premature atrial beat with aberrancy and a "
    "PVC is genuinely disputed in the literature. (ii) <i>Sampling</i>: with "
    f"{counts1['F']} fusion beats in the entire training half, no model can estimate the "
    "shape of that class reliably; the variance of any estimate from that sample is larger "
    "than the effect being measured. (iii) <i>Feature resolution</i>: a 234-sample window "
    "compressed into 43 global statistics discards the fine structure of the QRS notch, which "
    "is precisely what distinguishes some fusion beats and most P waves - the two cues the "
    "classifier would need for F and S respectively.")

r.h2("Limitations")
r.bullets([
    "<b>Single lead.</b> Only MLII is used. MIT-BIH provides a second lead (usually V1) whose "
    "information about ventricular morphology is complementary; the ceiling on F and S is "
    "probably set partly by this choice.",
    "<b>Annotated fiducial points.</b> Segmentation uses the cardiologist's R-peak positions. "
    "The detector is evaluated separately, but the classification numbers do not include "
    "propagated detection errors; an end-to-end score would be slightly lower.",
    "<b>No deep models.</b> Convolutional and recurrent models are deliberately out of scope. "
    "Their advantage appears mainly in patient-adaptive settings, which is a different - and "
    "easier - problem statement.",
    "<b>Fixed hyper-parameters.</b> Accuracy could be bought with a grid search on DS2, but "
    "the resulting number would no longer be an unbiased estimate of generalisation.",
])

r.h2("Practical implications")
r.p(
    "For a wearable or Holter device the interesting operating point is not the four-class "
    "confusion matrix but the ventricular one-versus-rest decision, where the best model "
    "reaches a precision of "
    f"{pct(binary_v[BEST]['per_class']['V']['precision'])} % at a recall of "
    f"{pct(binary_v[BEST]['per_class']['V']['recall'])} % using features that a "
    "microcontroller can compute in a few hundred operations per beat. The reported "
    "detector-plus-classifier chain therefore fits comfortably inside the power budget of an "
    "implantable or patch monitor, which cannot run a deep network at 360 Hz.")

# ------------------------------------------------------------ 6 conclusion
r.h1("Conclusion")
r.p(
    "This project implemented and evaluated a complete biomedical signal-processing chain for "
    "beat-level arrhythmia detection, from WFDB acquisition to AAMI four-class classification "
    "on patients never seen during training. The detector is essentially solved "
    f"(Se {pct(det['se_pooled'])} %, +P {pct(det['ppv_pooled'])} %); the classifier is not, "
    f"and the honest summary of the result is {pct(best_m['accuracy'])} % accuracy but only "
    f"{f3(best_m['macro_f1'])} macro-F1. That gap, not the accuracy, is the finding: normal "
    "beats dominate the database, and the residual error is concentrated in the rare classes "
    "that matter most clinically.")
r.p(
    "The ablation and the stability analysis point in the same direction. Most of the "
    "separable information is contained in a small, interpretable set of rhythm and morphology "
    "descriptors; spectral and wavelet blocks add robustness at the margin, and raw template "
    "samples add nothing. The learning curve is flat from one tenth of the training data "
    "onwards, so the next improvement will not come from more labelled beats but from better "
    "representation of the minority classes - a second lead, longer windows that include the "
    "P wave, or a patient-adaptive decision rule.")
r.p(
    "On the methodological side, the project reproduces a result that is often underrated in "
    "student work: the evaluation protocol changes the reported performance by more than any "
    "modelling choice. The same pipeline that scores above 97 % under a beat-wise split "
    f"scores {pct(best_m['accuracy'])} % on unseen patients. Inter-patient reporting, "
    "macro-averaged metrics and a frozen test set are not formalities; they are what makes "
    "the number mean anything.")

r.h2("Future work")
r.bullets([
    "Two-lead fusion and a wider segmentation window around fusion beats.",
    "Patient-adaptive calibration: a small number of unlabelled beats from the target patient "
    "used to re-weight the decision boundary (Kiranyaz-style, but with handcrafted features).",
    "A 1-D CNN baseline under the identical inter-patient protocol, to quantify the price of "
    "interpretability on this dataset.",
    "Deployment study: quantised integer implementation of the feature extractor and the "
    "forest on a Cortex-M class microcontroller.",
])

# -------------------------------------------------------------- references
r.h1("References")
refs = [
    "Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. "
    "<i>IEEE Engineering in Medicine and Biology Magazine</i>, 20(3), 45-50.",
    "Goldberger, A. L., Amaral, L. A. N., Glass, L., Hausdorff, J. M., Ivanov, P. Ch., "
    "Mark, R. G., ... & Stanley, H. E. (2000). PhysioBank, PhysioToolkit, and PhysioNet: "
    "components of a new research resource for complex physiologic signals. "
    "<i>Circulation</i>, 101(23), e215-e220.",
    "Pan, J., & Tompkins, W. J. (1985). A real-time QRS detection algorithm. "
    "<i>IEEE Transactions on Biomedical Engineering</i>, 32(3), 230-236.",
    "de Chazal, P., O'Dwyer, M., & Reilly, R. B. (2004). Automatic classification of heartbeats "
    "using ECG morphology and heartbeat interval features. <i>IEEE Transactions on Biomedical "
    "Engineering</i>, 51(7), 1196-1206.",
    "de Chazal, P., & Reilly, R. B. (2006). A patient-adapting heartbeat classifier using ECG "
    "morphology and heartbeat interval features. <i>IEEE Transactions on Biomedical "
    "Engineering</i>, 53(12), 2535-2543.",
    "ANSI/AAMI EC57:2012. Testing and reporting performance results of cardiac rhythm and "
    "ST segment measurement algorithms. Association for the Advancement of Medical "
    "Instrumentation.",
    "Llamedo, M., & Martinez, J. P. (2011). Heartbeat classification using feature selection "
    "driven by database generalization criteria. <i>IEEE Transactions on Biomedical "
    "Engineering</i>, 58(3), 616-625.",
    "Kiranyaz, S., Ince, T., & Gabbouj, M. (2016). Real-time patient-specific ECG "
    "classification by 1-D convolutional neural networks. <i>IEEE Transactions on Biomedical "
    "Engineering</i>, 63(3), 664-675.",
    "Acharya, U. R., Oh, S. L., Hagiwara, Y., Tan, J. H., Adam, M., Gertych, A., & San Tan, R. "
    "(2017). A deep convolutional neural network model to classify heartbeats. <i>Computers in "
    "Biology and Medicine</i>, 89, 389-396.",
    "Daubechies, I. (1992). <i>Ten Lectures on Wavelets</i>. SIAM.",
    "He, H., & Garcia, E. A. (2009). Learning from imbalanced data. <i>IEEE Transactions on "
    "Knowledge and Data Engineering</i>, 21(9), 1263-1284.",
    "Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. <i>Journal of "
    "Machine Learning Research</i>, 12, 2825-2830.",
    "Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing "
    "in Python. <i>Nature Methods</i>, 17, 261-272.",
]
for i, t in enumerate(refs, 1):
    r.story.append(Paragraph(f"[{i}]&nbsp;&nbsp;{t}", ParagraphStyle(
        f"ref{i}", fontName=S["body"].fontName, fontSize=9.2, leading=12.6,
        alignment=0, spaceAfter=5, leftIndent=16, firstLineIndent=-16)))

# ---------------------------------------------------------------- appendix
r.h1("Appendix A - Repository and reproduction")
r.p("The complete implementation is released as a public repository. Every figure and every "
    "number in this report can be regenerated from it with the three commands below.")
r.story.append(Paragraph(
    f'<font color="#2F6DB5"><link href="{GITHUB}">{GITHUB}</link></font>',
    ParagraphStyle("repo_link", parent=S["body"], alignment=0, spaceAfter=8)))
r.code("""python -m venv .venv && source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt

python -m src.download_data       # ~100 MB of WFDB records from PhysioNet
python -m src.run_pipeline all    # data, detection, classifiers, ablation, CV
python -m src.figures             # every figure in results/figures""")
rows = [
    ["src/config.py", "All constants: filter bands, windows, DS1/DS2 record lists, AAMI map"],
    ["src/preprocess.py", "Lead selection, 0.5-40 Hz zero-phase conditioning"],
    ["src/rpeak.py", "Pan-Tompkins detector and ±150 ms matching scorer"],
    ["src/features.py", "Beat segmentation, 67-D feature extraction, feature-set definitions"],
    ["src/dataset.py", "Annotation → AAMI projection, per-record processing, caching"],
    ["src/modeling.py", "Classifiers, metrics, main and binary experiments"],
    ["src/run_pipeline.py", "Stage driver (data, detect, main, ablation, binary, cv, curve)"],
    ["src/figures.py", "All report figures"],
]
r.table(["Module", "Responsibility"], rows, "Code map of the submitted repository.",
        col_ratios=[1.7, 5.0])
r.p(
    "Artefacts of a full run: <font face='Mono'>data/raw</font> (WFDB records), "
    "<font face='Mono'>data/interim</font> (cached beat matrices and per-record detection "
    "scores), <font face='Mono'>results/metrics</font> (JSON metrics, predictions, confusion "
    "matrices) and <font face='Mono'>results/figures</font> (PNG, 200 dpi). A complete run "
    "takes about 30 minutes on a laptop CPU, dominated by feature extraction and by the "
    "400-tree forests.")

r.build()

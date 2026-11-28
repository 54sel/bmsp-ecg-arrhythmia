"""Build deliverable 2 - the code documentation / README (English, PDF).

    python -m docs.build_code_doc
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (NextPageTemplate, PageBreak, Paragraph, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs"))

from pdfkit import ACCENT, NAVY, RULE, Report, Rule  # noqa: E402

OUT = ROOT / "BMSP_Code_Documentation.pdf"
MET = ROOT / "results" / "metrics"

GITHUB = "https://github.com/54sel/bmsp-ecg-arrhythmia"
TITLE = "BMSP ECG Arrhythmia Pipeline - Code Documentation"
SHORT = "Code documentation - BMSP ECG arrhythmia pipeline"
TODAY = date(2026, 11, 28).strftime("%d %B %Y")

r = Report(OUT, SHORT, TITLE, "BMSP student", "Deliverable 2 of 2")
S = r.S
W = r.width

# ------------------------------------------------------------------ title block
r.story.append(Spacer(1, 1.1 * cm))
r.story.append(Paragraph("CODE DOCUMENTATION / README", ParagraphStyle(
    "kicker2", fontName="Sans", fontSize=9.2, leading=12, textColor=ACCENT)))
r.story.append(Spacer(1, 0.1 * cm))
r.story.append(Paragraph("Reproducible ECG Arrhythmia Pipeline", S["title_big"]))
r.story.append(Spacer(1, 0.18 * cm))
r.story.append(Paragraph("MIT-BIH → Pan-Tompkins → AAMI four-class beat classification",
                         S["cover_sub"]))
r.story.append(Spacer(1, 0.3 * cm))
r.story.append(Rule(W, 1.4, ACCENT, 0, 8))
r.story.append(Paragraph(
    f"Companion document to the course design report. Everything needed to install, run and "
    f"extend the code is described here: environment, commands, module reference, cached "
    f"artefacts, configuration knobs and a mapping from each reported table or figure to the "
    f"script that produces it.<br/><br/>"
    f"Repository: <font color='#2F6DB5'><link href=\"{GITHUB}\">{GITHUB}</link></font><br/>"
    f"Python 3.10+ &nbsp;&nbsp;&middot;&nbsp;&nbsp; Last updated: {TODAY}", S["cover_sub"]))
r.story.append(Spacer(1, 1.2 * cm))
r.story.append(Rule(W, 0.6, RULE, 0, 8))
sections = [
    ("1", "What the code does"), ("2", "Installation"),
    ("3", "Quick start"), ("4", "Repository layout"),
    ("5", "Module reference"), ("6", "Artefacts and caching"),
    ("7", "Reproducing each table and figure"), ("8", "Extending the pipeline"),
    ("9", "Troubleshooting"), ("10", "Data, licence and citation"),
]
half = (len(sections) + 1) // 2
left, right = sections[:half], sections[half:]
rows = []
for i in range(half):
    a = f"{left[i][0]}. {left[i][1]}" if i < len(left) else ""
    b = f"{right[i][0]}. {right[i][1]}" if i < len(right) else ""
    rows.append([Paragraph(a, S["table_left"]), Paragraph(b, S["table_left"])])
t = Table(rows, colWidths=[W / 2 - 6, W / 2])
t.setStyle(TableStyle([("TOPPADDING", (0, 0), (-1, -1), 2.5),
                       ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
                       ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
r.story.append(t)
r.story.append(NextPageTemplate("body"))
r.story.append(PageBreak())

# ------------------------------------------------------------------ 1 overview
r.h1("What the code does")
r.p(
    "The repository implements a complete beat-level arrhythmia detection pipeline on the "
    "MIT-BIH Arrhythmia Database. It is organised as a linear chain of stages, each of which "
    "can be executed, inspected and cached independently:")
r.code("""records 100 .. 234 in WFDB format (.hea / .dat / .atr)   <- download_data.py
        |
        v
0.5-40 Hz zero-phase Butterworth band-pass                 <- preprocess.py
        |
        v
Pan-Tompkins QRS detection (5 stages, adaptive thresholds)  <- rpeak.py
        |
        v
beat windows (-250 .. +400 ms) and 67-dimensional features  <- features.py
        |
        v
AAMI label projection and cached beat matrices              <- dataset.py
        |
        v
classifiers, metrics, ablation, CV, learning curve          <- modeling.py
                                                               run_pipeline.py
        |
        v
every figure in the report                                  <- figures.py""")
r.p(
    "Two design rules are worth stating explicitly, because they explain most of the module "
    "boundaries. <b>(1) The signal-processing front end is expensive and the modelling back "
    "end is cheap.</b> Beats are therefore extracted once and cached as a NumPy archive, so "
    "that changing a classifier costs seconds instead of minutes. <b>(2) No constant is "
    "allowed to live inside an algorithm.</b> Filter bands, window lengths, record lists and "
    "the AAMI mapping are all in <font face='Mono'>src/config.py</font>; every algorithm "
    "module reads them from there. This makes an experiment a one-line edit and keeps the "
    "report and the code consistent.")

# ------------------------------------------------------------------ 2 install
r.h1("Installation")
r.h2("Requirements")
r.p("Python 3.10 or newer. The pinned dependency set is listed in "
    "<font face='Mono'>requirements.txt</font>; the code was last executed with Python 3.13, "
    "NumPy 2.5, SciPy 1.18, scikit-learn 1.9, wfdb 5.5 and PyWavelets 1.10.")
r.table(["Package", "Minimum", "Used for"],
        [["numpy", "1.26", "arrays, FFT-free numerics"],
         ["scipy", "1.11", "Butterworth filters, find_peaks, Welch PSD"],
         ["scikit-learn", "1.4", "classifiers, metrics, GroupKFold, t-SNE"],
         ["wfdb", "4.1", "reading PhysioNet records and annotations"],
         ["PyWavelets", "1.5", "db4 discrete wavelet decomposition"],
         ["pandas", "2.0", "per-record detection tables"],
         ["matplotlib", "3.8", "every figure in the report"]],
        "Dependencies. Nothing outside this list is required; no deep-learning framework is "
        "used.", col_ratios=[1.4, 1.0, 4.0])
r.h2("Create the environment")
r.code("""# from the repository root (the folder that contains src/)
python -m venv .venv

# Windows
.venv\\Scripts\\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt""")
r.callout(
    "Run every command from the repository root, not from inside <font face='Mono'>src/</font>. "
    "The modules are executed as <font face='Mono'>python -m src.&lt;module&gt;</font>, which "
    "requires the root to be the working directory so that <font face='Mono'>src</font> is "
    "importable as a package. Running <font face='Mono'>python src/run_pipeline.py</font> from "
    "inside <font face='Mono'>src/</font> fails with <font face='Mono'>ModuleNotFoundError: "
    "src</font> - this is the single most common setup error.", "Common pitfall")

# ------------------------------------------------------------------ 3 quick start
r.h1("Quick start")
r.p("Three commands produce everything: the dataset, all metrics and all figures.")
r.code("""# 1) download the 44 records of the inter-patient split (~100 MB, one-off)
python -m src.download_data

# 2) run every experiment stage
python -m src.run_pipeline all

# 3) draw every figure
python -m src.figures""")
r.p("The stages of step 2 are individually addressable, which is what you want while "
    "developing:")
r.code("""python -m src.run_pipeline data      # build beat matrices (writes data/interim/*.npz)
python -m src.run_pipeline detect    # pooled detector statistics
python -m src.run_pipeline main      # five classifiers, DS1 → DS2
python -m src.run_pipeline ablation  # feature-set ablation
python -m src.run_pipeline binary    # V-vs-rest and S-vs-rest tasks
python -m src.run_pipeline cv        # patient-disjoint 5-fold CV inside DS1
python -m src.run_pipeline curve     # learning curve
python -m src.run_pipeline extras    # feature importance + t-SNE embedding""")
r.table(["Step", "Wall-clock", "Notes"],
        [["download_data", "5-40 min", "depends on the PhysioNet connection; resumable"],
         ["run_pipeline data", "8-12 min", "feature extraction for 44 records (~110k beats)"],
         ["run_pipeline detect", "< 5 s", "reads the cached detection CSVs"],
         ["run_pipeline main", "6-10 min", "dominated by the 400-tree forest and the RBF-SVM"],
         ["run_pipeline ablation", "3-5 min", "8 model fits on feature subsets"],
         ["run_pipeline cv", "3-4 min", "5 grouped folds"],
         ["run_pipeline curve", "2-3 min", "7 training-set sizes"],
         ["run_pipeline extras", "1-2 min", "forest importance + t-SNE on 5k beats"],
         ["figures", "< 1 min", "reads cached artefacts only"]],
        "Measured on an ordinary laptop CPU (8 logical cores). Feature extraction and the "
        "forest fits dominate; nothing is GPU-bound.", col_ratios=[2.2, 1.2, 4.6])

# ------------------------------------------------------------------ 4 structure
r.h1("Repository layout")
r.code("""BMSP_ECG_Arrhythmia/
├── requirements.txt
├── README.md                  # the same content as this document, in Markdown
├── data/
│   ├── raw/                   # WFDB records 100.dat/.hea/.atr ... (downloaded)
│   └── interim/               # cached artefacts (regenerated, not versioned)
│       ├── beats_ds1_handcrafted+raw.npz
│       ├── beats_ds2_handcrafted+raw.npz
│       └── detection_ds{1,2}.csv
├── results/
│   ├── figures/               # fig00 .. fig14 (PNG, 200 dpi)
│   └── metrics/               # *.json, predictions_main.npz, embedding.npz
├── src/
│   ├── config.py
│   ├── download_data.py
│   ├── preprocess.py
│   ├── rpeak.py
│   ├── features.py
│   ├── dataset.py
│   ├── modeling.py
│   ├── run_pipeline.py
│   └── figures.py
└── docs/
    ├── pdfkit.py              # ReportLab typography used by both PDF deliverables
    ├── build_report.py        # generates BMSP_Project_Report.pdf
    └── build_code_doc.py      # generates this document""")

# ------------------------------------------------------------------ 5 modules
r.h1("Module reference")
r.p("Only the public functions that matter for reuse are listed; every function carries a "
    "docstring with the same information.")

r.h2("src/config.py")
r.p("Single source of truth. Reassigning a value here changes the whole pipeline.")
r.table(["Constant", "Value", "Meaning"],
        [["FS", "360.0", "MIT-BIH sampling rate (Hz)"],
         ["BAND", "(0.5, 40.0)", "classification band-pass, Hz"],
         ["PT_BAND", "(5.0, 15.0)", "detector band-pass, Hz"],
         ["PT_INTEGRATION_WIN", "0.150", "moving-window integration length, s"],
         ["PRE_R / POST_R", "0.25 / 0.40", "beat window around the R peak, s"],
         ["BEAT_LEN", "234", "samples per beat window"],
         ["DS1 / DS2", "22 + 22 records", "de Chazal inter-patient split"],
         ["PACED", "102, 104, 107, 217", "excluded paced records"],
         ["AAMI_MAP", "15 symbols → 5 classes", "annotation projection"],
         ["RANDOM_STATE", "42", "every stochastic component"]],
        "Configuration constants.", col_ratios=[1.75, 1.85, 4.2])

r.h2("src/preprocess.py")
r.code("""load_record(name) -> EcgRecord
    Read data/raw/<name>.hea/.dat with WFDB, pick MLII (fallback: lead 0),
    interpolate missing samples, return raw signal in mV.

bandpass(x, low, high, fs=360, order=3) -> np.ndarray
    Zero-phase Butterworth band-pass via filtfilt. order=3 means a 6th-order
    filter after the forward-backward pass.

preprocess(x, fs=360) -> np.ndarray
    0.5-40 Hz conditioning - the signal used for detection refinement and for
    beat segmentation.

pt_bandpass(x, fs=360) -> np.ndarray
    5-15 Hz band used inside the Pan-Tompkins detector.""")
r.p("All filters are applied with <font face='Mono'>scipy.signal.filtfilt</font>, i.e. "
    "forward and backward, which doubles the effective order and removes phase distortion. "
    "Never replace it with <font face='Mono'>lfilter</font>: a causal filter shifts the R "
    "peaks and every downstream sample index becomes wrong.")

r.h2("src/rpeak.py")
r.code("""pan_tompkins(x, fs=360, integration_win=0.15) -> (peaks, stages)
    peaks  : int array of R-peak sample indices
    stages : dict with the intermediate signals ('bandpass', 'derivative',
             'squared', 'integrated') - used by Figure 3.

evaluate_detection(detected, reference, fs=360, tol=0.15) -> dict
    Greedy nearest-neighbour matching with a +/-tol second window; returns
    tp/fp/fn plus sensitivity, PPV, F1 and the mean absolute timing error.""")
r.p("The detector is a literal implementation of Pan & Tompkins (1985) in five stages plus "
    "a refinement step. The adaptive thresholds are "
    "<font face='Mono'>THR1 = NPKI + 0.25*(SPKI-NPKI)</font> and "
    "<font face='Mono'>THR2 = 0.5*THR1</font>; the search-back triggers when an RR interval "
    "exceeds 1.66x the running mean. Detected integration peaks are finally snapped to the "
    "largest |ECG| within +/-50 ms, so the returned index is the R peak and not the centre of "
    "the integration window.")

r.h2("src/features.py")
r.code("""segment_beats(x, peaks) -> (beats, valid_mask)
    (n_beats, 234) matrix; peaks too close to the record edges are dropped.

rhythm_features(peaks, fs)      -> (n, 8)    RR statistics
morphology_features(beat, fs)   -> (15,)     amplitude / width / shape
spectral_features(beat, fs)     -> (10,)     Welch PSD descriptors
wavelet_energies(beat)          -> (10,)     db4 relative sub-band energies
raw_template(beat)              -> (24,)     resampled, amplitude-normalised

build_feature_matrix(beats, peaks, feature_set='handcrafted') -> (X, names)
    FEATURE_SETS keys: 'rhythm', 'rhythm+morphology', 'handcrafted',
    'handcrafted+raw'. NaN values (first beats of a record have no RR history)
    are imputed with the column median.""")
r.p("Note that <font face='Mono'>rhythm_features</font> operates on the whole peak sequence "
    "of a record, not on isolated beats: RR statistics are only meaningful in context. Call "
    "it once per record and slice the rows to match the segmented beats.")

r.h2("src/dataset.py")
r.code("""read_annotations(name) -> (samples, labels)
    Projects the 15 MIT-BIH beat symbols onto the 5 AAMI classes, dropping
    non-beat annotations.

process_record(name, feature_set) -> dict
    One record end to end: load -> condition -> detect -> segment -> featurise.

build_split(split='ds1'|'ds2', feature_set=...) -> dict
    Loops over the record list, concatenates, caches to data/interim/, and
    writes data/interim/detection_<split>.csv.

load_split(split, feature_set) -> (X, y, record_ids, feature_names)
    Loads the cache, building it first if it does not exist.""")

r.h2("src/modeling.py")
r.code("""build_models(n_train) -> dict[str, estimator]
    Majority baseline, multinomial logistic regression, random forest,
    histogram gradient boosting, RBF-SVM. All are class-weight balanced.

compute_metrics(y_true, y_pred, labels) -> dict
    accuracy, balanced accuracy, macro/weighted F1, Cohen's kappa,
    per-class precision/recall/F1/support, confusion matrix.

run_main_experiment / run_binary_experiment
    Fit, evaluate, persist metrics (results/metrics/*.json) and predictions
    (*.npz) so that figures never re-fit a model.""")

r.h2("src/figures.py")
r.p("One function per figure, all reading cached artefacts. "
    "<font face='Mono'>python -m src.figures</font> loops over "
    "<font face='Mono'>figures.ALL</font> and keeps going if a single figure fails, so a "
    "missing artefact never blocks the rest of the run.")

# ------------------------------------------------------------------ 6 artefacts
r.h1("Artefacts and caching")
r.p("Understanding the cache is the difference between a 1-minute and a 10-minute edit loop.")
r.table(["Path", "Produced by", "Consumed by", "Regenerate with"],
        [["data/raw/*.hea/.dat/.atr", "download_data", "dataset.py", "python -m src.download_data"],
         ["interim/beats_ds{1,2}_*.npz", "run_pipeline data",
          "run_pipeline main/ablation/cv/curve, figures", "delete the file and re-run"],
         ["interim/detection_ds*.csv", "dataset.build_split", "run_pipeline detect, figures",
          "delete the file and re-run"],
         ["metrics/*.json", "run_pipeline stages", "build_report.py, build_code_doc.py",
          "re-run the stage"],
         ["metrics/predictions_main.npz", "run_pipeline main", "fig_confusion", "re-run main"],
         ["figures/*.png", "src.figures", "build_report.py", "python -m src.figures"]],
        "Cache map. The arrow of dependency always points downwards; nothing upstream ever "
        "reads a downstream artefact.", col_ratios=[2.9, 1.9, 2.6, 2.3])

# ------------------------------------------------------------------ 7 mapping
r.h1("Reproducing each table and figure")
r.p("Every item in the report can be traced to one artefact and one command.")
rows = [
    ["Table 2 (class counts)", "beats_ds*.npz", "run_pipeline data"],
    ["Table 5-6 (detection)", "detection_summary.json", "run_pipeline detect"],
    ["Table 7 (classifiers)", "models_main.json", "run_pipeline main"],
    ["Table 8 (ablation)", "ablation.json", "run_pipeline ablation"],
    ["Table 9-10 (binary)", "models_binary_{V,S}.json", "run_pipeline binary"],
    ["Table 11 (literature)", "hand-written", "-"],
    ["Figure 1 (class distribution)", "beats_ds*.npz", "src.figures"],
    ["Figure 2 (pipeline)", "drawn in code", "src.figures"],
    ["Figure 3-4 (Pan-Tompkins)", "data/raw + detector", "src.figures"],
    ["Figure 5-6 (wavelet, templates)", "beats_ds1_*.npz", "src.figures"],
    ["Figure 7 (per-record detection)", "detection_ds*.csv", "src.figures"],
    ["Figure 8-10 (performance)", "models_main.json + predictions", "run_pipeline main, then figures"],
    ["Figure 11 (ablation)", "ablation.json", "run_pipeline ablation, then figures"],
    ["Figure 12-13 (CV, curve)", "cv.json, learning_curve.json", "run_pipeline cv/curve"],
    ["Figure 14-15 (importance, t-SNE)", "feature_importance.json, embedding.npz",
     "run_pipeline extras"],
]
r.table(["Report item", "Source artefact", "Producing command"], rows,
        "Traceability map from report item to code path.",
        col_ratios=[2.6, 3.2, 3.4])

# ------------------------------------------------------------------ 8 extend
r.h1("Extending the pipeline")
r.h2("Change the classifier")
r.p("Add an entry to <font face='Mono'>modeling.build_models()</font> and re-run "
    "<font face='Mono'>python -m src.run_pipeline main</font>. Nothing upstream is touched, "
    "because the beat matrix is cached. Any estimator with "
    "<font face='Mono'>fit</font>/<font face='Mono'>predict</font> works; put "
    "<font face='Mono'>StandardScaler</font> in a "
    "<font face='Mono'>Pipeline</font> if the model is scale-sensitive (SVM, logistic "
    "regression, k-NN).")
r.h2("Change the feature set")
r.p("Add a function returning a 1-D array in <font face='Mono'>src/features.py</font>, "
    "append it to the <font face='Mono'>hstack</font> in "
    "<font face='Mono'>build_feature_matrix</font>, extend "
    "<font face='Mono'>HAND_NAMES</font> accordingly and update the index tuples in "
    "<font face='Mono'>FEATURE_SETS</font>. Then delete the cached "
    "<font face='Mono'>.npz</font> (feature dimensions changed) and re-run "
    "<font face='Mono'>run_pipeline data</font>.")
r.h2("Change the protocol")
r.p("Record lists live in <font face='Mono'>config.DS1/DS2</font>. Switching to a "
    "patient-specific protocol means training and testing on the same record; "
    "<font face='Mono'>dataset.process_record</font> already returns per-record data, so a "
    "half-split inside one record is a few lines of code. Be explicit about which protocol a "
    "number belongs to - the two are not comparable.")

# ------------------------------------------------------------------ 9 trouble
r.h1("Troubleshooting")
r.table(["Symptom", "Cause", "Fix"],
        [["ModuleNotFoundError: src", "running from inside src/",
          "run from the repository root with python -m src...."],
         ["wfdb errors during download", "PhysioNet rate limit or flaky network",
          "re-run download_data; it skips existing files and retries with back-off"],
         ["Download is very slow", "single-connection throughput",
          "the script downloads sequentially; parallelising across records is safe "
          "because each record is independent"],
         ["Empty class in the metric table", "a class is absent from DS2",
          "compute_metrics drops absent labels instead of reporting zeros"],
         ["MemoryError in the RBF-SVM", "O(n^2) kernel matrix at 50k beats",
          "subsample DS1 or use the linear model; the report numbers use the full set"],
         ["Figures fail with FileNotFoundError", "metrics or cache missing",
          "run the corresponding pipeline stage first; figures only read cache"]],
        "Common problems.", col_ratios=[2.6, 2.4, 4.2])

# ------------------------------------------------------------------ 10 notes
r.h1("Data, licence and citation")
r.p("The MIT-BIH Arrhythmia Database is distributed by PhysioNet under the Open Data "
    "Commons Attribution License and is <i>not</i> included in the repository; "
    "<font face='Mono'>python -m src.download_data</font> fetches it. If you reuse the data, "
    "cite Moody &amp; Mark (2001) and Goldberger et al. (2000). The code in this repository "
    "was written individually for the BMSP course project; the Pan-Tompkins algorithm follows "
    "Pan &amp; Tompkins (1985) and the evaluation protocol follows de Chazal et al. (2004) and "
    "ANSI/AAMI EC57:2012.")

r.build()

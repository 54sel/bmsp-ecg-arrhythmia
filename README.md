# Beat-level Arrhythmia Detection on MIT-BIH with an Interpretable Signal-Processing Pipeline

Course project for **Biomedical Signal Processing (BMSP)**.

An end-to-end, reproducible ECG pipeline: PhysioNet acquisition -> 0.5-40 Hz
conditioning -> from-scratch Pan-Tompkins QRS detection -> AAMI 4-class beat
classification (N, S, V, F) with handcrafted rhythm / morphology / spectral /
wavelet features, evaluated under the **inter-patient** DS1 -> DS2 protocol.

The two PDF deliverables live next to this file:
`BMSP_Project_Report.pdf` (course design report) and
`BMSP_Code_Documentation.pdf` (this README as a PDF).

---

## 1. What is in the repository

```
BMSP_ECG_Arrhythmia/
├── data/
│   ├── raw/                  # WFDB records downloaded from PhysioNet
│   └── interim/              # cached beat matrices + per-record detection scores
├── results/
│   ├── figures/              # all report figures (PNG, 200 dpi)
│   └── metrics/              # JSON metrics, confusion matrices, predictions
├── src/
│   ├── config.py             # every constant: bands, windows, splits, AAMI mapping
│   ├── download_data.py      # stage 1  - acquire MIT-BIH from PhysioNet
│   ├── preprocess.py         # stage 2  - lead selection + band-pass conditioning
│   ├── rpeak.py              # stage 3  - Pan-Tompkins detector + detection metrics
│   ├── features.py           # stage 4  - segmentation and 67-D feature extraction
│   ├── dataset.py            # stage 5  - annotations -> AAMI labels -> cached beats
│   ├── modeling.py           # stage 6  - classifiers and metric definitions
│   ├── run_pipeline.py       # stage 7  - experiments (main / ablation / CV / curves)
│   └── figures.py            # stage 8  - report figures
├── docs/
│   ├── pdfkit.py             # ReportLab typography for both PDFs
│   ├── build_report.py       # generates BMSP_Project_Report.pdf
│   └── build_code_doc.py     # generates BMSP_Code_Documentation.pdf
├── BMSP_Project_Report.pdf   # deliverable 1 (24 pages)
├── BMSP_Code_Documentation.pdf  # deliverable 2 (9 pages)
└── README.md
```

## 2. Requirements

Python 3.10+ and the packages in `requirements.txt`:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13, numpy 2.5, scipy 1.18, scikit-learn 1.9, wfdb 5.5,
PyWavelets 1.10.

## 3. How to run

All commands are executed **from the repository root** (`BMSP_ECG_Arrhythmia/`)
so that `src` is importable as a package.

```bash
# 1) download the 44 MIT-BIH records of the inter-patient split (~100 MB)
python -m src.download_data

# 2) run every experiment stage (data, detect, main, ablation, binary, cv, curve, extras)
python -m src.run_pipeline all

# 3) regenerate all figures in results/figures
python -m src.figures

# 4) rebuild the two PDF deliverables (optional)
python -m docs.build_report
python -m docs.build_code_doc
```

Individual stages can be re-run on their own, e.g. `python -m src.run_pipeline main`.
Cached artefacts make the stages cheap to repeat:

| Stage | Input | Output |
|-------|-------|--------|
| `data` | `data/raw/*.hea` | `data/interim/beats_ds{1,2}_handcrafted+raw.npz` |
| `detect` | `data/interim/detection_ds*.csv` | `results/metrics/detection_summary.json` |
| `main` | beat matrices | `models_main.json`, `predictions_main.npz` |
| `ablation` | beat matrices | `ablation.json` |
| `cv` | DS1 beat matrix | `cv.json` |

Full run time on a laptop CPU: roughly 25-35 min (download excluded);
`main` + `ablation` dominate.

## 4. Method summary

| Stage | Choice | Why |
|-------|--------|-----|
| Lead | MLII (fallback lead 0) | highest QRS amplitude in MIT-BIH |
| Conditioning | 0.5-40 Hz, 6th-order Butterworth, `filtfilt` | AAMI EC57 band; removes baseline wander and >40 Hz muscle noise with zero phase distortion |
| QRS detection | Pan-Tompkins, implemented from scratch | band-pass 5-15 Hz -> 5-point derivative -> squaring -> 150 ms integration -> adaptive dual threshold with RR search-back, then local refinement |
| Segmentation | -250 ... +400 ms around the annotated R peak (234 samples @ 360 Hz) | covers QRS + ST/T without overlapping neighbouring beats at normal rates |
| Labels | AAMI EC57 super-classes N/S/V/F (Q excluded: 15 beats) | makes the 15 MIT-BIH symbols comparable with the literature |
| Features | 67-D: 8 rhythm + 15 morphology + 10 spectral + 10 wavelet + 24 raw template (43-D handcrafted core) | complementary views: timing, shape, frequency content, time-frequency energy |
| Models | majority baseline, multinomial logistic regression, random forest, histogram gradient boosting, RBF-SVM | from trivial to non-linear, all class-weighted |
| Protocol | train on DS1 (22 patients), test once on DS2 (22 disjoint patients) | inter-patient: no patient appears in both sets, the only honest estimate of clinical generalisation |

Metric of record: **macro F1** (each AAMI class weighted equally) together with
per-class precision/recall, balanced accuracy and Cohen's kappa. Accuracy alone
is meaningless here because normal beats are ~88 % of the data.

## 5. Data

MIT-BIH Arrhythmia Database v1.0.0, PhysioNet:
<https://physionet.org/content/mitdb/1.0.0/>

* 48 half-hour two-lead recordings, 47 subjects, 360 Hz, cardiologist beat annotations.
* This project uses the 44 non-paced records of the de Chazal inter-patient split
  (records 102, 104, 107, 217 are excluded because they are paced rhythms).
* The data are **not** committed to this repository; `python -m src.download_data`
  fetches them (WFDB format, ~100 MB).

## 6. Reproducibility notes

* Every random seed is fixed (`config.RANDOM_STATE = 42`).
* Record lists, filter bands, window lengths and the AAMI mapping live in
  `src/config.py` only - no magic numbers inside the algorithms.
* Beat matrices are cached as `.npz`, so a model change never requires
  re-running the signal-processing front end.
* Results quoted in the report are produced by exactly the commands in
  section 3; `results/metrics/*.json` holds the numbers used in the tables.

## 7. Licence / academic integrity

Code written individually for the BMSP course project. MIT-BIH data are
distributed by PhysioNet under the ODC Attribution License; cite
Moody & Mark (2001) and Goldberger et al. (2000) if you reuse them.

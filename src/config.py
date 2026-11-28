"""Global configuration for the BMSP ECG arrhythmia project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INT = ROOT / "data" / "interim"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"

for _d in (DATA_RAW, DATA_INT, RESULTS, FIGURES, METRICS):
    _d.mkdir(parents=True, exist_ok=True)

FS = 360.0                      # MIT-BIH sampling rate (Hz)

# 0.5-40 Hz AAMI-recommended pass band for beat classification
BAND = (0.5, 40.0)
FILTER_ORDER = 3                # -> 6th order zero-phase Butterworth

# Pan-Tompkins parameters (all in seconds / Hz, converted to samples at runtime)
PT_BAND = (5.0, 15.0)
PT_INTEGRATION_WIN = 0.150

# Beat segmentation window around the R peak (seconds)
PRE_R = 0.25
POST_R = 0.40
BEAT_LEN = int(round((PRE_R + POST_R) * FS))   # 234 samples

# de Chazal inter-patient split (widely used for honest evaluation)
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]

# Records dominated by paced rhythms / unusable lead II -> excluded from AAMI scoring
PACED = {"102", "104", "107", "217"}

# AAMI EC57 super-class mapping (MIT-BIH annotation symbol -> AAMI class)
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
AAMI_CLASSES = ["N", "S", "V", "F", "Q"]
# The Q super-class holds only 15 beats in the 44 non-paced records (8 of them in
# DS1). Fitting a class from 8 examples and then averaging it into a macro score
# produces noise, not an estimate, so Q is excluded from training *and* scoring,
# exactly as in de Chazal et al. (2004). The mapping above is kept complete for
# documentation purposes.
EVAL_CLASSES = ["N", "S", "V", "F"]
INCLUDE_Q = False
CLASS_NAMES = {
    "N": "Normal",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
    "Q": "Unknown / paced",
}

RANDOM_STATE = 42
LEAD = 0                        # MLII for most records; fallback to lead 1

"""
Shared settings for the Heartbeat XAI project.

Everything that more than one step needs lives here: file paths, the AAMI
class mapping, the feature list, and the train/test record split.

The five classes are the AAMI EC57 super-classes, which is the standard way
to group the MIT-BIH annotation symbols:

    N = normal beat
    S = supraventricular ectopic beat
    V = ventricular ectopic beat
    F = fusion beat
    Q = unknown / paced beat
"""

import os

# --------------------------------------------------------------------------
# Folders and files
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
MITDB_DIR = os.path.join(DATA_DIR, "mitdb")
FIG_DIR = os.path.join(HERE, "figures")

BEATS_CSV = os.path.join(DATA_DIR, "beats.csv")          # built by step 2
RECORD_STATS_CSV = os.path.join(DATA_DIR, "record_stats.csv")
MODEL_PATH = os.path.join(DATA_DIR, "mlp_model.pt")      # saved by step 3
SCALER_JSON = os.path.join(DATA_DIR, "scaler.json")
METRICS_JSON = os.path.join(DATA_DIR, "metrics.json")
SHAP_VALUES_NPZ = os.path.join(DATA_DIR, "shap_values.npz")

DATASET_URL = (
    "https://physionet.org/static/published-projects/mitdb/"
    "mit-bih-arrhythmia-database-1.0.0.zip"
)

# --------------------------------------------------------------------------
# AAMI EC57 super-classes
# --------------------------------------------------------------------------
# Maps the raw MIT-BIH annotation symbol -> one of the five AAMI classes.
SYMBOL_TO_AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",   # normal family
    "A": "S", "a": "S", "J": "S", "S": "S",             # supraventricular
    "V": "V", "E": "V",                                 # ventricular
    "F": "F",                                           # fusion
    "/": "Q", "f": "Q", "Q": "Q",                       # unknown / paced
}

CLASSES = ["N", "S", "V", "F", "Q"]

CLASS_NAMES = {
    "N": "Normal beat",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular ectopic beat",
    "F": "Fusion beat",
    "Q": "Unknown / paced beat",
}

# --------------------------------------------------------------------------
# Features extracted for every heartbeat (this is what SHAP will explain)
# --------------------------------------------------------------------------
# QRS-shape samples: the ECG amplitude at fixed offsets from the R peak.
# V beats, fusion beats and paced beats all have a different QRS shape, and
# timing numbers alone cannot tell them apart, so the shape is sampled too.
MORPH_OFFSETS_MS = [-120, -90, -60, -30, 30, 60, 90, 120]
MORPH_NAMES = [
    "shape_m120", "shape_m90", "shape_m60", "shape_m30",
    "shape_p30", "shape_p60", "shape_p90", "shape_p120",
]

FEATURE_NAMES = [
    "pre_rr",
    "post_rr",
    "rr_ratio",
    "rr_std",
    "qrs_width",
    "qrs_area",
    "r_amplitude",
] + MORPH_NAMES

# Every column step 2 writes into beats.csv, and what each one means.
FEATURE_DESCRIPTIONS = {
    "pre_rr": "Time since the previous beat (s)",
    "post_rr": "Time until the next beat (s)",
    "rr_ratio": "pre_rr divided by the local median RR (prematurity)",
    "rr_std": "Local RR-interval variability (s)",
    "qrs_width": "Width of the QRS complex (s)",
    "qrs_area": "Area under the QRS complex (mVs)",
    "r_amplitude": "Height of the R peak above baseline (mV)",
}
for _name, _ms in zip(MORPH_NAMES, MORPH_OFFSETS_MS):
    FEATURE_DESCRIPTIONS[_name] = (
        "ECG amplitude {} ms {} the R peak (mV)".format(
            abs(_ms), "before" if _ms < 0 else "after")
    )

# --------------------------------------------------------------------------
# Train / test split  --  split by PATIENT, never by beat.
#
# Beats from one patient are highly correlated, so putting some of a
# patient's beats in train and others in test leaks information and inflates
# accuracy. The base is the standard inter-patient split from
# de Chazal et al., "Automatic classification of heartbeats using ECG
# morphology and heartbeat interval features", IEEE TBME 2004.
#
# de Chazal leaves out records 102, 104, 107 and 217 because they are paced.
# That also removes almost every Q (paced / unknown) beat, and a 5-class
# model needs Q to exist on both sides, so two paced records are added to
# each split. No patient still appears in both train and test.
# --------------------------------------------------------------------------
TRAIN_RECORDS = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
    "102", "104",                      # paced - added so class Q is learnable
]

TEST_RECORDS = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
    "107", "217",                      # paced - added so class Q is testable
]

EXCLUDED_RECORDS = []

ALL_RECORDS = sorted(TRAIN_RECORDS + TEST_RECORDS + EXCLUDED_RECORDS)


def ensure_dirs():
    """Create the data/ and figures/ folders if they do not exist yet."""
    for path in (DATA_DIR, MITDB_DIR, FIG_DIR):
        os.makedirs(path, exist_ok=True)

"""Paths, column names and the train/test preparation shared by the scripts."""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "kepler_koi_cumulative.csv"
CLEAN_CSV = ROOT / "data" / "processed" / "kepler_koi_cleaned.csv"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42
ID_COLUMN = "kepoi_name"
TARGET = "koi_disposition"
FEATURES = [
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
    "koi_impact",
    "koi_steff",
    "koi_slogg",
    "koi_srad",
    "koi_kepmag",
    "koi_count",
]


def load_splits():
    """Return scaled X_train, X_test, y_train, y_test and the class names (in label order)."""
    df = pd.read_csv(CLEAN_CSV)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df[TARGET])  # 0 = CANDIDATE, 1 = CONFIRMED, 2 = FALSE POSITIVE

    # stratify keeps the class proportions the same in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # the scaler only ever sees training data
    scaler = StandardScaler().set_output(transform="pandas")
    return scaler.fit_transform(X_train), scaler.transform(X_test), y_train, y_test, encoder.classes_

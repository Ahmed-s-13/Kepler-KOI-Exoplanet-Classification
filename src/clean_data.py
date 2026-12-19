"""Build the cleaned dataset from the raw NASA KOI table.

Keeps the identifier, 13 physical/stellar features and the label, then drops incomplete rows.
koi_score and the koi_fpflag_* columns are left out on purpose: they encode NASA's own
vetting decisions, so keeping them would leak the answer to the models.

Usage: python src/clean_data.py
"""
import pandas as pd

from data import CLEAN_CSV, FEATURES, ID_COLUMN, RAW_CSV, TARGET


def clean(raw):
    return raw[[ID_COLUMN] + FEATURES + [TARGET]].dropna().reset_index(drop=True)


if __name__ == "__main__":
    raw = pd.read_csv(RAW_CSV, comment="#")  # the NASA export starts with a '#' header block
    cleaned = clean(raw)
    CLEAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_CSV, index=False)
    print(f"{raw.shape} -> {cleaned.shape}, saved to {CLEAN_CSV}")

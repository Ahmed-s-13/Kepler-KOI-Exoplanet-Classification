"""Stage 2: use conformal prediction to label the candidates as planet or false positive.

A Random Forest learns from the objects with a known answer (confirmed planets and false
positives). Conformal prediction then decides when its score is strong enough to act on.

Usage: python src/conformal.py
"""
import matplotlib

matplotlib.use("Agg")  # figures are saved, not shown

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

from data import CLEAN_CSV, FEATURES, ID_COLUMN, RANDOM_STATE, RESULTS_DIR, TARGET
from evaluate import save_figure

ERROR_RATE = 0.05  # aim to keep the true answer 95% of the time
MIN_SNR = 10  # below this there are too few confirmed planets to learn from


def split_by_star(df, test_size, seed=RANDOM_STATE):
    """Split the rows in two, keeping objects that orbit the same star together."""
    star = df[ID_COLUMN].str.split(".").str[0]  # K00752.01 -> K00752
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    first, second = next(splitter.split(df, groups=star))
    return df.iloc[first], df.iloc[second]


def find_cutoff(scores):
    """Return the score that only about 5% of the calibration objects fall below."""
    position = int(ERROR_RATE * (len(scores) + 1))
    return np.sort(scores)[position - 1]


def get_verdicts(planet_score, planet_cutoff, fp_cutoff):
    """Keep every answer that reaches its cutoff and turn what is left into a verdict."""
    planet = planet_score >= planet_cutoff
    false_positive = (1 - planet_score) >= fp_cutoff
    return np.select(
        [planet & false_positive, planet, false_positive],
        ["COULD BE EITHER", "PLANET", "FALSE POSITIVE"],
        default="NEITHER",
    )


def main():
    df = pd.read_csv(CLEAN_CSV)
    candidates = df[df[TARGET] == "CANDIDATE"].copy()
    known = df[(df[TARGET] != "CANDIDATE") & (df["koi_model_snr"] >= MIN_SNR)]

    # 60% to learn from, 20% to set the cutoffs, 20% to test
    rest, test = split_by_star(known, test_size=0.20)
    train, calibration = split_by_star(rest, test_size=0.25)

    # the best Random Forest settings from stage 1
    model = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=4, class_weight="balanced", random_state=RANDOM_STATE
    )
    model.fit(train[FEATURES], train[TARGET] == "CONFIRMED")

    def planet_score(rows):
        return model.predict_proba(rows[FEATURES])[:, 1]

    # each cutoff comes from the scores the model gave to the right answer
    score = planet_score(calibration)
    is_planet = calibration[TARGET] == "CONFIRMED"
    planet_cutoff = find_cutoff(score[is_planet])
    fp_cutoff = find_cutoff(1 - score[~is_planet])
    print(f"Cutoffs: planet {planet_cutoff:.3f}, false positive {fp_cutoff:.3f}")

    # check on the test objects: how often was the true answer kept?
    verdict = get_verdicts(planet_score(test), planet_cutoff, fp_cutoff)
    rows = []
    for label, name, cutoff in [
        ("CONFIRMED", "PLANET", planet_cutoff),
        ("FALSE POSITIVE", "FALSE POSITIVE", fp_cutoff),
    ]:
        v = verdict[test[TARGET] == label]
        rows.append({
            "True Class": label,
            "Cutoff": cutoff,
            "Objects": len(v),
            "Coverage": np.isin(v, [name, "COULD BE EITHER"]).mean(),
            "Single Answer": np.isin(v, ["PLANET", "FALSE POSITIVE"]).mean(),
        })
    coverage = pd.DataFrame(rows).round(4)
    coverage.to_csv(RESULTS_DIR / "conformal_coverage.csv", index=False)
    print("\n" + coverage.to_string(index=False))

    # label the candidates
    candidates["planet_score"] = planet_score(candidates).round(4)
    candidates["verdict"] = get_verdicts(planet_score(candidates), planet_cutoff, fp_cutoff)
    candidates.loc[candidates["koi_model_snr"] < MIN_SNR, "verdict"] = "NOT ENOUGH EVIDENCE"
    candidates = candidates.sort_values("planet_score", ascending=False)
    columns = [ID_COLUMN, "koi_model_snr", "planet_score", "verdict"]
    candidates[columns].to_csv(RESULTS_DIR / "candidate_predictions.csv", index=False)

    counts = candidates["verdict"].value_counts()
    print("\n" + counts.to_string())

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(counts.index, counts)
    ax.bar_label(bars, padding=3)
    ax.margins(x=0.1)  # room for the numbers
    ax.invert_yaxis()
    ax.set(xlabel="Number of candidates", title="Conformal Verdicts for the Candidates")
    save_figure(fig, RESULTS_DIR / "figures" / "candidate_verdicts.png")


if __name__ == "__main__":
    main()

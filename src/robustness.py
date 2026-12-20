"""Repeat both stages over 50 random splits, so the results do not depend on one lucky split.

Every split keeps the objects of one star together. Hyperparameters stay fixed at the values found by train.py.

Usage: python src/robustness.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from conformal import MIN_SNR, split_by_star
from data import CLEAN_CSV, FEATURES, RESULTS_DIR, TARGET

SPLITS = 50
SNR_BINS = [0, 10, 15, 30, 100, np.inf]
SNR_LABELS = ["<10", "10-15", "15-30", "30-100", ">100"]


def forest(seed, **settings):
    return RandomForestClassifier(
        **{"n_estimators": 100, "min_samples_leaf": 4, "class_weight": "balanced", "random_state": seed, **settings}
    )


def stage1(df, seed):
    """Test scores of the three tuned models on one split."""
    train, test = split_by_star(df, 0.2, seed)
    models = {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9, metric="manhattan")),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=10, ccp_alpha=0.0005, random_state=seed),
        "Random Forest": forest(seed),
    }
    rows = []
    for name, model in models.items():
        model.fit(train[FEATURES], train[TARGET])
        predicted, probability = model.predict(test[FEATURES]), model.predict_proba(test[FEATURES])
        per_class = f1_score(test[TARGET], predicted, average=None, labels=model.classes_)
        rows.append({
            "Split": seed, "Model": name, "Accuracy": accuracy_score(test[TARGET], predicted), "Macro F1": per_class.mean(),
            "AUC": roc_auc_score(test[TARGET], probability, multi_class="ovr", average="macro"),
            **{f"F1 {label}": value for label, value in zip(model.classes_, per_class)},
        })
    return rows


def weighted_cutoff(scores, weights, own_weight, error_rate):
    """Lowest score that still counts as normal, when every calibration object has a weight.

    With all weights equal to 1 this is the ordinary conformal cutoff.
    """
    order = np.argsort(-scores)
    covered = np.cumsum(weights[order])
    position = np.searchsorted(covered, (1 - error_rate) * (covered[-1] + own_weight))
    return np.append(scores[order], -np.inf)[np.minimum(position, len(scores))]


def keep_labels(method, error_rate, score, is_planet, weight, new_score, new_weight):
    """Which labels each method keeps for new objects. Returns (planet kept, false positive kept)."""
    if method == "Highest score":
        return new_score >= 0.5, new_score < 0.5
    if method == "Raw scores":  # treat the forest's scores as if they were true probabilities
        return new_score >= error_rate, 1 - new_score >= error_rate
    if method != "Weighted":
        weight, new_weight = np.ones_like(weight), np.ones_like(new_weight)
    if method == "Marginal":  # one cutoff shared by both classes
        right = np.where(is_planet, score, 1 - score)
        cutoff = weighted_cutoff(right, weight, new_weight, error_rate)
        return new_score >= cutoff, 1 - new_score >= cutoff
    planet = weighted_cutoff(score[is_planet], weight[is_planet], new_weight, error_rate)
    false_positive = weighted_cutoff(1 - score[~is_planet], weight[~is_planet], new_weight, error_rate)
    return new_score >= planet, 1 - new_score >= false_positive


def stage2(df, seed):
    """Coverage of the conformal methods on one split, and what they say about the candidates."""
    candidates = df[(df[TARGET] == "CANDIDATE") & (df["koi_model_snr"] >= MIN_SNR)]
    known = df[(df[TARGET] != "CANDIDATE") & (df["koi_model_snr"] >= MIN_SNR)]
    rest, test = split_by_star(known, 0.20, seed)
    train, calibration = split_by_star(rest, 0.25, seed)
    model = forest(seed).fit(train[FEATURES], train[TARGET] == "CONFIRMED")

    # a second forest tells candidates from known objects; its odds say how candidate-like an object is
    both = pd.concat([train, candidates])
    similarity = forest(seed, min_samples_leaf=20, n_estimators=300, class_weight=None, oob_score=True)
    similarity.fit(both[FEATURES], both[TARGET] == "CANDIDATE")

    def odds(p):
        p = np.clip(p, 0.005, 0.98)
        return p / (1 - p)

    def score_and_weight(rows):
        return model.predict_proba(rows[FEATURES])[:, 1], odds(similarity.predict_proba(rows[FEATURES])[:, 1])

    calibration_data = (*score_and_weight(calibration), (calibration[TARGET] == "CONFIRMED").values)
    score, weight, is_planet = calibration_data
    test_score, test_weight = score_and_weight(test)
    test_planet = (test[TARGET] == "CONFIRMED").values
    candidate_score = model.predict_proba(candidates[FEATURES])[:, 1]
    candidate_weight = odds(similarity.oob_decision_function_[len(train):, 1])

    rows = []
    for error_rate in (0.05, 0.10):
        for method in ("Highest score", "Raw scores", "Marginal", "Class-conditional", "Weighted"):
            planet, fp = keep_labels(method, error_rate, score, is_planet, weight, test_score, test_weight)
            right, single = np.where(test_planet, planet, fp), planet ^ fp
            row = {"Split": seed, "Error Rate": error_rate, "Method": method, "AUC": roc_auc_score(test_planet, test_score),
                   "Single Answer": single.mean(), "Single Answer Accuracy": right[single].mean()}
            for name, group in (("Planet", test_planet), ("FP", ~test_planet)):
                row[f"Coverage {name}"] = right[group].mean()
                row[f"Candidate-like Coverage {name}"] = np.average(right[group], weights=test_weight[group])
            planet, fp = keep_labels(method, error_rate, score, is_planet, weight, candidate_score, candidate_weight)
            row |= {"Candidates Planet": (planet & ~fp).sum(), "Candidates FP": (fp & ~planet).sum(),
                    "Candidates Either": (planet & fp).sum(), "Candidates Neither": (~planet & ~fp).sum()}
            rows.append(row)
    return rows


def coverage_by_snr(df, seed):
    """Class-conditional coverage per signal strength when faint objects are NOT set aside."""
    known = df[df[TARGET] != "CANDIDATE"]
    rest, test = split_by_star(known, 0.20, seed)
    train, calibration = split_by_star(rest, 0.25, seed)
    model = forest(seed).fit(train[FEATURES], train[TARGET] == "CONFIRMED")
    score, test_score = (model.predict_proba(part[FEATURES])[:, 1] for part in (calibration, test))
    is_planet, test_planet = ((part[TARGET] == "CONFIRMED").values for part in (calibration, test))
    ones = np.ones(len(calibration))
    planet, fp = keep_labels("Class-conditional", 0.05, score, is_planet, ones, test_score, np.ones(len(test)))
    return pd.DataFrame({"Class": test[TARGET], "SNR": pd.cut(test["koi_model_snr"], SNR_BINS, labels=SNR_LABELS, right=False),
                         "Covered": np.where(test_planet, planet, fp)})


def planet_count_check(df, seed):
    """Class-conditional conformal prediction with and without koi_count.

    Many Kepler planets were confirmed partly because their star has several KOIs, so koi_count may
    give the label away. Coverage is also split by whether the star has more than one KOI.
    """
    known = df[(df[TARGET] != "CANDIDATE") & (df["koi_model_snr"] >= MIN_SNR)]
    rest, test = split_by_star(known, 0.20, seed)
    train, calibration = split_by_star(rest, 0.25, seed)
    is_planet, test_planet = ((part[TARGET] == "CONFIRMED").values for part in (calibration, test))
    several = (test["koi_count"] > 1).values
    rows = []
    for name, features in (("All 13", FEATURES), ("Without koi_count", [f for f in FEATURES if f != "koi_count"])):
        model = forest(seed).fit(train[features], train[TARGET] == "CONFIRMED")
        score, test_score = (model.predict_proba(part[features])[:, 1] for part in (calibration, test))
        planet, fp = keep_labels("Class-conditional", 0.05, score, is_planet, np.ones(len(score)), test_score, np.ones(len(test)))
        right, single = np.where(test_planet, planet, fp), planet ^ fp
        rows.append({
            "Features": name, "AUC": roc_auc_score(test_planet, test_score), "Single Answer": single.mean(),
            "Planet Verdict Right": test_planet[planet & ~fp].mean(), "FP Verdict Right": (~test_planet)[fp & ~planet].mean(),
            "Coverage Planet": right[test_planet].mean(), "Coverage FP": right[~test_planet].mean(),
            "Coverage Planet, One KOI": right[test_planet & ~several].mean(),
            "Coverage Planet, Several KOIs": right[test_planet & several].mean(),
            "Coverage FP, One KOI": right[~test_planet & ~several].mean(),
            "Coverage FP, Several KOIs": right[~test_planet & several].mean(),
        })
    return rows


def compare(results, first, second, metric="Macro F1"):
    """Corrected resampled t-test (Nadeau and Bengio), which allows for the splits sharing training data."""
    table = results.pivot(index="Split", columns="Model", values=metric)
    difference = table[first] - table[second]
    t = difference.mean() / np.sqrt((1 / SPLITS + 0.2 / 0.8) * difference.var(ddof=1))
    p = 2 * stats.t.sf(abs(t), SPLITS - 1)
    print(f"{first} - {second}: {metric} {difference.mean():+.4f}, ahead in {(difference > 0).sum()}/{SPLITS}, p = {p:.2g}")


def main():
    df = pd.read_csv(CLEAN_CSV)

    def run(function):
        return Parallel(n_jobs=6)(delayed(function)(df, seed) for seed in range(SPLITS))

    first = pd.DataFrame(sum(run(stage1), []))
    summary = first.drop(columns="Split").groupby("Model").agg(["mean", "std"]).round(4)
    summary.columns = [" ".join(column) for column in summary.columns]
    summary.to_csv(RESULTS_DIR / "robustness_stage1.csv")
    print(summary.T.to_string())
    compare(first, "Random Forest", "Decision Tree")
    compare(first, "Random Forest", "KNN")

    second = pd.DataFrame(sum(run(stage2), [])).drop(columns="Split")
    summary = second.groupby(["Error Rate", "Method"], sort=False).agg(["mean", "std", "min", "max"]).round(4)
    summary.columns = [" ".join(column) for column in summary.columns]
    summary.to_csv(RESULTS_DIR / "robustness_stage2.csv")
    print("\n" + summary.filter(regex="mean").T.to_string())

    bins = pd.concat(run(coverage_by_snr)).groupby(["Class", "SNR"], observed=True)["Covered"].agg(["mean", "size"])
    bins["size"] = bins["size"] / SPLITS
    bins = bins.rename(columns={"mean": "Coverage", "size": "Objects per Split"}).round(4)
    bins.to_csv(RESULTS_DIR / "coverage_by_snr.csv")
    print("\n" + bins.to_string())

    count = pd.DataFrame(sum(run(planet_count_check), [])).groupby("Features").agg(["mean", "std"]).round(4)
    count.columns = [" ".join(column) for column in count.columns]
    count.to_csv(RESULTS_DIR / "planet_count_check.csv")
    print("\n" + count.T.to_string())


if __name__ == "__main__":
    main()

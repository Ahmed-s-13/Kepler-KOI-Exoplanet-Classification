"""Tune, compare and evaluate KNN, Decision Tree and Random Forest on the KOI data.

Each algorithm is run on all 13 features, on PCA components and with SelectKBest.
All tuning uses stratified 5-fold CV on the training set; the test set is only used
for the final scores. Tables and figures are written to results/.

Usage: python src/train.py
"""
import matplotlib

matplotlib.use("Agg")  # figures are saved, not shown

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data import RANDOM_STATE, RESULTS_DIR, load_splits
from evaluate import evaluate_model, save_figure

FIGURES_DIR = RESULTS_DIR / "figures"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
SCORING = "f1_macro"  # weighs the smaller CANDIDATE class the same as the others

# the scikit-learn defaults are included in every grid
MODELS = {
    "KNN": (
        KNeighborsClassifier(),
        {
            "n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31],
            "metric": ["minkowski", "manhattan", "chebyshev"],
            "weights": ["uniform", "distance"],
        },
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {
            "max_depth": [None, 5, 10, 15, 20],
            "min_samples_split": [2, 10, 20, 50],
            "min_samples_leaf": [1, 5, 10, 20],
            "ccp_alpha": [0.0, 0.0005, 0.001, 0.005],
        },
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE),
        {
            "n_estimators": [100, 300],
            "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.5],
            "class_weight": [None, "balanced"],
        },
    ),
}


def tune(model, grid, X, y, name):
    search = GridSearchCV(model, grid, cv=CV, scoring=SCORING, n_jobs=-1).fit(X, y)
    print(f"\n{name}: CV macro F1 {search.best_score_:.4f} with {search.best_params_}")
    return search


def fit_pca(X_train, target_variance=0.90):
    """Fit PCA with the fewest components that reach the target explained variance."""
    cumulative = np.cumsum(PCA(random_state=RANDOM_STATE).fit(X_train).explained_variance_ratio_)
    n_components = int(np.argmax(cumulative >= target_variance)) + 1
    print(f"\nPCA: {n_components} components explain {cumulative[n_components - 1]:.1%} of the variance")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
    ax.axhline(target_variance, color="r", linestyle="--", label=f"{target_variance:.0%} variance")
    ax.axvline(n_components, color="g", linestyle="--", label=f"{n_components} components")
    ax.set(
        xlabel="Number of Principal Components",
        ylabel="Cumulative Explained Variance",
        title="PCA Cumulative Explained Variance",
    )
    ax.legend()
    save_figure(fig, FIGURES_DIR / "pca_explained_variance.png")
    return PCA(n_components=n_components, random_state=RANDOM_STATE).fit(X_train)


def compare_imbalance_handling(best, X_train, y_train):
    """Cross-validated comparison of no balancing, class weights and SMOTE."""

    def with_smote(model):
        # inside a pipeline, SMOTE only resamples the training folds
        return ImbPipeline([("smote", SMOTE(random_state=RANDOM_STATE)), ("model", model)])

    # KNN has no class_weight option
    variants = {"KNN (No Balancing)": best["KNN"], "KNN (SMOTE)": with_smote(best["KNN"])}
    for name in ("Decision Tree", "Random Forest"):
        unweighted = clone(best[name]).set_params(class_weight=None)
        variants[f"{name} (No Balancing)"] = unweighted
        variants[f"{name} (Class Weights)"] = clone(best[name]).set_params(class_weight="balanced")
        variants[f"{name} (SMOTE)"] = with_smote(unweighted)

    rows = []
    for name, model in variants.items():
        y_pred = cross_val_predict(model, X_train, y_train, cv=CV)
        rows.append({
            "Model": name,
            "CV Accuracy": accuracy_score(y_train, y_pred),
            "CV Macro F1": f1_score(y_train, y_pred, average="macro"),
            "CANDIDATE Precision": precision_score(y_train, y_pred, average=None)[0],
            "CANDIDATE Recall": recall_score(y_train, y_pred, average=None)[0],
        })
    return pd.DataFrame(rows)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test, class_names = load_splits()
    print(f"Train {X_train.shape}, test {X_test.shape}")
    results = []

    def evaluate(model, X, name):
        results.append(evaluate_model(model, X, y_test, name, class_names, FIGURES_DIR))

    # 1. all 13 features
    best = {}
    for name, (model, grid) in MODELS.items():
        best[name] = tune(model, grid, X_train, y_train, f"{name} (All Features)").best_estimator_
        evaluate(best[name], X_test, f"{name} (All Features)")

    importances = pd.Series(best["Random Forest"].feature_importances_, index=X_train.columns).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    importances.plot(kind="barh", ax=ax, title="Random Forest Feature Importance")
    save_figure(fig, FIGURES_DIR / "random_forest_feature_importance.png")

    # 2. PCA components, re-tuned with the same grids
    pca = fit_pca(X_train)
    X_train_pca, X_test_pca = pca.transform(X_train), pca.transform(X_test)
    for name, (model, grid) in MODELS.items():
        search = tune(model, grid, X_train_pca, y_train, f"{name} (PCA)")
        evaluate(search.best_estimator_, X_test_pca, f"{name} (PCA)")

    # 3. SelectKBest, tuning k with the hyperparameters found in step 1
    # the selector sits in the pipeline so it is refit on every training fold
    for name, model in best.items():
        pipe = Pipeline([("select", SelectKBest(f_classif)), ("model", clone(model))])
        search = tune(pipe, {"select__k": list(range(3, 14))}, X_train, y_train, f"{name} (SelectKBest)")
        kept = X_train.columns[search.best_estimator_["select"].get_support()]
        print("Selected features:", ", ".join(kept))
        evaluate(search.best_estimator_, X_test, f"{name} (SelectKBest)")

    # 4. class imbalance comparison (training data only)
    imbalance = compare_imbalance_handling(best, X_train, y_train).round(4)
    imbalance.to_csv(RESULTS_DIR / "imbalance_comparison.csv", index=False)
    print("\n" + imbalance.to_string(index=False))

    summary = pd.DataFrame(results).round(4)
    summary.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print("\n" + summary.to_string(index=False))


if __name__ == "__main__":
    main()

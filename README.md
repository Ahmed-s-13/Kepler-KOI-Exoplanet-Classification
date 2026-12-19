# Kepler KOI Exoplanet Classification

Classifying Kepler Objects of Interest (KOIs) as **confirmed planets**, **candidates** or **false positives** from 13 physical and stellar measurements, using KNN, Decision Tree and Random Forest models.

Course project for CMP 466 Machine Learning and Data Mining (American University of Sharjah).
Team: Ahmed Sherif, Faisal Lari, Omar Elwy.

## Avoiding label leakage

The NASA table includes `koi_score` and four `koi_fpflag_*` columns that encode NASA's own vetting decisions. Models trained on them can score close to 100% by reproducing that vetting. This project leaves them out, so the scores below reflect what the measurements alone can tell us.

## Results

Scores on the held-out test set (1,840 objects). Precision, recall, F1 and AUC are macro averages over the three classes.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| KNN (All Features) | 0.684 | 0.617 | 0.618 | 0.612 | 0.820 |
| Decision Tree (All Features) | 0.756 | 0.720 | 0.723 | 0.721 | 0.887 |
| **Random Forest (All Features)** | **0.760** | **0.731** | **0.745** | **0.735** | **0.911** |
| KNN (PCA) | 0.634 | 0.574 | 0.579 | 0.576 | 0.783 |
| Decision Tree (PCA) | 0.641 | 0.576 | 0.577 | 0.576 | 0.790 |
| Random Forest (PCA) | 0.649 | 0.603 | 0.611 | 0.605 | 0.826 |
| KNN (SelectKBest) | 0.667 | 0.626 | 0.628 | 0.627 | 0.829 |
| Decision Tree (SelectKBest) | 0.756 | 0.720 | 0.723 | 0.721 | 0.887 |
| Random Forest (SelectKBest) | 0.760 | 0.731 | 0.745 | 0.735 | 0.911 |

![Random Forest confusion matrix and ROC curves](results/figures/random_forest_all_features.png)

- Random Forest on all 13 features is the best model.
- PCA (9 components, 90% of the variance) lowered macro F1 for every algorithm.
- SelectKBest only helped KNN, which did best with 4 features: `koi_depth`, `koi_teq`, `koi_model_snr` and `koi_count`. Both tree models kept all 13.
- CANDIDATE is the hardest class. These are unresolved objects, so their measurements overlap with both other classes.

All figures are in [`results/figures`](results/figures), and the comparison of class weights and SMOTE is in [`results/imbalance_comparison.csv`](results/imbalance_comparison.csv).

## Method

1. Drop incomplete rows: 9,564 raw objects become 9,200 (4,581 false positives, 2,746 confirmed, 1,873 candidates).
2. Stratified 80/20 train/test split, with scaling fitted on the training set only.
3. Tune each model with grid search and stratified 5-fold cross-validation, selecting on macro F1.
4. Repeat with PCA and with SelectKBest, then compare class weights and SMOTE on the training folds.

**Limitations:** the results come from a single train/test split with no significance testing. The split is not grouped by host star, so planets from the same system can appear in both sets.

## Repository layout

| Path | Contents |
|---|---|
| `src/clean_data.py` | Builds the cleaned dataset from the raw NASA table |
| `src/data.py` | Paths, feature list, train/test split and scaling |
| `src/train.py` | Tuning and all model comparisons |
| `src/evaluate.py` | Metrics, confusion matrices and ROC curves |
| `notebooks/` | The full analysis as a notebook, with saved outputs |
| `data/` | Raw and cleaned datasets |
| `results/` | Score tables and figures written by `train.py` |

## Running it

Tested with Python 3.13.

```bash
git clone https://github.com/Ahmed-s-13/Kepler-KOI-Exoplanet-Classification.git
cd Kepler-KOI-Exoplanet-Classification
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/clean_data.py   # optional, the cleaned data is already included
python src/train.py        # about 5 minutes on an 8-core laptop
```

Random Forest scores shift slightly between scikit-learn versions even with a fixed seed, so the version is pinned. The notebook's saved outputs come from the original Google Colab run and can differ from `results/` in the third decimal.

## Data

[Kepler Objects of Interest, cumulative table](https://doi.org/10.26133/NEA4), NASA Exoplanet Archive, downloaded September 2026. This research has made use of the NASA Exoplanet Archive, which is operated by the California Institute of Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program.

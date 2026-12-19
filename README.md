<div align="center">

<img src="docs/readme/logo.svg" alt="Project logo: a planet crossing its star above the dip it leaves in the light curve" width="110">

# Kepler KOI Exoplanet Classification

**Telling real planets from false alarms using only the physics, not NASA's own verdict**

[![Python 3.13][py-badge]][py] [![scikit-learn 1.6.1][sk-badge]][sk] [![imbalanced-learn][imb-badge]][imb] [![pandas][pd-badge]][pd] [![Jupyter notebook][nb-badge]][nb]

[![Accuracy 76.0%][acc-badge]](#results-at-a-glance) [![Macro F1 0.735][f1-badge]](#results-at-a-glance) [![Macro AUC 0.911][auc-badge]](#results-at-a-glance) [![Data: NASA Exoplanet Archive][nasa-badge]][nasa] [![AUS CMP 466][aus-badge]](#team) [![Last commit][commit-badge]][commits]

<a href="#results-at-a-glance"><img src="docs/readme/banner.svg" alt="Exoplanet Classification on NASA's Kepler Objects. Animated: a planet crosses its star and the light curve below dips at the same moment." width="100%"></a>

[![Results][btn-results]](#results-at-a-glance) [![How it works][btn-how]](#how-it-works) [![Quick start][btn-start]](#quick-start) [![Open in Colab][btn-colab]][colab]

</div>

NASA's Kepler telescope watched the brightness of stars for years. When something passes in front of a star, its light
dips, and every repeating dip was logged as a **Kepler Object of Interest (KOI)**: a possible planet. This project
trains KNN, Decision Tree and Random Forest models to sort 9,200 of them into **confirmed planets**, **candidates** and
**false positives**.

> [!IMPORTANT]
> **No shortcuts.** NASA's table includes `koi_score` and four `koi_fpflag_*` columns that encode its own vetting
> decisions. A model that sees them can score close to 100% by copying that vetting. They are removed here, so every
> score below comes from the measurements alone.

## Results at a glance

The best of nine models is a **Random Forest on all 13 features** with balanced class weights, tested on 1,840 objects
it never saw during training.

<img src="docs/readme/best_model.svg" alt="Random Forest: 76.0% accuracy, 0.735 macro F1, 0.911 macro AUC. F1 per class: confirmed 0.83, false positive 0.81, candidate 0.57" width="100%">

<img src="docs/readme/comparison.svg" alt="Macro F1 of KNN, Decision Tree and Random Forest with all features, PCA and SelectKBest" width="100%">

- **PCA hurt every model.** Nine components kept 90% of the variance, but macro F1 fell by 0.04 to 0.15.
- **SelectKBest only helped KNN**, which did best with four features: `koi_depth`, `koi_teq`, `koi_model_snr` and
  `koi_count`. Both tree models kept all 13.
- **Candidates are the hard class.** They are unresolved objects, so their measurements overlap with both other classes.
  The forest finds 64% of them, and about half of its candidate predictions are right.

<details>
<summary><b>Full score table</b></summary>

Precision, recall, F1 and AUC are macro averages over the three classes.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| KNN (All Features) | 0.684 | 0.617 | 0.618 | 0.612 | 0.820 |
| Decision Tree (All Features) | 0.756 | 0.720 | 0.723 | 0.721 | 0.887 |
| **Random Forest (All Features)** | **0.760** | **0.731** | **0.745** | **0.735** | **0.911** |
| KNN (PCA) | 0.634 | 0.574 | 0.579 | 0.576 | 0.783 |
| Decision Tree (PCA) | 0.641 | 0.576 | 0.577 | 0.576 | 0.790 |
| Random Forest (PCA) | 0.649 | 0.603 | 0.611 | 0.605 | 0.826 |
| KNN (SelectKBest) | 0.667 | 0.626 | 0.628 | 0.627 | 0.829 |
| Decision Tree (SelectKBest) | 0.756 | 0.720 | 0.723 | 0.721 | 0.887 |
| Random Forest (SelectKBest) | 0.760 | 0.731 | 0.745 | 0.735 | 0.911 |

</details>

<details>
<summary><b>Random Forest: confusion matrix, ROC curves and feature importance</b></summary>

<img src="results/figures/random_forest_all_features.png" alt="Random Forest confusion matrix and ROC curves" width="100%">

<img src="results/figures/random_forest_feature_importance.png" alt="Random Forest feature importance, led by signal-to-noise ratio and planet radius" width="75%">

</details>

<details>
<summary><b>Confusion matrices and ROC curves of the other models</b></summary>

**KNN, all 13 features**

<img src="results/figures/knn_all_features.png" alt="KNN, all 13 features: confusion matrix and ROC curves" width="100%">

**Decision Tree, all 13 features**

<img src="results/figures/decision_tree_all_features.png" alt="Decision Tree, all 13 features: confusion matrix and ROC curves" width="100%">

**KNN after PCA**

<img src="results/figures/knn_pca.png" alt="KNN after PCA: confusion matrix and ROC curves" width="100%">

**Decision Tree after PCA**

<img src="results/figures/decision_tree_pca.png" alt="Decision Tree after PCA: confusion matrix and ROC curves" width="100%">

**Random Forest after PCA**

<img src="results/figures/random_forest_pca.png" alt="Random Forest after PCA: confusion matrix and ROC curves" width="100%">

**KNN with SelectKBest (4 features)**

<img src="results/figures/knn_selectkbest.png" alt="KNN with SelectKBest (4 features): confusion matrix and ROC curves" width="100%">

The tree models with SelectKBest kept all 13 features, so their results are the same as without it.

</details>

## The data

<img src="docs/readme/transit.svg" alt="A light curve with two dips, marking the period between transits, the depth of each dip and its duration" width="100%">

Each object is described by 13 measurements from the [NASA Exoplanet Archive][nasa].

| Group | Features |
|---|---|
| **Transit signal** | orbital period, transit duration, transit depth, impact parameter, signal-to-noise ratio |
| **Planet** | radius, equilibrium temperature, insolation (energy received from the star) |
| **Host star** | temperature, surface gravity, radius, brightness in the Kepler band |
| **System** | number of candidates found around the same star |

<img src="docs/readme/classes.svg" alt="Class sizes: 4,581 false positives (50%), 2,746 confirmed (30%), 1,873 candidates (20%)" width="100%">

<details>
<summary><b>Column names and units</b></summary>

| Column | Meaning | Unit |
|---|---|---|
| `koi_period` | Time between transits (one full orbit) | days |
| `koi_duration` | Length of one transit | hours |
| `koi_depth` | Drop in the star's brightness during a transit | ppm |
| `koi_impact` | How far from the star's centre the transit path passes | |
| `koi_model_snr` | Strength of the transit signal against the noise | |
| `koi_prad` | Radius of the object | Earth radii |
| `koi_teq` | Equilibrium temperature of the object | K |
| `koi_insol` | Energy received from the star | relative to Earth |
| `koi_steff` | Surface temperature of the star | K |
| `koi_slogg` | Surface gravity of the star | log10(cm/s²) |
| `koi_srad` | Radius of the star | solar radii |
| `koi_kepmag` | Brightness of the star in the Kepler band | magnitude |
| `koi_count` | Candidates found around the same star | |

</details>

## How it works

<img src="docs/readme/pipeline.svg" alt="Pipeline in six steps: prepare, model, tune, reduce, balance, evaluate" width="100%">

1. **Prepare.** Dropping incomplete rows takes 9,564 objects to 9,200. The split is stratified, and scaling is fitted on
   the training set only.
2. **Model and tune.** Each algorithm goes through a grid search with stratified 5-fold cross-validation, selected on
   macro F1 so the smaller candidate class counts as much as the others.
3. **Reduce.** Everything is repeated on PCA components, and again with SelectKBest inside the cross-validation pipeline.
4. **Balance.** Class weights and SMOTE are compared on the training folds
   ([results](results/imbalance_comparison.csv)). Class weights gave the Random Forest its best score.
5. **Evaluate.** The test set is only used for the final scores.

<details>
<summary><b>Hyperparameter grids</b></summary>

| Model | Grid |
|---|---|
| **KNN** (48 combinations) | neighbours 3, 5, 7, 9, 11, 15, 21, 31 · Euclidean, Manhattan, Chebyshev · uniform or distance weights |
| **Decision Tree** (320) | max depth none, 5, 10, 15, 20 · min split 2, 10, 20, 50 · min leaf 1, 5, 10, 20 · pruning alpha 0, 0.0005, 0.001, 0.005 |
| **Random Forest** (72) | 100 or 300 trees · max depth none, 10, 20 · min leaf 1, 2, 4 · max features sqrt or 0.5 · class weights none or balanced |
| **SelectKBest** (11 per model) | k from 3 to 13 |

</details>

**Limitations.** The scores come from one train/test split, with no significance testing. The split is not grouped by
host star, so objects from the same system can appear in both sets.

## Quick start

**In the browser, nothing to install:** [open the notebook in Google Colab][colab].

**On your computer** (tested with Python 3.13):

```bash
git clone https://github.com/Ahmed-s-13/Kepler-KOI-Exoplanet-Classification.git
cd Kepler-KOI-Exoplanet-Classification
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/train.py                  # about 5 minutes, writes to results/
```

The cleaned dataset is included. `python src/clean_data.py` rebuilds it from the raw NASA table.

> [!NOTE]
> Random Forest scores shift slightly between scikit-learn versions even with a fixed seed, so the version is pinned.
> The notebook's saved outputs come from the original Colab run and differ from `results/` by less than 0.005.

<details>
<summary><b>Repository map</b></summary>

| Path | Contents |
|---|---|
| [`src/clean_data.py`](src/clean_data.py) | Builds the cleaned dataset from the raw NASA table |
| [`src/data.py`](src/data.py) | Paths, feature list, train/test split and scaling |
| [`src/train.py`](src/train.py) | Tuning and all model comparisons |
| [`src/evaluate.py`](src/evaluate.py) | Metrics, confusion matrices and ROC curves |
| [`notebooks/`](notebooks) | The full analysis as a notebook, with saved outputs |
| [`data/`](data) | Raw and cleaned datasets |
| [`results/`](results) | Score tables and figures written by `train.py` |
| [`docs/readme/`](docs/readme) | The graphics on this page and the script that draws them |

</details>

## Team

**Ahmed Sherif** ([@Ahmed-s-13](https://github.com/Ahmed-s-13)) · **Faisal Lari** · **Omar Elwy**

CMP 466 Machine Learning and Data Mining, [American University of Sharjah](https://www.aus.edu).

## Data source

[Kepler Objects of Interest, cumulative table][nasa], downloaded September 2026. This research has made use of the NASA
Exoplanet Archive, which is operated by the California Institute of Technology, under contract with the National
Aeronautics and Space Administration under the Exoplanet Exploration Program.

[py-badge]: https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white
[py]: https://www.python.org/downloads/
[sk-badge]: https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white
[sk]: https://scikit-learn.org/
[imb-badge]: https://img.shields.io/badge/imbalanced--learn-SMOTE-5C6B94
[imb]: https://imbalanced-learn.org/
[pd-badge]: https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white
[pd]: https://pandas.pydata.org/
[nb-badge]: https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white
[nb]: notebooks/kepler_koi_classification.ipynb
[acc-badge]: https://img.shields.io/badge/accuracy-76.0%25-2E7D32
[f1-badge]: https://img.shields.io/badge/macro--F1-0.735-2E7D32
[auc-badge]: https://img.shields.io/badge/macro--AUC-0.911-2E7D32
[nasa-badge]: https://img.shields.io/badge/data-NASA%20Exoplanet%20Archive-FC3D21
[nasa]: https://doi.org/10.26133/NEA4
[aus-badge]: https://img.shields.io/badge/AUS-CMP%20466-7A1F1A
[commit-badge]: https://img.shields.io/github/last-commit/Ahmed-s-13/Kepler-KOI-Exoplanet-Classification?logo=git&logoColor=white
[commits]: https://github.com/Ahmed-s-13/Kepler-KOI-Exoplanet-Classification/commits/main
[btn-results]: https://img.shields.io/badge/Results-FC3D21?style=for-the-badge
[btn-how]: https://img.shields.io/badge/How%20it%20works-2A355C?style=for-the-badge
[btn-start]: https://img.shields.io/badge/Quick%20start-2A355C?style=for-the-badge
[btn-colab]: https://img.shields.io/badge/Open%20in%20Colab-2A355C?style=for-the-badge&logo=googlecolab&logoColor=F9AB00
[colab]: https://colab.research.google.com/github/Ahmed-s-13/Kepler-KOI-Exoplanet-Classification/blob/main/notebooks/kepler_koi_classification.ipynb

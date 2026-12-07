# Beyond Price: Player Reception of Paid Indie Games on Steam

CSCI-UA 381 final project. We ask whether genre, language support, and platform availability improve predictions of the positive review rate for paid indie Steam games beyond price and release year.

## Data and sample

The source is the [Steam Games Dataset by Fronkon Games](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) on Kaggle. The source file was downloaded on December 4, 2026. The analysis uses released games labeled Indie with a recorded price above zero and at least 50 reviews. The cleaned sample contains **18,375 games**.

The target is `positive / (positive + negative)`, between 0 and 1. Review counts define the sample and target but are never model inputs. Developer names are used only to keep related games together during validation. The analysis does not measure sales or revenue.

The modeling notebook expects the cleaned file at `data/cleaned_games.csv`. The cleaned file is produced by the data-cleaning work and must be available at that path before running the notebook. The cleaning log and source metadata document the filtering steps and dataset provenance.

## Method

We compare a training-mean baseline with three Random Forest regressors:

| Model         | Inputs                                                                               |
| ------------- | ------------------------------------------------------------------------------------ |
| Mean baseline | Training-fold mean only                                                              |
| Price-only    | Price                                                                                |
| Basic         | Price and release year                                                               |
| Full          | Price, release year, genre indicators, language count, and Windows/Mac/Linux support |

Games connected by a shared developer are assigned to the same group. Five-fold `GroupKFold` validation prevents a developer from appearing in both training and validation within a fold. All models use the same folds for the main comparison; each game receives one out-of-fold prediction. Missing-value imputation and genre encoding for the full model are learned from the training portion of each fold. The Random Forest settings are held fixed across feature sets.

Our primary metric is mean absolute error (MAE), reported in **percentage points**; lower is better. Approximate 95% intervals for paired MAE improvements use 2,000 developer-group bootstrap resamples of the fixed out-of-fold predictions.

## Results

| Model                    | Out-of-fold MAE (percentage points) |
| ------------------------ | ----------------------------------: |
| Mean baseline            |                              12.041 |
| Price-only Random Forest |                              11.605 |
| Basic Random Forest      |                              11.499 |
| Full Random Forest       |                          **10.810** |

The full model improves MAE by **0.796 percentage points** compared with the price-only model (approximate 95% CI: 0.687–0.905) and **0.689 percentage points** compared with the basic model (0.594–0.786). The second comparison directly addresses whether the additional genre, language, and platform information improves prediction beyond price and release year _as a group_. It does not identify the standalone benefit of each added feature.

Validation-fold permutation importance shows the fitted full model relies most strongly on release year and genres. Importance measures how much validation error rises when a feature group is shuffled; it is neither a causal effect nor an additive contribution to the model improvement. Error analysis finds the largest MAE among games with 50–99 reviews, and predictions tend toward the middle of the observed review-rate range.

As a sensitivity check, raising the minimum to 100 reviews retains **13,228 games**. With new developer-grouped folds, the full model has an MAE of **10.149**, versus **10.871** for price-only and **10.801** for basic. Its improvements remain positive: 0.722 percentage points versus price-only (approximate 95% CI: 0.613–0.835) and 0.652 versus basic (0.550–0.758). These subset results use different folds and are not paired comparisons with the 50-review sample.

## Reproduce the modeling analysis

1. Use Python 3.11 with `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and a Jupyter notebook environment.
2. Put the cleaned dataset at `data/cleaned_games.csv` relative to the repository root.
3. Open `02_modeling.ipynb` from the repository root and run all cells in order. The notebook checks the required columns, sample rules, developer-group separation, and completeness of out-of-fold predictions.

The notebook contains executed outputs for review. Its opening synthetic example is labeled as practice and is not part of the Steam results.

## Limits

These are predictive associations, not causal estimates. Positive review rates reflect the people who chose to review a game, and the dataset is a snapshot rather than a historical record of the information available at release. The bootstrap intervals hold fitted predictions fixed, so they do not account for retraining or alternative validation splits.
# Beyond Price: Player Reception of Paid Indie Games on Steam

CSCI-UA 381 final project by Judy Yang and Mike Xu. We ask whether genre, language support, and platform availability improve predictions of the positive review rate for paid indie Steam games beyond price and release year.

## Data and sample

The source is the [Steam Games Dataset by Fronkon Games](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset) on Kaggle, downloaded on December 4, 2026. The analysis includes released games labeled Indie with a recorded price above zero and at least 50 reviews. The cleaned sample contains **18,375 games**.

The target is `positive / (positive + negative)`, between 0 and 1. Review counts define the sample and target but are not model inputs. Developer names are used only to keep related games together during validation. The analysis does not measure sales or revenue.

The notebook reads `data/cleaned_games.csv`. The raw Kaggle file is not included in this repository.

## Method

We compare a training-mean baseline with three Random Forest regressors:

| Model         | Inputs                                                                               |
| ------------- | ------------------------------------------------------------------------------------ |
| Mean baseline | Training-fold mean only                                                              |
| Price-only    | Price                                                                                |
| Basic         | Price and release year                                                               |
| Full          | Price, release year, genre indicators, language count, and Windows/Mac/Linux support |

Games connected by a shared developer are assigned to the same group. Five-fold `GroupKFold` validation prevents a developer from appearing in both training and validation within a fold. All models use the same folds for the main comparison, and each game receives one out-of-fold prediction. Missing-value imputation and genre encoding for the full model are learned from the training portion of each fold. Random Forest settings are held fixed across feature sets, with `random_state=42`.

The primary metric is mean absolute error (MAE), in **percentage points**; lower is better. Approximate 95% intervals for paired MAE improvements use 2,000 developer-group bootstrap resamples of fixed out-of-fold predictions, with a fixed random seed.

## Results

| Model                    | Out-of-fold MAE (percentage points) |
| ------------------------ | ----------------------------------: |
| Mean baseline            |                              12.041 |
| Price-only Random Forest |                              11.605 |
| Basic Random Forest      |                              11.499 |
| Full Random Forest       |                          **10.810** |

The full model improves MAE by **0.796 percentage points** compared with the price-only model (approximate 95% CI: 0.687–0.905) and **0.689 percentage points** compared with the basic model (0.594–0.786). The second comparison addresses whether genre, language, and platform information improve prediction beyond price and release year **as a group**. It does not identify the standalone benefit of each added feature.

Grouped permutation importance on validation folds is highest for release year (1.325 percentage points) and lowest for language count (0.151). Release year ranks first and language count last across all five folds. Genres (0.771), price (0.457), and platform support (0.356) follow on average, but their fold-level ranges overlap, so the order among them is less certain. Importance measures the fitted model’s reliance on each group, not causal effects or additive contributions to its improvement.

The full model has its highest MAE among games with 50–99 reviews (11.966 percentage points). Its predictions tend toward the middle of the observed review-rate range. These review-count subgroup differences are descriptive and do not establish an effect of review count.

Raising the minimum to 100 reviews retains **13,228 games**. With new developer-grouped folds, the full model has an MAE of **10.149**, versus **10.871** for price-only and **10.801** for basic. Its improvements remain positive: 0.722 percentage points versus price-only (approximate 95% CI: 0.613–0.835) and 0.652 versus basic (0.550–0.758). The subset uses different folds, so changes relative to the 50-review sample are not paired comparisons. Its mean-baseline MAE is 11.206 versus 12.041 for the original sample. Because this subset is easier to predict, compare the improvement over the reference models rather than the absolute MAEs across samples.

## Repository contents

- `clean_steam.py`: builds the analysis sample from the raw Kaggle file.
- `01_data_cleaning_eda.ipynb`: data-quality checks and exploratory analysis of the cleaned sample.
- `02_modeling.ipynb`: developer-grouped validation, model comparison, permutation importance, error analysis, and sensitivity check.
- `data/`: cleaned dataset, cleaning log, and dataset metadata.
- `requirements.txt`: pinned Python dependencies.

## Reproduce the analysis

1. Use Python 3.11 from the repository root. Install the dependencies with `python -m pip install -r requirements.txt`.
2. Download the original `games.csv` from the [Kaggle dataset page](https://www.kaggle.com/datasets/fronkongames/steam-games-dataset). The raw dataset is not committed to GitHub.
3. Place the downloaded `games.csv` in the repository root, then run `python clean_steam.py` from that directory. The script generates `data/cleaned_games.csv`, `data/cleaning_log.csv`, and `data/dataset_metadata.json`.
4. Open the repository folder in Visual Studio Code with the Python and Jupyter extensions installed. Select the Python 3.11 environment where `requirements.txt` was installed, open `02_modeling.ipynb`, and run every cell in order. The notebook checks required columns, sample rules, developer-group separation, and completeness of out-of-fold predictions.

The notebook retains executed outputs for review. Random seeds are fixed in the modeling, bootstrap, and permutation steps.

## Team contributions

- **Judy Yang:** research question and modeling notebook, developer-grouped validation, model comparisons, uncertainty and sensitivity checks, interpretation of results, and README documentation.
- **Mike Xu:** data acquisition and preprocessing, sample construction, preparation of the cleaned genre, language-count, and platform fields, data-quality validation, exploratory data analysis and visualization of price, genre, language support, and platform availability, as well as dataset documentation and reproducibility verification. Fold-specific genre indicators and missing-value imputation are constructed in Judy's modeling notebook.

## Limits

These are predictive associations, not causal estimates. Positive review rates reflect the people who chose to review a game, and the dataset is a snapshot rather than a historical record of the information available at release. The bootstrap intervals hold fitted predictions fixed, so they do not account for retraining or alternative validation splits. The sample requires at least 50 reviews per game, so the findings cannot be generalized to games with fewer reviews.

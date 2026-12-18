# Novartis breast cancer progression risk

The model uses medical history and follow-up records through treatment day 99 to rank patients within each study population. Higher scores indicate earlier predicted progression. Scores represent relative ranks and cannot estimate the probability of progression by a given date. This project is for competition research only.

## Current baseline

The training script, validation code and [notebook](novartis.ipynb) use [V3](versions/V3/README.md). Both [V3](versions/V3/cloud/score.json) and [V4](versions/V4/cloud/score.json) scored **0.70** on the public leaderboard. V3 remains the baseline because it performed better on average across 15 held-out groups. The target is 0.71 or higher.

The local version archives retain V3 predictions in `versions/V3/outputs/oof.csv` and group comparisons in `versions/V4/outputs/groups.csv`. Retraining here writes only to this project's `outputs/` directory.

## Running on Kaggle

Create a CPU notebook on the competition page, import `novartis.ipynb`, attach the official data and disable internet access. Save and run all cells, then submit the completed notebook version. Kaggle reruns training and inference with the hidden test set and writes `/kaggle/working/submission.csv`. The local test CSV contains six synthetic patients for format checks.

## Local reproduction

This project shares Python 3.12.14 with Santa 2026. Extract the data into `novartis-breast-cancer/data/` and start at the repository root.

```bash
uv sync --locked
cd novartis-breast-cancer
uv run --locked python train.py
uv run --locked python check.py
```

After editing `train.py`, run `uv run --locked python notebook.py` to regenerate the notebook. The checks cover sample alignment, prediction format, scoring edge cases and model reloads. They also compare concordance scores with lifelines.

## Methods and results

We stratify by `PROGRESS` and repeat five-fold cross-validation with seeds 42, 137 and 2027. The models use remaining time from day 99 and censoring status. Clinical features cover medical history, metastases, time since prior treatment, performance status, weight and questionnaires. The wide model also uses selected medication and adverse event codes. Only training folds determine rare-category filters, clipping thresholds, medians and scaling parameters. We exclude patient ID, study type and two ECG fields consistently missing in the clinical trial.

Each fold ranks risks within study type before blending. Each validation patient receives predictions from the three ensembles that held them out. Test predictions average all 15 ensembles.

| Component | Default weight |
| --- | ---: |
| V2 ensemble of clinical Cox, wide Cox, pairwise ranking and CatBoost Cox | 70% |
| CatBoost Cox with treatment duration features | 20% |
| Pairwise ranking balanced by age and treatment | 10% |

When an entire study population lacks prior medication records or key follow-up information, the model averages the default blend with a fallback Cox model. The pooled out-of-fold C-index is **0.64877**. All training patients come from observational studies, so local validation cannot measure performance in the clinical trial population.

The local `outputs/` directory contains `models.joblib` with 15 model and preprocessing bundles, `folds.csv` with fold scores, `oof.csv` with patient ranks and `submission.csv`. Only load trusted models you trained yourself. Git ignores the data and local outputs.

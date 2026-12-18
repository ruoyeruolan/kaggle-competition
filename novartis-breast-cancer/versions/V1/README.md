# Novartis breast cancer progression risk

The model uses medical history and follow-up records through treatment day 99 to rank patients within each study population. Higher scores indicate earlier predicted progression. Scores represent relative ranks and cannot estimate the probability of progression by a given date. This project is for competition research only.

## Running on Kaggle

Import [the archived notebook](kaggle/novartis.ipynb) into a CPU notebook on the competition page. Attach the official data, disable internet access, save and run all cells, then submit the completed version. Kaggle reruns training and inference on hidden test data and writes `/kaggle/working/submission.csv`. The six synthetic local test patients serve only to check formatting.

## Local reproduction

Run these commands from the repository root. V1 reads and writes relative to its working directory. The link below makes the extracted Novartis data available without copying it. Skip that step if V1 already has a data directory.

```bash
uv sync --locked
cd novartis-breast-cancer/versions/V1
ln -s ../../data data
uv run --locked python train.py
uv run --locked python check.py
```

After editing `train.py`, run `uv run --locked python notebook.py` to generate a local notebook. The checks cover sample alignment, prediction format, scoring edge cases, model reloads and agreement with lifelines.

## Methods and results

We stratify by `PROGRESS` and repeat five-fold cross-validation with seeds 42, 137 and 2027. The models use remaining time from day 99 and censoring status. Clinical features cover medical history, metastases, time since prior treatment, performance status, weight and questionnaires. The wide model also uses selected medication and adverse event codes. Only training folds determine rare-category filters, clipping thresholds, medians and scaling parameters. We exclude patient ID, study type and two ECG fields consistently missing in the clinical trial.

Each fold ranks risks within study type before blending. Each validation patient receives predictions from the three ensembles that held them out. Test predictions average all 15 ensembles.

| Model | Weight | Pooled out-of-fold C-index |
| --- | ---: | ---: |
| Clinical ridge Cox | 50% | 0.64451 |
| Wide ridge Cox | 25% | 0.63263 |
| Clinical CatBoost Cox | 25% | 0.63969 |
| Ensemble | 100% | 0.64817 |

The 15 folds averaged 0.64620 with a standard deviation of 0.02920. The pooled score averages each patient's three predictions before scoring all patients together. Feature and weight selection used these data, so scores may be optimistic. All training patients came from observational studies. We could not evaluate the clinical trial population locally, although it accounts for half the official score.

The local `outputs/` directory contains `models.joblib` with 15 model and preprocessing bundles, `folds.csv` with fold scores, `oof.csv` with patient ranks and `submission.csv`. Only load trusted models you trained yourself. Git ignores the data and local outputs.

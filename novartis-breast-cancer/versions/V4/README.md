# V4 survival model comparison

The public leaderboard target remained 0.71 or higher. We selected models using local data and kept V1 through V3 unchanged during the experiment. This project is for competition research only.

## Models and validation

- Within each outer training fold, we created three stratified inner folds. We trained V3, a random survival forest and a discrete-time model on each split. A regularized Cox partial likelihood fit nonnegative weights summing to one on inner out-of-fold predictions. We then retrained the base models on the full outer training fold and scored the untouched outer validation fold. We repeated five-fold validation three times and compared against fixed weights of 70%, 15% and 15%.
- The forest uses 80 trees and at least 22 patients per leaf. The discrete-time model divides treatment days 99 through 2555 into nine intervals. Each patient contributes completed event-free intervals and the interval containing the event. We discard incomplete intervals ending in censoring. Logistic regression estimates interval hazards. The negative restricted mean survival time derived from the survival curve gives the risk score.
- Optional experiment built with TabPFN by Prior Labs, using [TabPFN-v2 classification weights](https://huggingface.co/Prior-Labs/TabPFN-v2-clf) under their [license](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/LICENSE.txt). Three classifiers estimate progression risk by days 365, 730 and 1095. Each training fold excludes patients censored before the relevant horizon, which may introduce selection bias. We average the three percentile ranks and assign this result a preset 20% weight alongside the nested ensemble. This experiment reads local files using CUDA in the shared environment and runs outside the V4 notebook.
- We held out each of V3's 15 groups in turn and trained on the remaining patients with two seeds. The groups overlap and informed earlier exploration, limiting external validity. The nine V3 missing-data tests modify only temporary copies of validation inputs.

## Local reproduction

Use the shared root environment for all steps. From the repository root, extract the competition data into `novartis-breast-cancer/data/`. Generate the archived V3 baseline first if its local models and out-of-fold predictions are missing. The stress tests and consistency checks use these files.

```bash
uv sync --locked
cd novartis-breast-cancer
if [ ! -f versions/V3/outputs/models.joblib ] || [ ! -f versions/V3/outputs/oof.csv ]; then
  uv run --locked python versions/V3/train.py
fi
for script in train validate stress check; do
  uv run --locked python "versions/V4/$script.py" || exit 1
done
```

Load only trusted model files. Training and evaluation replace local results in `versions/V4/outputs/`. Back up any results you want to retain. The archived `requirements.txt` and `tab-requirements.txt` record the original experiments. Use the root `uv.lock` for current runs.

### Optional TabPFN experiment

Use a CUDA GPU. The validation step above prepares the clinical features and group masks. Place the licensed V2 checkpoint in the ignored `outputs/` directory. The script verifies its SHA-256 digest before loading it. If you already have the file, the download step is skipped.

```bash
v=versions/V4
weights="$v/outputs/tabpfn-v2-classifier.ckpt"
if [ ! -f "$weights" ]; then
  curl -fLsS 'https://huggingface.co/Prior-Labs/TabPFN-v2-clf/resolve/275f19d2add9c2c0de38f9ebaded3856599fa2e7/tabpfn-v2-classifier.ckpt' -o "$weights"
fi
uv run --locked python "$v/tabular.py"
HOLDOUT=1 uv run --locked python "$v/tabular.py"
uv run --locked python "$v/compare.py"
```

## Offline Kaggle execution

Extract `v4_offline.zip` as a separate dependency dataset and attach it alongside the official competition data. Run [the notebook](novartis_v4.ipynb) in a fresh kernel. The archive contains only Python packages. It covers Linux x86-64 with Python 3.11, 3.12 and 3.13. Local testing covered only Python 3.12. The image must already provide NumPy 2, SciPy, pandas and CatBoost.

The first cell verifies and loads matching wheels. Keep `outputs/wheels/` when rebuilding the notebook with `notebook.py` after editing `train.py`. Do not upload the full `outputs/` directory because it contains patient-level data and local diagnostics.

## Original results with TabPFN 2.2.1

| Model | Pooled out-of-fold C-index | Macro average across 15 groups |
| --- | ---: | ---: |
| V3 | 0.64877 | 0.62509 |
| V4 nested ensemble | 0.64885 | 0.62348 |
| Multi-horizon TabPFN | 0.64379 | 0.61949 |
| V4 with 20% TabPFN | 0.64908 | 0.62450 |

V4 assigned average weights of 75.59% to V3, 3.64% to the forest and 20.77% to the discrete-time model. The forest alone scored 0.63233, the discrete-time model 0.64616 and the fixed blend 0.64868. V4 improved in six of nine missing-data scenarios and declined in all three involving treatment history.

With predictions held fixed, 2,000 paired patient bootstrap samples gave 95% percentile intervals of [−0.00192, 0.00225] for V4's gain over V3 and [−0.00202, 0.00289] for the TabPFN blend's gain over V3. These intervals exclude uncertainty from retraining and model selection.

V3 remained the local baseline across groups. V4 remained experimental. At the time of this comparison, only V1 had been submitted, scoring 0.69. The [later V4 submission](cloud/score.json) scored 0.70. Local diagnostics appear in `outputs/comparison.csv`, `outputs/comparison_groups.csv`, `outputs/stress.csv` and `outputs/folds.csv`.

## Shared environment results

The shared environment uses scikit-learn 1.9.1, scikit-survival 0.28.0, TabPFN 10.5.0 and PyTorch 2.14.0. Retraining reproduced the original V3 and V4 out-of-fold predictions. The TabPFN rerun used the same V2 checkpoint, features, seeds and group masks on an RTX 5080. The updated software changed individual predictions.

| Model | Pooled out-of-fold C-index | Macro average across 15 groups |
| --- | ---: | ---: |
| Multi-horizon TabPFN | 0.64542 | 0.62027 |
| V4 with 20% TabPFN | 0.64983 | 0.62433 |

The blend's pooled score increased while its group average decreased slightly relative to the original blend. V3 still has the highest group average. These are local comparisons only.

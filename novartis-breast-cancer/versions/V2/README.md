# V2 candidate ensemble

The public leaderboard target was **C-index ≥ 0.71**. V1 scored 0.69 and remained the baseline during this experiment. V2 was never submitted. Local gains cannot predict leaderboard gains directly. We selected candidates locally and froze the code before evaluating public scores to avoid tuning weights against leaderboard feedback.

## Model

V2 adds pairwise logistic regression to two regularized Cox models and CatBoost Cox. Each model ranks patients within study type. The ensemble averages the four percentile ranks equally.

The ranker uses only patient pairs with a known event order. It uses a compact feature set and stronger regularization for variables that depend on follow-up schedules. Questionnaire summaries tolerate missing scales. The V2 reader also handles a prior treatment table containing only column headers.

## Model selection

| Candidate | Pooled out-of-fold C-index over three five-fold runs | Mean across nine held-out groups |
| --- | ---: | ---: |
| V1 | 0.64817 | 0.62874 |
| Replace wide features with compact features and add pairwise ranking | 0.64599 | 0.62689 |
| Add clinical pairwise ranking to V1 | 0.64829 | 0.62826 |
| V2 with wide features and separate feature selection and regularization for the ranker | 0.64843 | 0.62986 |

These results are exploratory because group scores informed candidate selection. V2 improved the pooled C-index by 0.00026 over V1. With predictions held fixed, 2,000 paired patient bootstrap samples gave a 95% percentile interval of [−0.00256, +0.00279]. This interval excludes uncertainty from retraining and model selection.

For each group, we excluded all members, trained on the remaining patients with two seeds and predicted the held-out group. The nine overlapping groups cover two age ranges, treatment regimen, prior medication, stage at diagnosis, two questionnaire coverage measures, performance status and a composite group. Their mean serves only as a comparison.

The composite stress test included 310 patients with initial ECOG 0, age under 60 and `THERAPY2 = 1`. These criteria do not represent trial eligibility. The composite score rose by 0.00716 while the two age group scores fell by 0.00185 and 0.00122. All training patients came from observational studies.

We also emptied six combinations of auxiliary tables in validation inputs, rebuilt features and reused the fitted fold models. V2 performed slightly better in four scenarios and slightly worse when questionnaires or all dynamic tables were missing. Removing prior treatment records caused the largest drop, to 0.62206. Both versions used the V2 reader for this comparison because V1 could not parse a header-only prior treatment table. Each retained its original feature selection and models. The V1 code stayed unchanged.

## Local reproduction

Run from `novartis-breast-cancer/` with the shared Python 3.12 environment and extracted data in `data/`. Load only trusted local models.

```bash
uv run --locked python versions/V2/train.py
uv run --locked python versions/V2/check.py
uv run --locked python versions/V2/validate.py
uv run --locked python versions/V2/stress.py
uv run --locked python versions/V2/notebook.py
```

Under `outputs/`, see `groups.csv` for group scores, `stress.csv` for missing-data tests and `paired_ci.txt` for paired intervals. Run [the notebook](novartis_v2.ipynb) on Kaggle with competition data attached and internet disabled. The local `submission.csv` contains only synthetic placeholders.

# V3 validation across patient groups

The public leaderboard target was 0.71 or higher. We trained only on observational data and chose models and weights without leaderboard feedback. V1 and V2 remained unchanged during this experiment.

## Training and inference

- The four V2 models contribute 70% through within-study percentile ranks. A new CatBoost Cox model contributes 20% and a group-balanced pairwise ranker contributes 10%. Local experiments informed these weights.
- For each prior treatment record, we compute duration and time from discontinuation to baseline. Features include log duration and exponential decay terms for short courses that ended recently or stopped because of progression. We exclude six negative durations while retaining other usable fields. Records may overlap, so summed durations can overstate total treatment days.
- Half the ranking loss uses all comparable pairs. A quarter balances comparisons within three age bands. The remaining quarter balances comparisons within the two `THERAPY2` groups. We skip groups with fewer than 100 pairs and renormalize weights to limit the influence of large groups.
- When a study type has no prior medication records, we average the main ensemble with a Cox model that omits treatment history. Otherwise, if all key follow-up features are missing for that study type, we average the ensemble with a static model. Missing records can be hard to distinguish from no treatment. An individual patient's missing data cannot trigger a group fallback.

## Local reproduction

Run from `novartis-breast-cancer/` with the shared Python 3.12 environment. Only load models you generated yourself.

```bash
uv run --locked python versions/V3/train.py
uv run --locked python versions/V3/check.py
uv run --locked python versions/V3/validate.py
uv run --locked python versions/V3/stress.py
uv run --locked python versions/V3/notebook.py
```

Run [the notebook](novartis_v3.ipynb) on Kaggle with the official data attached and internet disabled. The local `outputs/submission.csv` checks formatting against public placeholders.

## Validation design

V3 reuses V2's three five-fold splits. In `outputs/oof.csv`, `base` reproduces V2 and `blend` gives V3 predictions. We resampled patients in pairs across the two sets of fixed predictions 2,000 times. The interval excludes uncertainty from retraining, tuning and model selection.

Each row of `outputs/groups.csv` represents a group held out in full while we refit on remaining patients with two seeds. The original nine groups informed development. We evaluated six more after fixing the design. Groups may overlap. The `trial_proxy` group includes observational patients with initial ECOG 0, age under 60 and `THERAPY2 = 1`. None of these groups replaces actual trial validation.

For `outputs/stress.csv`, we altered temporary copies of validation inputs and regenerated predictions with saved fold models. With fixed seeds, `partial_history` removes all prior treatment records for about 40% of patients and `partial_visits` independently drops each visit with 40% probability. These scenarios cover only some missing-data mechanisms.

## Results

Adding many duration features directly to linear models yielded 0.62815 across the original nine groups, below V2's 0.62986. Adding compact history features to the ranker helped younger patients but lowered the pooled score to 0.64668. We retained the V2 core and limited the weights of new models.

| C-index | V2 | V3 |
| --- | ---: | ---: |
| Pooled out-of-fold | 0.64843 | 0.64877 |
| Original nine groups, mean | 0.62986 | 0.63126 |
| Six additional groups, mean | 0.61562 | 0.61583 |
| Empty prior treatment table | 0.62206 | 0.62703 |
| Age 70 or older with THERAPY2 = 1 | 0.65328 | 0.64744 |

V3 improved in 9 of 15 groups and 5 of 9 missing-data scenarios. The pooled gain was +0.00033 with a paired bootstrap 95% interval of [−0.00203, 0.00262]. At this stage V3 was an unsubmitted candidate with uncertain cross-study benefits. The [later submission](cloud/score.json) scored 0.70.

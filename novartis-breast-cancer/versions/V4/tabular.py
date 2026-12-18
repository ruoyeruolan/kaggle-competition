"""Optional offline experiment. Built with TabPFN by Prior Labs."""

from pathlib import Path
import os

os.environ.update(TABPFN_DISABLE_TELEMETRY="1", HF_HUB_OFFLINE="1", DO_NOT_TRACK="1")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tabpfn import TabPFNClassifier
import torch
import hashlib

here = Path(__file__).resolve().parent
checkpoint = here / "outputs/tabpfn-v2-classifier.ckpt"
assert (
    hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    == "f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f"
)
d = pd.read_csv(here / "outputs/clinical.csv", index_col=0)
t = d.pop("PROGRESSDAY").values
e = d.pop("PROGRESS").values
torch.set_num_threads(3)
if os.getenv("HOLDOUT"):
    masks = pd.read_csv(here / "outputs/masks.csv", index_col=0)
    assert masks.index.equals(d.index)
    scores = pd.DataFrame(index=d.index)
    for name in masks:
        tr = np.flatnonzero(~masks[name])
        va = np.flatnonzero(masks[name])
        predictions = []
        for seed in [42, 137]:
            for day in [365, 730, 1095]:
                idx = tr[(e[tr] == 1) | (t[tr] >= day)]
                clf = TabPFNClassifier(
                    n_estimators=3,
                    device="cuda",
                    model_path=checkpoint,
                    random_state=seed,
                    n_preprocessing_jobs=1,
                )
                clf.fit(d.iloc[idx].values, (t[idx] <= day) & (e[idx] == 1))
                predictions.append(
                    pd.Series(clf.predict_proba(d.iloc[va].values)[:, 1])
                    .rank(pct=True)
                    .values
                )
        scores.loc[d.index[va], name] = np.mean(predictions, axis=0)
        scores.to_csv(here / "outputs/tabgroups.csv")
        print(name, flush=True)
    raise SystemExit
results = []
for seed in [42, 137, 2027]:
    oof = pd.DataFrame(index=d.index)
    for k, (tr, va) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=seed).split(d, e)
    ):
        for day in [365, 730, 1095]:
            # A censored patient only has a known binary outcome through last observation.
            idx = tr[(e[tr] == 1) | (t[tr] >= day)]
            clf = TabPFNClassifier(
                n_estimators=3,
                device="cuda",
                model_path=checkpoint,
                random_state=seed + k,
                n_preprocessing_jobs=1,
            )
            clf.fit(d.iloc[idx].values, (t[idx] <= day) & (e[idx] == 1))
            pred = clf.predict_proba(d.iloc[va].values)[:, 1]
            oof.loc[d.index[va], str(day)] = pd.Series(pred).rank(pct=True).values
        print(seed, k, flush=True)
    results.append(oof)
    (sum(results) / len(results)).to_csv(here / "outputs/tabpfn.csv")

"""Hold out entire populations. Compare each version on identical patients."""

from pathlib import Path
import importlib.util
import joblib
import numpy as np
import pandas as pd
import train as v4
from threadpoolctl import threadpool_limits

here = Path(__file__).resolve().parent
ref = here.parent / "V3"
spec = importlib.util.spec_from_file_location("v3", ref / "train.py")
v3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v3)


def evaluate():
    y, x = v4.features(Path("data"), "train")
    _, old = v3.features(Path("data"), "train")
    assert old.index.equals(x.index)
    masks = {
        "younger": x.AGEGROUP.le(2),
        "older": x.AGEGROUP.ge(4),
        "therapy_other": x.THERAPY2.eq(0),
        "no_prior_drug": x.PriorMED.eq(0),
        "de_novo": x.de_novo.eq(1),
        "repeated_QS": x.QS1_day_size.ge(2),
        "missing_QS": x.QS1_day_size.isna(),
        "good_ECOG": x.ECOG_first.eq(0),
        "trial_proxy": x.ECOG_first.eq(0) & x.AGEGROUP.le(3) & x.THERAPY2.eq(1),
    }
    # Further holdouts evaluated only after fixing the model design.
    masks.update(
        {
            "under_50": x.AGEGROUP.eq(1),
            "age_60_69": x.AGEGROUP.eq(3),
            "therapy_1": x.THERAPY1.eq(1),
            "therapy_2": x.THERAPY2.eq(1),
            "young_therapy_2": x.AGEGROUP.le(2) & x.THERAPY2.eq(1),
            "older_therapy_2": x.AGEGROUP.ge(4) & x.THERAPY2.eq(1),
        }
    )
    pd.DataFrame(masks).to_csv(here / "outputs/masks.csv")
    x[v4.CLINICAL].join(y[["PROGRESSDAY", "PROGRESS"]]).to_csv(
        here / "outputs/clinical.csv"
    )
    if __import__("os").getenv("PREP_ONLY"):
        return

    def one(name, mask):
        tr = y.loc[~mask]
        row = dict(group=name, n=int(mask.sum()), events=int(y.PROGRESS[mask].sum()))
        votes = []
        for seed in [42, 137]:
            model = v4.models(
                x.loc[~mask], tr.PROGRESSDAY.values, tr.PROGRESS.values, seed
            )
            votes.append(v4.predict(model, x.loc[mask], y.STUDYTYPE[mask]))
        avg = sum(votes) / len(votes)
        for col in avg:
            row[col] = v4.score(y[mask], avg[col].values)
        avg.to_csv(here / "outputs" / ("holdout_" + name + ".csv"))
        row["V3"] = row.pop("v3")
        row["V4"] = row.pop("blend")
        print(row, flush=True)
        return row

    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        records = joblib.Parallel(n_jobs=5)(
            joblib.delayed(one)(name, mask) for name, mask in masks.items()
        )
    for i, row in enumerate(records):
        row["set"] = "original" if i < 9 else "additional"
    df = pd.DataFrame(records)
    df["change"] = df.V4 - df.V3
    df.to_csv(here / "outputs/groups.csv", index=False)
    print(df.mean(numeric_only=True))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()

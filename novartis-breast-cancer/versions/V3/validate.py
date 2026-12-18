"""Hold out entire populations. Compare each version on identical patients."""

from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import train as v3
from threadpoolctl import threadpool_limits

here = Path(__file__).resolve().parent
ref = here.parent / "V2"
spec = importlib.util.spec_from_file_location("v2", ref / "train.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)


def evaluate():
    y, x = v3.features(Path("data"), "train")
    _, old = v2.features(Path("data"), "train")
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
    records = []
    for name, mask in masks.items():
        tr = y.loc[~mask]
        row = dict(group=name, n=int(mask.sum()), events=int(y.PROGRESS[mask].sum()))
        for tag, m, frame in [("V2", v2, old), ("V3", v3, x)]:
            votes = []
            for seed in [42, 137]:
                model = m.models(
                    frame.loc[~mask],
                    tr.PROGRESSDAY.to_numpy(),
                    tr.PROGRESS.to_numpy(),
                    seed,
                )
                votes.append(
                    m.predict(model, frame.loc[mask], y.STUDYTYPE[mask]).reset_index(
                        drop=True
                    )
                )
            avg = sum(votes) / len(votes)
            row[tag] = v3.score(y[mask], avg.blend.values)
            if tag == "V3":
                for col in avg:
                    row[col] = v3.score(y[mask], avg[col].values)
        row["set"] = "original" if len(records) < 9 else "additional"
        records.append(row)
        print(row, flush=True)
    df = pd.DataFrame(records)
    df["change"] = df.V3 - df.V2
    df.to_csv(here / "outputs/groups.csv", index=False)
    print(df.mean(numeric_only=True))


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        evaluate()

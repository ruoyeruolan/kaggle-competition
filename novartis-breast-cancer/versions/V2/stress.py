"""Use saved fold models. Perturb raw inputs only at validation time."""

import tempfile
import shutil
from validate import here, ref, v1, v2, np, pd, Path
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits


def evaluate(folder, module, root, extractor=None):
    y, x = (extractor or module).features(root, "train")
    models = iter(module.joblib.load(folder / "outputs/models.joblib"))
    preds = np.zeros(len(y))
    for seed in module.SEEDS:
        for _, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(
            x, y.PROGRESS
        ):
            preds[va] += module.predict(
                next(models), x.iloc[va], y.STUDYTYPE.iloc[va]
            ).blend.values
    assert next(models, None) is None
    return y, preds / len(module.SEEDS)


def bootstrap(y, p, q):
    # Patient-level resampling, fixed OOF predictions. Preserve pair multiplicity.
    t, e = y.PROGRESSDAY.values, y.PROGRESS.values
    i, j = np.where(
        (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0)))
    )

    def points(r):
        return (r[i] > r[j]).astype(float) + 0.5 * (r[i] == r[j])

    delta = points(q) - points(p)
    rng = np.random.default_rng(73)
    a = np.zeros((len(y), len(y)), dtype=np.float32)
    b = np.zeros_like(a)
    a[i, j] = delta
    b[i, j] = 1
    w = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), 2000).astype(np.float32)
    change = ((w @ a) * w).sum(axis=1) / ((w @ b) * w).sum(axis=1)
    return np.quantile(change, [0.025, 0.975])


def main():
    records = []
    for label, missing in [
        ("intact", []),
        ("no_surveys", ["QS1", "QS2"]),
        ("no_ECG", ["ECG"]),
        ("no_ECOG", ["ECOG"]),
        ("no_vitals", ["VS"]),
        ("no_prior", ["PriorSUR", "PriorRAD", "PriorMED"]),
        ("no_dynamic", ["QS1", "QS2", "ECG", "VS", "ECOG"]),
    ]:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shutil.copytree("data/train", root / "train")
            shutil.copy("data/train.csv", root)
            for table in missing:
                path = root / "train" / (table + ".csv")
                pd.read_csv(path, nrows=0).to_csv(path, index=False)
            # V1 cannot parse empty prior tables. Use the V2 parser for this case only.
            y, p = evaluate(ref, v1, root, v2 if label == "no_prior" else None)
            y2, q = evaluate(here, v2, root)
            assert y.equals(y2)
            if not missing:
                for folder, pred in [(ref, p), (here, q)]:
                    expected = pd.read_csv(folder / "outputs/oof.csv", index_col=0).loc[
                        y.index, "blend"
                    ]
                    np.testing.assert_allclose(pred, expected)
                ci = bootstrap(y, p, q)
                print("Paired bootstrap interval", ci, flush=True)
                np.savetxt(here / "outputs/paired_ci.txt", ci)
            records.append(dict(scenario=label, V1=v2.score(y, p), V2=v2.score(y, q)))
            print(records[-1], flush=True)
    results = pd.DataFrame(records)
    results["change"] = results.V2 - results.V1
    results.to_csv(here / "outputs/stress.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()

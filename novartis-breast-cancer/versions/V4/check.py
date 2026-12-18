"""Run after training. Cross-check scores against lifelines when available."""

from train import ID, features, score, Path, np, pd

root = Path("data")
y, x = features(root, "train")
test, xt = features(root, "test")
assert not {ID, "STUDYTYPE", "PROGRESS", "PROGRESSDAY", "QRSINTERV", "PRINTERV"} & set(
    x
)
assert x.columns.is_unique and x.index.equals(y.index)
assert xt.index.equals(test.index)
pairs = pd.DataFrame(
    dict(
        STUDYTYPE=[1, 1, 1, 2, 2],
        PROGRESSDAY=[121, 121, 122, 120, 150],
        PROGRESS=[1, 0, 1, 1, 1],
    )
)
assert score(pairs, np.array([3, 1, 2, 0, 1])) == 0.5
assert score(pairs, np.ones(5)) == 0.5
oof = pd.read_csv("versions/V4/outputs/oof.csv", index_col=ID)
assert oof.index.equals(y.index) and np.isfinite(oof).all().all()
sub = pd.read_csv("versions/V4/outputs/submission.csv", dtype={ID: str})
assert sub.columns.tolist() == [ID, "prediction"]
assert sub[ID].tolist() == test.index.tolist() and np.isfinite(sub.prediction).all()
try:
    from lifelines.utils import concordance_index
except ImportError:
    concordance_index = None
for name in oof:
    risk = oof[name].values
    value = score(y, risk)
    if concordance_index:
        assert np.isclose(value, concordance_index(y.PROGRESSDAY, -risk, y.PROGRESS))
    print(name, round(float(value), 5))
for group, idx in x.groupby(x.QS1_day_size.fillna(0).ge(2)).indices.items():
    print("Repeated QS1", group, len(idx), score(y.iloc[idx], oof.blend.values[idx]))

from train import predict, joblib

bundles = joblib.load("versions/V4/outputs/models.joblib")
pred = sum(predict(m, xt, test.STUDYTYPE).blend for m in bundles) / len(bundles)
np.testing.assert_allclose(sub.prediction, sub[ID].map(pred))
print("Saved ensemble reproduces submission.")

from train import person_period

i, k, event = person_period(
    np.array([100, 179, 180, 180, 181, 271]), np.array([0, 1, 0, 1, 1, 0])
)
assert list(zip(i, k, event)) == [
    (1, 0, 1),
    (2, 0, 0),
    (3, 0, 1),
    (4, 0, 0),
    (4, 1, 1),
    (5, 0, 0),
    (5, 1, 0),
]
assert len(bundles) == 15
for _, w in bundles:
    assert (w >= 0).all() and np.isclose(w.sum(), 1)
v3 = pd.read_csv("versions/V3/outputs/oof.csv", index_col=ID)
np.testing.assert_allclose(v3.blend, oof.v3)
print("Interval boundaries, convex weights and V3 baseline verified.")

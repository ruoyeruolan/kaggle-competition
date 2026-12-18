"""Compare TabPFN with V3 and the nested V4 candidate on matched splits."""

from train import ID, read, score, np, pd, Path
from stress import bootstrap

out = Path(__file__).parent / "outputs"
y = read(Path("data"), "train").set_index(ID)
p = pd.read_csv(out / "oof.csv", index_col=ID)
tab = pd.read_csv(out / "tabpfn.csv", index_col=ID)
assert y.index.equals(p.index) and y.index.equals(tab.index)
p["tab"] = tab.mean(axis=1)
p["mix"] = 0.8 * p.blend + 0.2 * p.tab
assert np.isfinite(p.values).all()
np.savetxt(out / "mixed_ci.txt", bootstrap(y, p.v3.values, p.mix.values))
summary = pd.Series({c: score(y, p[c].values) for c in p}, name="C-index")
summary.to_csv(out / "comparison.csv")
print(summary)
groups = pd.read_csv(out / "groups.csv", index_col="group")
hold = pd.read_csv(out / "tabgroups.csv", index_col=ID)
assert set(hold) == set(groups.index)
for group in hold:
    block = pd.read_csv(out / f"holdout_{group}.csv", index_col=ID)
    assert block.index.equals(hold[group].dropna().index)
    pred = hold.loc[block.index, group]
    target = y.loc[block.index]
    groups.loc[group, "tab"] = score(target, pred.values)
    groups.loc[group, "mix"] = score(
        target, 0.8 * block.blend.values + 0.2 * pred.values
    )
groups.to_csv(out / "comparison_groups.csv")
print(groups[["V3", "V4", "tab", "mix"]].round(5))
print(groups[["V3", "V4", "tab", "mix"]].mean())

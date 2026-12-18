"""Day-99 progression risk. Run from the project root or as a Kaggle cell."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from catboost import CatBoostRegressor
import joblib

ID = "USUBJID"
SEEDS = [42, 137, 2027]


def read(root, name):
    return pd.read_csv(root / (name + ".csv"), dtype={ID: str})


# %%
def features(root, split):
    base = read(root, split).set_index(ID)
    assert base.index.is_unique
    x = base.drop(
        columns=["STUDYTYPE", "PROGRESS", "PROGRESSDAY"], errors="ignore"
    ).astype(float)
    codes = x.filter(regex="^(SAE|CTC|MH|CM).*_").columns
    x[codes] = x[codes].fillna(0)
    x = x.copy()
    x["sites"] = x.filter(regex="^METALOC").sum(axis=1)
    x["de_novo"] = x.STAGEINIT.eq(8).astype(float)
    x["diagnosis_years"] = -x.STAGEINITDAY / 365.25
    x["recent_recurrence"] = (
        x.STAGEINIT.lt(8) & x.diagnosis_years.between(0, 2)
    ).astype(float)
    x["HISTGRAD"] = x.HISTGRAD.replace(99, np.nan)
    x["AEACNRIB"] = x.AEACNRIB.fillna(0)
    x["grade3"] = x.HISTGRAD.ge(3).astype(float)
    parts = [x]
    for table, day in [
        ("VS", "VSTESTDAY"),
        ("ECOG", "ECOGDAY"),
        ("ECG", "ECGDAY"),
        ("QS1", "QSDAY"),
        ("QS2", "QSDAY"),
    ]:
        d = read(root, split + "/" + table).drop(
            columns=["QRSINTERV", "PRINTERV"], errors="ignore"
        )
        d = d.set_index(ID).astype(float)
        d = d.loc[d[day] <= 99].sort_values(day, kind="stable")
        g = d.groupby(level=0)
        v = g[list(d.columns.drop(day))]
        first, last = v.first(), v.last()
        delta = (last - first).where(v.count() >= 2)
        parts.extend(
            [
                first.add_suffix("_first"),
                last.add_suffix("_last"),
                v.mean().add_suffix("_mean"),
                delta.add_suffix("_delta"),
                g[day].agg(["min", "max", "size"]).add_prefix(table + "_day_"),
            ]
        )
        if table == "VS":
            parts.extend(
                [
                    (last.WEIGHT / (last.HEIGHT / 100) ** 2).rename("BMI"),
                    (delta.WEIGHT / first.WEIGHT).rename("weight_change"),
                ]
            )
        if table == "ECOG":
            parts.append(v.max().add_suffix("_worst"))
    for table in ["PriorMED", "PriorRAD", "PriorSUR"]:
        d = read(root, split + "/" + table).set_index(ID).astype(float)
        dates = d.filter(regex="DAY$")
        if dates.gt(99).any().any():
            raise ValueError("Unexpected post-landmark history")
        parts.append(dates.groupby(level=0).max().add_suffix("_latest"))
        counts = d.groupby(level=0).size().rename(table)
        cats = (
            pd.get_dummies(
                d.drop(columns=dates.columns).astype("Int64").astype("string"),
                dtype=float,
            )
            .groupby(level=0)
            .sum()
        )
        parts.append(
            pd.concat([counts.to_frame(), cats], axis=1).reindex(x.index, fill_value=0)
        )
    f = pd.concat(parts, axis=1).loc[x.index].replace([np.inf, -np.inf], np.nan)
    f["health"] = (
        f.SCORE1_last + f.SCORE2_last - f.SCORE3_last - f.SCORE4_last + f.SCORE5_last
    ) / 5
    # Recency conditional on prior treatment, with no-history encoded as zero.
    for col in [
        "SURGERYDAY_latest",
        "PTMEDSTARTDAY_latest",
        "PTMEDENDDAY_latest",
        "RADIOENDDAY_latest",
    ]:
        years = (-f[col] / 365.25).clip(lower=0)
        f[col + "_recent"] = np.exp(-years / 4).fillna(0)
    f["relapse"] = (1 - f.de_novo) * np.exp(-f.diagnosis_years.clip(lower=0) / 5)
    f["any_prior"] = (
        f[["PriorMED", "PriorRAD", "PriorSUR"]].gt(0).any(axis=1).astype(float)
    )
    f["prior_recent"] = f.filter(regex="_recent$").max(axis=1)
    f["single_site"] = f.sites.eq(1).astype(float)
    f["non_metastatic"] = f.STAGEBSL.lt(8).astype(float)
    f["pulse"] = f[["HRTRATE_mean", "EGHEARTRAT_mean"]].mean(axis=1)
    f["qol_initial"] = (
        f.SCORE1_first
        + f.SCORE2_first
        - f.SCORE3_first
        - f.SCORE4_first
        + f.SCORE5_first
    ) / 5
    # Alternative summary independent of visit counts and coding dictionaries.
    for visit in ["first", "last"]:
        values = f[[f"SCORE{i}_{visit}" for i in range(1, 6)]]
        f["quality_" + visit] = (
            (values * [1, 1, -1, -1, 1]).mean(axis=1).where(values.count(axis=1) >= 2)
        )
    f["progression_history"] = (
        f.reindex(columns=["PTMEDREAS_1", "PTMEDBRESP_4"], fill_value=0)
        .max(axis=1)
        .clip(upper=1)
    )
    f["med_exposure"] = f.PriorMED.clip(upper=3)
    f["initial_stage"] = f.STAGEINIT.mask(f.STAGEINIT == 8)
    f["recent_surgery"] = f.SURGERYDAY_latest_recent
    f["prior_timing"] = f.PTMEDSTARTDAY_latest_recent
    f["recent_radiation"] = f.RADIOENDDAY_latest_recent
    # Calculate durations within each recorded course, before patient aggregation.
    med = read(root, split + "/PriorMED").set_index(ID).astype(float)
    days = med.PTMEDENDDAY - med.PTMEDSTARTDAY
    days = days.where(days >= 0)
    years = (-med.PTMEDSTARTDAY / 365.25).clip(lower=0)
    gap = (-med.PTMEDENDDAY / 365.25).clip(lower=0)
    failed = med.PTMEDREAS.eq(1) | med.PTMEDBRESP.eq(4)
    history = pd.DataFrame(
        {
            "recent_courses": np.exp(-years / 3),
            "recent_ends": np.exp(-gap / 1.5),
            "recent_failure": failed * np.exp(-gap / 2),
            "short_course": np.exp(-days / 365.25) * np.exp(-years / 4),
            "long_course": np.log1p(days / 365.25),
            "recent_class5": med.PTMEDNAM.eq(5) * np.exp(-years / 4),
            "recent_other": med.PTMEDNAM.ne(5) * np.exp(-years / 4),
        }
    )
    sums = history.groupby(level=0).sum().clip(upper=3)
    sums["span"] = np.log1p(
        (
            med.PTMEDENDDAY.groupby(level=0).max()
            - med.PTMEDSTARTDAY.groupby(level=0).min()
        ).clip(lower=0)
        / 365.25
    )
    f = f.join(sums.reindex(f.index).fillna(0))
    f["recurrence_window"] = (1 - f.de_novo) * np.exp(
        -f.diagnosis_years.clip(lower=0) / 2
    )
    # Recency is computed separately for each course.
    f["recent_any"] = f[["recent_radiation", "recent_surgery", "prior_timing"]].max(
        axis=1
    )
    f["short_failure"] = (
        (failed * np.exp(-days / 730)).groupby(level=0).max().reindex(f.index).fillna(0)
    )
    f["recent_end"] = np.exp(-gap / 2).groupby(level=0).max().reindex(f.index).fillna(0)
    return base, f


# %%
CORE = """AGEGROUP MENOSTAT STAGEINIT de_novo diagnosis_years recent_recurrence LOC
sites METALOC1 METALOC2 METALOC3 METALOC4 METALOC5 METALOC6 HISTGRAD
RECSTATUS1 RECSTATUS2 RECSTATUS3 THERAPY1 THERAPY2 THERAPY3 AEACNRIB
SAECOUNT CTCCOUNT MHCOUNT CMCOUNT PriorMED PriorRAD PriorSUR PTMEDREAS_1
PTMEDSET_3 PTMEDENDDAY_latest ECOG_mean ECOG_last ECOG_delta HRTRATE_mean
EGHEARTRAT_mean BMI weight_change WEIGHT_last SCORE1_last SCORE2_last SCORE3_last
SCORE4_last SCORE5_last health SCORE1_delta SCORE2_delta SCORE3_delta""".split()


CLINICAL = """AGEGROUP MENOSTAT STAGEINIT de_novo relapse non_metastatic META
sites METALOC1 METALOC2 METALOC3 METALOC4 METALOC5 METALOC6 HISTGRAD
RECSTATUS1 RECSTATUS2 RECSTATUS3 THERAPY1 THERAPY3 AEACNRIB
SAECOUNT CTCCOUNT MHCOUNT CMCOUNT PriorMED PriorRAD PriorSUR PTMEDREAS_1
PTMEDSET_3 ECOG_mean ECOG_last ECOG_delta ECOG_worst pulse BMI weight_change
qol_initial health SURGERYDAY_latest_recent PTMEDSTARTDAY_latest_recent
PTMEDENDDAY_latest_recent RADIOENDDAY_latest_recent prior_recent""".split()


STABLE = """AGEGROUP MENOSTAT initial_stage de_novo relapse non_metastatic META
sites METALOC1 METALOC2 METALOC3 METALOC4 METALOC5 METALOC6 HISTGRAD
RECSTATUS2 THERAPY1 med_exposure progression_history ECOG_mean ECOG_last ECOG_delta
pulse weight_change quality_first quality_last recent_surgery prior_timing recent_radiation""".split()


HISTORY = """recent_courses recent_ends recent_failure short_course long_course
recent_class5 recent_other span recurrence_window""".split()
DYNAMIC = """ECOG_mean ECOG_last ECOG_delta ECOG_worst pulse BMI weight_change
qol_initial health""".split()


def cindex(time, event, risk):
    i, j = np.where(
        (event[:, None] == 1)
        & ((time[:, None] < time) | ((time[:, None] == time) & (event == 0)))
    )
    if not len(i):
        raise ValueError("No comparable pairs")
    return (risk[i] > risk[j]).mean() + 0.5 * (risk[i] == risk[j]).mean()


def score(y, risk):
    return np.mean(
        [
            cindex(g.PROGRESSDAY.to_numpy(), g.PROGRESS.to_numpy(), risk[idx])
            for idx in y.groupby("STUDYTYPE").indices.values()
            for g in [y.iloc[idx]]
        ]
    )


# %%
def fit_linear(a, t, e, penalty, pairwise=False, groups=None):
    # Fit winsorization, median imputation and scaling on this fold only.
    lo, hi = a.quantile(0.01), a.quantile(0.99)
    lo, hi = lo.where(lo < hi, a.min()), hi.where(lo < hi, a.max())
    med = a.median().fillna(0)
    z = a.clip(lo, hi, axis=1).fillna(med)
    scale = z.std().clip(lower=0.1)
    if pairwise:
        # Shrink measurements sensitive to follow-up schedules more strongly.
        scale.loc[
            [
                "pulse",
                "quality_first",
                "quality_last",
                "ECOG_delta",
                "ECOG_mean",
                "weight_change",
            ]
        ] *= 1.6
    order = np.argsort(-t)
    x = ((z - z.mean()) / scale).to_numpy()[order]
    # Breslow ties: all events on a day share the full risk set.
    ends = np.searchsorted(-t[order], -t[order], side="right") - 1
    events = e[order]
    weights = np.bincount(ends, weights=events, minlength=len(t))

    def objective(beta):
        eta = x @ beta
        hazard = np.exp(eta.clip(-500, 500))
        sums = hazard.cumsum()
        loss = weights @ np.log(sums) - events @ eta
        grad = hazard * (weights / sums)[::-1].cumsum()[::-1] - events
        return loss + 0.5 * penalty * (beta @ beta), x.T @ grad + penalty * beta

    if pairwise:
        # Pairwise logistic surrogate for Harrell concordance, ties as in the metric.
        ts = t[order]
        i, j = np.where(
            (events[:, None] == 1)
            & ((ts[:, None] < ts) | ((ts[:, None] == ts) & (events == 0)))
        )

        # Half the loss uses all pairs. Balance the remainder within age and therapy groups.
        mass = np.full(len(i), 1 / len(i))
        if groups is not None:
            for group in groups:
                labels = np.asarray(group)[order]
                same = labels[i] == labels[j]
                within = np.zeros(len(i))
                for label in np.unique(labels):
                    take = same & (labels[i] == label)
                    if take.sum() >= 100:
                        within[take] = 1 / take.sum()
                if within.sum():
                    mass += 0.5 * within / within.sum()
            mass /= mass.sum()

        def ranking(beta):
            risk = x @ beta
            margin = risk[j] - risk[i]
            w = expit(margin) * mass
            g = np.bincount(j, weights=w, minlength=len(x)) - np.bincount(
                i, weights=w, minlength=len(x)
            )
            return (np.logaddexp(0, margin) * mass).sum() + 0.5 * penalty * (
                beta @ beta
            ), x.T @ g + penalty * beta

    fit = minimize(
        ranking if pairwise else objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return (lo, hi, med, z.mean(), scale, fit.x)


def v3_fit(a, t, e, seed):
    core = [c for c in CORE if c in a]
    out = {}
    clinical = [c for c in CLINICAL if c in a]
    out["clinical"] = fit_linear(a[clinical], t, e, 180)
    # Remove rare codes inside each training fold.
    keep = [
        c
        for c in a
        if c in core
        or c in clinical
        or (a[c].notna().sum() >= 35 and a[c].value_counts().max() <= a[c].count() - 25)
    ]
    keep = [
        c
        for c in keep
        if c not in HISTORY + ["recent_any", "short_failure", "recent_end"]
    ]
    out["wide"] = fit_linear(a[keep], t, e, 1200)
    out["ranking"] = fit_linear(a[STABLE], t, e, 0.09, pairwise=True)
    shared = [
        c
        for c in STABLE
        if c
        not in [
            "initial_stage",
            "MENOSTAT",
            "progression_history",
            "med_exposure",
            "recent_surgery",
            "recent_radiation",
            "prior_timing",
        ]
    ]
    shared += [
        "PriorMED",
        "recent_any",
        "recent_end",
        "short_failure",
        "PTMEDREAS_1",
        "prior_timing",
        "recent_surgery",
        "recent_radiation",
        "CTCCOUNT",
        "SAECOUNT",
    ]
    shared += [
        "initial_stage",
        "MENOSTAT",
        "CMCOUNT",
        "THERAPY3",
        "recent_failure",
        "long_course",
    ]
    age = np.select([a.AGEGROUP <= 2, a.AGEGROUP >= 4], [0, 2], default=1)
    out["balanced"] = fit_linear(
        a[STABLE + ["short_failure", "recent_end"]], t, e, 0.14, True, [age, a.THERAPY2]
    )
    static = [c for c in clinical if c not in DYNAMIC]
    no_prior = [
        c
        for c in clinical
        if not c.startswith(("Prior", "PTMED", "RADIO", "SURGERY", "prior_"))
    ]
    out["static"] = fit_linear(a[static + HISTORY], t, e, 220)
    out["no_prior"] = fit_linear(a[no_prior], t, e, 220)
    duration = t - 99
    signed = np.where(e == 1, duration, -duration)
    model = CatBoostRegressor(
        loss_function="Cox",
        iterations=180,
        depth=4,
        learning_rate=0.035,
        l2_leaf_reg=6,
        random_seed=seed,
        thread_count=3,
        verbose=False,
        allow_writing_files=False,
    )
    out["compact"] = model.fit(a[clinical], signed)
    out["tree"] = CatBoostRegressor(
        loss_function="Cox",
        iterations=220,
        depth=4,
        learning_rate=0.03,
        l2_leaf_reg=8,
        random_seed=seed,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    ).fit(a[shared], signed)
    return out


def v3_predict(bundle, frame, study):
    raw = pd.DataFrame(index=frame.index)
    for name in bundle:
        if name in ("compact", "tree"):
            continue
        lo, hi, med, mean, scale, beta = bundle[name]
        b = frame.reindex(columns=lo.index, fill_value=0)
        raw[name] = (
            (b.clip(lo, hi, axis=1).fillna(med) - mean) / scale
        ).to_numpy() @ beta
    model = bundle["compact"]
    raw["compact"] = model.predict(
        frame.reindex(columns=model.feature_names_, fill_value=0),
        prediction_type="RawFormulaVal",
    )
    tree = bundle["tree"]
    raw["tree"] = tree.predict(
        frame.reindex(columns=tree.feature_names_, fill_value=0),
        prediction_type="RawFormulaVal",
    )
    ranked = raw.groupby(study).rank(pct=True)
    ranked["base"] = ranked[["clinical", "wide", "ranking", "compact"]].mean(axis=1)
    ranked["blend"] = 0.7 * ranked.base + 0.2 * ranked.tree + 0.1 * ranked.balanced
    # Use specialists only when a whole study has no corresponding records.
    for idx in study.groupby(study).indices.values():
        rows = frame.iloc[idx]
        target = rows.index
        if rows.PriorMED.sum() == 0:
            ranked.loc[target, "blend"] = 0.5 * (
                ranked.loc[target, "blend"] + ranked.loc[target, "no_prior"]
            )
        elif not rows[DYNAMIC].notna().any().any():
            ranked.loc[target, "blend"] = 0.5 * (
                ranked.loc[target, "blend"] + ranked.loc[target, "static"]
            )
    return ranked


# %%
from sksurv.ensemble import RandomSurvivalForest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Intervals are (left, right] in days since treatment start.
EDGES = np.array([99, 180, 270, 365, 540, 730, 1095, 1460, 1825, 2555])
LEVELS = ["v3", "rsf", "discrete"]


def person_period(t, e):
    event = (t[:, None] <= EDGES[1:]) & (t[:, None] > EDGES[:-1]) & (e[:, None] == 1)
    observed = event | (t[:, None] >= EDGES[1:])
    i, k = np.where(observed)
    return i, k, event[i, k].astype(int)


def fit_base(a, t, e, seed):
    prev = v3_fit(a, t, e, seed)
    cols = CLINICAL + ["recent_end", "short_failure", "long_course", "recent_failure"]
    meds = a[cols].median().fillna(0)
    dense = a[cols].fillna(meds)
    scaler = StandardScaler()
    z = scaler.fit_transform(dense).clip(-4, 4)
    target = np.rec.fromarrays(
        [e.astype(bool), t.astype(float)], names=["event", "time"]
    )
    forest = RandomSurvivalForest(
        n_estimators=80,
        min_samples_leaf=22,
        max_features=0.35,
        max_depth=6,
        n_jobs=1,
        random_state=seed,
        low_memory=True,
    )
    forest.fit(z, target)
    i, k, event = person_period(t, e)
    # Partial pooling of early/late effects, with separate interval intercepts.
    design = np.column_stack(
        [z[i], 0.45 * z[i] * (k[:, None] < 4), np.eye(len(EDGES) - 1)[k] * 5]
    )
    hazard = LogisticRegression(C=0.006, max_iter=400).fit(design, event)
    return prev, meds, scaler, forest, hazard


def predict_base(base, frame, study):
    prev, meds, scaler, forest, hazard = base
    risk = v3_predict(prev, frame, study).blend
    z = scaler.transform(
        frame.reindex(columns=meds.index, fill_value=0).fillna(meds)
    ).clip(-4, 4)
    forest_risk = forest.predict(z)
    # Negative expected restricted survival, so larger means earlier progression.
    survival = np.ones(len(z))
    rmst = np.zeros(len(z))
    for k, width in enumerate(np.diff(EDGES)):
        block = np.tile(np.eye(len(EDGES) - 1)[k] * 5, (len(z), 1))
        prob = hazard.predict_proba(np.column_stack([z, 0.45 * z * (k < 4), block]))[
            :, 1
        ]
        rmst += width * survival * (1 - prob / 2)
        survival *= 1 - prob
    ranks = (
        pd.DataFrame(dict(rsf=forest_risk, discrete=-rmst), index=frame.index)
        .groupby(study)
        .rank(pct=True)
    )
    ranks["v3"] = risk
    return ranks[LEVELS]


def stack_weights(oof, t, e):
    # Convex Cox partial likelihood with a penalty towards the incumbent.
    order = np.argsort(-t)
    ends = np.searchsorted(-t[order], -t[order], side="right") - 1
    X = oof[order] * 2
    events = e[order]
    prior = np.array([0.7, 0.15, 0.15])

    def loss(w):
        eta = X @ w
        log_risk = np.log(np.exp(eta).cumsum()[ends])
        return events @ (log_risk - eta) / events.sum() + 0.015 * np.sum(
            (w - prior) ** 2
        )

    sol = minimize(
        loss,
        prior,
        method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-10},
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.x


def models(a, t, e, seed):
    # Only the outer training set enters the inner cross-fit.
    inner = np.full((len(a), 3), np.nan)
    for k, (tr, va) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=seed + 300).split(a, e)
    ):
        base = fit_base(a.iloc[tr], t[tr], e[tr], seed + 500 + k)
        inner[va] = predict_base(
            base, a.iloc[va], pd.Series(2, index=a.index[va])
        ).values
    assert np.isfinite(inner).all()
    return fit_base(a, t, e, seed), stack_weights(inner, t, e)


def predict(bundle, frame, study):
    base, w = bundle
    p = predict_base(base, frame, study)
    p["fixed"] = p[LEVELS].values @ np.array([0.7, 0.15, 0.15])
    p["blend"] = p[LEVELS].values @ w
    return p


def fit_fold(x, t, e, tr, seed):
    with threadpool_limits(limits=1, user_api="blas"):
        return models(x.iloc[tr], t[tr], e[tr], seed)


def run(root, output, seeds=SEEDS, save_models=False):
    bundles = []
    y, x = features(root, "train")
    test, xt = features(root, "test")
    xt = xt.reindex(columns=x.columns, fill_value=0)
    t, e = y.PROGRESSDAY.to_numpy(), y.PROGRESS.to_numpy()
    assert (t > 99).all() and set(e) == {0, 1}
    print("Training:", x.shape, "Test:", xt.shape)
    oofs, preds, records = [], [], []
    for seed in seeds:
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        oof = pd.DataFrame(index=x.index)
        splits = list(folds.split(x, e))
        with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
            fitted = joblib.Parallel(n_jobs=4 if save_models else 1)(
                joblib.delayed(fit_fold)(x, t, e, tr, seed + fold)
                for fold, (tr, va) in enumerate(splits)
            )
        for fold, (tr, va) in enumerate(splits):
            bundle = fitted[fold]
            if save_models:
                bundles.append(bundle)
            valid = predict(bundle, x.iloc[va], y.STUDYTYPE.iloc[va])
            unseen = predict(bundle, xt, test.STUDYTYPE)
            oof.loc[valid.index, valid.columns] = valid
            preds.append(unseen)
            row = {c: score(y.iloc[va], valid[c].to_numpy()) for c in valid}
            records.append(
                dict(
                    seed=seed,
                    fold=fold,
                    **row,
                    **dict(zip(["w_" + c for c in LEVELS], bundle[1])),
                )
            )
            print(
                seed, fold, {k: round(float(v), 4) for k, v in row.items()}, flush=True
            )
        oofs.append(oof)
    oof = sum(oofs) / len(oofs)
    pred = sum(preds) / len(preds)
    print("Pooled OOF:", {c: round(float(score(y, oof[c].to_numpy())), 5) for c in oof})
    output.mkdir(exist_ok=True, parents=True)
    if not np.isfinite(oof.to_numpy()).all():
        raise ValueError("Invalid OOF scores")
    if save_models:
        joblib.dump(bundles, output / "models.joblib", compress=3)
        oof.to_csv(output / "oof.csv")
    pd.DataFrame(records).to_csv(output / "folds.csv", index=False)
    sub = read(root, "sample_submission")
    assert sub[ID].is_unique and set(sub[ID]) == set(test.index)
    sub["prediction"] = sub[ID].map(pred.blend)
    assert np.isfinite(sub.prediction).all()
    sub[[ID, "prediction"]].to_csv(output / "submission.csv", index=False)


# %%
if __name__ == "__main__":
    kaggle = Path("/kaggle/input")
    with threadpool_limits(limits=1, user_api="blas"):
        if kaggle.exists():
            root = next(
                p.parent
                for p in kaggle.rglob("train.csv")
                if (p.parent / "train/ECOG.csv").exists()
            )
            run(root, Path("/kaggle/working"))
        else:
            run(Path("data"), Path("versions/V4/outputs"), save_models=True)

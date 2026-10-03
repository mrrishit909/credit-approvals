"""Steps 2-4: audit the applications, then ask whether any model beats a one-column rule, with honest uncertainty (10 x 5-fold cross-validation, Nadeau-Bengio intervals).

    ./venv/bin/python analyze.py
        -> results/audit.csv  missing.csv  a9_table.csv  folds.csv  cv_predictions.csv  fold_scores.csv  models.csv  single_feature.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

HERE = Path(__file__).parent
R = HERE / "results"
COLS = [f"A{i}" for i in range(1, 17)]
NUM = ["A2", "A3", "A8", "A11", "A14", "A15"]
CAT = ["A1", "A4", "A5", "A6", "A7", "A9", "A10", "A12", "A13"]
MODELS = ["always refuse", "A9 rule", "logistic regression", "logistic regression, tuned", "gradient boosting", "random forest"]
SPLITS, REPEATS = 5, 10


def prep(onehot=True):
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler() if onehot else "passthrough")
    cat = make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore") if onehot else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    return ColumnTransformer([("n", num, NUM), ("c", cat, CAT)])


def build(name):
    if name == "logistic regression":
        return make_pipeline(prep(), LogisticRegression(max_iter=5000, tol=1e-10))
    if name == "logistic regression, tuned":
        return GridSearchCV(make_pipeline(prep(), LogisticRegression(max_iter=5000, tol=1e-10)), {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, cv=5, scoring="accuracy")
    if name == "gradient boosting":
        return make_pipeline(prep(onehot=False), HistGradientBoostingClassifier(random_state=0, categorical_features=list(range(len(NUM), len(NUM) + len(CAT)))))
    return make_pipeline(prep(), RandomForestClassifier(n_estimators=300, random_state=0))


def corrected(values, n_test_over_train):
    """Nadeau-Bengio: the 50 fold scores are not independent (the training sets overlap), so the variance of their mean is inflated by (1/J + n_test/n_train)."""
    v = np.asarray(values, float); J = len(v)
    se = np.sqrt((1 / J + n_test_over_train) * v.var(ddof=1)); t = stats.t.ppf(0.975, J - 1)
    return v.mean(), se, v.mean() - t * se, v.mean() + t * se, 2 * stats.t.sf(abs(v.mean() / se), J - 1) if se > 0 else float("nan")


def main():
    R.mkdir(exist_ok=True)
    d = pd.read_csv(HERE / "data" / "crx.data", header=None, names=COLS, na_values="?")
    y = (d["A16"] == "+").astype(int).to_numpy(); X = d.drop(columns="A16")

    # Step 2: audit
    pd.DataFrame([("applications", len(d)), ("approved (+)", int(y.sum())), ("refused (-)", int((1 - y).sum())), ("approved (%)", round(100 * y.mean(), 1)), ("rows with any missing value", int(d.isna().any(axis=1).sum())),
                  ("missing cells", int(d.isna().sum().sum())), ("duplicate rows", int(d.duplicated().sum())), ("accuracy of 'approve if A9 = t' (%)", round(100 * ((d["A9"] == "t") == (y == 1)).mean(), 2))],
                 columns=["check", "value"]).to_csv(R / "audit.csv", index=False)
    pd.DataFrame({"column": d.columns[:-1], "missing": d.drop(columns="A16").isna().sum().to_numpy()}).query("missing > 0").to_csv(R / "missing.csv", index=False)
    a9 = d.assign(approved=y).groupby("A9").agg(applications=("approved", "size"), approved=("approved", "sum")).reset_index(); a9["approved_pct"] = (100 * a9["approved"] / a9["applications"]).round(1); a9.to_csv(R / "a9_table.csv", index=False)

    # Step 3: ten repeats of 5-fold cross-validation, the same folds for every model
    splits = list(RepeatedStratifiedKFold(n_splits=SPLITS, n_repeats=REPEATS, random_state=0).split(X, y))
    folds = pd.DataFrame([(i // SPLITS, i % SPLITS, int(r)) for i, (_, te) in enumerate(splits) for r in te], columns=["repeat", "fold", "row"]); folds.to_csv(R / "folds.csv", index=False)
    preds = folds.assign(y=y[folds["row"]]); scores = []
    for name in MODELS:
        col = np.zeros(len(folds))
        for i, (tr, te) in enumerate(splits):
            if name == "always refuse":
                p = np.zeros(len(te))
            elif name == "A9 rule":
                p = (X["A9"].iloc[te] == "t").to_numpy() * 1.0
            else:
                p = build(name).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            idx = np.flatnonzero(((folds["repeat"] == i // SPLITS) & (folds["fold"] == i % SPLITS)).to_numpy())     # this fold's block of rows, in the order of `te`
            col[idx] = p
            scores.append({"repeat": i // SPLITS, "fold": i % SPLITS, "model": name, "accuracy": float(((p > 0.5) == y[te]).mean()), "auc": float(roc_auc_score(y[te], p))})
        preds[name] = col
    preds.to_csv(R / "cv_predictions.csv", index=False)
    sc = pd.DataFrame(scores); sc.to_csv(R / "fold_scores.csv", index=False)
    rows = []
    rule = sc[sc["model"] == "A9 rule"].sort_values(["repeat", "fold"])["accuracy"].to_numpy()
    for name in MODELS:
        s = sc[sc["model"] == name].sort_values(["repeat", "fold"]); m, se, lo, hi, _ = corrected(s["accuracy"], 1 / (SPLITS - 1))
        dm, dse, dlo, dhi, dp = corrected(s["accuracy"].to_numpy() - rule, 1 / (SPLITS - 1)) if name != "A9 rule" else (0, 0, 0, 0, float("nan"))
        rows.append({"model": name, "accuracy_pct": 100 * m, "ci_lo": 100 * lo, "ci_hi": 100 * hi, "auc": s["auc"].mean(), "diff_vs_rule_pts": 100 * dm, "diff_lo": 100 * dlo, "diff_hi": 100 * dhi, "p_vs_rule": dp})
    pd.DataFrame(rows).round(4).to_csv(R / "models.csv", index=False)

    # Step 4: how well does each single categorical column do on its own (the majority outcome of each category, learned on the training folds)?
    one = []
    for c in CAT:
        accs = []
        for tr, te in splits:
            lab = pd.Series(y[tr]).groupby(X[c].iloc[tr].fillna("?").to_numpy()).mean() >= 0.5
            pred = X[c].iloc[te].fillna("?").map(lab).fillna(y[tr].mean() >= 0.5).to_numpy().astype(bool)
            accs.append((pred == y[te]).mean())
        one.append({"feature": c, "categories": int(X[c].nunique()), "accuracy_pct": 100 * float(np.mean(accs))})
    pd.DataFrame(one).sort_values("accuracy_pct", ascending=False).round(3).to_csv(R / "single_feature.csv", index=False)
    print(pd.read_csv(R / "audit.csv").to_string(index=False)); print(pd.read_csv(R / "a9_table.csv").to_string(index=False)); print(pd.read_csv(R / "models.csv").to_string(index=False)); print(pd.read_csv(R / "single_feature.csv").to_string(index=False))


if __name__ == "__main__":
    main()

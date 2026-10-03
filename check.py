"""Step 5: the project's check. Recompute with different code: the audit from the raw file, every fold's accuracy and AUC from the saved predictions (AUC by a rank formula), the
corrected confidence intervals from textbook formulas, the single-column rules from the raw file and the saved folds, and the plain logistic regression refitted by hand
on every fold (imputation, scaling, one-hot columns and a ridge-penalised Newton-Raphson, none of it scikit-learn). The other models are not refitted.

    ./venv/bin/python check.py
"""
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
R = HERE / "results"
COLS = [f"A{i}" for i in range(1, 17)]
NUM = ["A2", "A3", "A8", "A11", "A14", "A15"]
CAT = ["A1", "A4", "A5", "A6", "A7", "A9", "A10", "A12", "A13"]
MODELS = ["always refuse", "A9 rule", "logistic regression", "logistic regression, tuned", "gradient boosting", "random forest"]
n_ok = 0


def same(label, got, want, tol=1e-6, abs_tol=None):
    global n_ok
    n_ok += 1
    limit = abs_tol if abs_tol is not None else tol * max(1.0, abs(float(want)))
    assert abs(float(got) - float(want)) <= limit, f"{label}: recount {got} != results {want}"


def table(name):
    return list(csv.DictReader(open(R / f"{name}.csv")))


def auc(y, p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    ranks, i = [0.0] * len(p), 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and p[order[j + 1]] == p[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    n1 = sum(y)
    return (sum(r for r, v in zip(ranks, y) if v) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def corrected(vals, ratio):
    J = len(vals); m = sum(vals) / J
    var = sum((v - m) ** 2 for v in vals) / (J - 1); se = math.sqrt((1 / J + ratio) * var); t = stats.t.ppf(0.975, J - 1)
    return m, m - t * se, m + t * se, (2 * stats.t.sf(abs(m / se), J - 1) if se > 0 else float("nan"))


def ridge_logistic(X, y, C=1.0):
    """minimise C * (sum of log-losses) + 0.5 * ||w||^2, the intercept unpenalised: scikit-learn's objective, by Newton-Raphson"""
    Z = np.column_stack([np.ones(len(X)), X])
    pen = np.eye(Z.shape[1]); pen[0, 0] = 0
    b = np.zeros(Z.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-Z @ b))
        step = np.linalg.solve(C * Z.T @ (Z * (p * (1 - p))[:, None]) + pen, C * Z.T @ (p - y) + pen @ b)
        b -= step
        if np.abs(step).max() < 1e-12:
            break
    return b


def main():
    raw = [dict(zip(COLS, line.strip().split(","))) for line in open(HERE / "data" / "crx.data") if line.strip()]
    n = len(raw)
    y = np.array([1.0 if r["A16"] == "+" else 0.0 for r in raw])
    a = {r["check"]: float(r["value"]) for r in table("audit")}
    same("applications", n, a["applications"], 0); same("approved", y.sum(), a["approved (+)"], 0); same("refused", n - y.sum(), a["refused (-)"], 0); same("approved %", 100 * y.mean(), a["approved (%)"], abs_tol=0.051)
    same("rows with a missing value", sum(any(v == "?" for v in r.values()) for r in raw), a["rows with any missing value"], 0); same("missing cells", sum(v == "?" for r in raw for v in r.values()), a["missing cells"], 0)
    same("duplicate rows", n - len({tuple(r.values()) for r in raw}), a["duplicate rows"], 0)
    same("A9 rule accuracy", 100 * sum((r["A9"] == "t") == (yy == 1) for r, yy in zip(raw, y)) / n, a["accuracy of 'approve if A9 = t' (%)"], abs_tol=0.0051)
    for r in table("missing"):
        same("missing " + r["column"], sum(x[r["column"]] == "?" for x in raw), r["missing"], 0)
    for r in table("a9_table"):
        rows = [i for i, x in enumerate(raw) if x["A9"] == r["A9"]]
        same("A9=" + r["A9"] + " applications", len(rows), r["applications"], 0); same("A9=" + r["A9"] + " approved", y[rows].sum(), r["approved"], 0); same("A9=" + r["A9"] + " approved %", 100 * y[rows].mean(), r["approved_pct"], abs_tol=0.051)

    folds = table("folds")
    fold_of = {}
    for f in folds:
        fold_of[int(f["repeat"]), int(f["row"])] = int(f["fold"])
    same("fold rows", len(folds), 10 * n, 0); same("each row once per repeat", len(fold_of), 10 * n, 0)
    preds = table("cv_predictions")
    assert [(int(p["repeat"]), int(p["fold"]), int(p["row"])) for p in preds] == [(int(f["repeat"]), int(f["fold"]), int(f["row"])) for f in folds], "prediction rows differ from folds"
    assert all(int(p["y"]) == int(y[int(p["row"])]) for p in preds), "saved outcomes differ"
    by = {}
    for p in preds:
        by.setdefault((int(p["repeat"]), int(p["fold"])), []).append(p)
    scores = {(m, r, f): None for m in MODELS for (r, f) in by}
    for m in MODELS:
        for (r, f), ps in by.items():
            yy, pp = [int(p["y"]) for p in ps], [float(p[m]) for p in ps]
            scores[m, r, f] = (sum((v > 0.5) == bool(t) for v, t in zip(pp, yy)) / len(yy), auc(yy, pp))
    for s in table("fold_scores"):
        acc, au = scores[s["model"], int(s["repeat"]), int(s["fold"])]
        same(f"fold {s['model']} {s['repeat']}.{s['fold']} accuracy", acc, s["accuracy"], 1e-9); same(f"fold {s['model']} {s['repeat']}.{s['fold']} auc", au, s["auc"], 1e-9)
    keys = sorted(by)
    rule = [scores["A9 rule", r, f][0] for r, f in keys]
    for r in table("models"):
        acc = [scores[r["model"], rr, ff][0] for rr, ff in keys]
        m, lo, hi, _ = corrected(acc, 0.25)
        same(r["model"] + " accuracy", 100 * m, r["accuracy_pct"], abs_tol=5.1e-5); same(r["model"] + " ci lo", 100 * lo, r["ci_lo"], abs_tol=5.1e-4); same(r["model"] + " ci hi", 100 * hi, r["ci_hi"], abs_tol=5.1e-4)
        same(r["model"] + " auc", sum(scores[r["model"], rr, ff][1] for rr, ff in keys) / len(keys), r["auc"], abs_tol=5.1e-5)
        if r["model"] != "A9 rule":
            dm, dlo, dhi, dp = corrected([x - y_ for x, y_ in zip(acc, rule)], 0.25)
            same(r["model"] + " diff", 100 * dm, r["diff_vs_rule_pts"], abs_tol=5.1e-4); same(r["model"] + " diff lo", 100 * dlo, r["diff_lo"], abs_tol=5.1e-4); same(r["model"] + " diff hi", 100 * dhi, r["diff_hi"], abs_tol=5.1e-4)
            same(r["model"] + " p", dp, r["p_vs_rule"], abs_tol=5.1e-5)

    for r in table("single_feature"):                                  # a column on its own: each category's majority outcome learned on the training folds
        c, accs = r["feature"], []
        for rep, f in keys:
            tr = [i for i in range(n) if fold_of[rep, i] != f]; te = [i for i in range(n) if fold_of[rep, i] == f]
            cnt = {}
            for i in tr:
                cnt.setdefault(raw[i][c], []).append(y[i])
            lab = {k: (sum(v) / len(v)) >= 0.5 for k, v in cnt.items()}; default = (sum(y[i] for i in tr) / len(tr)) >= 0.5
            accs.append(sum(lab.get(raw[i][c], default) == bool(y[i]) for i in te) / len(te))
        same(c + " single-column accuracy", 100 * sum(accs) / len(accs), r["accuracy_pct"], abs_tol=5.1e-4)
        same(c + " categories", len({x[c] for x in raw} - {"?"}), r["categories"], 0)

    worst = 0.0                                                        # the plain logistic regression, refitted by hand on all 50 folds
    for rep, f in keys:
        tr = [i for i in range(n) if fold_of[rep, i] != f]; te = [i for i in range(n) if fold_of[rep, i] == f]
        cols_tr, cols_te = [], []
        for c in NUM:
            vals = [float(raw[i][c]) for i in tr if raw[i][c] != "?"]
            med = float(np.median(vals))
            a_tr = np.array([float(raw[i][c]) if raw[i][c] != "?" else med for i in tr]); a_te = np.array([float(raw[i][c]) if raw[i][c] != "?" else med for i in te])
            sd = a_tr.std() or 1.0
            cols_tr.append((a_tr - a_tr.mean()) / sd); cols_te.append((a_te - a_tr.mean()) / sd)
        for c in CAT:
            cnt = Counter(raw[i][c] for i in tr if raw[i][c] != "?")
            top = min(k for k, v in cnt.items() if v == max(cnt.values()))
            g_tr = [raw[i][c] if raw[i][c] != "?" else top for i in tr]; g_te = [raw[i][c] if raw[i][c] != "?" else top for i in te]
            for lev in sorted(set(g_tr)):
                cols_tr.append(np.array([1.0 * (g == lev) for g in g_tr])); cols_te.append(np.array([1.0 * (g == lev) for g in g_te]))
        Xtr, Xte = np.column_stack(cols_tr), np.column_stack(cols_te)
        b = ridge_logistic(Xtr, y[tr])
        p = 1 / (1 + np.exp(-(np.column_stack([np.ones(len(te)), Xte]) @ b)))
        saved = [float(q["logistic regression"]) for q in by[rep, f]]
        worst = max(worst, float(np.abs(p - np.array(saved)).max()))
    same("hand-fitted logistic regression: largest probability difference on any fold", worst, 0, abs_tol=1e-4)
    print(f"check.py: {n_ok} recomputed numbers agree with results/ (hand-fitted logistic regression differs from scikit-learn's by at most {worst:.1e})")


if __name__ == "__main__":
    main()

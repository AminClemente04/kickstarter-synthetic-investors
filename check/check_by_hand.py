"""check_by_hand.py - recompute the headline numbers WITHOUT the agent.

Run from the project folder (my-analysis):
    uv run python check/check_by_hand.py

Reads data/derived/scored_merged.csv with columns:
  Funding Status, goal, country, created_at,
  p_growth, p_cautious, p_social_impact, p_mean,
  invest_growth, invest_cautious, invest_social_impact   (values "yes"/"no")

Rules (must match plan.md, Amendments 1 and 2):
  - log(goal); country = US vs Other;
    year of created_at in 4 groups: 2009-2012, 2013, 2014, 2015.
  - 5 folds: for each class separately, permute row positions with
    numpy default_rng(42); fold = position % 5. Out-of-fold predictions pooled.
  - AUC by ranks. Delta AUC bootstrap: default_rng(42), 1000 resamples of rows.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

PATH = "data/derived/scored_merged.csv"
SEED = 42
K = 5
B = 1000
PERSONAS = ["growth", "cautious", "social_impact"]


def auc(score, y):
    r = rankdata(score)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def design(d, extra=None):
    X = pd.DataFrame({"log_goal": np.log(d["goal"].to_numpy())})
    country = d["country"].where(d["country"] == "US", "Other")
    yr = pd.to_datetime(d["created_at"]).dt.year
    year = yr.where(yr >= 2013, 2012)  # groups: 2009-2012, 2013, 2014, 2015
    X = pd.concat(
        [
            X,
            pd.get_dummies(country, prefix="c", drop_first=True, dtype=float),
            pd.get_dummies(year, prefix="y", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    if extra is not None:
        for name, col in extra.items():
            X[name] = col
    return sm.add_constant(X, has_constant="add").astype(float)


def folds_for(y):
    rng = np.random.default_rng(SEED)
    fold = np.zeros(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        perm = rng.permutation(idx)
        fold[perm] = np.arange(len(perm)) % K
    return fold


def oof_pred(X, y, fold):
    pred = np.zeros(len(y))
    for k in range(K):
        tr, te = fold != k, fold == k
        res = sm.Logit(y[tr], X[tr]).fit(disp=0, maxiter=200)
        pred[te] = res.predict(X[te])
    return pred


d = pd.read_csv(PATH)
y = (d["Funding Status"] == "Successful").astype(int).to_numpy()
print(f"rows: {len(d)}  successful: {y.sum()}")

print(f"\nAUC goal alone (in-sample, ranks): {auc(-d['goal'].to_numpy(), y):.4f}")

fold = folds_for(y)
Xb = design(d).to_numpy()
Xc = design(d, {"p_mean": d["p_mean"].to_numpy() / 100}).to_numpy()
pb = oof_pred(Xb, y, fold)
pc = oof_pred(Xc, y, fold)
ab, ac = auc(pb, y), auc(pc, y)
print(f"CV AUC (b) log goal + country + year:        {ab:.4f}")
print(f"CV AUC (c) b + mean investor score:          {ac:.4f}")
print(f"delta AUC (c - b):                           {ac - ab:.4f}")

rng = np.random.default_rng(SEED)
deltas = []
for _ in range(B):
    i = rng.integers(0, len(y), len(y))
    deltas.append(auc(pc[i], y[i]) - auc(pb[i], y[i]))
lo, hi = np.percentile(deltas, [2.5, 97.5])
print(f"delta AUC 95% bootstrap CI:                  [{lo:.4f}, {hi:.4f}]")

print("\nCV AUC with each persona alone added to (b):")
for p in PERSONAS:
    Xp = design(d, {f"p_{p}": d[f"p_{p}"].to_numpy() / 100}).to_numpy()
    print(f"  {p}: {auc(oof_pred(Xp, y, fold), y):.4f}")

inv = np.column_stack([(d[f"invest_{p}"] == "yes").astype(int) for p in PERSONAS])
pairs = [(0, 1), (0, 2), (1, 2)]
pair_agree = np.mean([(inv[:, a] == inv[:, b]).mean() for a, b in pairs])
all_agree = (inv.min(axis=1) == inv.max(axis=1)).mean()
table, _ = aggregate_raters(inv)
print(f"\nmean pairwise agreement (invest yes/no):     {pair_agree:.4f}")
print(f"share of projects where all three agree:     {all_agree:.4f}")
print(f"Fleiss kappa:                                {fleiss_kappa(table):.4f}")

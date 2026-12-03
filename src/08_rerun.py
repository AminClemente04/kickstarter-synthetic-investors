"""08_rerun.py — independent re-implementation of the main test of plan.md (Amendment 1).

Written from plan.md and data/README.md only (no other analysis script was read).

Reads   data/derived/scored_merged.csv   (made by src/05_merge_scores.py; numeric
                                          columns and investor scores only, no text)
Writes  results/08_rerun.txt             (same text as printed)

Main test (plan.md Amendment 1):
  5-fold stratified CV; folds: for each class separately, permute row positions with
  numpy default_rng(42), fold = position mod 5; out-of-fold predictions pooled.
  (a) goal alone  (b) log goal + country (US vs Other) + year group
  (c) b + main score (p_mean = mean of the three personas' p_funded)
  Delta AUC = AUC(c) - AUC(b), 95% bootstrap CI (1000 resamples of projects,
  default_rng(42)).
Agreement: mean pairwise agreement of the yes/no answers, share where all three
  agree, Fleiss' kappa.

Choices not fixed by plan.md are marked CHOICE in the code and listed in the output.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

IN = Path("data/derived/scored_merged.csv")
OUT = Path("results/08_rerun.txt")
SEED = 42
K = 5
N_BOOT = 1000
PERSONAS = ["growth", "cautious", "social_impact"]

lines: list[str] = []


def say(x: str = "") -> None:
    lines.append(x)
    print(x)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Mann-Whitney AUC; ties count 1/2."""
    y = np.asarray(y).astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def make_folds(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # CHOICE: one generator default_rng(42), used first for class 0 (Failed), then class 1
    # (Successful); within each class rows are taken in file order (sorted by row_id).
    fold = np.full(len(y), -1)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        perm = rng.permutation(len(idx))  # perm[pos] = which row of this class sits at pos
        fold[idx[perm]] = np.arange(len(idx)) % K
    assert (fold >= 0).all()
    return fold


def oof_predict(X: pd.DataFrame, y: np.ndarray, fold: np.ndarray) -> np.ndarray:
    # CHOICE: unpenalised maximum-likelihood logistic regression with intercept
    # (statsmodels Logit, Newton), no scaling.
    pred = np.full(len(y), np.nan)
    Xc = sm.add_constant(X.astype(float), has_constant="add")
    for k in range(K):
        tr, te = fold != k, fold == k
        m = sm.Logit(y[tr], Xc[tr]).fit(disp=0, method="newton", maxiter=100)
        if not m.mle_retvals["converged"]:
            raise SystemExit(f"logit did not converge in fold {k}")
        pred[te] = m.predict(Xc[te])
    assert not np.isnan(pred).any()
    return pred


def main() -> None:
    df = pd.read_csv(IN)
    say(f"input: {IN}; rows read: {len(df)}")

    # --- checks that can fail
    assert df["row_id"].is_unique, "duplicated row_id"
    assert set(df["Funding Status"]) <= {"Successful", "Failed"}, "unexpected outcome value"
    assert (df["goal"] > 0).all(), "goal <= 0, log undefined"
    for p in PERSONAS:
        assert df[f"invest_{p}"].isin(["yes", "no"]).all(), f"invest_{p} not yes/no"
        assert df[f"p_{p}"].between(0, 100).all(), f"p_{p} outside 0-100"
    recomputed = df[[f"p_{p}" for p in PERSONAS]].mean(axis=1)
    assert np.allclose(recomputed, df["p_mean"]), "p_mean != mean of the three personas"
    say("checks passed: unique row_id, outcome in {Successful, Failed}, goal > 0, "
        "invest yes/no, p in 0-100, p_mean equals mean of the three p columns")

    # --- variables
    df = df.sort_values("row_id").reset_index(drop=True)
    y = (df["Funding Status"] == "Successful").astype(int).to_numpy()
    say(f"outcome: Successful = {y.sum()}, Failed = {(1 - y).sum()}")

    df["log_goal"] = np.log(df["goal"])  # CHOICE: natural log of goal in its own currency
    df["us"] = (df["country"] == "US").astype(int)
    year = pd.to_datetime(df["created_at"], format="%Y-%m-%d %H:%M:%S").dt.year
    outside = ~year.between(2009, 2015)
    say(f"projects with created_at year outside 2009-2015: {outside.sum()} (none dropped; "
        "the script stops if any)")
    if outside.any():
        raise SystemExit("year outside 2009-2015: plan.md groups do not cover it")
    ygrp = pd.cut(year, [2008, 2012, 2013, 2014, 2015], labels=["2009-2012", "2013", "2014", "2015"])
    say("country: " + ", ".join(f"{k} = {v}" for k, v in
                                (("US", df["us"].sum()), ("Other", (1 - df["us"]).sum()))))
    say("year group: " + ", ".join(f"{k} = {v}" for k, v in ygrp.value_counts().sort_index().items()))
    # CHOICE: dummy coding, reference = 2009-2012
    ydum = pd.get_dummies(ygrp, prefix="y", drop_first=True).astype(int)

    X_a = df[["log_goal"]]
    X_b = pd.concat([df[["log_goal", "us"]], ydum], axis=1)
    X_c = pd.concat([X_b, df[["p_mean"]]], axis=1)

    # --- folds
    rng = np.random.default_rng(SEED)
    fold = make_folds(y, rng)
    say("folds (n, Successful): " + "; ".join(
        f"{k}: ({(fold == k).sum()}, {y[fold == k].sum()})" for k in range(K)))
    for k in range(K):  # every training set must contain every year group and both countries
        tr = fold != k
        assert X_b[tr].drop(columns="log_goal").nunique().min() == 2, f"constant dummy in fold {k}"

    pa, pb, pc = (oof_predict(X, y, fold) for X in (X_a, X_b, X_c))
    auc_a, auc_b, auc_c = auc(y, pa), auc(y, pb), auc(y, pc)
    delta = auc_c - auc_b

    # --- bootstrap of the pooled out-of-fold predictions (no refitting)
    brng = np.random.default_rng(SEED)
    n = len(y)
    deltas = []
    n_skip = 0
    for _ in range(N_BOOT):
        i = brng.integers(0, n, n)
        if y[i].min() == y[i].max():  # CHOICE: skip one-class resamples (AUC undefined)
            n_skip += 1
            continue
        deltas.append(auc(y[i], pc[i]) - auc(y[i], pb[i]))
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])  # CHOICE: percentile CI

    say()
    say("== Main test: 5-fold stratified CV, pooled out-of-fold predictions ==")
    say(f"projects in analysis: {n}")
    say(f"AUC (a) goal alone (log goal):                {auc_a:.4f}")
    say(f"AUC (b) log goal + country + year group:      {auc_b:.4f}")
    say(f"AUC (c) b + main score (p_mean):              {auc_c:.4f}")
    say(f"delta AUC = AUC(c) - AUC(b):                  {delta:.4f}")
    say(f"95% bootstrap CI (percentile, {len(deltas)} resamples used, {n_skip} skipped "
        f"as one-class): [{lo:.4f}, {hi:.4f}]")

    # --- decision rule (plan.md Amendment 1), stated mechanically
    say()
    say("decision rule inputs: goal-alone AUC < 0.60? "
        f"{auc_a < 0.60}; delta AUC > 0.05? {delta > 0.05}; CI includes 0.05? {lo <= 0.05 <= hi}")

    # --- agreement on yes/no
    yes = np.column_stack([(df[f"invest_{p}"] == "yes").to_numpy() for p in PERSONAS])
    pairs = [(0, 1), (0, 2), (1, 2)]
    pair_agree = {f"{PERSONAS[i]}-{PERSONAS[j]}": (yes[:, i] == yes[:, j]).mean() for i, j in pairs}
    mean_pair = np.mean(list(pair_agree.values()))
    all3 = (yes.all(axis=1) | (~yes).all(axis=1)).mean()

    # Fleiss' kappa by hand, checked against statsmodels
    counts = np.column_stack([yes.sum(axis=1), 3 - yes.sum(axis=1)])
    m = 3
    P_i = ((counts ** 2).sum(axis=1) - m) / (m * (m - 1))
    p_j = counts.sum(axis=0) / (n * m)
    P_bar, P_e = P_i.mean(), (p_j ** 2).sum()
    kappa = (P_bar - P_e) / (1 - P_e)
    kappa_sm = fleiss_kappa(aggregate_raters(yes.astype(int))[0], method="fleiss")
    assert np.isclose(kappa, kappa_sm), f"Fleiss kappa mismatch: {kappa} vs {kappa_sm}"
    assert np.isclose(P_bar, mean_pair), "mean per-project pairwise agreement != mean of pair rates"

    say()
    say("== Agreement of the three personas' yes/no answers ==")
    say("yes count per persona: " + ", ".join(f"{p} = {yes[:, k].sum()}" for k, p in enumerate(PERSONAS)))
    for k, v in pair_agree.items():
        say(f"pairwise agreement {k}: {v:.4f}")
    say(f"mean pairwise agreement:   {mean_pair:.4f}")
    say(f"share where all three agree: {all3:.4f} ({int(round(all3 * n))} of {n})")
    say(f"Fleiss' kappa:             {kappa:.4f} (statsmodels: {kappa_sm:.4f})")

    say()
    say("== Choices not fixed by plan.md ==")
    for c in [
        "model (a) uses natural log of goal (plan.md says 'goal alone'); goal is in each project's own currency, not converted (data/README.md)",
        "logistic regression: unpenalised MLE with intercept (statsmodels Logit, Newton), no feature scaling",
        "country: indicator US = 1, every other code = 0 (Other)",
        "year: calendar year of created_at as written in the file (timezone unknown), groups 2009-2012 / 2013 / 2014 / 2015, dummy coded with 2009-2012 as reference",
        "main score enters model (c) linearly on its 0-100 scale",
        "folds: rows sorted by row_id; one default_rng(42) used first for Failed then for Successful; position in the permuted order mod 5",
        "bootstrap: resample the 200 pooled out-of-fold predictions with a separate default_rng(42); models not refitted; one-class resamples skipped; percentile 2.5/97.5 CI",
        "AUC: Mann-Whitney with ties counted 1/2",
        "agreement uses the invest yes/no answers; mean pairwise agreement = mean of the three pairwise agreement rates",
    ]:
        say(f"- {c}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()

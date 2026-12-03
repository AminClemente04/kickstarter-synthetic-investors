"""06_models.py — cross-validated AUCs, delta AUC with bootstrap CI, persona AUCs, agreement.

Reads   data/derived/scored_merged.csv        (made by src/05_merge_scores.py; columns used:
                                               goal, country, created_at, Funding Status,
                                               p_growth, p_cautious, p_social_impact, p_mean,
                                               invest_growth, invest_cautious, invest_social_impact)
Never   touches data/derived/sample_text.csv, name or desc. Makes no model (LLM) call.
Writes  results/06_auc.csv, results/06_delta_auc.txt, results/06_personas.csv,
        results/06_agreement.txt, results/06_auc.png

Follows plan.md Amendment 1 (unchanged by Amendments 2-5):
  outcome  y = 1 if Funding Status == "Successful", else 0
  log_goal = natural log of goal
  country  = "US" vs "Other"  -> dummy country_US (reference: Other)
  year of created_at in 2009-2012, 2013, 2014, 2015 -> dummies year_2013, year_2014,
           year_2015 (reference: 2009-2012; drop-first)
  models (statsmodels Logit, with a constant):
    (a) goal alone: score = -goal, no fitted model. Its pooled out-of-fold AUC (scores
        assembled fold by fold) is identical by construction to its AUC on all rows of
        scored_merged.csv, since nothing is fitted; both are printed, not checked.
    secondary, not in plan.md: a Logit on log_goal fitted per fold (row
        "a_logit_secondary" in 06_auc.csv). It is NOT model (a).
    (b) log_goal + country_US + year dummies
    (c) (b) + p_mean / 100
  5-fold stratified CV: for class 0 then class 1, with ONE generator default_rng(42):
    order = rng.permutation(row positions of that class); fold of order[k] = k mod 5.
  AUC: rank-based, scipy.stats.rankdata(method="average") on pooled out-of-fold scores.
  Delta AUC = AUC(c) - AUC(b); 95% CI = 2.5th / 97.5th percentiles (numpy default,
  linear interpolation) of 1000 bootstrap deltas; rows drawn with a NEW
  default_rng(42).integers(0, n, n); both AUCs recomputed on the resampled pooled
  out-of-fold predictions (models are not refitted).
  Personas: model (b) + p_<persona> / 100, same folds.
  Agreement on invest yes/no: mean pairwise agreement, share all three agree,
  Fleiss' kappa (statsmodels aggregate_raters + fleiss_kappa).
No row is dropped here: drops were done in src/05_merge_scores.py. Any missing or
unexpected value stops the script. Paths can be changed with arguments so the script
can be tested on made-up files (tests/test_06_models.py).
"""

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa  # noqa: E402

SEED = 42
N_FOLDS = 5
N_BOOT = 1000
PERSONAS = ["growth", "cautious", "social_impact"]
USED_COLS = (["row_id", "goal", "country", "created_at", "Funding Status"]
             + [f"p_{p}" for p in PERSONAS] + ["p_mean"] + [f"invest_{p}" for p in PERSONAS])
BASE_X = ["log_goal", "country_US", "year_2013", "year_2014", "year_2015"]

lines: list[str] = []
fit_log: list[dict] = []


def say(x: str = "") -> None:
    lines.append(x)
    print(x)


# ---------------------------------------------------------------- AUC
def auc_rank(y: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUC (ties averaged). y is 0/1."""
    y = y.astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(score, method="average")
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auc_pairs(y: np.ndarray, score: np.ndarray) -> float:
    """Independent check: P(score_pos > score_neg) + 0.5 P(tie) over all pairs."""
    y = y.astype(bool)
    sp, sn = score[y][:, None], score[~y][None, :]
    return float(((sp > sn).sum() + 0.5 * (sp == sn).sum()) / (sp.size * sn.size))


def qc_auc(name: str, y: np.ndarray, score: np.ndarray, auc: float) -> None:
    other = auc_pairs(y, score)
    ok = bool(np.isclose(auc, other, rtol=0, atol=1e-12))
    say(f"  QC {name}: rank AUC == pairwise AUC ({other:.6f}): {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit(f"stopping: AUC check failed for {name}")


# ---------------------------------------------------------------- data
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=USED_COLS,
                     dtype={"country": str, "created_at": str, "Funding Status": str,
                            **{f"invest_{p}": str for p in PERSONAS}})
    say(f"source: {path}")
    say(f"rows read: {len(df)}")

    # input checks (each can fail on a bad file)
    n_na = int(df.isna().sum().sum())
    if n_na:
        sys.exit(f"stopping: {n_na} missing values in used columns:\n{df.isna().sum()}")
    if df["row_id"].duplicated().any():
        sys.exit("stopping: duplicated row_id")
    status = set(df["Funding Status"].unique())
    if not status <= {"Successful", "Failed"}:
        sys.exit(f"stopping: unexpected Funding Status values {status}")
    if not (df["goal"] > 0).all():
        sys.exit("stopping: goal <= 0, log(goal) undefined")
    for c in [f"p_{p}" for p in PERSONAS] + ["p_mean"]:
        if not df[c].between(0, 100).all():
            sys.exit(f"stopping: {c} outside 0-100")
    p_mean_check = df[[f"p_{p}" for p in PERSONAS]].mean(axis=1)
    if not np.allclose(df["p_mean"], p_mean_check, rtol=0, atol=1e-9):
        sys.exit("stopping: p_mean is not the mean of the three persona p columns")
    for p in PERSONAS:
        if not df[f"invest_{p}"].isin(["yes", "no"]).all():
            sys.exit(f"stopping: invest_{p} not yes/no")

    created = pd.to_datetime(df["created_at"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    if created.isna().any():
        sys.exit(f"stopping: {int(created.isna().sum())} created_at values not 'YYYY-MM-DD HH:MM:SS'")
    year = created.dt.year
    if not year.between(2009, 2015).all():
        sys.exit(f"stopping: created_at year outside 2009-2015: {sorted(set(year) - set(range(2009, 2016)))}")

    df["y"] = (df["Funding Status"] == "Successful").astype(int)
    df["log_goal"] = np.log(df["goal"])
    df["country_US"] = (df["country"] == "US").astype(int)
    df["year_group"] = np.where(year <= 2012, "2009-2012", year.astype(str))
    for g in ["2013", "2014", "2015"]:
        df[f"year_{g}"] = (df["year_group"] == g).astype(int)
    df["p_mean_100"] = df["p_mean"] / 100
    for p in PERSONAS:
        df[f"p_{p}_100"] = df[f"p_{p}"] / 100

    say(f"rows used (no row dropped in this script): {len(df)}")
    say(f"Successful: {int(df['y'].sum())}; Failed: {int((1 - df['y']).sum())}")
    say(f"country: US {int(df['country_US'].sum())}; Other {int((1 - df['country_US']).sum())}")
    say("year group counts: " + ", ".join(f"{g} {n}" for g, n in
                                          df["year_group"].value_counts().sort_index().items()))
    return df


def make_folds(y: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    fold = np.full(len(y), -1)
    for c in (0, 1):
        order = rng.permutation(np.flatnonzero(y == c))
        fold[order] = np.arange(len(order)) % N_FOLDS
    # checks that can fail
    assert (fold >= 0).all(), "row without a fold"
    for c in (0, 1):
        counts = np.bincount(fold[y == c], minlength=N_FOLDS)
        assert counts.max() - counts.min() <= 1, f"class {c} fold sizes unbalanced: {counts}"
    return fold


# ---------------------------------------------------------------- models
def fit_logit(df_train: pd.DataFrame, xcols: list[str], model: str, fold: int):
    X = sm.add_constant(df_train[xcols].astype(float), has_constant="add")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            res = sm.Logit(df_train["y"].astype(float), X).fit(disp=0)
        except Exception as e:  # singular matrix, perfect separation error, ...
            sys.exit(f"stopping: Logit fit failed for model {model}, fold {fold}: {type(e).__name__}: {e}")
    converged = bool(res.mle_retvals.get("converged", False))
    msgs = sorted({f"{x.category.__name__}: {x.message}" for x in w})
    fit_log.append({"model": model, "fold": fold, "converged": converged, "warnings": msgs})
    return res


def cv_predict(df: pd.DataFrame, fold: np.ndarray, xcols: list[str], model: str) -> np.ndarray:
    oof = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        res = fit_logit(df[tr], xcols, model, k)
        Xte = sm.add_constant(df.loc[te, xcols].astype(float), has_constant="add")
        oof[te] = res.predict(Xte)
    assert np.isfinite(oof).all(), f"missing out-of-fold prediction for {model}"
    return oof


def fit_summary(model: str) -> tuple[int, int, int]:
    rows = [f for f in fit_log if f["model"] == model]
    return len(rows), sum(not f["converged"] for f in rows), sum(bool(f["warnings"]) for f in rows)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/derived/scored_merged.csv"))
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    args = ap.parse_args()
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)

    say("=== data ===")
    df = load(args.data)
    y = df["y"].to_numpy()
    n = len(df)
    fold = make_folds(y)
    say("fold sizes (Failed / Successful): " + ", ".join(
        f"fold {k}: {int(((fold == k) & (y == 0)).sum())}/{int(((fold == k) & (y == 1)).sum())}"
        for k in range(N_FOLDS)))

    say("\n=== cross-validated AUCs ===")
    # model (a): score = -goal, assembled fold by fold (no fitted model)
    goal_score = -df["goal"].to_numpy(dtype=float)
    oof_a = np.full(n, np.nan)
    for k in range(N_FOLDS):
        oof_a[fold == k] = goal_score[fold == k]
    assert np.isfinite(oof_a).all(), "missing out-of-fold score for model a"
    preds = {
        "a": oof_a,
        "a_logit_secondary": cv_predict(df, fold, ["log_goal"], "a_logit_secondary"),
        "b": cv_predict(df, fold, BASE_X, "b"),
        "c": cv_predict(df, fold, BASE_X + ["p_mean_100"], "c"),
    }
    desc = {
        "a": "goal alone; score = -goal (no fitted model)",
        "a_logit_secondary": "secondary, not in plan.md: Logit on log_goal (not model a)",
        "b": "Logit: log_goal + country_US + year dummies",
        "c": "Logit: b + p_mean/100",
    }
    auc = {m: auc_rank(y, s) for m, s in preds.items()}
    for m in preds:
        say(f"AUC {m} ({desc[m]}): {auc[m]:.6f}")
        qc_auc(m, y, preds[m], auc[m])

    # model (a) on all rows of the scored file (no folds). Not a check: with no fitted
    # model the out-of-fold scores are the same numbers in a different order.
    auc_all = auc_rank(y, goal_score)
    say(f"\nAUC goal alone, all rows of {args.data.name} (n={n}, no folds): {auc_all:.6f}")
    say(f"AUC goal alone, pooled out-of-fold (model a):          {auc['a']:.6f}")
    say("  identical by construction (no fitted model), not a check")

    rows = []
    for m in preds:
        nf, nnc, nw = fit_summary(m)
        rows.append({"model": m, "description": desc[m], "rows": "scored, pooled 5-fold out-of-fold",
                     "n": n, "n_successful": int(y.sum()), "auc": auc[m],
                     "n_fits": nf, "n_not_converged": nnc, "n_fits_with_warnings": nw})
    rows.append({"model": "a_all_rows", "description": "goal alone; score = -goal (no fitted model)",
                 "rows": f"all rows of {args.data.name}, no folds", "n": n,
                 "n_successful": int(y.sum()), "auc": auc_all,
                 "n_fits": 0, "n_not_converged": 0, "n_fits_with_warnings": 0})
    pd.DataFrame(rows).to_csv(out / "06_auc.csv", index=False)

    # ---- delta AUC with bootstrap CI
    say("\n=== delta AUC (c - b) ===")
    delta = auc["c"] - auc["b"]
    rng_b = np.random.default_rng(SEED)
    deltas = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng_b.integers(0, n, n)
        deltas[i] = auc_rank(y[idx], preds["c"][idx]) - auc_rank(y[idx], preds["b"][idx])
    n_bad = int(np.isnan(deltas).sum())
    lo, hi = np.percentile(deltas[~np.isnan(deltas)], [2.5, 97.5])
    dtxt = [
        "made by src/06_models.py",
        f"source: {args.data}",
        f"n: {n}; Successful: {int(y.sum())}",
        f"AUC(b) [log_goal + country_US + year dummies]: {auc['b']:.6f}",
        f"AUC(c) [b + p_mean/100]: {auc['c']:.6f}",
        f"delta AUC = AUC(c) - AUC(b): {delta:.6f}",
        f"95% bootstrap CI (2.5th, 97.5th percentile): [{lo:.6f}, {hi:.6f}]",
        f"bootstrap: {N_BOOT} resamples of rows, numpy default_rng({SEED}).integers(0, n, n), "
        f"AUCs recomputed on pooled out-of-fold predictions (no refit)",
        f"bootstrap resamples with only one class (AUC undefined, left out): {n_bad}",
    ]
    for t in dtxt[2:]:
        say(t)
    (out / "06_delta_auc.txt").write_text("\n".join(dtxt) + "\n", encoding="utf-8")

    # ---- personas
    say("\n=== personas: model (b) + p_<persona>/100 ===")
    prow = []
    for p in PERSONAS:
        m = f"b+{p}"
        s = cv_predict(df, fold, BASE_X + [f"p_{p}_100"], m)
        a = auc_rank(y, s)
        say(f"AUC {m}: {a:.6f} (minus AUC(b): {a - auc['b']:+.6f})")
        qc_auc(m, y, s, a)
        nf, nnc, nw = fit_summary(m)
        prow.append({"persona": p, "model": f"b + p_{p}/100", "n": n, "auc": a,
                     "auc_minus_auc_b": a - auc["b"], "n_fits": nf, "n_not_converged": nnc,
                     "n_fits_with_warnings": nw})
    pdf = pd.DataFrame(prow)
    pdf.to_csv(out / "06_personas.csv", index=False)

    # ---- agreement
    say("\n=== agreement of invest yes/no ===")
    inv = np.column_stack([(df[f"invest_{p}"] == "yes").astype(int) for p in PERSONAS])
    pair_rates = {}
    for i, j in itertools.combinations(range(3), 2):
        pair_rates[f"{PERSONAS[i]} vs {PERSONAS[j]}"] = float((inv[:, i] == inv[:, j]).mean())
    mean_pair = float(np.mean(list(pair_rates.values())))
    k_yes = inv.sum(axis=1)
    all_agree = float(((k_yes == 0) | (k_yes == 3)).mean())
    table, _ = aggregate_raters(inv)
    kappa = float(fleiss_kappa(table, method="fleiss"))

    # independent checks
    per_proj = (k_yes * (k_yes - 1) / 2 + (3 - k_yes) * (2 - k_yes) / 2) / 3
    ok1 = bool(np.isclose(per_proj.mean(), mean_pair, rtol=0, atol=1e-12))
    pj = np.array([(3 - k_yes).sum(), k_yes.sum()]) / (3 * n)  # share of no / yes answers
    p_bar = ((k_yes * (k_yes - 1) + (3 - k_yes) * (2 - k_yes)) / 6).mean()
    pe = float((pj ** 2).sum())
    kappa_hand = (p_bar - pe) / (1 - pe) if pe < 1 else float("nan")
    ok2 = bool(np.isclose(kappa, kappa_hand, rtol=0, atol=1e-12, equal_nan=True))

    atxt = ["made by src/06_models.py", f"source: {args.data}", f"n projects: {n}"]
    for p in PERSONAS:
        atxt.append(f"share invest == yes, {p}: {(df[f'invest_{p}'] == 'yes').mean():.6f}")
    for k, v in pair_rates.items():
        atxt.append(f"pairwise agreement {k}: {v:.6f}")
    atxt += [
        f"mean pairwise agreement (main measure): {mean_pair:.6f}",
        f"share of projects where all three agree: {all_agree:.6f}",
        f"Fleiss' kappa (statsmodels aggregate_raters + fleiss_kappa, method='fleiss'): {kappa:.6f}",
        f"QC mean pairwise agreement == per-project formula: {'PASS' if ok1 else 'FAIL'}",
        f"QC Fleiss' kappa == hand formula ({kappa_hand:.6f}): {'PASS' if ok2 else 'FAIL'}",
    ]
    for t in atxt[2:]:
        say(t)
    if not (ok1 and ok2):
        sys.exit("stopping: agreement check failed; 06_agreement.txt not written")
    (out / "06_agreement.txt").write_text("\n".join(atxt) + "\n", encoding="utf-8")

    # ---- convergence report
    say("\n=== Logit fits: convergence and warnings ===")
    say(f"fits: {len(fit_log)}; not converged: {sum(not f['converged'] for f in fit_log)}; "
        f"with warnings: {sum(bool(f['warnings']) for f in fit_log)}")
    for f in fit_log:
        if not f["converged"] or f["warnings"]:
            say(f"  model {f['model']}, fold {f['fold']}: converged={f['converged']}; "
                + ("; ".join(f["warnings"]) or "no warning"))

    # ---- figure
    labels = ["(a) goal alone", "(b) goal + country + year", "(c) b + mean investor score",
              "b + growth", "b + cautious", "b + social impact"]
    vals = [auc["a"], auc["b"], auc["c"], *pdf["auc"].tolist()]
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    ypos = np.arange(len(vals))[::-1]
    ax.barh(ypos, [v - 0.5 for v in vals], left=0.5, height=0.55, color="#3a6ea5")
    for yy, v in zip(ypos, vals):
        ax.text(max(v, 0.5) + 0.005, yy, f"{v:.3f}", va="center", fontsize=8, color="#222222")
    ax.axvline(0.5, color="#888888", lw=1)
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.set_xlim(min(0.4, min(vals) - 0.03), 1.0)
    ax.set_xlabel("AUC (pooled 5-fold out-of-fold; 0.5 = chance)", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"AUC by model, n = {n} projects. Delta AUC (c - b) = {delta:.3f}, "
                 f"95% CI [{lo:.3f}, {hi:.3f}]", fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(out / "06_auc.png")
    plt.close(fig)

    say("\nwritten (made by src/06_models.py): " + ", ".join(
        str(out / f) for f in ["06_auc.csv", "06_delta_auc.txt", "06_personas.csv",
                               "06_agreement.txt", "06_auc.png"]))


if __name__ == "__main__":
    main()

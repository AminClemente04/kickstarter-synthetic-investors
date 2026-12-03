"""07_robustness.py — three robustness checks, decided AFTER seeing the main results.

See plan.md, NOTE of 27 November 2026 (18:29 CET). These checks do not change the
decision rule of Amendment 1. Every output line is labelled
"robustness check, decided after seeing results".

Reads   data/derived/scored_merged.csv (same file and columns as src/06_models.py, plus
        `currency`). Never touches data/derived/sample_text.csv, name or desc.
        Makes no model (LLM) call.
Reuses  the definitions of src/06_models.py (imported, not copied): load(), make_folds(),
        cv_predict(), auc_rank(), auc_pairs(), BASE_X, SEED, N_FOLDS.
Writes  results/07_robustness.txt

(a) Main analysis unchanged (folds default_rng(42), models b and c). Percentile 95% CI of
    delta AUC with 10,000 bootstrap resamples of rows (no refit), for seeds 1, 2, 3, 4, 5, 42
    (each seed: new default_rng(seed).integers(0, n, n) per resample).
(b) Refit bootstrap, 500 resamples, ONE generator default_rng(42). In each resample:
    idx = rng.integers(0, n, n); then 5 new stratified folds are drawn with the same rng
    over the DISTINCT projects in the resample (same rule as make_folds: per class,
    permutation, fold = position mod 5), and every copy of a project gets that project's
    fold, so no project is in both a training and a test fold; models (b) and (c) are
    refitted per fold on the resampled rows; delta AUC = AUC(c) - AUC(b) on the pooled
    out-of-fold predictions of the resampled rows. Resamples where any Logit fit raises an
    error are left out and counted. Reported: mean, 2.5th and 97.5th percentiles
    (numpy default, linear interpolation).
(c) Main analysis restricted to currency == "USD", country dropped:
    (a) score = -goal; (b) log_goal + year dummies; (c) (b) + p_mean/100.
    New folds with make_folds (default_rng(42)) on the subset; delta AUC 95% CI from 1000
    resamples, default_rng(42), no refit (as in src/06_models.py).
"""

import argparse
import importlib.util
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("m06", HERE / "06_models.py")
m06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m06)

LABEL = "robustness check, decided after seeing results"
SEED = m06.SEED
N_FOLDS = m06.N_FOLDS
BASE_X = m06.BASE_X
SEEDS_A = [1, 2, 3, 4, 5, 42]
N_BOOT_A = 10_000
N_BOOT_B = 500
N_BOOT_C = 1000

lines: list[str] = []


def say(x: str = "") -> None:
    t = f"[{LABEL}] {x}" if x else f"[{LABEL}]"
    lines.append(t)
    print(t, flush=True)


def boot_ci(y, pc, pb, seed, n_boot):
    """Percentile CI of AUC(c) - AUC(b), resampling rows, no refit (as src/06_models.py)."""
    n = len(y)
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d[i] = m06.auc_rank(y[idx], pc[idx]) - m06.auc_rank(y[idx], pb[idx])
    n_bad = int(np.isnan(d).sum())
    lo, hi = np.percentile(d[~np.isnan(d)], [2.5, 97.5])
    return float(lo), float(hi), n_bad


def cv_predict_safe(df, fold, xcols):
    """Same fit as m06.fit_logit/cv_predict, but returns None instead of stopping on error.
    Also returns (n_not_converged, n_with_warnings)."""
    oof = np.full(len(df), np.nan)
    nnc = nw = 0
    for k in range(N_FOLDS):
        tr, te = fold != k, fold == k
        Xtr = sm.add_constant(df.loc[tr, xcols].astype(float), has_constant="add")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                res = sm.Logit(df.loc[tr, "y"].astype(float), Xtr).fit(disp=0)
            except Exception:
                return None, nnc, nw
        nnc += not bool(res.mle_retvals.get("converged", False))
        nw += bool(w)
        Xte = sm.add_constant(df.loc[te, xcols].astype(float), has_constant="add")
        oof[te] = res.predict(Xte)
    if not np.isfinite(oof).all():
        return None, nnc, nw
    return oof, nnc, nw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/derived/scored_merged.csv"))
    ap.add_argument("--ref06", type=Path, default=Path("results/06_delta_auc.txt"))
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    say("made by src/07_robustness.py; see plan.md NOTE of 27 November 2026, 18:29 CET")
    say("these checks do not change the decision rule of Amendment 1")
    say()
    say("=== data (loaded with src/06_models.py load()) ===")
    df = m06.load(args.data)
    for t in m06.lines:
        lines.append(f"[{LABEL}] {t}")  # load() printed these already; keep them in the file
    cur = pd.read_csv(args.data, usecols=["row_id", "currency"], dtype={"currency": str})
    if cur["currency"].isna().any():
        sys.exit("stopping: missing currency")
    n0 = len(df)
    df = df.merge(cur, on="row_id", how="left", validate="one_to_one")
    say(f"merge currency on row_id: rows {n0} -> {len(df)} (reason: add currency column; "
        "one-to-one, no row should be added or lost)")
    if len(df) != n0 or df["currency"].isna().any():
        sys.exit("stopping: currency merge changed rows or left gaps")

    y = df["y"].to_numpy()
    n = len(df)
    fold = m06.make_folds(y)
    pb = m06.cv_predict(df, fold, BASE_X, "b")
    pc = m06.cv_predict(df, fold, BASE_X + ["p_mean_100"], "c")
    auc_b, auc_c = m06.auc_rank(y, pb), m06.auc_rank(y, pc)
    delta = auc_c - auc_b
    say(f"main analysis recomputed: n {n}; Successful {int(y.sum())}; AUC(b) {auc_b:.6f}; "
        f"AUC(c) {auc_c:.6f}; delta AUC {delta:.6f}")

    # QC: the recomputed main analysis must reproduce results/06_delta_auc.txt
    ref = args.ref06.read_text(encoding="utf-8")
    ref_delta = float(re.search(r"delta AUC = AUC\(c\) - AUC\(b\): ([-\d.]+)", ref).group(1))
    ref_lo, ref_hi = map(float, re.search(r"CI .*?: \[([-\d.]+), ([-\d.]+)\]", ref).groups())
    lo42, hi42, _ = boot_ci(y, pc, pb, SEED, m06.N_BOOT)
    ok = (abs(delta - ref_delta) < 5e-7 and abs(lo42 - ref_lo) < 5e-7 and abs(hi42 - ref_hi) < 5e-7)
    say(f"QC: delta {delta:.6f} and seed-42 1000-resample CI [{lo42:.6f}, {hi42:.6f}] match "
        f"{args.ref06} ({ref_delta:.6f}, [{ref_lo:.6f}, {ref_hi:.6f}]): {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit("stopping: main analysis not reproduced")

    # ---------------------------------------------------------------- (a)
    say()
    say(f"=== (a) percentile 95% CI of delta AUC, {N_BOOT_A} resamples, no refit, "
        f"seeds {SEEDS_A} ===")
    say(f"delta AUC point estimate (same for every seed): {delta:.6f}")
    for s in SEEDS_A:
        lo, hi, nbad = boot_ci(y, pc, pb, s, N_BOOT_A)
        say(f"seed {s}: lower {lo:.6f}; upper {hi:.6f}; resamples with one class left out: {nbad}")

    # ---------------------------------------------------------------- (b)
    say()
    say(f"=== (b) refit bootstrap: {N_BOOT_B} resamples, default_rng({SEED}); folds redrawn "
        "over distinct projects; models (b) and (c) refitted ===")
    rng = np.random.default_rng(SEED)
    deltas, n_fail, n_nc, n_w = [], 0, 0, 0
    for i in range(N_BOOT_B):
        idx = rng.integers(0, n, n)
        uniq = np.unique(idx)
        fold_of = np.full(n, -1)
        for c in (0, 1):
            order = rng.permutation(uniq[y[uniq] == c])
            fold_of[order] = np.arange(len(order)) % N_FOLDS
        f_r = fold_of[idx]
        assert (f_r >= 0).all(), "resampled row without a fold"
        d_r = df.iloc[idx].reset_index(drop=True)
        y_r = d_r["y"].to_numpy()
        ob, nc1, w1 = cv_predict_safe(d_r, f_r, BASE_X)
        oc, nc2, w2 = cv_predict_safe(d_r, f_r, BASE_X + ["p_mean_100"])
        if ob is None or oc is None:
            n_fail += 1
            continue
        n_nc += nc1 + nc2
        n_w += w1 + w2
        deltas.append(m06.auc_rank(y_r, oc) - m06.auc_rank(y_r, ob))
    deltas = np.array(deltas)
    deltas = deltas[~np.isnan(deltas)]
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    say(f"resamples used: {len(deltas)} of {N_BOOT_B}; left out because a Logit fit raised an "
        f"error: {n_fail}")
    say(f"fits in used resamples: {10 * len(deltas)}; not converged: {n_nc}; with warnings: {n_w}")
    say(f"mean delta AUC: {deltas.mean():.6f}")
    say(f"2.5th percentile: {lo:.6f}; 97.5th percentile: {hi:.6f}")

    # ---------------------------------------------------------------- (c)
    say()
    say("=== (c) currency == \"USD\" only; country dropped from the models ===")
    say("country by currency (all rows): " + "; ".join(
        f"{cu}/{co} {k}" for (cu, co), k in df.groupby(["currency", "country"]).size().items()))
    du = df[df["currency"] == "USD"].reset_index(drop=True)
    say(f"filter currency == \"USD\": rows {n} -> {len(du)} (reason: keep only goals in USD)")
    yu = du["y"].to_numpy()
    say(f"n {len(du)}; Successful {int(yu.sum())}; Failed {int((1 - yu).sum())}")
    say("year group counts: " + ", ".join(
        f"{g} {k}" for g, k in du["year_group"].value_counts().sort_index().items()))
    xb = ["log_goal", "year_2013", "year_2014", "year_2015"]
    for c in xb[1:]:
        if du[c].nunique() < 2:
            sys.exit(f"stopping: {c} is constant in the USD subset")
    fu = m06.make_folds(yu)
    say("fold sizes (Failed / Successful): " + ", ".join(
        f"fold {k}: {int(((fu == k) & (yu == 0)).sum())}/{int(((fu == k) & (yu == 1)).sum())}"
        for k in range(N_FOLDS)))
    n_fits0 = len(m06.fit_log)
    pa_u = -du["goal"].to_numpy(dtype=float)
    pb_u = m06.cv_predict(du, fu, xb, "usd_b")
    pc_u = m06.cv_predict(du, fu, xb + ["p_mean_100"], "usd_c")
    for name, s in [("a", pa_u), ("b", pb_u), ("c", pc_u)]:
        a = m06.auc_rank(yu, s)
        ok = np.isclose(a, m06.auc_pairs(yu, s), rtol=0, atol=1e-12)
        say(f"AUC ({name}): {a:.6f}   [QC rank AUC == pairwise AUC: {'PASS' if ok else 'FAIL'}]")
        if not ok:
            sys.exit("stopping: AUC check failed")
    new = m06.fit_log[n_fits0:]
    say(f"Logit fits: {len(new)}; not converged: {sum(not f['converged'] for f in new)}; "
        f"with warnings: {sum(bool(f['warnings']) for f in new)}")
    d_u = m06.auc_rank(yu, pc_u) - m06.auc_rank(yu, pb_u)
    lo, hi, nbad = boot_ci(yu, pc_u, pb_u, SEED, N_BOOT_C)
    say(f"delta AUC = AUC(c) - AUC(b): {d_u:.6f}")
    say(f"95% bootstrap CI ({N_BOOT_C} resamples, default_rng({SEED}), no refit): "
        f"[{lo:.6f}, {hi:.6f}]; resamples with one class left out: {nbad}")

    out = args.outdir / "07_robustness.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()

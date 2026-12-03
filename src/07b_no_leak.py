"""07b_no_leak.py — robustness check without 5 projects whose text reveals the outcome.

Decided AFTER seeing the results. See plan.md, NOTE of 27 November 2026 (20:40 CET).
It does not change the decision rule of Amendment 1. Every output line is labelled
"robustness check, decided after seeing results".

Reads   data/derived/scored_merged.csv (same columns as src/06_models.py).
        Never touches data/derived/sample_text.csv, name or desc. Makes no model (LLM) call.
Reuses  src/06_models.py (imported, not copied): load(), make_folds(), cv_predict(),
        auc_rank(), auc_pairs(), BASE_X, SEED, N_FOLDS, N_BOOT.
        src/07_robustness.py (imported): boot_ci(), cv_predict_safe(). The refit-bootstrap
        loop of 07 (b) lives inside its main(), so it is repeated here line for line.
Writes  results/07b_no_leak.txt

Steps
  1. load() as in 06; QC: the full data reproduce results/06_delta_auc.txt.
  2. Drop row_ids 16955, 32445, 62544, 66187, 67742 (stop if any is not in the file).
  3. New folds with make_folds (default_rng(42)) on the remaining rows.
  4. AUC (a) score = -goal, (b) log_goal + country_US + year dummies, (c) (b) + p_mean/100.
  5. Delta AUC = AUC(c) - AUC(b); 95% CI, 1000 resamples, default_rng(42), no refit.
  6. Refit bootstrap as src/07_robustness.py (b): 500 resamples, ONE default_rng(42).
"""

import argparse
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _import(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m06 = _import("m06", "06_models.py")
m07 = _import("m07", "07_robustness.py")
m07.m06 = m06  # make 07's helpers use the same 06 module instance

LABEL = "robustness check, decided after seeing results"
LEAK_IDS = [16955, 32445, 62544, 66187, 67742]
SEED = m06.SEED
N_FOLDS = m06.N_FOLDS
BASE_X = m06.BASE_X
N_BOOT = m06.N_BOOT        # 1000
N_BOOT_REFIT = m07.N_BOOT_B  # 500

lines: list[str] = []


def say(x: str = "") -> None:
    t = f"[{LABEL}] {x}" if x else f"[{LABEL}]"
    lines.append(t)
    print(t, flush=True)


def refit_bootstrap(df, y, n_boot, seed):
    """Same procedure as src/07_robustness.py (b)."""
    n = len(df)
    rng = np.random.default_rng(seed)
    deltas, n_fail, n_nc, n_w = [], 0, 0, 0
    for _ in range(n_boot):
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
        ob, nc1, w1 = m07.cv_predict_safe(d_r, f_r, BASE_X)
        oc, nc2, w2 = m07.cv_predict_safe(d_r, f_r, BASE_X + ["p_mean_100"])
        if ob is None or oc is None:
            n_fail += 1
            continue
        n_nc += nc1 + nc2
        n_w += w1 + w2
        deltas.append(m06.auc_rank(y_r, oc) - m06.auc_rank(y_r, ob))
    deltas = np.array(deltas)
    n_nan = int(np.isnan(deltas).sum())
    deltas = deltas[~np.isnan(deltas)]
    return deltas, n_fail, n_nan, n_nc, n_w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/derived/scored_merged.csv"))
    ap.add_argument("--ref06", type=Path, default=Path("results/06_delta_auc.txt"))
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    say("made by src/07b_no_leak.py; see plan.md NOTE of 27 November 2026, 20:40 CET")
    say("does not change the decision rule of Amendment 1")
    say()
    say("=== data (loaded with src/06_models.py load()) ===")
    df = m06.load(args.data)
    for t in m06.lines:
        lines.append(f"[{LABEL}] {t}")

    # QC: full data reproduce results/06_delta_auc.txt (could fail if the file or code changed)
    y0 = df["y"].to_numpy()
    f0 = m06.make_folds(y0)
    pb0 = m06.cv_predict(df, f0, BASE_X, "b_full")
    pc0 = m06.cv_predict(df, f0, BASE_X + ["p_mean_100"], "c_full")
    d0 = m06.auc_rank(y0, pc0) - m06.auc_rank(y0, pb0)
    lo0, hi0, _ = m07.boot_ci(y0, pc0, pb0, SEED, N_BOOT)
    ref = args.ref06.read_text(encoding="utf-8")
    ref_d = float(re.search(r"delta AUC = AUC\(c\) - AUC\(b\): ([-\d.]+)", ref).group(1))
    ref_lo, ref_hi = map(float, re.search(r"CI .*?: \[([-\d.]+), ([-\d.]+)\]", ref).groups())
    ok = abs(d0 - ref_d) < 5e-7 and abs(lo0 - ref_lo) < 5e-7 and abs(hi0 - ref_hi) < 5e-7
    say(f"QC full data: delta {d0:.6f}, CI [{lo0:.6f}, {hi0:.6f}] vs {args.ref06} "
        f"({ref_d:.6f}, [{ref_lo:.6f}, {ref_hi:.6f}]): {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit("stopping: main analysis not reproduced")

    # ---- drop the 5 row_ids
    say()
    say("=== drop 5 projects whose text reveals the outcome ===")
    present = df["row_id"].isin(LEAK_IDS)
    missing = sorted(set(LEAK_IDS) - set(df.loc[present, "row_id"]))
    if missing:
        sys.exit(f"stopping: row_ids not in {args.data}: {missing}")
    say("Funding Status of the dropped rows: " + "; ".join(
        f"{r} {s}" for r, s in df.loc[present, ["row_id", "Funding Status"]].itertuples(index=False)))
    n_before, s_before = len(df), int(df["y"].sum())
    df = df.loc[~present].reset_index(drop=True)
    say(f"drop row_ids {LEAK_IDS}: rows {n_before} -> {len(df)} (reason: text reveals the "
        "outcome, a canceled status, found by hand reading; plan.md NOTE 20:40 CET)")
    say(f"Successful: {s_before} -> {int(df['y'].sum())}; "
        f"Failed: {n_before - s_before} -> {len(df) - int(df['y'].sum())}")
    if len(df) != n_before - len(LEAK_IDS) or df["row_id"].isin(LEAK_IDS).any():
        sys.exit("stopping: drop did not remove exactly the 5 row_ids")

    y = df["y"].to_numpy()
    n = len(df)
    fold = m06.make_folds(y)
    say("new folds, make_folds default_rng(42) (Failed / Successful): " + ", ".join(
        f"fold {k}: {int(((fold == k) & (y == 0)).sum())}/{int(((fold == k) & (y == 1)).sum())}"
        for k in range(N_FOLDS)))

    # ---- AUCs
    say()
    say("=== cross-validated AUCs without the 5 projects ===")
    n_fits0 = len(m06.fit_log)
    preds = {
        "a": -df["goal"].to_numpy(dtype=float),  # no fitted model; folds do not matter
        "b": m06.cv_predict(df, fold, BASE_X, "b_noleak"),
        "c": m06.cv_predict(df, fold, BASE_X + ["p_mean_100"], "c_noleak"),
    }
    desc = {"a": "goal alone; score = -goal (no fitted model)",
            "b": "Logit: log_goal + country_US + year dummies",
            "c": "Logit: b + p_mean/100"}
    auc = {}
    for m, s in preds.items():
        auc[m] = m06.auc_rank(y, s)
        ok = np.isclose(auc[m], m06.auc_pairs(y, s), rtol=0, atol=1e-12)
        say(f"AUC ({m}) [{desc[m]}]: {auc[m]:.6f}   "
            f"[QC rank AUC == pairwise AUC: {'PASS' if ok else 'FAIL'}]")
        if not ok:
            sys.exit("stopping: AUC check failed")
    new = m06.fit_log[n_fits0:]
    say(f"Logit fits: {len(new)}; not converged: {sum(not f['converged'] for f in new)}; "
        f"with warnings: {sum(bool(f['warnings']) for f in new)}")

    # ---- delta AUC, no-refit bootstrap
    say()
    say(f"=== delta AUC (c - b), {N_BOOT} resamples, default_rng({SEED}), no refit ===")
    delta = auc["c"] - auc["b"]
    lo, hi, nbad = m07.boot_ci(y, preds["c"], preds["b"], SEED, N_BOOT)
    say(f"n {n}; Successful {int(y.sum())}")
    say(f"delta AUC = AUC(c) - AUC(b): {delta:.6f}")
    say(f"95% bootstrap CI (2.5th, 97.5th percentile): [{lo:.6f}, {hi:.6f}]; "
        f"resamples with one class left out: {nbad}")

    # ---- refit bootstrap
    say()
    say(f"=== refit bootstrap as src/07_robustness.py (b): {N_BOOT_REFIT} resamples, "
        f"default_rng({SEED}); folds redrawn over distinct projects; (b) and (c) refitted ===")
    deltas, n_fail, n_nan, n_nc, n_w = refit_bootstrap(df, y, N_BOOT_REFIT, SEED)
    rlo, rhi = np.percentile(deltas, [2.5, 97.5])
    say(f"resamples used: {len(deltas)} of {N_BOOT_REFIT}; left out because a Logit fit raised "
        f"an error: {n_fail}; left out because AUC undefined: {n_nan}")
    say(f"fits in used resamples: {10 * len(deltas)}; not converged: {n_nc}; with warnings: {n_w}")
    say(f"mean delta AUC: {deltas.mean():.6f}")
    say(f"2.5th percentile: {rlo:.6f}; 97.5th percentile: {rhi:.6f}")

    out = args.outdir / "07b_no_leak.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {out}")


if __name__ == "__main__":
    main()

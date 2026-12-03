"""Tests for src/06_models.py on a made-up file of 200 rows (no real data is read).

Writes into tests/tmp_06/ (overwritten each run):
  scored_merged_fake.csv   200 made-up rows, same columns as src/05_merge_scores.py writes
  out/, out_rerun/         outputs of two runs (must be identical)
The made-up p columns depend on the made-up outcome, so model (c) should beat (b).
Invest answers follow a fixed pattern whose agreement numbers are worked out by hand.

Independent re-computations here: folds (own loop), out-of-fold predictions with
statsmodels GLM Binomial (not Logit), AUC by counting all pairs (not ranks), and the
bootstrap with that pairwise AUC.

Run: uv run python tests/test_06_models.py
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tests" / "tmp_06"
PERSONAS = ["growth", "cautious", "social_impact"]
n_fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global n_fail
    n_fail += not cond
    print(f"{'PASS' if cond else 'FAIL'}: {name}{' -- ' + detail if detail and not cond else ''}")


def make_fake(n: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    goal = np.round(np.exp(rng.normal(8.5, 1.2, n)), 0)
    country = rng.choice(["US", "GB", "CA", "AU"], n, p=[0.7, 0.15, 0.1, 0.05])
    year = rng.choice(np.arange(2009, 2016), n, p=[0.04, 0.06, 0.08, 0.12, 0.2, 0.25, 0.25])
    month = rng.integers(1, 13, n)
    day = rng.integers(1, 28, n)
    created = [f"{y}-{m:02d}-{d:02d} 12:30:00" for y, m, d in zip(year, month, day)]
    deadline = [f"{y}-{m:02d}-{d:02d} 12:30:00" for y, m, d in zip(year, month, np.minimum(day + 1, 28))]
    lin = -0.6 * (np.log(goal) - 8.5) - 0.7 + 0.3 * (country == "US")
    y = rng.random(n) < 1 / (1 + np.exp(-lin))
    df = pd.DataFrame({
        "row_id": np.arange(1000, 1000 + n), "goal": goal, "country": country,
        "currency": np.where(country == "US", "USD", "XXX"), "created_at": created,
        "deadline": deadline, "disable_communication": "False",
        "Funding Status": np.where(y, "Successful", "Failed"),
    })
    for p in PERSONAS:
        df[f"p_{p}"] = np.clip(np.round(30 + 25 * y + rng.normal(0, 15, n)), 0, 100)
    df["p_mean"] = df[[f"p_{p}" for p in PERSONAS]].mean(axis=1)
    # invest pattern: 80 x (yes,yes,yes), 40 x (no,no,no), 40 x (yes,yes,no), 40 x (no,yes,no)
    pat = [("yes", "yes", "yes")] * 80 + [("no", "no", "no")] * 40 + \
          [("yes", "yes", "no")] * 40 + [("no", "yes", "no")] * 40
    pat = [pat[i] for i in rng.permutation(n)]
    for j, p in enumerate(PERSONAS):
        df[f"invest_{p}"] = [t[j] for t in pat]
    return df


def auc_pairs(y, s):
    y = np.asarray(y, bool)
    sp, sn = s[y][:, None], s[~y][None, :]
    return ((sp > sn).sum() + 0.5 * (sp == sn).sum()) / (sp.size * sn.size)


def folds_independent(y):
    rng = np.random.default_rng(42)
    fold = np.zeros(len(y), int)
    for c in [0, 1]:
        pos = np.where(y == c)[0]
        perm = rng.permutation(pos)
        for k, row in enumerate(perm):
            fold[row] = k % 5
    return fold


def design(df):
    yr = pd.to_datetime(df["created_at"]).dt.year
    X = pd.DataFrame({"log_goal": np.log(df["goal"]), "us": (df["country"] == "US") * 1.0,
                      "y13": (yr == 2013) * 1.0, "y14": (yr == 2014) * 1.0, "y15": (yr == 2015) * 1.0})
    return X


def oof_glm(X, y, fold):
    pred = np.zeros(len(y))
    for k in range(5):
        tr = fold != k
        m = sm.GLM(y[tr], sm.add_constant(X[tr], has_constant="add"),
                   family=sm.families.Binomial()).fit()
        pred[fold == k] = m.predict(sm.add_constant(X[fold == k], has_constant="add"))
    return pred


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / "src" / "06_models.py"), *args],
                          cwd=ROOT, capture_output=True, text=True)


def kv(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        if ": " in line:
            k, v = line.rsplit(": ", 1)
            out[k] = v
    return out


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    df = make_fake()
    data = TMP / "scored_merged_fake.csv"
    df.to_csv(data, index=False)
    print(f"made-up file: {data} ({len(df)} rows, {(df['Funding Status'] == 'Successful').sum()} Successful)")

    print("\n=== normal run ===")
    out = TMP / "out"
    r = run("--data", str(data), "--outdir", str(out))
    print(r.stdout, r.stderr)
    check("exit code 0", r.returncode == 0)
    for f in ["06_auc.csv", "06_delta_auc.txt", "06_personas.csv", "06_agreement.txt", "06_auc.png"]:
        check(f"{f} written", (out / f).exists() and (out / f).stat().st_size > 0)
    check("prints rows read: 200", "rows read: 200" in r.stdout)

    y = (df["Funding Status"] == "Successful").to_numpy().astype(int)
    auc = pd.read_csv(out / "06_auc.csv").set_index("model")
    check("AUC(a) == pairwise AUC of -goal", np.isclose(auc.loc["a", "auc"], auc_pairs(y, -df["goal"].to_numpy())))
    check("a_all_rows: all 200 scored rows, AUC == pairwise AUC of -goal",
          np.isclose(auc.loc["a_all_rows", "auc"], auc_pairs(y, -df["goal"].to_numpy()))
          and auc.loc["a_all_rows", "n"] == 200)
    check("a_all_rows AUC == model a pooled out-of-fold AUC (exactly)",
          auc.loc["a_all_rows", "auc"] == auc.loc["a", "auc"])
    check("script labels the model (a) equality as identical by construction, not a QC check",
          "identical by construction (no fitted model), not a check" in r.stdout
          and "QC model a" not in r.stdout)
    check("Logit on log(goal) is labelled secondary, not model a",
          "goal_all_rows" not in auc.index and "a_logit" not in auc.index
          and auc.loc["a_logit_secondary", "description"].startswith("secondary, not in plan.md"))
    check("script does not read sample_numeric_clean.csv", "sample_numeric_clean" not in r.stdout)

    fold = folds_independent(y)
    X = design(df)
    pb = oof_glm(X.to_numpy(), y, fold)
    Xc = X.assign(pm=df["p_mean"] / 100).to_numpy()
    pc = oof_glm(Xc, y, fold)
    ab, ac = auc_pairs(y, pb), auc_pairs(y, pc)
    check("AUC(b) matches independent folds + GLM + pairwise AUC",
          np.isclose(auc.loc["b", "auc"], ab, atol=1e-9), f"{auc.loc['b', 'auc']} vs {ab}")
    check("AUC(c) matches independent folds + GLM + pairwise AUC",
          np.isclose(auc.loc["c", "auc"], ac, atol=1e-9), f"{auc.loc['c', 'auc']} vs {ac}")
    check("model b and c: 5 fits each, all converged",
          (auc.loc[["b", "c"], "n_fits"] == 5).all() and (auc.loc[["b", "c"], "n_not_converged"] == 0).all())

    pers = pd.read_csv(out / "06_personas.csv").set_index("persona")
    for p in PERSONAS:
        pp = oof_glm(X.assign(pm=df[f"p_{p}"] / 100).to_numpy(), y, fold)
        check(f"persona {p} AUC matches independent computation",
              np.isclose(pers.loc[p, "auc"], auc_pairs(y, pp), atol=1e-9))

    d = kv(out / "06_delta_auc.txt")
    rb = np.random.default_rng(42)
    deltas = []
    for _ in range(1000):
        i = rb.integers(0, len(y), len(y))
        deltas.append(auc_pairs(y[i], pc[i]) - auc_pairs(y[i], pb[i]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    got = d["95% bootstrap CI (2.5th, 97.5th percentile)"].strip("[]").split(", ")
    check("delta AUC point estimate matches", np.isclose(float(d["delta AUC = AUC(c) - AUC(b)"]), ac - ab, atol=1e-6))
    check("bootstrap CI matches independent bootstrap",
          np.isclose(float(got[0]), lo, atol=1e-5) and np.isclose(float(got[1]), hi, atol=1e-5),
          f"{got} vs {lo:.6f}, {hi:.6f}")
    check("made-up informative p_mean: CI lower bound > 0", float(got[0]) > 0, str(got))

    a = kv(out / "06_agreement.txt")
    # by hand: pairs g-c 0.8, g-s 0.8, c-s 0.6; mean 0.733333; all agree 120/200 = 0.6;
    # p_yes = 360/600 = 0.6, Pe = 0.52, kappa = (0.733333 - 0.52) / 0.48 = 0.444444
    check("mean pairwise agreement = 0.733333", a["mean pairwise agreement (main measure)"] == "0.733333")
    check("pairwise cautious vs social_impact = 0.600000", a["pairwise agreement cautious vs social_impact"] == "0.600000")
    check("all three agree = 0.600000", a["share of projects where all three agree"] == "0.600000")
    check("Fleiss' kappa = 0.444444",
          a["Fleiss' kappa (statsmodels aggregate_raters + fleiss_kappa, method='fleiss')"] == "0.444444")

    print("\n=== rerun: same outputs ===")
    out2 = TMP / "out_rerun"
    r2 = run("--data", str(data), "--outdir", str(out2))
    same = all((out / f).read_bytes() == (out2 / f).read_bytes()
               for f in ["06_auc.csv", "06_delta_auc.txt", "06_personas.csv", "06_agreement.txt"])
    check("second run gives identical text outputs", r2.returncode == 0 and same)

    print("\n=== bad inputs must stop the script ===")
    bad = df.copy()
    bad.loc[0, "created_at"] = "2016-01-05 10:00:00"
    bad.to_csv(TMP / "bad_year.csv", index=False)
    r = run("--data", str(TMP / "bad_year.csv"), "--outdir", str(TMP / "out_bad"))
    check("year 2016 -> nonzero exit", r.returncode != 0 and "outside 2009-2015" in r.stderr, r.stderr)
    bad = df.copy()
    bad.loc[5, "p_cautious"] = np.nan
    bad.to_csv(TMP / "bad_missing.csv", index=False)
    r = run("--data", str(TMP / "bad_missing.csv"), "--outdir", str(TMP / "out_bad"))
    check("missing p value -> nonzero exit", r.returncode != 0 and "missing values" in r.stderr, r.stderr)
    bad = df.copy()
    bad.loc[3, "p_mean"] = bad.loc[3, "p_mean"] + 5
    bad.to_csv(TMP / "bad_pmean.csv", index=False)
    r = run("--data", str(TMP / "bad_pmean.csv"), "--outdir", str(TMP / "out_bad"))
    check("p_mean not the mean of the three -> nonzero exit", r.returncode != 0, r.stderr)

    print(f"\n{'ALL PASSED' if n_fail == 0 else f'{n_fail} CHECK(S) FAILED'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

"""03_auc_goal.py — rank-based AUC of goal alone for Funding Status == "Successful".

Reads   data/derived/sample_numeric_clean.csv
Never   touches data/derived/sample_text.csv (forbidden by AGENTS.md)
Writes  results/03_auc_goal.txt  (same text as printed)

Score: -goal (a higher goal means a lower predicted probability of success).
AUC = (sum of ranks of Successful rows - n_pos*(n_pos+1)/2) / (n_pos*n_neg),
with ranks from scipy.stats.rankdata (method="average", so tied goals count 1/2).
No rows are filtered or dropped. No randomness, so no seed is needed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

SRC = Path("data/derived/sample_numeric_clean.csv")
OUT = Path("results/03_auc_goal.txt")

lines: list[str] = []


def say(x: str = "") -> None:
    lines.append(x)
    print(x)


def main() -> None:
    df = pd.read_csv(SRC, usecols=["goal", "Funding Status"])
    say(f"source: {SRC}")
    say(f"rows: {len(df)}")

    # input checks: these fail if the file has missing or unexpected values
    assert df["goal"].notna().all(), "missing goal values"
    status_values = set(df["Funding Status"].unique())
    assert status_values <= {"Successful", "Failed"}, f"unexpected Funding Status values: {status_values}"

    y = (df["Funding Status"] == "Successful").to_numpy()
    score = -df["goal"].to_numpy(dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    assert n_pos > 0 and n_neg > 0, "need both classes to compute AUC"
    say(f"Successful: {n_pos}")

    ranks = rankdata(score, method="average")
    auc = (ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    say(f"AUC (score = -goal, rank-based): {auc:.6f}")

    # QC: independent pairwise computation over all Successful x Failed pairs
    # (P(score_pos > score_neg) + 0.5 * P(tie)); fails if the rank formula is wrong.
    sp = score[y][:, None]
    sn = score[~y][None, :]
    auc_pairs = ((sp > sn).sum() + 0.5 * (sp == sn).sum()) / (n_pos * n_neg)
    ok = bool(np.isclose(auc, auc_pairs, rtol=0, atol=1e-12))
    say(f"QC rank AUC == pairwise AUC ({auc_pairs:.6f}): {'PASS' if ok else 'FAIL'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {OUT} (made by src/03_auc_goal.py)")
    assert ok, "rank-based AUC disagrees with pairwise AUC"


if __name__ == "__main__":
    main()

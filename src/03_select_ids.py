"""03_select_ids.py — choose the 200 projects to be scored by the model investors.

Reads   data/derived/sample_numeric_clean.csv  (ONLY the row_id column; the
        outcome column is never loaded, so the choice cannot depend on it)
Writes  data/derived/scored_ids.csv            (one column: row_id)
Never   touches data/derived/sample_text.csv (forbidden by AGENTS.md)

Selection: numpy.random.default_rng(42).choice(row_ids, size=200, replace=False),
where row_ids are taken in ascending order first, so the result does not depend
on the row order of the source file. Saved in ascending row_id order (the
scoring order is shuffled separately, with seed 42, in src/04_score.py).
Plan reference: plan.md, Amendment 2 (200 projects, seed 42, outcome not used).
Prints counts only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("data/derived/sample_numeric_clean.csv")
OUT = Path("data/derived/scored_ids.csv")
SEED = 42
N = 200


def main() -> None:
    df = pd.read_csv(SRC, usecols=["row_id"])
    print(f"rows read from {SRC} (column row_id only): {len(df)}")

    # input checks that can fail
    assert df["row_id"].notna().all(), "missing row_id values"
    assert df["row_id"].is_unique, "row_id is not unique in the source file"
    assert len(df) >= N, f"source has fewer than {N} rows"

    ids = np.sort(df["row_id"].to_numpy(dtype=np.int64))
    rng = np.random.default_rng(SEED)
    chosen = np.sort(rng.choice(ids, size=N, replace=False))
    print(f"rows selected: {len(chosen)} of {len(ids)} (reason: random sample of {N}, seed {SEED}, plan Amendment 2)")

    out = pd.DataFrame({"row_id": chosen})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    # QC: read the file back and check it against the source (these can fail)
    back = pd.read_csv(OUT)
    n_back = len(back)
    n_unique = back["row_id"].nunique()
    n_in_source = int(back["row_id"].isin(df["row_id"]).sum())
    print(f"QC rows in {OUT}: {n_back} (expected {N}): {'PASS' if n_back == N else 'FAIL'}")
    print(f"QC unique row_ids: {n_unique} (expected {N}): {'PASS' if n_unique == N else 'FAIL'}")
    print(f"QC row_ids found in source: {n_in_source} (expected {N}): {'PASS' if n_in_source == N else 'FAIL'}")
    assert n_back == N and n_unique == N and n_in_source == N, "QC failed"
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()

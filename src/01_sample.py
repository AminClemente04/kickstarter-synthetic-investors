"""01_sample.py — draw a fixed random sample from the raw kickstarter dataset.

Reads   data/raw/core-text-cls-kickstarter-funding/data.parquet
Writes  data/derived/sample_text.csv     (row_id, name, desc)
        data/derived/sample_numeric.csv  (row_id, goal, country, currency,
                                          deadline, created_at,
                                          disable_communication, Funding Status)

sample_text.csv is written once and is NEVER opened or printed by this or
any other script; it exists only for the user's local model.

row_id = the original positional index of the row in the raw parquet, so any
row in the sample can be traced back to the raw file without touching the
text columns.
"""

from pathlib import Path

import pandas as pd

SRC = Path("data/raw/core-text-cls-kickstarter-funding/data.parquet")
OUT_TEXT = Path("data/derived/sample_text.csv")
OUT_NUM = Path("data/derived/sample_numeric.csv")
SEED = 42  # fixed project seed
N = 3000

TEXT_COLS = ["row_id", "name", "desc"]
NUM_COLS = [
    "row_id",
    "goal",
    "country",
    "currency",
    "deadline",
    "created_at",
    "disable_communication",
    "Funding Status",
]


def main() -> None:
    df = pd.read_parquet(SRC)
    print(f"rows in raw data: {len(df)} ({SRC})")

    # simple random sample, fixed seed
    sample = df.sample(n=N, random_state=SEED)
    print(f"rows after sampling: {len(sample)} (= requested {N}, seed {SEED})")

    sample = sample.reset_index().rename(columns={"index": "row_id"})

    OUT_TEXT.parent.mkdir(parents=True, exist_ok=True)
    sample[TEXT_COLS].to_csv(OUT_TEXT, index=False)
    sample[NUM_COLS].to_csv(OUT_NUM, index=False)
    print(f"wrote {OUT_TEXT} ({len(sample)} rows; contents never read or printed)")
    print(f"wrote {OUT_NUM} ({len(sample)} rows)")

    # All statistics below are computed by reading back the saved numeric
    # file, so the printed numbers are exactly what the file contains.
    num = pd.read_csv(OUT_NUM)
    print(f"\nrow count (from {OUT_NUM}): {len(num)}")
    print("\nshare by Funding Status (% of the 3000 sample):")
    print(num["Funding Status"].value_counts(normalize=True).mul(100).round(2))
    print("\nmedian goal per Funding Status:")
    print(num.groupby("Funding Status")["goal"].median())


if __name__ == "__main__":
    main()

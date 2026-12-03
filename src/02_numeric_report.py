"""02_numeric_report.py — descriptive report from the numeric sample only.

Reads   data/derived/sample_numeric_clean.csv
Never   touches data/derived/sample_text.csv (forbidden by AGENTS.md)
Writes  results/02_numeric_report.txt  (same text as printed)

Rules enforced here:
- no rows are filtered or dropped; missing/odd values are counted, not removed
- no modelling; purely descriptive
All numbers in any write-up must be taken from results/02_numeric_report.txt,
made by this script.
"""

from pathlib import Path

import pandas as pd

SRC = Path("data/derived/sample_numeric_clean.csv")
OUT = Path("results/02_numeric_report.txt")

lines: list[str] = []


def say(x: str = "") -> None:
    lines.append(x)
    print(x)


def main() -> None:
    df = pd.read_csv(SRC)
    say(f"source: {SRC}; rows read: {len(df)}")

    assert "name" not in df.columns and "desc" not in df.columns  # guard

    # --- 1. row count ---
    say(f"\n[1] Row count: {len(df)}")

    # --- 2. outcome shares ---
    n = len(df)
    for status, c in df["Funding Status"].value_counts(dropna=False).items():
        say(f"[2] {status}: {c} rows = {c / n * 100:.1f}%")

    # --- 3. goal summary ---
    g = df["goal"]
    say(f"\n[3] goal: min={g.min():.2f} median={g.median():.2f} max={g.max():.2f}")
    say(f"[3] missing goal: {g.isna().sum()}")
    say(f"[3] goal > 1,000,000: {(g > 1_000_000).sum()} rows")
    odd = df.loc[g < 1, "row_id"]
    say(f"[3] rows with goal < 1: {len(odd)} (row_id list: {list(odd.values)})")

    # --- 4. country shares ---
    say("\n[4] country shares:")
    for country, c in df["country"].value_counts(dropna=False).items():
        say(f"[4] {country}: {c} rows = {c / n * 100:.1f}%")

    # --- 5. projects per year of created_at ---
    created = df["created_at"]
    if pd.api.types.is_numeric_dtype(created) and created.dropna().gt(1e8).all():
        year = pd.to_datetime(created, unit="s").dt.year
        say("\n[5] created_at read as unix seconds")
    else:
        year = pd.to_datetime(created).dt.year
        say("\n[5] created_at read as datetime")
    say("[5] projects per year:")
    for y, c in year.value_counts(dropna=False).sort_index().items():
        say(f"[5] {y}: {c}")

    # --- 6. other odd values ---
    say("\n[6] disable_communication values:")
    for v, c in df["disable_communication"].value_counts(dropna=False).items():
        say(f"[6] value={v}: {c}")
    flaws = df.isna().sum()
    say("[6] missing values per column:")
    for col, c in flaws.items():
        if c > 0:
            say(f"[6] {col}: {c} missing")
    if flaws.sum() == 0:
        say("[6] none")

    OUT.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {OUT} (made by src/02_numeric_report.py)")


if __name__ == "__main__":
    main()

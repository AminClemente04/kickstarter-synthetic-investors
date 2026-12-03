"""02_clean_numeric.py — clean the numeric sample for modelling.

Reads   data/derived/sample_numeric.csv
Writes  data/derived/sample_numeric_clean.csv   (new file; original untouched)
Never   opens data/derived/sample_text.csv (forbidden by AGENTS.md)

Cleaning: strips the LITERAL quotation-mark characters that were stored
around country and currency values (e.g. stored value \"US\" -> US).
Nothing else is changed: no rows are dropped, no values recoded, no
columns renamed.
"""

from pathlib import Path

import pandas as pd

SRC = Path("data/derived/sample_numeric.csv")
DEST = Path("data/derived/sample_numeric_clean.csv")


def strip_quotes(s: pd.Series) -> pd.Series:
    """'\"US\"' (4 chars incl. literal quote marks) -> 'US'."""
    return s.astype(str).str.replace('"', "", regex=False)


def value_counts_str(series: pd.Series, label: str) -> None:
    print(f"\n{label}:")
    for v, c in series.value_counts(dropna=False).items():
        print(f"  {v!r}: {c}")


assert "name" not in pd.read_csv(SRC, nrows=0).columns  # never touch text file

df = pd.read_csv(SRC)
rows_before = len(df)
print(f"rows before: {rows_before}")

value_counts_str(df["country"], "country BEFORE cleaning")
value_counts_str(df["currency"], "currency BEFORE cleaning")

df["country"] = strip_quotes(df["country"])
df["currency"] = strip_quotes(df["currency"])

# sanity check
qc = {
    "no quote marks left in country": not df["country"].str.contains('"').any(),
    "no quote marks left in currency": not df["currency"].str.contains('"').any(),
}

rows_after = len(df)
print(f"\nrows after: {rows_after} (no rows dropped; cleaning is value-level only, so before == after by design)")

value_counts_str(df["country"], "country AFTER cleaning")
value_counts_str(df["currency"], "currency AFTER cleaning")

print("\nQC checks:")
for k, v in qc.items():
    print(f"  {k}: {'PASS' if v else 'FAIL'}")

df.to_csv(DEST, index=False)
print(f"\nwrote {DEST} ({len(df)} rows); original {SRC} untouched")

# QC on the written file: re-read DEST from disk (as raw strings, so codes like
# "NA" are not turned into NaN) and check quotes and row count against SRC.
on_disk = pd.read_csv(DEST, dtype=str, keep_default_na=False)
src_rows = len(pd.read_csv(SRC, usecols=["row_id"]))
disk_ok = {
    "on-disk clean file: no quote marks in country": not on_disk["country"].str.contains('"').any(),
    "on-disk clean file: no quote marks in currency": not on_disk["currency"].str.contains('"').any(),
    f"on-disk clean file: row count {len(on_disk)} == source row count {src_rows}": len(on_disk) == src_rows,
}
print("\nQC checks on file re-read from disk:")
for k, v in disk_ok.items():
    print(f"  {k}: {'PASS' if v else 'FAIL'}")
assert all(disk_ok.values()), "QC on re-read clean file failed"

"""05_merge_scores.py — one row per scored project: investor answers + numeric columns.

Reads   data/derived/scores_log.jsonl        (made by src/04_score.py; only these keys
                                              are kept from each line: event, row_id,
                                              persona, model, model_api_version,
                                              model_returned, call_ok, parse_ok,
                                              p_funded, invest. Prompts, raw output and
                                              reasoning text are never kept or printed.)
        data/derived/scored_ids.csv          (the 200 row_ids, src/03_select_ids.py)
        data/derived/sample_numeric_clean.csv
Never   touches data/derived/sample_text.csv
Writes  data/derived/scored_merged.csv
        results/05_merge_counts.txt          (same text as printed)

Steps (row counts printed after each, with the reason):
  1. log: keep lines with event == "call" and call_ok true.
  2. model version check on every answer of step 1: (model, model_api_version,
     model_returned) must take a single value; otherwise the script stops and
     writes nothing (plan.md Amendment 5: a different version must be recorded).
  3. for each (row_id, persona) keep the last such line in file order.
  4. start from the row_ids in scored_ids.csv and merge with
     sample_numeric_clean.csv on row_id (inner; must keep all of them).
  5. drop projects with a missing answer (a persona with no call_ok line).
  6. drop projects with an unparseable answer (parse_ok not true, p_funded not a
     number in 0-100, or invest not "yes"/"no").
p_mean = mean of p_growth, p_cautious, p_social_impact. No randomness: no seed.

All paths can be changed with arguments, so the script can be tested on
made-up files (tests/test_05_scripts.py).
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PERSONAS = ["growth", "cautious", "social_impact"]
KEEP_KEYS = ["event", "row_id", "persona", "model", "model_api_version", "model_returned",
             "call_ok", "parse_ok", "p_funded", "invest"]
NUMERIC_COLS = ["row_id", "goal", "country", "currency", "created_at", "deadline",
                "disable_communication", "Funding Status"]
OUT_COLS = (NUMERIC_COLS
            + [f"p_{p}" for p in PERSONAS] + ["p_mean"]
            + [f"invest_{p}" for p in PERSONAS])

lines: list[str] = []


def say(x: str = "") -> None:
    lines.append(x)
    print(x)


def read_log(path: Path) -> tuple[list[dict], int, int]:
    """Only KEEP_KEYS of each JSON line. Returns (records, n_lines, n_bad_json)."""
    recs, n_lines, n_bad = [], 0, 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_lines += 1
            try:
                full = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            recs.append({k: full.get(k) for k in KEEP_KEYS})
            del full
    return recs, n_lines, n_bad


def valid_answer(r: dict) -> bool:
    p = r["p_funded"]
    return (r["parse_ok"] is True
            and isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= p <= 100
            and r["invest"] in ("yes", "no"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=Path("data/derived/scores_log.jsonl"))
    ap.add_argument("--ids", type=Path, default=Path("data/derived/scored_ids.csv"))
    ap.add_argument("--numeric", type=Path, default=Path("data/derived/sample_numeric_clean.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/derived/scored_merged.csv"))
    ap.add_argument("--counts", type=Path, default=Path("results/05_merge_counts.txt"))
    args = ap.parse_args()

    # ---- 1. log lines -> answered calls
    recs, n_lines, n_bad = read_log(args.log)
    say(f"log: {args.log}")
    say(f"log lines read: {n_lines}; not valid JSON (skipped): {n_bad}")
    calls = [r for r in recs if r["event"] == "call"]
    say(f"lines with event == 'call': {len(calls)} (dropped {len(recs) - len(calls)}: other events, e.g. retry_429)")
    ok = [r for r in calls if r["call_ok"] is True]
    say(f"calls with call_ok true: {len(ok)} (dropped {len(calls) - len(ok)}: failed calls)")
    unknown = sorted({r["persona"] for r in ok} - set(PERSONAS), key=str)
    if unknown:
        sys.exit(f"stopping: unexpected persona values in log: {unknown}")

    # ---- 2. model version check
    versions = Counter((r["model"], r["model_api_version"], r["model_returned"]) for r in ok)
    say("model versions among call_ok answers (model, model_api_version, model_returned): count")
    for v, n in versions.most_common():
        say(f"  {v}: {n}")
    if len(versions) != 1:
        say(f"MODEL VERSION CHECK FAILED: {len(versions)} different versions; nothing written")
        args.counts.parent.mkdir(parents=True, exist_ok=True)
        args.counts.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sys.exit(1)
    say("model version check: PASS (one version for every answer)")

    # ---- 3. last call_ok line per (row_id, persona)
    last: dict[tuple[int, str], dict] = {}
    for r in ok:
        last[(int(r["row_id"]), r["persona"])] = r
    say(f"(row_id, persona) pairs after keeping the last call_ok line: {len(last)} "
        f"(dropped {len(ok) - len(last)}: earlier duplicates of the same pair)")

    # ---- 4. scored ids + numeric columns
    ids = pd.read_csv(args.ids)
    say(f"row_ids in {args.ids}: {len(ids)}; unique: {ids['row_id'].nunique()}")
    if ids["row_id"].duplicated().any():
        sys.exit("stopping: duplicated row_id in scored_ids")
    num = pd.read_csv(args.numeric, usecols=NUMERIC_COLS,
                      dtype={c: str for c in NUMERIC_COLS if c not in ("row_id", "goal")})
    say(f"rows in {args.numeric}: {len(num)}")
    if num["row_id"].duplicated().any():
        sys.exit("stopping: duplicated row_id in numeric file")
    df = ids[["row_id"]].merge(num, on="row_id", how="inner", validate="one_to_one")
    say(f"projects after merging scored_ids with numeric file on row_id: {len(df)} "
        f"(dropped {len(ids) - len(df)}: row_id not in numeric file)")
    if len(df) != len(ids):
        sys.exit("stopping: some scored row_ids are missing from the numeric file")

    n_outside = len({rid for rid, _ in last} - set(df["row_id"]))
    say(f"projects in the log but not in scored_ids (ignored): {n_outside}")

    # ---- 5. missing answers
    missing = {rid: [p for p in PERSONAS if (rid, p) not in last] for rid in df["row_id"]}
    has_missing = df["row_id"].map(lambda rid: bool(missing[rid]))
    for p in PERSONAS:
        say(f"  projects with no answer for {p}: {sum(p in m for m in missing.values())}")
    before = len(df)
    df = df[~has_missing].copy()
    say(f"projects after dropping those with any missing answer: {len(df)} (dropped {before - len(df)})")

    # ---- 6. unparseable answers
    bad = df["row_id"].map(lambda rid: [p for p in PERSONAS if not valid_answer(last[(rid, p)])])
    for p in PERSONAS:
        say(f"  projects with an unparseable answer for {p}: {sum(p in b for b in bad)}")
    before = len(df)
    df = df[bad.map(len) == 0].copy()
    say(f"projects after dropping those with any unparseable answer: {len(df)} (dropped {before - len(df)})")

    # ---- build columns
    for p in PERSONAS:
        df[f"p_{p}"] = df["row_id"].map(lambda rid: last[(rid, p)]["p_funded"]).astype(float)
        df[f"invest_{p}"] = df["row_id"].map(lambda rid: last[(rid, p)]["invest"])
    df["p_mean"] = df[[f"p_{p}" for p in PERSONAS]].mean(axis=1)
    df = df[OUT_COLS].sort_values("row_id").reset_index(drop=True)

    # output checks that can fail
    assert df["row_id"].is_unique, "duplicated row_id in output"
    assert df[OUT_COLS].notna().all().all(), "missing values in output"
    assert df["p_mean"].between(0, 100).all(), "p_mean outside 0-100"
    for p in PERSONAS:
        assert df[f"invest_{p}"].isin(["yes", "no"]).all(), f"invest_{p} not yes/no"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    say(f"final projects: {len(df)}; columns: {len(df.columns)}")
    say(f"written: {args.out}")
    args.counts.parent.mkdir(parents=True, exist_ok=True)
    args.counts.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {args.counts}")


if __name__ == "__main__":
    main()

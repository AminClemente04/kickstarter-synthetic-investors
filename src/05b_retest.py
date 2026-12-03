"""05b_retest.py — test-retest agreement of the model investors (plan.md Amendment 1, Checks).

Reads   data/derived/retest_log.jsonl   (second run on the retest projects)
        data/derived/scores_log.jsonl   (main run)
        From each line only these keys are kept: event, row_id, persona, model,
        model_api_version, model_returned, call_ok, parse_ok, p_funded, invest.
        Prompts, raw output and reasoning text are never kept or printed.
Never   touches data/derived/sample_text.csv
Writes  results/05b_retest.txt  (same text as printed)

Per log: keep lines with event == "call" and call_ok true; for each
(row_id, persona) keep the last one in file order; keep only parseable answers
(parse_ok true, p_funded a number in 0-100, invest "yes"/"no").
Model versions of both logs are printed; if they are not one and the same
version, the script stops (a retest on another version is not a retest).
Compared pairs: (row_id, persona) present in both logs after these steps.
Per persona (and all personas pooled): number of pairs, share of pairs with the
same invest answer, mean absolute difference in p_funded (percentage points).
No randomness: no seed.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PERSONAS = ["growth", "cautious", "social_impact"]
KEEP_KEYS = ["event", "row_id", "persona", "model", "model_api_version", "model_returned",
             "call_ok", "parse_ok", "p_funded", "invest"]

lines: list[str] = []


def say(x: str = "") -> None:
    lines.append(x)
    print(x)


def valid_answer(r: dict) -> bool:
    p = r["p_funded"]
    return (r["parse_ok"] is True
            and isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= p <= 100
            and r["invest"] in ("yes", "no"))


def load(path: Path, label: str) -> tuple[dict[tuple[int, str], dict], Counter]:
    """Last parseable call_ok answer per (row_id, persona), and the version counts."""
    recs, n_bad = [], 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                full = json.loads(line)
            except json.JSONDecodeError:
                n_bad += 1
                continue
            recs.append({k: full.get(k) for k in KEEP_KEYS})
            del full
    say(f"{label}: {path}")
    say(f"  lines read: {len(recs) + n_bad}; not valid JSON (skipped): {n_bad}")
    ok = [r for r in recs if r["event"] == "call" and r["call_ok"] is True]
    say(f"  call lines with call_ok true: {len(ok)} (dropped {len(recs) - len(ok)}: other events or failed calls)")
    versions = Counter((r["model"], r["model_api_version"], r["model_returned"]) for r in ok)
    last: dict[tuple[int, str], dict] = {}
    for r in ok:
        last[(int(r["row_id"]), r["persona"])] = r
    say(f"  pairs after keeping the last call_ok line: {len(last)} (dropped {len(ok) - len(last)}: earlier duplicates)")
    good = {k: r for k, r in last.items() if valid_answer(r)}
    say(f"  pairs with a parseable answer: {len(good)} (dropped {len(last) - len(good)}: unparseable)")
    return good, versions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retest", type=Path, default=Path("data/derived/retest_log.jsonl"))
    ap.add_argument("--main", type=Path, default=Path("data/derived/scores_log.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("results/05b_retest.txt"))
    args = ap.parse_args()

    rt, v_rt = load(args.retest, "retest log")
    mn, v_mn = load(args.main, "main log")

    say("model versions (model, model_api_version, model_returned): count")
    for label, v in (("retest", v_rt), ("main", v_mn)):
        for k, n in v.most_common():
            say(f"  {label}: {k}: {n}")
    all_versions = set(v_rt) | set(v_mn)
    if len(all_versions) != 1:
        say(f"MODEL VERSION CHECK FAILED: {len(all_versions)} different versions across the two logs; no comparison made")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sys.exit(1)
    say("model version check: PASS (same single version in both logs)")

    common = sorted(set(rt) & set(mn))
    say(f"pairs in both logs (compared): {len(common)}; only in retest log: {len(set(rt) - set(mn))}")
    unknown = sorted({p for _, p in common} - set(PERSONAS), key=str)
    if unknown:
        sys.exit(f"stopping: unexpected persona values: {unknown}")
    say(f"projects compared: {len({rid for rid, _ in common})}")

    say("")
    say(f"{'persona':<15}{'n_pairs':>8}{'share_same_invest':>19}{'mean_abs_diff_p':>17}")
    for p in PERSONAS + ["all"]:
        keys = [k for k in common if p == "all" or k[1] == p]
        n = len(keys)
        if n == 0:
            say(f"{p:<15}{0:>8}{'n/a':>19}{'n/a':>17}")
            continue
        same = sum(rt[k]["invest"] == mn[k]["invest"] for k in keys) / n
        mad = sum(abs(float(rt[k]["p_funded"]) - float(mn[k]["p_funded"])) for k in keys) / n
        say(f"{p:<15}{n:>8}{same:>19.3f}{mad:>17.2f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()

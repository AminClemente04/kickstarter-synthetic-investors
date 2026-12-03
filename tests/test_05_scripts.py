"""Tests for src/05_merge_scores.py and src/05b_retest.py on small made-up files.

No real project text and no real data file is read: the logs, scored_ids and
numeric CSV are written here by hand into tests/tmp_05/ (overwritten each run).
Each log line also has fake "prompt" and "raw_output" fields, to check that
they never reach the output.

Run: uv run python tests/test_05_scripts.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tests" / "tmp_05"
V = {"model": "fake-model", "model_api_version": "v-test-1", "model_returned": "fake-model"}

n_fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global n_fail
    n_fail += not cond
    print(f"{'PASS' if cond else 'FAIL'}: {name}{' -- ' + detail if detail and not cond else ''}")


def call(rid, persona, p, inv, call_ok=True, parse_ok=True, **over):
    rec = {"event": "call", "row_id": rid, "persona": persona, **V, "call_ok": call_ok,
           "parse_ok": parse_ok if call_ok else False,
           "p_funded": p if call_ok and parse_ok else None,
           "invest": inv if call_ok and parse_ok else None,
           "prompt": "MADE-UP PROMPT", "raw_output": "MADE-UP OUTPUT"}
    rec.update(over)
    return json.dumps(rec)


def retry(rid, persona):
    return json.dumps({"event": "retry_429", "row_id": rid, "persona": persona, **V,
                       "call_ok": False, "http_status": 429})


def write(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


MAIN_LOG = [
    # row 1: growth answered twice (keep the later 40), then a later failed call (ignored)
    call(1, "growth", 10, "no"), call(1, "growth", 40, "yes"), call(1, "growth", None, None, call_ok=False),
    call(1, "cautious", 20, "no"), call(1, "social_impact", 60, "yes"),
    # row 2: cautious first failed, then answered
    call(2, "growth", 70, "yes"), call(2, "cautious", None, None, call_ok=False),
    call(2, "cautious", 30, "no"), call(2, "social_impact", 50, "no"),
    # row 3: social_impact only failed -> missing -> dropped
    call(3, "growth", 30, "no"), call(3, "cautious", 30, "no"),
    call(3, "social_impact", None, None, call_ok=False),
    # row 4: growth unparseable -> dropped
    call(4, "growth", None, None, parse_ok=False), call(4, "cautious", 50, "yes"), call(4, "social_impact", 50, "yes"),
    # row 5: with 429 retries
    retry(5, "growth"), retry(5, "growth"), call(5, "growth", 10, "no"),
    call(5, "cautious", 5, "no"), call(5, "social_impact", 15, "no"),
    # row 6: parse_ok true but p_funded out of range -> treated as unparseable -> dropped
    call(6, "growth", 90, "yes"), call(6, "cautious", 180, "yes"), call(6, "social_impact", 85, "yes"),
    # row 8: all answered, invest values fine
    call(8, "growth", 0, "no"), call(8, "cautious", 100, "yes"), call(8, "social_impact", 50, "no"),
    # row 99: answered but not in scored_ids -> ignored
    call(99, "growth", 50, "yes"), call(99, "cautious", 50, "yes"), call(99, "social_impact", 50, "yes"),
    '{"event": "call", "row_id": 7, "persona": "gro',  # truncated line (bad JSON)
]

RETEST_LOG = [
    call(1, "growth", 50, "yes"), call(1, "cautious", 20, "yes"), call(1, "social_impact", 60, "yes"),
    call(2, "growth", 70, "yes"), call(2, "cautious", 40, "no"), call(2, "social_impact", 50, "yes"),
    call(4, "growth", 40, "yes"),        # main answer unparseable -> not compared
    call(4, "cautious", 99, "no"), call(4, "cautious", 50, "yes"),  # keep the later one
    call(50, "growth", 10, "no"),        # not in main log -> not compared
    call(2, "social_impact", None, None, call_ok=False),  # later failure: ignored
]


def run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "src" / script), *args],
                          cwd=ROOT, capture_output=True, text=True)


def test_merge() -> None:
    print("\n=== 05_merge_scores.py: normal case ===")
    log = write(TMP / "scores_log.jsonl", MAIN_LOG)
    ids = write(TMP / "scored_ids.csv", ["row_id", "1", "2", "3", "4", "5", "6", "8"])
    num = write(TMP / "numeric.csv", [
        "row_id,goal,country,currency,deadline,created_at,disable_communication,Funding Status",
        *[f"{i},{1000 * i}.0,US,USD,2014-0{i}-10 10:00:00,2014-0{i}-01 10:00:00,False,"
          f"{'Successful' if i % 2 else 'Failed'}" for i in range(1, 10)],
    ])
    out, counts = TMP / "merged.csv", TMP / "merge_counts.txt"
    for f in (out, counts):
        f.unlink(missing_ok=True)
    r = run("05_merge_scores.py", "--log", str(log), "--ids", str(ids), "--numeric", str(num),
            "--out", str(out), "--counts", str(counts))
    print(r.stdout, r.stderr)
    check("exit code 0", r.returncode == 0)
    df = pd.read_csv(out, dtype={"disable_communication": str})
    expected_cols = ["row_id", "goal", "country", "currency", "created_at", "deadline",
                     "disable_communication", "Funding Status", "p_growth", "p_cautious",
                     "p_social_impact", "p_mean", "invest_growth", "invest_cautious", "invest_social_impact"]
    check("columns named and ordered exactly", list(df.columns) == expected_cols, str(list(df.columns)))
    check("rows kept are 1, 2, 5, 8", df["row_id"].tolist() == [1, 2, 5, 8], str(df["row_id"].tolist()))
    r1 = df.set_index("row_id").loc[1]
    check("row 1 keeps the LAST call_ok growth answer (40, yes)",
          (r1["p_growth"], r1["invest_growth"]) == (40, "yes"), str((r1["p_growth"], r1["invest_growth"])))
    check("row 1 p_mean = (40+20+60)/3 = 40", abs(r1["p_mean"] - 40) < 1e-9, str(r1["p_mean"]))
    r8 = df.set_index("row_id").loc[8]
    check("row 8 p_mean = 50 and invest values", abs(r8["p_mean"] - 50) < 1e-9
          and [r8["invest_growth"], r8["invest_cautious"], r8["invest_social_impact"]] == ["no", "yes", "no"])
    check("row 2 cautious after a failed call = 30", df.set_index("row_id").loc[2, "p_cautious"] == 30)
    check("numeric columns carried over (row 5 goal 5000, Successful, created 2014-05-01)",
          df.set_index("row_id").loc[5, ["goal", "Funding Status", "created_at"]].tolist()
          == [5000.0, "Successful", "2014-05-01 10:00:00"])
    text = out.read_text() + counts.read_text() + r.stdout
    check("no prompt or raw output text in outputs", "MADE-UP" not in text)
    c = counts.read_text()
    for s in ["not valid JSON (skipped): 1", "dropped 2: other events",
              "dropped 3: failed calls", "dropped 1: earlier duplicates",
              "projects in the log but not in scored_ids (ignored): 1",
              "projects with no answer for social_impact: 1",
              "any missing answer: 6 (dropped 1)", "any unparseable answer: 4 (dropped 2)",
              "model version check: PASS"]:
        check(f"counts file says '{s}'", s in c)

    print("\n=== 05_merge_scores.py: two model versions ===")
    log2 = write(TMP / "scores_log_2versions.jsonl",
                 MAIN_LOG[:-1] + [call(8, "growth", 1, "no", model_api_version="v-test-2")])
    out.unlink(missing_ok=True)
    r = run("05_merge_scores.py", "--log", str(log2), "--ids", str(ids), "--numeric", str(num),
            "--out", str(out), "--counts", str(counts))
    print(r.stdout, r.stderr)
    check("stops with exit code 1", r.returncode == 1)
    check("no merged file written", not out.exists())
    check("counts file reports the failed check", "MODEL VERSION CHECK FAILED" in counts.read_text())

    print("\n=== 05_merge_scores.py: a scored row_id missing from the numeric file ===")
    ids2 = write(TMP / "scored_ids_extra.csv", ["row_id", "1", "2", "12345"])
    r = run("05_merge_scores.py", "--log", str(log), "--ids", str(ids2), "--numeric", str(num),
            "--out", str(out), "--counts", str(counts))
    check("stops with nonzero exit code", r.returncode != 0, r.stdout)
    check("no merged file written", not out.exists())


def test_retest() -> None:
    print("\n=== 05b_retest.py: normal case ===")
    main_log = write(TMP / "scores_log.jsonl", MAIN_LOG)
    rt_log = write(TMP / "retest_log.jsonl", RETEST_LOG)
    out = TMP / "retest.txt"
    out.unlink(missing_ok=True)
    r = run("05b_retest.py", "--retest", str(rt_log), "--main", str(main_log), "--out", str(out))
    print(r.stdout, r.stderr)
    check("exit code 0", r.returncode == 0)
    rows = {}
    for line in out.read_text().splitlines():
        parts = line.split()
        if parts and parts[0] in ("growth", "cautious", "social_impact", "all") and len(parts) == 4:
            rows[parts[0]] = (int(parts[1]), float(parts[2]), float(parts[3]))
    # hand-computed expectations (see comments in RETEST_LOG / MAIN_LOG)
    expected = {"growth": (2, 1.000, 5.00),          # r1 |50-40|, r2 0; invest same, same
                "cautious": (3, 0.667, 3.33),        # r1 0 (yes vs no), r2 10, r4 0
                "social_impact": (2, 0.500, 0.00),   # r1 same, r2 yes vs no
                "all": (7, 0.714, 2.86)}             # 5/7 same; 20/7
    for p, e in expected.items():
        check(f"{p}: n, share same invest, mean abs diff = {e}", rows.get(p) == e, str(rows.get(p)))
    check("only-in-retest pairs counted (row 50 growth, row 4 growth)", "only in retest log: 2" in out.read_text())
    check("no prompt or raw output text in outputs", "MADE-UP" not in out.read_text() + r.stdout)

    print("\n=== 05b_retest.py: retest on a different model version ===")
    rt2 = write(TMP / "retest_log_v2.jsonl", [call(1, "growth", 50, "yes", model_api_version="v-test-2")])
    out.unlink(missing_ok=True)
    r = run("05b_retest.py", "--retest", str(rt2), "--main", str(main_log), "--out", str(out))
    print(r.stdout, r.stderr)
    check("stops with exit code 1", r.returncode == 1)
    check("output reports the failed check, with no table",
          "MODEL VERSION CHECK FAILED" in out.read_text() and "n_pairs" not in out.read_text())


def main() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    test_merge()
    test_retest()
    print(f"\n{'ALL PASSED' if n_fail == 0 else f'{n_fail} CHECK(S) FAILED'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

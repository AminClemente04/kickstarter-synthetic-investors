"""Tests for personas.parse_answer on six made-up strings (no project text).

Run: uv run python tests/test_parse_answer.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from personas import parse_answer  # noqa: E402

# (made-up raw output, expected parse_ok, expected p_funded, expected invest)
CASES = [
    ('{"p_funded": 70, "invest": "yes"}', True, 70, "yes"),
    ('  {"invest": "no", "p_funded": 0}\n', True, 0, "no"),
    ('{"p_funded": 150, "invest": "yes"}', False, None, None),   # out of range
    ('{"p_funded": "70", "invest": "maybe"}', False, None, None),  # wrong types/values
    ("p_funded: 70, invest: yes", False, None, None),             # not JSON
    ('{"p_funded": 55, "invest": "yes"', False, None, None),      # truncated JSON
]


def main() -> None:
    n_fail = 0
    for i, (raw, ok, p, inv) in enumerate(CASES, 1):
        r = parse_answer(raw)
        passed = (r["parse_ok"], r["p_funded"], r["invest"]) == (ok, p, inv)
        n_fail += not passed
        print(f"case {i}: parse_ok={r['parse_ok']} p_funded={r['p_funded']} invest={r['invest']} "
              f"error={r['parse_error']!r} -> {'PASS' if passed else 'FAIL'}")
    print(f"{len(CASES) - n_fail}/{len(CASES)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

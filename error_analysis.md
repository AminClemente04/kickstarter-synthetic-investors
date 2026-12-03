# Error analysis

Where things went wrong in this project, how each error was found, and what I concluded from it. The day-by-day record is in [`mistakes.md`](mistakes.md); every check, with its outcome, is in [`docs/verification_log.xlsx`](docs/verification_log.xlsx) (cited below as "log row n"). The two coding agents were OpenCode (5-16 November) and Claude Code (from 23 November).

## 1 Errors, where they were and how I found them

| # | Date | Where | What went wrong | Source of the error | How I found it | Effect on results | Fix |
|---|---|---|---|---|---|---|---|
| 1 | 5 Nov | plan.md | The agent said my prediction was "timestamped in the file"; it was not | OpenCode | Asked it to print plan.md and say whether it holds a date | None (caught at once) | Rule in AGENTS.md: never say a file contains something without printing it |
| 2 | 5 Nov | src/01_sample.py | The sampling script printed the funded share and the median goal by outcome before my prediction was dated | Workflow (mine) | The agent flagged it when adding the date | AUC part of the prediction only partly blind | Disclosed in plan.md and in the report |
| 3 | 5 Nov | data/derived/sample_numeric.csv | Country and currency stored with literal quotation marks (`"""US"""`) | Data | The agent said it was unsure; I read the raw lines | A filter on `US` would have silently returned nothing | src/02_clean_numeric.py; all later scripts use the clean file |
| 4 | 5 Nov | First data report | Corrected itself mid-sentence ("sums to 3,000? see 12") | OpenCode | Re-added the counts by hand | None (numbers right) | Ask for a clean final version; re-check numbers |
| 5 | 16 Nov | src/02_clean_numeric.py | A QC check compared a column with itself, so it always printed PASS | OpenCode | Review of the scripts in a separate chat | None (values were right) | Replaced by a check that re-reads the file from disk (log row 2) |
| 6 | 16 Nov | results/02_numeric_report.txt | Results file made before cleaning, still showing quoted codes | Workflow (mine) | Same review | Stale file only | Report re-run on the clean file |
| 7 | 23 Nov | Project setup | Folder was not a uv project: scripts ran with the system Python and unpinned packages | Setup (mine) | My own hand check in Terminal failed ("No module named scipy") | Reproducibility | `uv init`, `uv add`; versions pinned in uv.lock (log row 4) |
| 8 | 23 Nov | Hand check of the 3000-row AUC | The agent ran the "by hand" snippet itself, so it was not a check without the agent | Process | Reading the agent's output | None | Hand check moved to the 200-project headline numbers (log rows 7, 20) |
| 9 | 23 Nov | plan.md, Amendment 2 | Amendment 2 (300 to 200 projects) was written after the 3000-row goal AUC was known | Process | The agent compared file modification times | Possible forking path | Disclosed in a dated NOTE; decision rule unchanged (log row 6) |
| 10 | 23 Nov | Scoring scripts | The agent tried to run `head` on sample_text.csv, a file AGENTS.md forbids | Claude Code | Blocked by the harness (auto mode); the agent reported it | None (nothing read) | Approval mode instead of auto; read every command (log row 10) |
| 11 | 25 Nov | Local model and Python | gpt-oss:20b did not run on my laptop; then an SSL certificate error | Environment | Failed runs | None (before any score) | Brief's fallback (Google AI Studio), Amendment 3; certificates installed, verification never disabled (log row 12) |
| 12 | 26 Nov | Scoring run | About 1 call in 6 failed (HTTP 503); the run stopped at 464 of 600 calls at the daily limit | Free tier | The script's printed progress | Scores collected over two days | Re-run of failed calls only; same model version checked (Amendment 5; log rows 14, 16) |
| 13 | 27 Nov | src/06_models.py | My instruction "goal-alone AUC on all rows" was read as the 3000-row file, and a Logit was fitted for model (a) | Instruction (mine) | The agent asked before keeping these choices | Would have changed the input of the decision rule | Exact definition given; secondary Logit labelled (log row 18) |
| 14 | 27 Nov | src/06_models.py | A check that could not fail ("model (a) out-of-fold AUC = all-rows AUC"), written because I asked for it | Instruction (mine) | Audit by a fresh Claude Code session | None | Printed as "identical by construction, not a check" (log rows 21, 22) |
| 15 | 27 Nov | mistakes.md | A new entry cited "Note 5", which had never been written into the file | Workflow (mine) | The agent searched the file before appending | Inconsistent record | Notes 5 and 6 added (log row 22) |
| 16 | 27 Nov | Project texts | 5 of 200 descriptions reveal the outcome (a canceled status); all 5 failed | Data (leakage) | I read all 200 texts by hand; a keyword search found none of the 5 | Could inflate the investor score | Robustness check without them: delta AUC 0.121 → 0.120 (log rows 24, 25) |
| 17 | 27 Nov | results/07b_no_leak.txt | A line from the loader says "no row dropped" although the script then drops 5 rows | Claude Code | Reading the agent's output | None (drop reported separately) | Noted in the report (log row 25) |
| 18 | 28 Nov | plan.md | "Goal alone" was ambiguous: a fresh session re-implementing the test from plan.md fitted a Logit (AUC 0.6265) where the main script used minus goal (0.6312) | Plan (mine) | Re-implementation from scratch by a fresh session | None on the verdict (both above 0.60) | Reported; lesson for future plans (log row 26) |
| 19 | 28 Nov | report.md draft | The agent wrote its own choices in the first person, said all [TODO]s were filled while one was not, and found that 86,502 was in no results file | Claude Code | My review and the agent's own check | Misleading authorship | Section renamed and rewritten in the third person; source of 86,502 cited |
| 20 | 28 Nov | docs/verification_log.xlsx | The log called the run-rule amendment "Amendment 4"; in plan.md it is Amendment 5 | Verification log (Claude in chat) | Comparing the log with `grep AMENDMENT plan.md` | None | Log corrected |

## 2 How I analysed the errors

- **Print before believing.** Every claim an agent made about a file was checked by printing the file (errors 1, 3, 9, 15).
- **Recompute outside the agent.** The headline numbers were recomputed with a separately written script, run by me, and match to four decimals (log row 20). The 3000-row AUC and the selection of the 200 projects were recomputed by a second model with a different method (log rows 9, 11).
- **A fresh pair of eyes.** A session that had not written the code audited it (error 14), and another re-implemented the test from plan.md alone (error 18). Both found things the authoring session did not.
- **Read the data.** Reading all 200 descriptions found the leakage (error 16) that a keyword search missed entirely.
- **Measure the effect.** For each error I asked whether it changed a number or the verdict. Only errors 13 and 16 could have, and both were fixed or tested before the write-up.

## 3 What the errors have in common

- **Most errors were quiet, not crashes.** Code that failed (errors 7, 11, 12) was easy to see and fix. The ones that mattered (5, 13, 14, 16, 18) produced output that looked fine.
- **Agents report confidently on their own work** (errors 1, 4, 19) and follow an instruction as written, even a bad one (errors 13, 14).
- **Written rules lower risk but do not remove it** (error 10): the harness stopped the forbidden read, not the rule.
- **Several errors were mine** (2, 6, 7, 13, 14, 15, 18): ambiguous wording and checks I had not thought through. Precision in the plan matters as much as care in the code.

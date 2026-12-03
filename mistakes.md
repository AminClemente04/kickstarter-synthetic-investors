## Mistake 1 (5 Nov 2026)
What went wrong: After writing plan.md, the agent (OpenCode) said my prediction was "timestamped in the file". I had not asked for a timestamp.
How I found out: I asked it to print plan.md and say whether it contains a date. It did not, and the agent then retracted the claim.
Why it matters: The prediction is only credible if it is dated before the analysis. A confident but false statement about its own work could have gone unnoticed.
Rule added to AGENTS.md: Never say a file contains something (a date, a number, a section) without printing it first to show it.

## Note 2 (5 Nov 2026)
What happened: The sampling script printed the funded share and the median goal per group before my prediction was dated. My line said "before any analysis", which was not exactly true.
How I found out: The agent (OpenCode) flagged it itself when it added the date line.
What I did: I rewrote the line in plan.md to say exactly what had been seen. The AUC prediction is still valid because no model had been run.
Lesson: Sampling scripts should print only row counts. Descriptive statistics by outcome come after the plan is dated.

## Note 3 (5 Nov 2026): quotation marks stored inside values
What happened: In data/derived/sample_numeric.csv the country and currency values are stored with literal quotation marks inside them (the file shows """US""").
How I found out: OpenCode's data report said it was not sure about it. I checked the raw lines of the file and confirmed it.
Why it matters: Any grouping by country would use "US" with quotes, and a filter written as US would silently return nothing.
Fix: src/02_clean_numeric.py writes sample_numeric_clean.csv without the quotes. All later scripts use the clean file.

## Note 4 (5 Nov 2026): messy report
What happened: OpenCode's first data report corrected itself in the middle of a sentence (items 6, 11, 12: "sums to 3,000? see 12") and left unclear wording in its list of analysis choices.
How I found out: I re-added the country and year counts by hand. The numbers were right, but the report was not clean enough to hand in as written.
Lesson: The agent writes with confidence first and corrects itself later. I should ask for a clean final version and re-check any number before using it.

## Mistake (23 November 2026): attempted to read a forbidden file
What went wrong: While writing the scoring scripts, Claude Code included a `head` command on data/derived/sample_text.csv, which AGENTS.md explicitly forbids.
How I found out: Claude Code's auto mode blocked the command; the agent then reported it in its summary and re-ran the command without that part.
Why it matters: A written rule did not stop the agent; the harness did. Without the block, project text would have been sent to a hosted model.
Lesson: Rules in AGENTS.md reduce but do not prevent violations. For forbidden files I rely on the harness (permissions) and on reading every command before approving it.

## Note (25 November 2026): planned local model replaced
What happened: gpt-oss:20b via Ollama did not run reliably on my laptop. I switched to the brief's fallback, Google AI Studio free tier (gemini-3.5-flash-lite), recorded in plan.md Amendment 3 before any score existed.
Then: the first test failed before any call with an SSL certificate error, because the python.org Python on macOS had no certificates. I fixed it by running "Install Certificates.command", not by disabling verification.
Result: a 1-project test (3 calls) ran with 0 failures; the API reports model version 3.5-flash-lite-07-2026.

## Note (26 November 2026): free-tier limits
What happened: about 1 call in 6 failed with HTTP 503 (server unavailable), and the main run stopped at 464 of 600 calls when the free tier's daily request limit was reached.
How I found out: the script's printed progress (call failures, 300-second waits, then every remaining call failing).
Why it matters: the scores are collected over more than one day; I check that the model version is the same in every run.
Fix: failed calls are re-run the next day; the script skips calls already answered.

## Note 5 (found 16 November 2026, fixed 23 November 2026): a check that could not fail
What went wrong: In src/02_clean_numeric.py, written by OpenCode, the QC line "country values unchanged apart from quotes" compared the cleaned column with itself, so it always printed PASS.
How I found out: I asked Claude, in a separate chat, to review the scripts on 16 November.
Fix (23 November): replaced with a check that re-reads the clean file from disk and can fail; no value changed (results/02_numeric_report.txt has the same numbers).
Lesson: a PASS printed by the agent does not mean the check tests anything.

## Note 6 (found 16 November 2026, fixed 23 November 2026): stale results file
What happened: results/02_numeric_report.txt had been made from the file before cleaning and still showed country codes with quotation marks.
Fix: the report script now reads the clean file and was re-run. This was a gap in my workflow, not an agent error.

## Mistake (27 November 2026): a check that could not fail, from my own instruction
What went wrong: I asked the agent to check that model (a)'s pooled out-of-fold AUC equals its AUC on all rows. Model (a) has no fitted parameters, so both are the same scores in a different order and the check always passes. It broke the AGENTS.md rule that every QC check must be able to fail.
How I found out: an audit of the scripts by a fresh Claude Code session, which had not written the code.
Why it matters: the same kind of error as Note 5 (OpenCode), this time in my instructions. The agent that wrote the code followed the instruction without flagging it.
Fix: the line is now printed as "identical by construction, not a check". No number changed.
Lesson: before asking for a check, I ask myself how it could fail.

## Hand reading (27 November 2026)
The plan fixed 30 descriptions; after seeing the results I decided to read all 200 scored projects myself, without the agent. 5 of 200 reveal the outcome, all through a canceled status in the project text, and all 5 failed. A keyword search flagged 4 other descriptions, none a real clue, and missed all 5 real ones. Lesson: leakage was found only by reading, not by searching.

## Reflection (final)
Pattern. Across both agents, the errors were confident claims about their own work that I could only disprove by printing, recomputing or asking a fresh reviewer: OpenCode said a file was timestamped when it was not (Mistake 1) and wrote a check that could not fail (Note 5); Claude Code tried to read a forbidden file despite an explicit rule, and was stopped by the harness, not by the rule; and I wrote an instruction that produced another check that could not fail, which the agent followed without comment.
Why. The agents optimise for completing the instruction as written. A written rule lowers the risk of a violation but does not remove it; an ambiguous instruction ("all rows") gets a plausible reading, not necessarily mine. The agent that writes code does not audit its own assumptions; a fresh session that did not write the code found what the first one missed.
What worked. Asking before changes to plan.md; dated amendments written before any score; logs kept separate from results; recomputing the headline numbers outside the agent (all matched to four decimals); an audit by a fresh session; reading all 200 descriptions by hand; and robustness checks clearly labelled as decided after seeing the results.
What I would do next time. Write the exact decision-rule computation in plan.md before any code; ask "how could this check fail?" before requesting one; run every agent in approval mode, not auto; budget for the free tier's limits (server errors and a daily cap stopped the run once); read the texts by hand before scoring, not after; and always pair the agent that writes code with a fresh session that audits it.

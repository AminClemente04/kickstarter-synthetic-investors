# Synthetic investors on Kickstarter

Do language-model "investors" that read only a Kickstarter project's title and short description predict whether it gets funded, and do they add anything beyond the funding goal?

Individual AI project for 20595 Business Analytics (Bocconi University), idea 11 of the course brief ("Synthetic investors"). Author: Clemente Amin Cavallaro.

## Result in short

On 200 randomly chosen projects (created 2009-2015), three model investors (growth, cautious and social-impact personas of `gemini-3.5-flash-lite`) raised the cross-validated AUC of a logistic model with goal, country and year from 0.598 to 0.719 (delta AUC 0.121, 95% CI [0.0505, 0.196]). By the decision rule written before any score existed, my theory that the investors add only a little is **rejected**. Robustness checks decided afterwards show that the gain is clearly above 0 but not robustly above the 0.05 threshold. Full details, limits and verification are in the report.

## Where to find each part

| Required part | Where |
|---|---|
| **Code** of the agents | [`src/`](src) (every script, numbered in the order it runs), [`tests/`](tests), [`check/`](check); the agents' instructions in [`AGENTS.md`](AGENTS.md) and [`CLAUDE.md`](CLAUDE.md); the persona prompts and model settings in [`codebook.md`](codebook.md) |
| **README** | this file |
| **Error analysis** | [`error_analysis.md`](error_analysis.md): every error, where it was, how I found it and analysed it, and its effect. Day-by-day record in [`mistakes.md`](mistakes.md) |
| **Reflection** (one page) | [`reflection.md`](reflection.md) |

Also:

| File | What it is |
|---|---|
| [`report.md`](report.md) | The full analysis: question, theory, method, results, verdict, robustness, limits, verification |
| [`plan.md`](plan.md) | Question, theory, dated prediction and every dated amendment and note, written before the results they concern |
| [`docs/verification_log.xlsx`](docs/verification_log.xlsx) | Every check: what, how, against what, by whom, and the outcome |
| [`results/`](results) | Every table and figure, each made by one script |

## Repository layout

```
AGENTS.md            standing instructions for the coding agent
plan.md              question, theory, decision rule, amendments
mistakes.md          agent errors and how they were found
report.md            final write-up
codebook.md          the three persona prompts, word for word, and model settings
data/README.md       every column, its meaning and units
data/derived/        numeric files made by the scripts (no project text)
src/                 code, numbered in the order it runs
tests/               tests run on made-up data
error_analysis.md    errors: where, how found, how analysed
reflection.md        one-page reflection
check/               check_by_hand.py: headline numbers recomputed outside the agent
results/             every table and figure, each made by one script
docs/                verification log
```

## Data

MulTaBench `BIN_TEXT_KICKSTARTER_FUNDING` (86,502 projects), from Hugging Face; `src/fetch_kickstarter_funding.py` downloads it into `data/raw/`. Raw data, project titles and descriptions, and the model logs (which contain them) are **not** in this repository. Only numeric derived files are included.

## How to reproduce

Requires [uv](https://docs.astral.sh/uv/). Install the pinned packages with `uv sync`.

From the numeric files in this repository (no API key or project text needed):

```
uv run python src/06_models.py         # main analysis      -> results/06_*
uv run python src/07_robustness.py     # robustness checks  -> results/07_robustness.txt
uv run python src/07b_no_leak.py       # without 5 leaking projects -> results/07b_no_leak.txt
uv run python src/08_rerun.py          # independent re-implementation -> results/08_rerun.txt
uv run python check/check_by_hand.py   # headline numbers recomputed outside the agent
```

From scratch (downloads the data and calls the Gemini API, so it needs a Google AI Studio key in a local `.env` file as `GEMINI_API_KEY=...`, never committed):

```
uv run python src/fetch_kickstarter_funding.py
uv run python src/01_sample.py
uv run python src/02_clean_numeric.py
uv run python src/02_numeric_report.py
uv run python src/03_auc_goal.py
uv run python src/03_select_ids.py
uv run python src/04_score.py --n 200 --log data/derived/scores_log.jsonl
uv run python src/05_merge_scores.py
```

Model answers depend on the model version (`3.5-flash-lite-07-2026` in this run); a later version may give different scores.

## Use of AI

Code was written by coding agents (OpenCode, then Claude Code) under the rules in `AGENTS.md`; every change to `plan.md` was authorised and dated. Investor scores come from `gemini-3.5-flash-lite` via Google AI Studio's free tier. The report was drafted with Claude Code and edited with the help of Claude (chat); error_analysis.md and reflection.md were drafted with Claude (chat) from the project records and reviewed by me. How each output was checked is in `docs/verification_log.xlsx`.

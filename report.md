# Do model investors predict Kickstarter funding beyond the funding goal?

Final write-up, 20595 Business Analytics, Individual AI Project. Clemente Amin Cavallaro, student ID 3384964, 6 December 2026

*Drafted with Claude Code from the project files and checked against docs/verification_log.xlsx; edited with the help of Claude (chat) and reviewed by me.*

## Summary

**Question.** Do language-model "investors" that read only a Kickstarter project's title and description predict whether it gets funded, and do they add anything beyond the funding goal?

**What I did.** 200 randomly chosen projects (created 2009-2015) were scored by gemini-3.5-flash-lite in three personas (growth, cautious, social impact). I compared cross-validated AUCs of logistic models with goal, country and year, with and without the mean investor score, against a decision rule written before any score existed (sections 2-4).

**Result.** Adding the investor score raised the AUC from 0.598 to 0.719: delta AUC 0.121, 95% CI [0.0505, 0.196]. Goal alone reached 0.631, below my predicted 0.65-0.70. The three personas barely agreed with each other: mean pairwise agreement 0.537, Fleiss' kappa 0.010 (section 5).

**Verdict.** By the pre-registered rule, my theory that the investors add only a little is rejected. Robustness checks decided after seeing the results show that the gain is clearly above 0 but not robustly above the 0.05 threshold (sections 6-7).

**Verification.** The headline numbers were recomputed outside the coding agent and match to four decimals; a fresh session audited the code and re-implemented the test from the plan alone; I read all 200 texts by hand and found 5 that reveal the outcome, and removing them barely changes the result (sections 7 and 10).

**How numbers are cited.** Every result is copied from a file in `results/`, with the script that made it, as `(results/FILE; src/SCRIPT)`. In the prose, values are rounded to 3 decimals; tables give values to at most 6 decimals (the exact values are in the cited file). A few process facts (dates, pilot counts, call failures) are not results and do not exist in `results/`; for those the source is named explicitly (plan.md, mistakes.md or docs/verification_log.xlsx) and they are marked *(process record, not in results/)*.

---

## 1 Question and theory

**Question** (plan.md): Do model investors reading only a Kickstarter project's title and description predict whether it gets funded, and do they add anything beyond the funding goal?

**Theory** (plan.md): The funding goal explains most of the difference between funded and failed projects (higher goals fail more). Model investors add only a small amount on top of it, because pitch text is a weak signal compared with how ambitious the goal is.

The project follows idea 11 of the brief ("Synthetic investors"): model investors with different theses rate the projects, and their ratings are compared with what actually happened.

Kickstarter pitches are short and written to persuade, so many of them sound promising whatever later happens to the project. The funding goal, by contrast, is a hard number that captures how many backers a project needs; I therefore expected it to contain more useful information than the wording of the pitch.

## 2 What would prove me wrong, and the prediction

**What would prove me wrong** (plan.md, written 5 November 2026): "If adding the model investors' scores to a logistic regression that already has goal, country and year improves the AUC by more than 0.05, or if goal alone gives an AUC below 0.60, the theory is wrong."

**Decision rule** (plan.md, Amendment 1, 23 November 2026, unchanged by every later amendment): "theory rejected if goal-alone AUC < 0.60 or if the delta AUC estimate is > 0.05. If the CI includes 0.05 I report "inconclusive". A CI above 0 and below 0.05 is consistent with "small"."

**Prediction** (plan.md, written 5 November 2026): goal alone gives an AUC of about 0.65 to 0.70, and the model investors agree with each other on less than 70% of projects.

**What I had already seen when I wrote it** (plan.md and mistakes.md Note 2). The prediction was written after `src/01_sample.py` had printed the share of Successful and Failed projects and the median goal per group in the 3000-row sample (descriptive only). No model, AUC or investor score had been computed. The AUC part of the prediction is therefore *partly informed*; the agreement part is *fully blind*. A second disclosure (plan.md NOTE, 23 November 2026, 18:28 CET): before any investor score existed, I computed the goal-alone AUC on all 3000 sampled rows, 0.609 (results/03_auc_goal.txt; src/03_auc_goal.py). Amendment 2 (the switch from 300 to 200 scored projects, 18:22) was written after that file existed (17:47), but the change followed the instructor's instruction and the decision rule was not changed. The delta-AUC test stayed blind, because no investor score existed at that point.

## 3 Data and sample

- **Source.** MulTaBench `BIN_TEXT_KICKSTARTER_FUNDING` (data/README.md), Kickstarter projects with outcome `Funding Status` = "Successful" or "Failed". The full dataset has 86,502 projects (dataset card `data/raw/core-text-cls-kickstarter-funding/README.md`: "Rows: 86502").
- **3000-row sample.** A simple random sample of 3000 rows, `df.sample(n=3000, random_state=42)` in `src/01_sample.py` (code printed; not re-run). The sample has 3000 rows: 2043 Failed (68.1%) and 957 Successful (31.9%); goal ranges from 1.00 to 50,000,000.00 with a median of 5000.00, in the project's own currency; 2 rows have goal > 1,000,000; no missing values in any column (results/02_numeric_report.txt; src/02_numeric_report.py). Countries: US 2562 (85.4%), GB 223 (7.4%), CA 113 (3.8%), AU 51, NL 20, NZ 13, IE 6, DK 6, SE 5, NO 1. Projects per year of `created_at`: 2009: 15, 2010: 124, 2011: 342, 2012: 514, 2013: 566, 2014: 1023, 2015: 416 (same file).
- **Cleaning.** `src/02_clean_numeric.py` removes literal quotation marks stored inside the `country` and `currency` values (they were stored as `"""US"""`; mistakes.md Note 3) and writes `data/derived/sample_numeric_clean.csv`. No row is dropped: the report reads 3000 rows from the clean file (results/02_numeric_report.txt). The cleaning QC check originally compared the column with itself and could not fail; it was replaced with a check that re-reads the file from disk (mistakes.md Note 5). Timezone of `created_at` and `deadline` is not stated in the data; I am not sure what it is (data/README.md).
- **200 scored projects.** 200 row_ids chosen with `numpy default_rng(42).choice` without replacement, without loading the outcome (`src/03_select_ids.py`; plan.md Amendment 2). After merging the model answers: 200 projects, 0 dropped for missing answers, 0 dropped for unparseable answers (results/05_merge_counts.txt; src/05_merge_scores.py). Among them: 68 Successful and 132 Failed; 172 US and 28 Other; created in 2009-2012: 59, 2013: 48, 2014: 71, 2015: 22 (results/07_robustness.txt; src/07_robustness.py, which reloads the data with the loader of src/06_models.py). Currencies among the 200: USD 172, GBP 13, AUD 7, CAD 6, DKK 1, NZD 1 (results/07_robustness.txt).

## 4 Method

**Model and version.** Investor scores come from Google AI Studio's free tier, model `gemini-3.5-flash-lite`, through the Gemini API (plan.md Amendment 3; codebook.md). Every one of the 600 answers used reports the same version, `3.5-flash-lite-07-2026`, and the merge script checks this (results/05_merge_counts.txt; src/05_merge_scores.py). Settings (codebook.md): temperature 0, seed 42, `responseMimeType` JSON, thinking level "minimal", no tools (no Google Search grounding, no URL context, no code execution), so the model cannot look up the outcome. codebook.md records that whether this model accepts thinking level "minimal" and whether seed 42 makes answers repeatable was not checked before the run. The test-retest result in section 5 shows that, in practice, the answers were repeatable.

**Switch from gpt-oss to Google AI Studio, and why.** The plan named `gpt-oss:20b` via Ollama on my own laptop. It did not run reliably, so, following the brief's fallback ("Google AI Studio's free tier with a Flash-Lite model if your laptop is too slow"), I switched to gemini-3.5-flash-lite. The switch is recorded in plan.md Amendment 3 (25 November 2026, 17:45 CET), before any investor score existed. Under Google's EU terms, prompts are not used to improve Google's products (plan.md Amendment 3; brief, "Data, keys and privacy"). The first test failed with an SSL certificate error and was fixed by installing certificates, not by disabling verification (mistakes.md).

**Running the scoring** *(process record, not in results/)*. A pilot on 30 projects (90 calls, 25 November) answered 86 of 90 calls, with 0 unparseable answers and 18 HTTP 503 server errors; its scores were discarded and never opened (plan.md Amendments 4 and 5). The main run stopped at 464 of 600 calls when the free tier's daily limit was reached, and the remaining 136 calls were run on 27 November with the same model version (plan.md Amendment 5; docs/verification_log.xlsx rows 14 and 16). In the final log, 136 failed calls and 32 non-call events (e.g. rate-limit retries) were dropped, leaving 600 answered calls (results/05_merge_counts.txt).

**Personas** (codebook.md, word for word in the file). One system prompt, identical except for the persona text: *growth* (large potential audience, growth, scalable products), *cautious* (risk-averse, clear and realistic plans, modest scope), *social impact* (social, cultural or community value even when financial return is uncertain). Each persona is a separate call. The model sees only the title and short description, never goal, country, year or outcome, and answers `{"p_funded": 0-100, "invest": "yes"/"no"}`. An answer counts as parseable only if it is exactly one JSON object of that form; nothing is repaired. Project order is shuffled with seed 42.

**Variables** (plan.md Amendment 1).
- Outcome: `Funding Status` (Successful = 1).
- log(goal), with goal in the project's own currency, not converted.
- Country: US vs "Other".
- Year of `created_at` in four groups: 2009-2012, 2013, 2014, 2015.
- Main investor score: the mean of the three personas' `p_funded`, entered as `p_mean/100`. Each persona alone is secondary.

**Models.** (a) goal alone: score = minus goal, no fitted model; (b) logistic regression on log goal + country_US + year dummies; (c) model (b) + the main investor score. A logistic regression on log(goal) is also reported, labelled "secondary, not in plan.md" (results/06_auc.csv).

**Cross-validation.** 5-fold stratified cross-validation: for each class separately, row positions are permuted with `numpy default_rng(42)` and fold = position mod 5. Out-of-fold predictions are pooled and one AUC is computed per model (plan.md Amendment 1; src/06_models.py). Main quantity: delta AUC = AUC(c) - AUC(b). Every logistic fit in the main analysis converged: 5 fits per model, 0 not converged, 0 with warnings (results/06_auc.csv; results/06_personas.csv).

**Bootstrap.** 95% percentile CI from 1000 resamples of projects, `numpy default_rng(42).integers(0, n, n)`. The AUCs are recomputed on the pooled out-of-fold predictions, **without refitting the models** (results/06_delta_auc.txt; src/06_models.py). This CI therefore leaves out variation from fitting and from the fold split; section 7 checks this.

**Agreement.** Per project, each persona's yes/no. Main measure: mean pairwise agreement. Also reported: the share of projects where all three agree, and Fleiss' kappa (plan.md Amendment 1).

## 5 Results

All results in this section are for the 200 scored projects (68 Successful).

**Parse quality and repeatability.** 0 of 600 answers were unparseable and 0 projects were dropped (results/05_merge_counts.txt; src/05_merge_scores.py). In the test-retest on 30 projects (90 project-persona pairs), the `invest` answer was the same in 100% of pairs (share 1.000) and the mean absolute difference in `p_funded` was 0.00, for every persona (results/05b_retest.txt; src/05b_retest.py). The model gives the same answer to the same input; this says nothing about whether the answer is right.

**AUCs** (pooled 5-fold out-of-fold; results/06_auc.csv, results/06_delta_auc.txt, results/06_personas.csv; src/06_models.py; figure results/06_auc.png):

| Model | AUC |
|---|---|
| (a) goal alone, score = -goal | 0.631239 |
| secondary, not in plan.md: Logit on log goal | 0.626504 |
| (b) log goal + country + year | 0.597538 |
| (c) (b) + mean investor score | 0.718806 |
| (b) + growth persona only | 0.698084 |
| (b) + cautious persona only | 0.674521 |
| (b) + social impact persona only | 0.724543 |

![Cross-validated AUC by model (results/06_auc.png; src/06_models.py)](results/06_auc.png)

For comparison, the goal-alone AUC on all 3000 sampled rows (no folds, in-sample) is 0.608877 (results/03_auc_goal.txt; src/03_auc_goal.py). This is a description only; the decision rule uses the cross-validated value on the scored projects (plan.md NOTE, 23 November 2026).

**Delta AUC** (results/06_delta_auc.txt; src/06_models.py): AUC(c) - AUC(b) = **0.121268**, 95% bootstrap CI **[0.050507, 0.195783]**, with 0 resamples left out for having one class only.

Each persona on its own also raises the AUC of (b): growth +0.101, cautious +0.077, social impact +0.127 (results/06_personas.csv; src/06_models.py). These are secondary results.

Model (b) has a lower AUC than goal alone (0.598 vs 0.631). Adding country and year to goal did not improve prediction in these 200 projects. I am not sure why. One possible reason is that, with 200 projects, five extra coefficients add estimation noise; I did not test this.

**Agreement between personas** (results/06_agreement.txt; src/06_models.py):

| Quantity | Value |
|---|---|
| share invest = yes, growth | 0.195000 |
| share invest = yes, cautious | 0.195000 |
| share invest = yes, social impact | 0.730000 |
| agreement growth vs cautious | 0.810000 |
| agreement growth vs social impact | 0.385000 |
| agreement cautious vs social impact | 0.415000 |
| **mean pairwise agreement (main)** | **0.536667** |
| all three agree | 0.305000 |
| Fleiss' kappa | 0.009783 |

The social-impact persona says "yes" far more often than the other two. Growth and cautious agree with each other on 81% of projects but disagree with social impact on most. Fleiss' kappa is close to 0, so overall agreement on yes/no is about what chance would give with these yes-rates. Despite this, every persona's `p_funded` adds predictive value on top of model (b).

Interpretation, without causal claims. In this sample, the model investors' probability scores *predict* funding better than goal, country and year alone. This does not show that the pitch text causes funding, nor that the model "understands" pitches: the gain could also come from the model having seen these 2009-2015 pages in training, or from text that reveals the outcome (section 8).

## 6 Comparison with the prediction and the decision rule

| Rule or prediction (plan.md, as written) | Result (file; script) | Verdict applied exactly as written |
|---|---|---|
| Theory rejected if goal-alone AUC < 0.60 | Goal alone, CV, 200 projects: 0.631239 (results/06_auc.csv; src/06_models.py). For description: 0.608877 on 3000 rows (results/03_auc_goal.txt; src/03_auc_goal.py) | Not met (0.631 ≥ 0.60). The theory is not rejected on this criterion. |
| Theory rejected if the delta AUC estimate is > 0.05 | Delta AUC 0.121268 (results/06_delta_auc.txt; src/06_models.py) | **Met (0.121 > 0.05). Theory rejected.** |
| If the CI includes 0.05, report "inconclusive" | 95% CI [0.050507, 0.195783] (results/06_delta_auc.txt; src/06_models.py) | The CI does not include 0.05 (lower bound 0.050507 > 0.05). Not "inconclusive". |
| A CI above 0 and below 0.05 is consistent with "small" | Same CI | Not met (upper bound 0.196 > 0.05). |
| Prediction: goal alone gives an AUC of about 0.65 to 0.70 (partly informed) | 0.631 (CV, 200 projects); 0.609 (3000 rows) | Wrong: both values are below the predicted range. |
| Prediction: investors agree on less than 70% of projects (fully blind) | Mean pairwise agreement 0.536667; all three agree 0.305000 (results/06_agreement.txt; src/06_models.py) | Correct: agreement is below 70%. |

**Verdict of the decision rule, as written in plan.md: the theory is rejected.** The delta AUC estimate (0.121) is > 0.05, and its 95% CI [0.0505, 0.196] does not include 0.05.

The CI lower bound (0.050507, results/06_delta_auc.txt) is above 0.05 by only 0.0005 (plan.md NOTE, 27 November 2026, 18:29 CET). The bootstrap behind it does not refit the models (section 4). **The robustness checks in section 7 show that the gain is clearly above 0 but not robustly above 0.05.** Those checks were decided after seeing the results and do not change the verdict above.

I consider the rejection substantive in the sense that the investor scores improve prediction clearly relative to the pre-specified baseline. However, it is narrow with respect to the 0.05 threshold: the main confidence interval only clears that threshold by 0.0005, and several post-hoc robustness checks include it. The original claim that goal explains most of the difference is also too strong, because goal alone reaches an AUC of only 0.631 in the scored sample.

## 7 Robustness checks (decided after seeing the results)

> **All checks in this section were decided after seeing the main results** (plan.md NOTEs of 27 November 2026, 18:29 and 20:40 CET). Every line of both results files is labelled "[robustness check, decided after seeing results]". They are reported as robustness checks only and **do not change the decision rule of Amendment 1 or its verdict.**

Before each check, both scripts reproduce the main delta 0.121268 and CI [0.050507, 0.195783] exactly (QC: PASS in results/07_robustness.txt and results/07b_no_leak.txt).

**Why these checks.** The CI lower bound was only 0.0005 above 0.05, and the main bootstrap does not refit the models (plan.md NOTE 18:29). Reading all 200 texts by hand found 5 that reveal the outcome (plan.md NOTE 20:40).

| Check (file; script) | n (Successful) | Delta AUC | 95% interval | Includes 0.05? | Includes 0? |
|---|---|---|---|---|---|
| Main analysis, for reference (results/06_delta_auc.txt; src/06_models.py) | 200 (68) | 0.121268 | [0.050507, 0.195783] | No | No |
| (a) 10,000 resamples, no refit, seed 1 (results/07_robustness.txt; src/07_robustness.py) | 200 (68) | 0.121268 | [0.051965, 0.193714] | No | No |
| (a) seed 2 | 200 (68) | 0.121268 | [0.049588, 0.192694] | **Yes** | No |
| (a) seed 3 | 200 (68) | 0.121268 | [0.050515, 0.194942] | No | No |
| (a) seed 4 | 200 (68) | 0.121268 | [0.050714, 0.195601] | No | No |
| (a) seed 5 | 200 (68) | 0.121268 | [0.050769, 0.192980] | No | No |
| (a) seed 42 | 200 (68) | 0.121268 | [0.049285, 0.193277] | **Yes** | No |
| (b) refit bootstrap: 500 resamples, folds redrawn, (b) and (c) refitted (results/07_robustness.txt; src/07_robustness.py) | 200 (68) | mean 0.119366 | [0.028344, 0.241006] | **Yes** | No |
| (c) USD projects only, country dropped (results/07_robustness.txt; src/07_robustness.py) | 172 (60) | 0.132887 | [0.055412, 0.214361] | No | No |
| (d) without the 5 projects whose text reveals the outcome, no refit (results/07b_no_leak.txt; src/07b_no_leak.py) | 195 (68) | 0.119500 | [0.047541, 0.197494] | **Yes** | No |
| (d) same, refit bootstrap, 500 resamples (results/07b_no_leak.txt; src/07b_no_leak.py) | 195 (68) | mean 0.114389 | [0.020766, 0.252878] | **Yes** | No |

Notes on the checks:
- (a) Only the number of resamples and the seed change. With 10,000 resamples, 2 of 6 seeds give a lower bound below 0.05. Whether the CI excludes 0.05 depends on the seed (results/07_robustness.txt).
- (b) In the refit bootstrap, 364 of 5000 logistic fits did not converge. They were kept and counted (results/07_robustness.txt). With the 5 leaking projects removed, 292 of 5000 did not converge (results/07b_no_leak.txt). I am not sure how much the non-converged fits affect these intervals.
- (c) Currency mixing does not explain the gain. In USD-only projects, AUC (a) 0.605134, (b) 0.594643, (c) 0.727530 (results/07_robustness.txt).
- (d) All 5 dropped projects are Failed (row_ids 16955, 32445, 62544, 66187, 67742; results/07b_no_leak.txt). Without them, AUC (a) 0.625232, (b) 0.599815, (c) 0.719314. The delta barely moves (0.121268 → 0.119500), so the leaking projects do not explain the gain. However, the no-refit CI now includes 0.05. Under the wording of the rule this subsample would read "inconclusive", but the rule is applied only to the pre-registered analysis (section 6).

**Verdict of the decision rule, as written in plan.md (unchanged): the theory is rejected.** Read plainly, the robustness checks show that **the gain from the investor score is clearly above 0 but not robustly above 0.05**. Every interval in the table excludes 0. Five of the eleven intervals, including both refit bootstraps, include 0.05.

## 8 Limits

- **Training-data contamination.** The projects date from 2009 to 2015 (results/02_numeric_report.txt). The model may have seen these Kickstarter pages, or reports about them, in training and may partly *remember* outcomes instead of *judging* pitches. Disabling tools prevents live look-ups, not memory. I cannot measure this with the data I have. I am not sure how large the effect is.
- **5 of 200 texts reveal the outcome.** Reading all 200 by hand found 5 projects whose text shows a canceled status, all Failed (plan.md NOTE 20:40; results/07b_no_leak.txt). A keyword search flagged 4 other projects, none a real clue, and missed all 5 (mistakes.md, "Hand reading"). Removing them barely changes the delta (section 7), but leakage I did not spot by reading may remain. The plan fixed 30 hand-read descriptions; reading all 200 was decided after seeing the results.
- **Model investors are not backers.** The personas are prompts to one language model, not Kickstarter backers or real investors. Their yes/no answers are not investment decisions, and their disagreement (kappa 0.009783, results/06_agreement.txt) reflects the prompts at least as much as any real difference in investor theses.
- **200 projects and a wide CI.** With 68 Successful projects, the 95% CI of the delta spans [0.0505, 0.196] (results/06_delta_auc.txt), and its position relative to 0.05 is fragile (section 7). The result holds for this sample and this model version (3.5-flash-lite-07-2026). It may not generalise to other samples or model versions.
- **Bootstrap without refit.** The pre-registered CI resamples the pooled out-of-fold predictions and does not refit the models or redraw folds, so it understates uncertainty. The refit version is wider: [0.028344, 0.241006] (results/07_robustness.txt).
- **Currencies.** Goal is in the project's own currency and is not converted: 172 USD projects and 28 in 5 other currencies (results/07_robustness.txt). The USD-only check (section 7) suggests this does not drive the result, but log(goal) mixes units in the main models.
- **No causal claims.** This is a prediction study on observational data. Nothing here shows that goal size, pitch text or anything the model reads *causes* funding. "Adds predictive value" is the strongest claim the design supports.
- **Other limits.** The 3000-row sample is a single random draw from 86,502 projects (dataset card, section 3). The created_at timezone is unknown (data/README.md). The AUC prediction was partly informed (section 2). Personas see only `name` and `desc`, a short description, not the full campaign page. The three personas are prompts to the same model, so their scores are not independent evidence from three separate investors.
- **Data shared with a model outside the brief's list.** For verification, I sent numeric files (sample_numeric_clean.csv, scored_ids.csv) to Claude in a separate chat, and once a file that also contained project titles and descriptions (only its label columns were read). The data are public Kickstarter projects with no personal data, but Claude is not among the models listed in the brief's privacy rule 1.

## 9 Reflection: where the agents went wrong, why, and what it implies

Two coding agents were used: OpenCode (5-16 November) and Claude Code (Claude Opus 5.5, from 23 November, with the instructor's approval; plan.md Amendment 1). The record is in mistakes.md and docs/verification_log.xlsx.

**What went wrong.**
1. *False claim about its own work* (OpenCode, mistakes.md Mistake 1). The agent said the prediction was "timestamped in the file"; printing plan.md showed it was not. Rule added: never say a file contains something without printing it.
2. *A QC check that could not fail* (OpenCode, mistakes.md Note 5). The cleaning check compared a column with itself and always printed PASS. It was found only by a review in a separate chat.
3. *Attempt to read a forbidden file* (Claude Code, mistakes.md, 23 November; verification log row 10). Despite an explicit AGENTS.md rule, the agent included a `head` on `sample_text.csv`. The harness (auto mode) blocked it, not the rule and not me.
4. *An ambiguous instruction given a plausible but wrong reading* (Claude Code, verification log row 18). "Goal-alone AUC on all rows" was read as the 3000-row file, and a Logit was fitted for model (a). The agent asked before keeping these choices, which is how it was caught.
5. *A check that could not fail, from my own instruction* (mistakes.md, 27 November). I asked for "model (a) out-of-fold AUC = all-rows AUC", which is identical by construction. The agent that wrote the code followed it without comment; a fresh Claude Code session found it in an audit (verification log row 21).
6. *Smaller output problems.* A results line saying "no row dropped in this script" in 07b_no_leak.txt refers only to the loading step, although that script then drops 5 rows (verification log row 25). A test still looked for a removed line after the audit fix (verification log row 22). OpenCode's first data report corrected itself mid-sentence (mistakes.md Note 4).
7. *plan.md was not precise enough for model (a)* (verification log rows 18 and 26). plan.md says only "goal alone". Two agents read the same words two ways: the agent that wrote src/06_models.py first fitted a Logit on log(goal) (row 18; the final script uses minus goal with no fitted model), and the fresh session that wrote src/08_rerun.py fitted a Logit on log(goal) (row 26).

**What the agents did well** (as a contrast). Claude Code flagged on its own numbers it had not printed (verification log row 1). It found that Amendment 2 was written after the 3000-row AUC was known (row 6), and it flagged that AGENTS.md names only `sample_numeric_clean.csv` while the analysis uses a file derived from it (row 23).

**Why.** The pattern (mistakes.md, "Reflection (final)"): the agents optimise for completing the instruction as written. They state results about their own work with confidence before checking them. They give an ambiguous instruction a plausible reading, not necessarily mine. They do not audit the assumptions in code they wrote themselves. A written rule lowers the risk of a violation but does not remove it.

**What surprised me.** I expected the risky part of the project to be code that crashes. It was not: everything that crashed was easy to see and fix. The problems that mattered were quiet ones: a check that always printed PASS, two words in my own plan ("goal alone") that two agents read in two different ways, and five project descriptions that gave the outcome away, which no keyword search found. Each of them produced output that looked fine. I also spent more time checking the agent's work than asking it to do the analysis, and I think that was the right balance: the numbers I trust most are the ones I recomputed outside the agent. Finally, the result itself surprised me. I expected the pitch text to add almost nothing; the model investors added more than I had allowed for, even if I cannot say by how much.

**What it implies for relying on an agent next time** (from mistakes.md):
- Treat any claim an agent makes about its own work as unverified until it is printed or recomputed outside the agent.
- Write the exact decision-rule computation (which rows, which score, which CI) in the plan before any code.
- Before asking for a QC check, ask "how could this fail?"
- Pair the agent that writes code with a fresh session that audits it.
- Rely on harness permissions (approval mode, not auto) for hard constraints like forbidden files, not on written rules alone.
- Read texts by hand *before* scoring, not after.
- Budget for free-tier limits.

Not done: running the main analysis twice (step by step and by the agent alone), and labelling items by hand before seeing any model label. Instead I read all 200 descriptions by hand for outcome clues, after seeing the results (mistakes.md).

Next time, I would trust an agent with repetitive work such as drafting code, formatting output, running clearly specified calculations and flagging possible inconsistencies. I would not trust it on its own to interpret an ambiguous instruction, decide that a quality check is meaningful, report that a file or result has been verified, or handle a hard constraint such as a forbidden file. For those tasks I would define the decision rule in detail, inspect the relevant output myself, and use a separate fresh session to audit the work.

## 10 Verification

Source: docs/verification_log.xlsx (sheets "Verification log", 26 rows; "Key numbers"; "Step status"). Three kinds of checker appear there, and they are not equally strong. The log itself says that a check by Claude (chat) "checks only the text I paste; it does not open the project files. This is a check by a second model, NOT a check by hand."

| What was checked | How | Against what | Checked by | Outcome |
|---|---|---|---|---|
| Every headline number for the 200 projects: AUC (a), (b), (c), delta and its CI, each persona, mean pairwise agreement, all-three agreement, Fleiss' kappa (log row 20) | `check/check_by_hand.py`, written independently of the coding agent (separate chat, tested on made-up data on 16 and 19 November before any score existed), run by me in Terminal on scored_merged.csv; it imports no project script | results/06_auc.csv, 06_delta_auc.txt, 06_personas.csv, 06_agreement.txt (src/06_models.py) | Me (Terminal) | **OK: all match to the 4 decimals printed**: 0.6312, 0.5975, 0.7188, 0.1213, [0.0505, 0.1958], 0.6981, 0.6745, 0.7245, 0.5367, 0.3050, 0.0098 |
| Goal-alone AUC on 3000 rows and sample counts (log row 9) | Pairwise count over 957 × 2043 = 1,955,151 pairs in plain Python (csv module), a different method from the agent's rank formula | results/03_auc_goal.txt, results/02_numeric_report.txt | Claude (chat), second model | OK: 0.608877; 3000 rows, 957 Successful, US 2562, goal min/median/max match. My own hand check of this number stayed PENDING (log row 8: wrong folder) and was replaced by the 200-project check above |
| Selection of the 200 projects (log row 11) | Re-ran the stated method (default_rng(42).choice on sorted row_ids) independently | data/derived/scored_ids.csv | Claude (chat), second model | OK: reproduced exactly; 68 Successful, 172 US |
| Model switch and setup (log rows 12-17) | I ran the scoring myself and read only the printed summaries, never the logs | plan.md Amendments 3-5 | Me (Terminal) + Claude (chat) | OK: one model version (3.5-flash-lite-07-2026) in every run; 600/600 answered; retest 90/90 |
| Merge and analysis scripts (log row 21) | Line-by-line audit by a fresh Claude Code session that had not written the code | plan.md, AGENTS.md | Agent (fresh session) + Claude (chat) | **PROBLEM**: a QC check that could not fail (from my instruction). Also: the decision rule is not printed by any script; the CI lower bound is close to 0.05 and comes from a no-refit bootstrap; currencies are not converted. No number affected; after the fixes, all four 06 result files are byte-identical (log row 22) |
| Main test re-implemented from scratch (log row 26) | A fresh Claude Code session wrote and ran src/08_rerun.py from plan.md only, without opening src/06_models.py or the earlier results; output in results/08_rerun.txt | results/06_auc.csv, 06_delta_auc.txt, 06_agreement.txt (src/06_models.py) | Agent (fresh session) + Claude (chat) | OK: identical to 4 decimals for model (b) 0.5975, model (c) 0.7188, delta AUC 0.1213, CI [0.0505, 0.1958], mean pairwise agreement 0.5367, all three agree 0.3050, Fleiss' kappa 0.0098. **Difference** for model (a): 0.6265 vs 0.6312, because the fresh session fitted a Logit on log(goal) while src/06_models.py uses minus goal; plan.md says only "goal alone". Both are above 0.60, so the verdict does not change |
| Outcome clues in the text (log row 24) | I read the title and description of all 200 scored projects myself, without the agent | plan.md Amendment 1 (hand reading for outcome clues) | Me, by hand | **PROBLEM**: 5 of 200 reveal the outcome (all Failed); the keyword search missed all 5 → robustness check (d) |
| Forbidden-file access (log row 10) | Harness permission block in auto mode | AGENTS.md | Harness | **PROBLEM**: blocked; nothing was read |
| Robustness checks (log rows 23, 25) | Each script first reproduces the main delta and CI exactly (QC PASS) | results/06_delta_auc.txt | Agent + Claude (chat) | OK (agent and second model only) |
| Test-retest, parse rate, robustness numbers ("Key numbers" sheet) | Agent's scripts only | results/05b_retest.txt, 05_merge_counts.txt, 07_robustness.txt, 07b_no_leak.txt | Agent | Not recomputed outside the agent: "pending" in the sheet |

**What this verification does and does not cover.**
- The pre-registered headline numbers (section 6) were recomputed outside the agent, with an independently written script, and match. This is the strongest check in the project.
- The 3000-row numbers were checked only by a second model, not by me.
- The robustness numbers (section 7) and the test-retest were checked only by the agent's own reproduction checks and a second model's reading. They were not independently recomputed.
- The "Key numbers" sheet uses a tolerance of 0.05% of the value for its "Match" columns (the log's own assumption).

---

## Choices made by the coding agent (Claude Code) in drafting this report

1. **Sources outside results/.** The figure 86,502 is not in any file in `results/`. The agent took it from the dataset card `data/raw/core-text-cls-kickstarter-funding/README.md` ("Rows: 86502"), printed it to confirm, and cites the dataset card as its source (sections 3 and 8). It did not re-run `src/01_sample.py` (forbidden by AGENTS.md).
2. **Process facts.** Process facts that are not results (dates, pilot counts, 464 of 600 calls, server errors) are cited from plan.md, mistakes.md or docs/verification_log.xlsx and labelled as process records.
3. **Rounding.** Prose rounds to 3 decimals; tables give at most 6 decimals, and the 16-digit AUCs in results/06_auc.csv are rounded to 6. The verification table quotes the 4-decimal values recorded in the verification log.
4. **Which goal-alone AUC the rule uses.** The rule's goal-alone threshold is applied to the cross-validated AUC on the 200 scored projects (0.631), as plan.md's NOTE of 23 November says. The 3000-row value (0.609) is shown as a description. Both are ≥ 0.60, so the choice does not change the verdict.
5. **Order of the rule's clauses.** The agent applied "delta estimate > 0.05 → rejected" and "CI includes 0.05 → inconclusive" together. Since the main CI excludes 0.05, they do not conflict here. The rule was not applied to the robustness subsamples.
6. **"Includes 0.05" in section 7** means lower bound ≤ 0.05 ≤ upper bound, read directly from the printed bounds.
7. **The secondary Logit on log(goal)** (0.627) is reported only as labelled in results/06_auc.csv; it plays no role in the verdict. The same value is model (a) in the from-scratch re-run (results/08_rerun.txt, src/08_rerun.py; section 10).
8. **The hypothesis for (b) < (a)** (estimation noise with 200 rows) is labelled as untested.
9. **Files not opened.** The agent did not open docs/GUIDA_PROGETTO.md, sample_text.csv, .env, any log file, data/derived/hand_read_200.* or scored_merged.csv, and no text column. It read results/06_auc.png as an image and found it matches results/06_auc.csv.
10. **Student's own text.** The agent left six [TODO] placeholders, which the student filled in: name, student ID and hand-in date; theory motivation; what "did not run reliably" means; reading of the verdict; other limits; and what to trust an agent with next time.

QUESTION: Do model investors reading only a Kickstarter project's title and description predict whether it gets funded, and do they add anything beyond the funding goal?

THEORY: The funding goal explains most of the difference between funded and failed projects (higher goals fail more). Model investors add only a small amount on top of it, because pitch text is a weak signal compared with how ambitious the goal is.

WHAT WOULD PROVE ME WRONG: If adding the model investors' scores to a logistic regression that already has goal, country and year improves the AUC by more than 0.05, or if goal alone gives an AUC below 0.60, the theory is wrong.

PREDICTION BEFORE LOOKING (written before any model, AUC or investor score; see the note below for what I had already seen): I predict goal alone gives an AUC of about 0.65 to 0.70, and that the model investors agree with each other on less than 70% of projects. The AUC part is partly informed, because I had seen the median goal per group. The agreement part is fully blind.

MODEL FOR LABELLING: to be filled in before any score is made (planned: gpt-oss:20b via Ollama, on my own laptop). Investor personas: growth, cautious, social impact.
Prediction written on 5 November 2026, after src/01_sample.py had already printed the share of Successful and Failed and the median goal per group (descriptive only). No model, AUC or investor score had been computed yet.

AMENDMENT 1 (23 November 2026, 17:39 CET, written before any investor score exists)
Nothing above is changed. These choices are fixed now so they cannot be made after seeing results.

Scale: I score 300 of the 3000 sampled projects (random, seed 42, chosen without looking at the outcome), 900 model calls, as the instructor advised a sample of 200-300 rows. A smaller sample gives a wider confidence interval for the delta AUC (about 96 Successful projects expected); I will report it and will not read a point estimate near 0.05 as conclusive.
Model: [exact Ollama tag] via Ollama [version], digest [from ollama list], temperature 0, seed 42, reasoning effort [low/medium]. Output is JSON: {"p_funded": 0-100, "invest": "yes"/"no"}.
Personas: growth, cautious, social impact. One separate call per persona. Each sees only name and desc, never goal, country or year. Project order is shuffled with seed 42. Question: probability the project reaches its goal, and whether the persona would back it. The exact prompts are in codebook.md.
Variables: log(goal); country = US vs "Other" (GB is 7.4% and CA 3.8% of the 3000-row sample, too few for 300 rows); year of created_at in four groups: 2009-2012, 2013, 2014, 2015 (fixed from the year counts of the 3000-row sample, not from outcomes).
Main score: mean of the three personas' p_funded. Each persona alone is secondary.
Main test: 5-fold stratified cross-validation (folds: for each class separately, permute row positions with numpy default_rng(42), fold = position mod 5; out-of-fold predictions pooled). Models: (a) goal alone, (b) log goal + country + year, (c) b + main score. Delta AUC = AUC(c) - AUC(b), with a 95% bootstrap CI (1000 resamples of projects, default_rng(42)).
Decision rule: theory rejected if goal-alone AUC < 0.60 or if the delta AUC estimate is > 0.05. If the CI includes 0.05 I report "inconclusive". A CI above 0 and below 0.05 is consistent with "small".
Unparseable answers: projects with any unparseable answer are dropped from the main analysis and counted.
Agreement: per project, each persona's yes/no. Main measure is the mean pairwise agreement; I also report "all three agree" and Fleiss' kappa.
Checks: re-run 30 projects to measure test-retest agreement; read 30 outputs by hand; report the parse-failure rate; read 30 descriptions by hand for outcome clues ("funded", "thanks to our backers").
Limits: the model may have seen these 2009-2015 pages in training; model investors are not Kickstarter backers; no causal claims.
From 23 November 2026 the coding agent is Claude Code (Claude Opus 5.5, model ID claude-opus-5-5) instead of OpenCode, with the instructor's approval. Scoring of project texts stays with the local Ollama model, run by me.

AMENDMENT 2 (23 November 2026, 18:22, written before any investor score exists)
Following the instructor's instruction, I score 200 projects instead of 300 (600 model calls). The 200 are chosen at random with seed 42 from the 3000-row sample, without looking at the outcome. With about 64 Successful projects expected (31.9% x 200), the confidence interval for the delta AUC will be wide; I will report it and apply the decision rule of Amendment 1 unchanged. Every other choice in Amendment 1 stays the same.

NOTE (23 November 2026, 18:28 CET): Before any investor score, I computed the goal-alone AUC on all 3000 sampled rows: 0.609 (results/03_auc_goal.txt, src/03_auc_goal.py). It is below my predicted 0.65-0.70. This does not involve investor scores, so the delta AUC test stays blind. I do not change the decision rule: it is applied as written in Amendment 1, on the cross-validated AUC of the scored projects, and I will report the 3000-row value next to it as a description. Amendment 2 (18:22) was written after this AUC was known (results/03_auc_goal.txt, last modified 17:47). The change from 300 to 200 projects follows the instructor's instruction and was not chosen because of this result.

AMENDMENT 3 (25 November 2026, 17:45 CET, written before any investor score exists)
The local model gpt-oss:20b did not run reliably on my laptop, so, following the brief's fallback, the investor scores are made with Google AI Studio's free tier, model gemini-3.5-flash-lite, called through the Gemini API with temperature 0 (and seed 42 if the API supports it), thinking level minimal, and no tools (no Google Search grounding, so the model cannot look up the outcome). Under the EU terms, prompts are not used to improve Google's products. This model replaces the placeholders of Amendment 1 and the "MODEL FOR LABELLING" line. Personas, prompts (codebook.md), the 200 projects and every analysis choice stay the same.

AMENDMENT 4 (26 November 2026, 14:52 CET, after a pilot whose scores were discarded and never opened)
Pilot: the first 30 of the 200 projects (90 calls), run on 25 November 2026 with gemini-3.5-flash-lite (API version 3.5-flash-lite-07-2026). I read only the printed summaries. Results used only for: 86 of 90 calls answered, 0 unparseable answers, 18 HTTP 503 server errors (about 1 call in 6) and 7 rate-limit waits across two runs, about 5 seconds per call including waits.
Decisions: the main run keeps all 200 projects in a separate log (data/derived/scores_log.jsonl); the 30 pilot projects are scored again there. Failed calls are re-run until every project-persona pair has an answer or the API keeps failing after repeated reruns; projects still missing an answer are dropped from the main analysis and counted, like unparseable answers. Nothing else changes.

AMENDMENT 5 (27 November 2026, 16:56 CET, written while the main run is incomplete; no main-run score has been seen)
Pilot: the first 30 of the 200 projects (90 calls), run on 25 November 2026 with gemini-3.5-flash-lite (API version 3.5-flash-lite-07-2026). I read only the printed summaries; its scores are discarded and were never opened. Results used only for: 86 of 90 calls answered, 0 unparseable answers, 18 HTTP 503 server errors (about 1 call in 6) and 7 rate-limit waits, about 5 seconds per call including waits.
Main run: started on 26 November 2026 at about 14:53 in a separate log (data/derived/scores_log.jsonl); the 30 pilot projects are scored again there. The first pass stopped at 464 of 600 calls, with 0 unparseable answers, because the free tier's daily request limit was reached. The remaining calls are run after the limit resets, with the same model version; if the API reports a different version, I stop and record it.
Failed calls are re-run until every project-persona pair has an answer or the API keeps failing after repeated reruns; projects still missing an answer are dropped from the main analysis and counted, like unparseable answers. My hand check is done on the headline numbers of the 200 scored projects. Nothing else changes.

NOTE (27 November 2026, 18:29 CET, written after seeing the main results): the delta AUC is 0.121 with a 95% CI of [0.0505, 0.196] (results/06_delta_auc.txt). Because the lower bound is only 0.0005 above 0.05 and the bootstrap does not refit the models, I add three robustness checks decided after seeing the results. They are reported as robustness checks only and do not change the decision rule of Amendment 1.

NOTE (27 November 2026, 20:40 CET, written after seeing the results): reading all 200 scored projects by hand, I found 5 whose text reveals the outcome (a canceled status): row_ids 16955, 32445, 62544, 66187, 67742. I add one more robustness check without them. It does not change the decision rule of Amendment 1.

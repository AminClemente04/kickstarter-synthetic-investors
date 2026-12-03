# Codebook — model investors (src/04_score.py, src/personas.py)

## What the model sees
Only the project's title (`name`) and short description (`desc`), never goal, country, year or outcome.
User message: `Title: {name}\nDescription: {desc}`

## System prompt (identical for every persona; `{persona}` replaced by the text below)
You are an investor. Approach: {persona}. You see only the title and short description of a Kickstarter project. You do not know its funding goal. Estimate the probability (0-100) that the project reaches its funding goal, and say whether you would back it. Answer only with JSON: {"p_funded": integer, "invest": "yes" or "no"}.

## Personas (word for word)
- **growth**: you look for large potential audience, growth and scalable products
- **cautious**: you are risk-averse: you back clear, realistic plans and modest scope and avoid vague or overambitious ideas
- **social_impact**: you back projects that create social, cultural or community value, even when financial return is uncertain

## Variables
- `p_funded`: integer, 0-100. The model's probability that the project reaches its funding goal. 0 = sure to fail, 100 = sure to reach the goal.
- `invest`: "yes" or "no". Whether this persona would back the project.
- `parse_ok`: true only if the raw output is one JSON object with an integer `p_funded` in 0-100 and `invest` exactly "yes" or "no". Nothing is repaired or extracted. Otherwise false, and both values are empty.

## Model and settings
gemini-3.5-flash-lite, Google AI Studio free tier, Gemini API (`v1beta/models/gemini-3.5-flash-lite:generateContent`), see plan.md Amendment 3. The system prompt is sent as `systemInstruction`, the user message as one `contents` entry with role "user". generationConfig: temperature 0, seed 42, responseMimeType "application/json", thinkingConfig thinkingLevel "minimal". No tools are sent (no Google Search grounding, no URL context, no code execution). The model version returned by the API (`modelVersion`) is written in every log line.
Note: whether this model accepts thinkingLevel "minimal", and whether seed 42 makes its answers repeatable, was not checked before the run.
Replaces (Amendment 3): gpt-oss:20b via local Ollama, which did not run reliably.

## Order and sample
200 row_ids from src/03_select_ids.py (seed 42, row_id only). Scoring order: sorted row_ids shuffled with Python `random.Random(42)`. Personas per project in the order growth, cautious, social_impact.

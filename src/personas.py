"""personas.py — investor persona texts, prompt builder and answer parser.

The persona texts and the system prompt are copied word for word from the
user's instruction (23 November 2026) and are repeated in codebook.md.
This module reads no data file. parse_answer() is tested in
tests/test_parse_answer.py on made-up strings only.
"""

import json

PERSONA_ORDER = ["growth", "cautious", "social_impact"]

PERSONAS = {
    "growth": "you look for large potential audience, growth and scalable products",
    "cautious": (
        "you are risk-averse: you back clear, realistic plans and modest scope "
        "and avoid vague or overambitious ideas"
    ),
    "social_impact": (
        "you back projects that create social, cultural or community value, "
        "even when financial return is uncertain"
    ),
}

# {persona} is filled with str.replace, not str.format, because the template
# itself contains JSON braces.
SYSTEM_TEMPLATE = (
    "You are an investor. Approach: {persona}. You see only the title and short "
    "description of a Kickstarter project. You do not know its funding goal. "
    "Estimate the probability (0-100) that the project reaches its funding goal, "
    "and say whether you would back it. Answer only with JSON: "
    '{"p_funded": integer, "invest": "yes" or "no"}.'
)

# The user message holds only the title (name) and the short description (desc).
USER_TEMPLATE = "Title: {name}\nDescription: {desc}"


def system_prompt(persona: str) -> str:
    return SYSTEM_TEMPLATE.replace("{persona}", PERSONAS[persona])


def user_prompt(name: str, desc: str) -> str:
    return USER_TEMPLATE.format(name=name, desc=desc)


def parse_answer(raw: str) -> dict:
    """Strict parser for one model answer.

    parse_ok is True only if raw (after stripping surrounding whitespace) is a
    single JSON object with
      p_funded: a JSON integer (not bool, not float, not string) from 0 to 100
      invest:   exactly the string "yes" or "no" (lower case)
    Extra keys are ignored. No text is extracted from around the JSON and no
    value is repaired: anything else gives parse_ok False and both values None.
    """
    fail = lambda why: {"p_funded": None, "invest": None, "parse_ok": False, "parse_error": why}
    if not isinstance(raw, str) or not raw.strip():
        return fail("empty output")
    try:
        obj = json.loads(raw.strip())
    except json.JSONDecodeError as e:
        return fail(f"invalid JSON: {e.msg}")
    if not isinstance(obj, dict):
        return fail("JSON is not an object")
    if "p_funded" not in obj or "invest" not in obj:
        return fail("missing key")
    p, inv = obj["p_funded"], obj["invest"]
    if isinstance(p, bool) or not isinstance(p, int):
        return fail("p_funded is not an integer")
    if not 0 <= p <= 100:
        return fail("p_funded out of 0-100")
    if inv not in ("yes", "no"):
        return fail("invest is not 'yes' or 'no'")
    return {"p_funded": p, "invest": inv, "parse_ok": True, "parse_error": None}

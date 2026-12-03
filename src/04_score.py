"""04_score.py — score the selected projects with three model investors (Gemini API).

RUN BY THE USER ONLY. The agent never runs this script (AGENTS.md): it reads
data/derived/sample_text.csv and sends project text to a hosted model
(allowed only through this script, plan.md Amendment 3).

Reads   data/derived/scored_ids.csv   (row_id; made by src/03_select_ids.py)
        data/derived/sample_text.csv  (row_id, name, desc; only name and desc
                                       are sent to the model, never goal,
                                       country or year)
        .env                          (GEMINI_API_KEY; the key is never printed
                                       or logged)
Writes  one JSON line per model call (and one per HTTP 429 retry), appended to
        --log (default data/derived/scores_log.jsonl; it contains the prompts,
        so it holds project text and must not be opened by the agent)

Model:  gemini-3.5-flash-lite via the Gemini API (Google AI Studio free tier),
        POST {API}/models/{MODEL}:generateContent, standard library only
        (urllib). The key is sent in the x-goog-api-key header, never in the
        URL. generationConfig: temperature 0, seed 42,
        responseMimeType application/json, thinkingConfig thinkingLevel
        "minimal". No "tools" field is sent: no Google Search grounding, no URL
        context, no code execution.
Order:  row_ids sorted ascending, then shuffled with random.Random(42);
        --n keeps the first n projects of that order. For each project the
        personas run in the order growth, cautious, social_impact.
Restart: (row_id, persona) pairs already in the log with call_ok true are
        skipped. Failed calls are logged with call_ok false and retried on the
        next run.
Rate limits: on HTTP 429 the script waits (the delay the API asks for, else
        30 s doubling up to 300 s) and retries, up to MAX_429_RETRIES times;
        each retry is a log line with event "retry_429". If the retries run
        out, the call is logged as failed and the run stops, so it can be
        restarted later (e.g. when a daily quota resets).
Prints: progress counts, HTTP status codes and average seconds per call only
        (no project text, no API key).
"""

import argparse
import csv
import json
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from personas import PERSONA_ORDER, parse_answer, system_prompt, user_prompt

IDS = Path("data/derived/scored_ids.csv")
TEXT = Path("data/derived/sample_text.csv")
ENV = Path(".env")
DEFAULT_LOG = Path("data/derived/scores_log.jsonl")
API = "https://generativelanguage.googleapis.com/v1beta"
MODEL = "gemini-3.5-flash-lite"
SEED = 42
GENERATION_CONFIG = {
    "temperature": 0,
    "seed": SEED,
    "responseMimeType": "application/json",
    "thinkingConfig": {"thinkingLevel": "minimal"},
}
TIMEOUT_S = 600
PROGRESS_EVERY = 10
MAX_429_RETRIES = 6
FIRST_WAIT_S = 30
MAX_WAIT_S = 300


def read_api_key(path: Path = ENV) -> str:
    """GEMINI_API_KEY from .env (KEY=VALUE lines). The value is never printed."""
    if not path.exists():
        sys.exit(f"stopping: {path} not found")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == "GEMINI_API_KEY":
            v = v.strip().strip('"').strip("'")
            if v:
                return v
    sys.exit(f"stopping: GEMINI_API_KEY not found in {path}")


def http_json(url: str, key: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json", "x-goog-api-key": key}
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


def model_info(key: str) -> dict:
    """Metadata of MODEL from the models.get endpoint (no project text is sent)."""
    try:
        return http_json(f"{API}/models/{MODEL}", key)
    except urllib.error.HTTPError as e:
        sys.exit(f"stopping: model lookup for {MODEL} failed with HTTP {e.code}")


def retry_delay_s(err: urllib.error.HTTPError, body: str, attempt: int) -> float:
    """Delay asked for by the API (Retry-After header or RetryInfo.retryDelay), else backoff."""
    ra = err.headers.get("Retry-After") if err.headers else None
    if ra:
        try:
            return min(float(ra), MAX_WAIT_S)
        except ValueError:
            pass
    try:
        for d in json.loads(body).get("error", {}).get("details", []):
            if d.get("@type", "").endswith("google.rpc.RetryInfo") and d.get("retryDelay"):
                return min(float(d["retryDelay"].rstrip("s")) + 1, MAX_WAIT_S)
    except (json.JSONDecodeError, ValueError, AttributeError):
        pass
    return min(FIRST_WAIT_S * 2 ** (attempt - 1), MAX_WAIT_S)


def load_done(log: Path) -> set[tuple[int, str]]:
    """(row_id, persona) pairs already answered. Reads only those two keys and call_ok."""
    done: set[tuple[int, str]] = set()
    if not log.exists():
        return done
    with log.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("call_ok"):
                done.add((int(rec["row_id"]), rec["persona"]))
    return done


def response_text(resp: dict) -> tuple[str, str | None, str | None]:
    """(answer text, thought text or None, finishReason or block reason)."""
    cands = resp.get("candidates") or []
    if not cands:
        block = (resp.get("promptFeedback") or {}).get("blockReason")
        return "", None, f"no candidate (blockReason={block})"
    c = cands[0]
    parts = (c.get("content") or {}).get("parts") or []
    answer = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    thought = "".join(p.get("text", "") for p in parts if p.get("thought")) or None
    return answer, thought, c.get("finishReason")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="score only the first n projects of the shuffled order")
    ap.add_argument("--log", type=Path, default=DEFAULT_LOG)
    args = ap.parse_args()

    with IDS.open(newline="") as f:
        ids = sorted(int(r["row_id"]) for r in csv.DictReader(f))
    print(f"row_ids read from {IDS}: {len(ids)}")

    order = list(ids)
    random.Random(SEED).shuffle(order)
    if args.n is not None:
        order = order[: args.n]
    print(f"projects kept: {len(order)} (reason: --n={args.n}; first n of order shuffled with seed {SEED})")

    keep = set(order)
    texts: dict[int, tuple[str, str]] = {}
    with TEXT.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rid = int(r["row_id"])
            if rid in keep:
                texts[rid] = (r["name"], r["desc"])
    missing = len(keep) - len(texts)
    print(f"projects with text found: {len(texts)}; missing: {missing}")
    if missing:
        sys.exit("stopping: some selected row_ids are not in sample_text.csv")

    key = read_api_key()
    info = model_info(key)
    print(f"model: {MODEL}; api name: {info.get('name')}; api version: {info.get('version')}")

    done = load_done(args.log)
    todo = [(rid, p) for rid in order for p in PERSONA_ORDER if (rid, p) not in done]
    total = len(order) * len(PERSONA_ORDER)
    print(f"calls planned: {total}; already in log: {total - len(todo)}; to run now: {len(todo)}")

    url = f"{API}/models/{MODEL}:generateContent"
    args.log.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_parse_fail = n_call_fail = n_retry = 0
    secs_total = 0.0
    stop = False
    with args.log.open("a", encoding="utf-8") as log:
        for i, (rid, persona) in enumerate(todo, 1):
            name, desc = texts[rid]
            sys_text = system_prompt(persona)
            user_text = user_prompt(name, desc)
            payload = {
                "systemInstruction": {"parts": [{"text": sys_text}]},
                "contents": [{"role": "user", "parts": [{"text": user_text}]}],
                "generationConfig": GENERATION_CONFIG,
            }
            base = {
                "row_id": rid,
                "persona": persona,
                "model": MODEL,
                "model_api_version": info.get("version"),
                "request_options": GENERATION_CONFIG,
                "tools": None,
            }
            rec = {
                "event": "call",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **base,
                "prompt": [
                    {"role": "system", "content": sys_text},
                    {"role": "user", "content": user_text},
                ],
            }
            t0 = time.perf_counter()
            attempt = 0
            while True:
                try:
                    resp = http_json(url, key, payload)
                    secs = time.perf_counter() - t0
                    raw, thought, finish = response_text(resp)
                    parsed = parse_answer(raw)
                    rec.update(
                        call_ok=True,
                        error=None,
                        retries_429=attempt,
                        model_returned=resp.get("modelVersion"),
                        response_id=resp.get("responseId"),
                        done_reason=finish,
                        usage=resp.get("usageMetadata"),
                        raw_output=raw,
                        raw_thinking=thought,
                        p_funded=parsed["p_funded"],
                        invest=parsed["invest"],
                        parse_ok=parsed["parse_ok"],
                        parse_error=parsed["parse_error"],
                        seconds=round(secs, 3),
                    )
                    n_ok += 1
                    n_parse_fail += not parsed["parse_ok"]
                    break
                except urllib.error.HTTPError as e:
                    body = e.read().decode("utf-8", errors="replace")
                    if e.code == 429 and attempt < MAX_429_RETRIES:
                        attempt += 1
                        wait = retry_delay_s(e, body, attempt)
                        log.write(json.dumps({
                            "event": "retry_429",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            **base,
                            "call_ok": False,
                            "http_status": 429,
                            "attempt": attempt,
                            "wait_s": wait,
                        }) + "\n")
                        log.flush()
                        n_retry += 1
                        print(f"HTTP 429 on call {i}/{len(todo)}: retry {attempt}/{MAX_429_RETRIES} in {wait:.0f} s")
                        time.sleep(wait)
                        continue
                    secs = time.perf_counter() - t0
                    try:
                        api_msg = json.loads(body).get("error", {}).get("status")
                    except (json.JSONDecodeError, AttributeError):
                        api_msg = None
                    rec.update(
                        call_ok=False,
                        error=f"HTTPError {e.code} {api_msg or ''}".strip(),
                        retries_429=attempt,
                        raw_output=None,
                        p_funded=None,
                        invest=None,
                        parse_ok=False,
                        parse_error=None,
                        seconds=round(secs, 3),
                    )
                    n_call_fail += 1
                    print(f"call {i}/{len(todo)} failed: HTTP {e.code} {api_msg or ''}")
                    if e.code == 429:
                        stop = True
                    break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
                    secs = time.perf_counter() - t0
                    rec.update(
                        call_ok=False,
                        error=type(e).__name__,
                        retries_429=attempt,
                        raw_output=None,
                        p_funded=None,
                        invest=None,
                        parse_ok=False,
                        parse_error=None,
                        seconds=round(secs, 3),
                    )
                    n_call_fail += 1
                    break
            secs_total += secs
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            log.flush()

            if i % PROGRESS_EVERY == 0 or i == len(todo) or stop:
                print(f"[{i}/{len(todo)}] ok={n_ok} parse_fail={n_parse_fail} "
                      f"call_fail={n_call_fail} retries_429={n_retry} avg_s_per_call={secs_total / i:.2f}")
            if stop:
                print(f"stopping: HTTP 429 after {MAX_429_RETRIES} retries (quota?). Run again later; "
                      "answered calls are skipped.")
                break

    print(f"done. calls run: {i if todo else 0}; ok: {n_ok}; parse failures: {n_parse_fail}; "
          f"call failures: {n_call_fail}; 429 retries: {n_retry}; log: {args.log}")


if __name__ == "__main__":
    main()

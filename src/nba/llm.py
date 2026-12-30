"""Thin client for any OpenAI-compatible chat endpoint, with JSON output and usage logging."""
import json
import time

from openai import OpenAI

from .config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

CALLS: list[dict] = []  # every prompt sent, so tests and evals can audit it


def chat_json(system: str, user: str, schema: dict, temperature=0.0, seed=0, max_tokens=400, model=None) -> dict:
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=600)
    t = time.perf_counter()
    r = client.chat.completions.create(
        model=model or LLM_MODEL, temperature=temperature, seed=seed, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}})
    text = r.choices[0].message.content
    CALLS.append(dict(system=system, user=user, output=text, seconds=round(time.perf_counter() - t, 2),
                      prompt_tokens=r.usage.prompt_tokens, completion_tokens=r.usage.completion_tokens))
    try:
        return json.loads(text)
    except json.JSONDecodeError:  # cut off at max_tokens
        return {}

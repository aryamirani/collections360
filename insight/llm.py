"""Thin wrapper around the Anthropic SDK for Layer 2 (structured outputs, caching, logging).

* `structured_call()` returns a validated Pydantic object (client.messages.parse).
* The large, static part of the prompt (schema context, rules) is sent as a cached system
  block so repeated questions pay cache-read prices.
* Server-side refusal fallbacks (`fallbacks="default"`, beta server-side-fallback-2026-07-01)
  are requested when INSIGHT_LLM_FALLBACKS is on; if the SDK/API rejects them we retry plainly.
* Every call is appended to data/logs/insight_llm.jsonl (model, tag, tokens, latency) so the
  answer card can be replayed and cost tracked.
"""

from __future__ import annotations

import json
import threading
import time
from typing import TypeVar

from pydantic import BaseModel

from insight import config

T = TypeVar("T", bound=BaseModel)

_client = None
_lock = threading.Lock()
_fallbacks_ok = config.USE_FALLBACKS
USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
         "cache_creation_input_tokens": 0}


class LLMError(RuntimeError):
    pass


def client():
    global _client
    with _lock:
        if _client is None:
            import anthropic

            _client = anthropic.Anthropic(max_retries=3, timeout=180.0)
        return _client


def _log(entry: dict) -> None:
    try:
        config.LLM_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(config.LLM_LOG, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass


def _system_blocks(system: str | list[str]) -> list[dict]:
    parts = [system] if isinstance(system, str) else list(system)
    blocks = [{"type": "text", "text": p} for p in parts if p]
    if blocks:
        blocks[-1]["cache_control"] = {"type": "ephemeral"}
    return blocks


def structured_call(
    system: str | list[str],
    user: str,
    output_model: type[T],
    model: str | None = None,
    effort: str | None = None,
    max_tokens: int = 8000,
    tag: str = "",
    history: list[dict] | None = None,
) -> T:
    """One structured-output request. Raises LLMError on refusal / unparsable output."""
    global _fallbacks_ok
    import anthropic

    model = model or config.MODEL_MAIN
    messages = list(history or []) + [{"role": "user", "content": user}]
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=_system_blocks(system),
        messages=messages,
        output_format=output_model,
    )
    if effort and not model.startswith("claude-haiku"):  # effort is not supported on Haiku 4.5
        kwargs["output_config"] = {"effort": effort}
    t0 = time.time()
    resp = None
    if _fallbacks_ok and model.startswith(("claude-sonnet-5-5", "claude-opus-5")):
        try:
            resp = client().beta.messages.parse(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
            )
        except (anthropic.BadRequestError, anthropic.PermissionDeniedError, anthropic.NotFoundError,
                anthropic.UnprocessableEntityError, TypeError) as e:
            _fallbacks_ok = False
            _log({"ts": time.time(), "tag": tag, "event": "fallbacks_disabled", "error": str(e)[:300]})
            resp = None
    if resp is None:
        resp = client().messages.parse(**kwargs)
    dt = time.time() - t0
    u = getattr(resp, "usage", None)
    entry = {"ts": time.time(), "tag": tag, "model": getattr(resp, "model", model), "latency_s": round(dt, 2),
             "stop_reason": getattr(resp, "stop_reason", None)}
    if u is not None:
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            v = getattr(u, k, 0) or 0
            entry[k] = v
            USAGE[k] = USAGE.get(k, 0) + v
    USAGE["calls"] += 1
    _log(entry)
    if getattr(resp, "stop_reason", None) == "refusal":
        raise LLMError("model declined the request (stop_reason=refusal)")
    parsed = getattr(resp, "parsed_output", None)
    if parsed is None:
        raise LLMError(f"no structured output (stop_reason={getattr(resp, 'stop_reason', None)})")
    return parsed


def usage_summary() -> dict:
    """Rough cost in USD at Sonnet 5.5 list prices ($2 in / $10 out / $0.20 cache read / $2.50 cache write)."""
    cost = (USAGE["input_tokens"] * 2 + USAGE["output_tokens"] * 10 + USAGE["cache_read_input_tokens"] * 0.2
            + USAGE["cache_creation_input_tokens"] * 2.5) / 1e6
    return {**USAGE, "approx_cost_usd": round(cost, 3)}

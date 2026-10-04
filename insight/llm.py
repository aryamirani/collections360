"""LLM access for Layer 2: structured outputs, caching, logging, two providers.

Provider (insight.config.llm_provider): ANTHROPIC_API_KEY -> Anthropic; else DEEPINFRA_API_KEY -> DeepInfra's
OpenAI-compatible endpoint (default model deepseek-ai/DeepSeek-V4-Flash, INSIGHT_LLM_MODEL overrides); else none
(the pipeline answers offline with rules and templates).

DeepInfra path (`_deepinfra_call`), two mandatory cost controls:
  * disk cache: every response is stored under data/cache/llm/<sha256(model + messages + format)>.json, so a re-run
    of the same prompts is free (parsing is redone on every read, so parser fixes cost nothing);
  * spend ledger: data/llm_spend.json accumulates cost = usage x price (the larger of that and the provider's own
    `estimated_cost`, when it reports one); a call that would take the total past LLM_BUDGET_USD (default 2.50)
    raises BudgetExceeded *before* any request is sent, and the pipeline degrades to the offline path.
The system prompt is the first message and is never edited per question, so provider-side prefix caching applies
(the JSON-schema instruction is appended to the system message, per output model). The API key is only ever read
from the environment; it is never logged, cached or written to the ledger.

* `structured_call()` returns a validated Pydantic object (client.messages.parse on Anthropic).
* The large, static part of the prompt (schema context, rules) is sent as a cached system
  block so repeated questions pay cache-read prices.
* Server-side refusal fallbacks (`fallbacks="default"`, beta server-side-fallback-2026-07-01)
  are requested when INSIGHT_LLM_FALLBACKS is on; if the SDK/API rejects them we retry plainly.
* Every call is appended to data/logs/insight_llm.jsonl (model, tag, tokens, latency) so the
  answer card can be replayed and cost tracked.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from insight import config

T = TypeVar("T", bound=BaseModel)

_client = None
_lock = threading.Lock()
_fallbacks_ok = config.USE_FALLBACKS
USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
         "cache_creation_input_tokens": 0, "cache_hits": 0}


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    """The cumulative spend cap (LLM_BUDGET_USD) would be exceeded: no request was sent."""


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
    provider = config.llm_provider()
    if provider == "deepinfra":
        return _deepinfra_call(system, user, output_model, model, max_tokens, tag, history)
    if provider == "none":
        raise LLMError("no LLM provider configured (set ANTHROPIC_API_KEY or DEEPINFRA_API_KEY)")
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


# ====================================================================== DeepInfra (OpenAI-compatible)
# USD per million tokens: (input, cache read, output). Unknown models are priced conservatively; override with
# INSIGHT_LLM_PRICE="in,cache,out". Prices as given for the hackathon account (4 Oct 2026).
PRICES = {
    "deepseek-ai/DeepSeek-V4-Flash": (0.09, 0.018, 0.18),
    "Qwen/Qwen3-235B-A22B-Instruct-2507": (0.09, 0.09, 0.55),
    "openai/gpt-oss-120b-Turbo": (0.15, 0.15, 0.60),
    "meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.10, 0.10, 0.32),
}
# Extra request parameters per model (prefix match; INSIGHT_LLM_PARAMS='{"k": "v"}' overrides). gpt-oss is a reasoning
# model: reasoning tokens are billed as output and count against max_tokens, so keep its effort low.
MODEL_PARAMS = {"openai/gpt-oss": {"reasoning_effort": "low"}}


def model_params(model: str) -> dict:
    out: dict = {}
    for prefix, extra in MODEL_PARAMS.items():
        if model.startswith(prefix):
            out.update(extra)
    try:
        out.update(json.loads(os.environ.get("INSIGHT_LLM_PARAMS") or "{}"))
    except ValueError:
        pass
    return out
DEFAULT_PRICE = (1.00, 1.00, 3.00)

_ledger_lock = threading.Lock()
_transport = None  # tests inject httpx.MockTransport here; real network calls are refused under pytest otherwise
_dp_client = None


def set_transport(transport) -> None:
    """Route DeepInfra requests through `transport` (an httpx transport). Used by the unit tests."""
    global _transport, _dp_client
    _transport, _dp_client = transport, None


def budget_usd() -> float:
    try:
        return float(os.environ.get("LLM_BUDGET_USD", "2.50"))
    except ValueError:
        return 2.50


def price_for(model: str) -> tuple[float, float, float]:
    env = os.environ.get("INSIGHT_LLM_PRICE")
    if env:
        try:
            a, b, c = (float(x) for x in env.split(","))
            return a, b, c
        except ValueError:
            pass
    return PRICES.get(model, DEFAULT_PRICE)


def cost_usd(model: str, usage: dict) -> float:
    """Cost of one response from its `usage` object x price (cached prompt tokens at the cache-read price)."""
    p_in, p_cache, p_out = price_for(model)
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("cached_tokens") or 0)
    cached = min(cached, prompt)
    completion = int(usage.get("completion_tokens") or 0)
    computed = ((prompt - cached) * p_in + cached * p_cache + completion * p_out) / 1e6
    est = usage.get("estimated_cost")
    return max(computed, float(est)) if isinstance(est, (int, float)) else computed


def _load_ledger() -> dict:
    try:
        d = json.loads(Path(config.LLM_SPEND_FILE).read_text())
        if isinstance(d, dict) and "total_usd" in d:
            return d
    except (OSError, ValueError):
        pass
    return {"total_usd": 0.0, "calls": 0, "cache_hits": 0, "prompt_tokens": 0, "cached_tokens": 0,
            "completion_tokens": 0, "by_model": {}}


def _save_ledger(d: dict) -> None:
    f = Path(config.LLM_SPEND_FILE)
    f.parent.mkdir(parents=True, exist_ok=True)
    d["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(f)


def spend_summary() -> dict:
    with _ledger_lock:
        d = _load_ledger()
    return {"total_usd": round(d["total_usd"], 5), "cap_usd": budget_usd(), "calls": d["calls"],
            "cache_hits": d["cache_hits"], "prompt_tokens": d["prompt_tokens"], "cached_tokens": d["cached_tokens"],
            "completion_tokens": d["completion_tokens"]}


def _check_budget(model: str, prompt_chars: int, max_tokens: int) -> None:
    """Refuse the request when total + a worst-case estimate of this call would pass the cap."""
    p_in, _, p_out = price_for(model)
    worst = (prompt_chars / 3.0 * p_in + max_tokens * p_out) / 1e6
    with _ledger_lock:
        total = _load_ledger()["total_usd"]
    cap = budget_usd()
    if total >= cap or total + worst > cap:
        raise BudgetExceeded(f"LLM budget cap ${cap:.2f} reached (spent ${total:.4f}, this call could cost up to "
                             f"${worst:.4f}); the pipeline falls back to the offline path")


def _record(model: str, usage: dict, cached_hit: bool) -> float:
    with _ledger_lock:
        d = _load_ledger()
        if cached_hit:
            d["cache_hits"] += 1
            _save_ledger(d)
            return 0.0
        c = cost_usd(model, usage)
        details = usage.get("prompt_tokens_details") or {}
        d["total_usd"] = float(d["total_usd"]) + c
        d["calls"] += 1
        d["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        d["cached_tokens"] += int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        d["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        m = d["by_model"].setdefault(model, {"calls": 0, "usd": 0.0})
        m["calls"] += 1
        m["usd"] = round(m["usd"] + c, 6)
        _save_ledger(d)
        return c


def _http():
    global _dp_client
    import httpx

    with _lock:
        if _dp_client is None:
            if _transport is None and os.environ.get("PYTEST_CURRENT_TEST"):
                raise LLMError("real LLM requests are disabled while running pytest (inject a mock transport)")
            key = os.environ.get("DEEPINFRA_API_KEY", "")
            _dp_client = httpx.Client(transport=_transport, timeout=httpx.Timeout(120.0, connect=15.0),
                                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        return _dp_client


def _cache_key(model: str, messages: list[dict], extra: dict) -> str:
    blob = json.dumps({"model": model, "messages": messages, **extra}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cache_get(key: str) -> dict | None:
    try:
        return json.loads((Path(config.LLM_CACHE_DIR) / f"{key}.json").read_text())
    except (OSError, ValueError):
        return None


def _cache_put(key: str, entry: dict) -> None:
    try:
        d = Path(config.LLM_CACHE_DIR)
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f"{key}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp.write_text(json.dumps(entry, ensure_ascii=False))
        tmp.replace(d / f"{key}.json")
    except OSError:
        pass


def _post(body: dict) -> dict:
    """POST with a small retry on 429 / 5xx / transport errors. Never logs headers or the key."""
    import httpx

    last = None
    for attempt in range(3):
        try:
            r = _http().post(config.DEEPINFRA_URL, json=body)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last = f"{type(e).__name__}"
        else:
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError as e:
                    raise LLMError("DeepInfra returned a non-JSON body") from e
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (408, 409, 429, 500, 502, 503, 504):
                break
        time.sleep(1.5 * (attempt + 1))
    raise LLMError(f"DeepInfra request failed: {last}")


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str):
    """The first balanced JSON object in a model reply (tolerates fences, <think> blocks, leading/trailing prose)."""
    t = _THINK.sub("", text or "").strip()
    m = _FENCE.search(t)
    if m:
        t = m.group(1).strip()
    start = t.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(t[start:i + 1], strict=False)  # raw newlines inside strings are tolerated
    raise ValueError("unterminated JSON object in the reply")


def _fill_missing(model_cls: type[BaseModel], obj: dict) -> dict:
    """Optional / list fields the model left out become null / [] (the schema marks them required)."""
    for name, f in model_cls.model_fields.items():
        if name in obj or not f.is_required():
            continue
        ann = str(f.annotation)
        if "None" in ann:
            obj[name] = None
        elif ann.startswith(("list", "typing.List")):
            obj[name] = []
        elif ann == "<class 'bool'>":
            obj[name] = False
    return obj


def parse_reply(content: str, output_model: type[T]) -> T:
    try:
        obj = extract_json(content)
        if not isinstance(obj, dict):
            raise ValueError("JSON reply is not an object")
        return output_model.model_validate(_fill_missing(output_model, obj))
    except (ValueError, ValidationError) as e:
        raise LLMError(f"unparsable structured output: {str(e).splitlines()[0][:200]}") from e


def _schema_instruction(output_model: type[BaseModel]) -> str:
    schema = json.dumps(output_model.model_json_schema(), separators=(",", ":"))
    return ("\n\n## Output format\nReply with exactly one JSON object (no prose, no markdown fences) that matches this "
            f"JSON schema. Every field is required; use null for an unknown optional value.\n{schema}")


REPAIR_SYSTEM = ("You repair malformed JSON. The user gives a reply that should be exactly one JSON object matching the "
                 "schema below, plus the parse error. Return only the corrected JSON object: keep every value, remove stray "
                 "tokens, fix quotes / commas / escaping of newlines inside strings, and make each field the schema's type.")


def _repair_reply(content: str, err: str, output_model: type[T], model: str, tag: str) -> T:
    """One cheap re-ask (about 1.5k tokens, not the whole planner prompt) when a reply does not parse. Cached like
    every other call; raises LLMError when the repaired reply still does not parse."""
    messages = [{"role": "system", "content": REPAIR_SYSTEM + _schema_instruction(output_model)},
                {"role": "user", "content": f"Parse error: {err}\n\nReply to repair:\n{content}"}]
    max_tokens = min(max(512, len(content) // 2), config.DEEPINFRA_MAX_TOKENS)
    extra = model_params(model)
    key = _cache_key(model, messages, {"format": "json_object", "max_tokens": max_tokens, "temperature": 0, **extra})
    hit = _cache_get(key)
    if hit is not None and isinstance(hit.get("content"), str):
        _record(model, {}, True)
        return parse_reply(hit["content"], output_model)
    _check_budget(model, sum(len(m["content"]) for m in messages), max_tokens)
    t0 = time.time()
    data = _post({"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                  "response_format": {"type": "json_object"}, **extra})
    try:
        out = data["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise LLMError("DeepInfra repair reply has no content") from e
    usage = data.get("usage") or {}
    spent = _record(model, usage, False)
    _cache_put(key, {"model": model, "content": out, "usage": usage, "repair": True})
    USAGE["calls"] += 1
    _log({"ts": time.time(), "tag": tag + ":repair", "model": model, "latency_s": round(time.time() - t0, 2),
          "cached": False, "cost_usd": round(spent, 6), "input_tokens": int(usage.get("prompt_tokens") or 0),
          "output_tokens": int(usage.get("completion_tokens") or 0)})
    return parse_reply(out, output_model)


def _parse_or_repair(content: str, output_model: type[T], model: str, tag: str) -> T:
    try:
        return parse_reply(content, output_model)
    except LLMError as first:
        try:
            return _repair_reply(content, str(first), output_model, model, tag)
        except LLMError as second:
            raise LLMError(f"{first}; repair failed: {second}") from second


def _deepinfra_call(system, user: str, output_model: type[T], model: str | None, max_tokens: int, tag: str,
                    history: list[dict] | None) -> T:
    model = model if (model and "/" in model) else config.llm_model()
    parts = [system] if isinstance(system, str) else list(system)
    sys_text = "\n\n".join(p for p in parts if p) + _schema_instruction(output_model)
    messages = [{"role": "system", "content": sys_text}] + list(history or []) + [{"role": "user", "content": user}]
    max_tokens = min(max_tokens, config.DEEPINFRA_MAX_TOKENS)  # output is a few hundred tokens: a cap bounds the tail
    extra = model_params(model)
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "response_format": {"type": "json_object"}, **extra}
    key = _cache_key(model, messages, {"format": "json_object", "max_tokens": max_tokens, "temperature": 0, **extra})
    t0 = time.time()
    hit = _cache_get(key)
    if hit is not None and isinstance(hit.get("content"), str):
        _record(model, {}, True)
        USAGE["cache_hits"] = USAGE.get("cache_hits", 0) + 1
        _log({"ts": time.time(), "tag": tag, "model": model, "cached": True, "latency_s": round(time.time() - t0, 3)})
        return _parse_or_repair(hit["content"], output_model, model, tag)

    _check_budget(model, sum(len(m["content"]) for m in messages), max_tokens)
    data = _post(body)
    dt = time.time() - t0
    try:
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise LLMError("DeepInfra reply has no choices[0].message.content") from e
    usage = data.get("usage") or {}
    spent = _record(model, usage, False)
    _cache_put(key, {"model": model, "content": content, "usage": usage, "finish_reason": choice.get("finish_reason"),
                     "cached_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    entry = {"ts": time.time(), "tag": tag, "model": model, "latency_s": round(dt, 2), "cached": False,
             "stop_reason": choice.get("finish_reason"), "cost_usd": round(spent, 6)}
    for k_src, k_dst in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        v = int(usage.get(k_src) or 0)
        entry[k_dst] = v
        USAGE[k_dst] = USAGE.get(k_dst, 0) + v
    cr = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    entry["cache_read_input_tokens"] = cr
    USAGE["cache_read_input_tokens"] = USAGE.get("cache_read_input_tokens", 0) + cr
    USAGE["calls"] += 1
    _log(entry)
    return _parse_or_repair(content, output_model, model, tag)


def usage_summary() -> dict:
    """Session token counts plus a cost: on DeepInfra the cumulative ledger (data/llm_spend.json, all sessions),
    else a rough figure at Sonnet 5.5 list prices ($2 in / $10 out / $0.20 cache read / $2.50 cache write)."""
    if config.llm_provider() == "deepinfra":
        return {**USAGE, "provider": "deepinfra", "model": config.llm_model(), **{"spend_" + k: v for k, v in
                                                                                       spend_summary().items()}}
    cost = (USAGE["input_tokens"] * 2 + USAGE["output_tokens"] * 10 + USAGE["cache_read_input_tokens"] * 0.2
            + USAGE["cache_creation_input_tokens"] * 2.5) / 1e6
    return {**USAGE, "approx_cost_usd": round(cost, 3)}

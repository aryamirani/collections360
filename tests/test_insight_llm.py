"""DeepInfra provider: selection, request shape, JSON parsing, disk cache, spend ledger, budget cap, degradation.

All HTTP goes through httpx.MockTransport: no network and no real key are used.
"""

import json

import httpx
import pytest
from pydantic import BaseModel, Field

from insight import config, llm

SECRET = "sk-test-SECRET-123"


class Plan(BaseModel):
    answer: str = Field(description="short answer")
    score: float | None = Field(description="optional score")
    tags: list[str] = Field(description="tags")


def _reply(content: str, prompt=1000, cached=0, completion=100, **extra):
    usage = {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
             "prompt_tokens_details": {"cached_tokens": cached}, **extra}
    return {"id": "x", "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                                    "finish_reason": "stop"}], "usage": usage}


@pytest.fixture()
def env(monkeypatch, tmp_path):
    """DeepInfra selected, cache / ledger / log under tmp_path, MockTransport recording every request."""
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "INSIGHT_OFFLINE", "INSIGHT_LLM_MODEL", "INSIGHT_LLM_PRICE",
              "LLM_BUDGET_USD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DEEPINFRA_API_KEY", SECRET)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "LLM_SPEND_FILE", tmp_path / "spend.json")
    monkeypatch.setattr(config, "LLM_LOG", tmp_path / "log.jsonl")
    state = {"requests": [], "replies": [], "default": _reply('{"answer": "ok", "score": 1.5, "tags": ["a"]}')}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        r = state["replies"].pop(0) if state["replies"] else state["default"]
        if isinstance(r, httpx.Response):
            return r
        return httpx.Response(200, json=r)

    llm.set_transport(httpx.MockTransport(handler))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    yield state
    llm.set_transport(None)


# ---------------------------------------------------------------- provider selection
def test_provider_selection_order(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DEEPINFRA_API_KEY", "INSIGHT_OFFLINE", "INSIGHT_LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    assert config.llm_provider() == "none" and not config.has_api_key()
    monkeypatch.setenv("DEEPINFRA_API_KEY", "k")
    assert config.llm_provider() == "deepinfra" and config.has_api_key()
    assert config.llm_model() == "openai/gpt-oss-120b-Turbo"  # fastest accurate model on DeepInfra (6/6, 4-7 s)
    monkeypatch.setenv("INSIGHT_LLM_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")
    assert config.llm_model() == "Qwen/Qwen3-235B-A22B-Instruct-2507"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a")
    assert config.llm_provider() == "anthropic"  # Anthropic wins when both are set
    monkeypatch.setenv("INSIGHT_OFFLINE", "1")
    assert config.llm_provider() == "none"


def test_no_provider_raises_llm_error(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DEEPINFRA_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(llm.LLMError):
        llm.structured_call("sys", "q", Plan)


# ---------------------------------------------------------------- request + parsing
def test_request_shape_and_parse(env):
    out = llm.structured_call(["SYSTEM A", "SYSTEM B"], "the question", Plan, tag="t")
    assert out == Plan(answer="ok", score=1.5, tags=["a"])
    (req,) = env["requests"]
    assert str(req.url) == "https://api.deepinfra.com/v1/openai/chat/completions"
    assert req.headers["authorization"] == f"Bearer {SECRET}"
    body = json.loads(req.content)
    assert body["model"] == "openai/gpt-oss-120b-Turbo" and body["reasoning_effort"] == "low"
    assert body["response_format"] == {"type": "json_object"} and body["temperature"] == 0
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[1]["content"] == "the question"
    # stable prefix: the system parts come first, unedited, then the schema instruction
    assert msgs[0]["content"].startswith("SYSTEM A\n\nSYSTEM B\n\n## Output format") and '"answer"' in msgs[0]["content"]


def test_model_override_by_env(env, monkeypatch):
    monkeypatch.setenv("INSIGHT_LLM_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")
    llm.structured_call("s", "q", Plan, model="claude-sonnet-5-5")  # a Claude id from the callers is ignored
    assert json.loads(env["requests"][0].content)["model"] == "Qwen/Qwen3-235B-A22B-Instruct-2507"


@pytest.mark.parametrize("content", [
    '```json\n{"answer": "ok", "score": 1.5, "tags": ["a"]}\n```',
    '<think>reasoning {with braces}</think>\nHere you go: {"answer": "ok", "score": 1.5, "tags": ["a"]} done.',
    '{"answer": "ok", "tags": ["a"]}',  # optional field left out
])
def test_robust_json_extraction(env, content):
    env["replies"].append(_reply(content))
    out = llm.structured_call("s", "q" + content[:5], Plan)
    assert out.answer == "ok" and out.tags == ["a"]


@pytest.mark.parametrize("content", ["no json at all", '{"answer": 5, "tags": "x"}', '{"answer": "unterminated'])
def test_unparsable_reply_raises_llm_error(env, content):
    env["replies"] += [_reply(content), _reply(content)]  # the reply and its one repair attempt are both unparsable
    with pytest.raises(llm.LLMError, match="unparsable"):
        llm.structured_call("s", "q", Plan)
    assert len(env["requests"]) == 2


def test_http_errors_retry_then_raise(env):
    env["replies"] += [httpx.Response(503, text="busy"), httpx.Response(429, text="slow")]
    out = llm.structured_call("s", "q", Plan)  # third attempt succeeds
    assert out.answer == "ok" and len(env["requests"]) == 3
    env["replies"] += [httpx.Response(500, text="x")] * 3
    with pytest.raises(llm.LLMError, match="HTTP 500"):
        llm.structured_call("s", "different", Plan)
    env["replies"].append(httpx.Response(401, text="bad key"))
    with pytest.raises(llm.LLMError, match="HTTP 401"):
        llm.structured_call("s", "another", Plan)
    assert len(env["requests"]) == 3 + 3 + 1  # a 401 is not retried


def test_real_requests_refused_under_pytest_without_transport(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPINFRA_API_KEY", SECRET)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(config, "LLM_CACHE_DIR", tmp_path / "c")
    monkeypatch.setattr(config, "LLM_SPEND_FILE", tmp_path / "s.json")
    llm.set_transport(None)
    with pytest.raises(llm.LLMError, match="pytest"):
        llm.structured_call("s", "q", Plan)


# ---------------------------------------------------------------- disk cache
def test_disk_cache_makes_reruns_free(env, tmp_path):
    a = llm.structured_call("s", "q1", Plan)
    b = llm.structured_call("s", "q1", Plan)
    assert a == b and len(env["requests"]) == 1
    files = list((tmp_path / "cache").glob("*.json"))
    assert len(files) == 1 and len(files[0].stem) == 64  # sha256 hex
    assert json.loads(files[0].read_text())["usage"]["prompt_tokens"] == 1000
    sp = llm.spend_summary()
    assert sp["calls"] == 1 and sp["cache_hits"] == 1
    llm.structured_call("s", "q2", Plan)  # a different prompt is a different key
    assert len(env["requests"]) == 2


def test_cached_reply_is_reparsed_so_parser_fixes_are_free(env):
    env["replies"] += [_reply("garbage"), _reply("still garbage")]  # the reply and its repair
    with pytest.raises(llm.LLMError):
        llm.structured_call("s", "q", Plan)
    with pytest.raises(llm.LLMError):  # both served from the cache (paid once), still unparsable
        llm.structured_call("s", "q", Plan)
    assert len(env["requests"]) == 2


# ---------------------------------------------------------------- spend ledger
def test_cost_from_usage_times_price():
    u = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": 400}}
    assert llm.cost_usd("deepseek-ai/DeepSeek-V4-Flash", u) == pytest.approx((600 * 0.09 + 400 * 0.018 + 100 * 0.18) / 1e6)
    assert llm.cost_usd("Qwen/Qwen3-235B-A22B-Instruct-2507", {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
                        ) == pytest.approx(0.09 + 0.55)
    assert llm.cost_usd("some/unknown-model", {"prompt_tokens": 1_000_000}) == pytest.approx(1.00)  # conservative
    assert llm.cost_usd("deepseek-ai/DeepSeek-V4-Flash", {**u, "estimated_cost": 0.5}) == 0.5  # provider figure if larger


def test_ledger_accumulates_and_never_holds_the_key(env, tmp_path, monkeypatch):
    monkeypatch.setenv("INSIGHT_LLM_MODEL", "deepseek-ai/DeepSeek-V4-Flash")
    env["replies"] += [_reply('{"answer": "a", "score": null, "tags": []}', prompt=2_000_000, cached=1_000_000,
                              completion=500_000)]
    llm.structured_call("s", "q-one", Plan)
    expected = 1_000_000 * 0.09 / 1e6 + 1_000_000 * 0.018 / 1e6 + 500_000 * 0.18 / 1e6
    ledger = json.loads((tmp_path / "spend.json").read_text())
    assert ledger["total_usd"] == pytest.approx(expected) and ledger["calls"] == 1
    assert ledger["by_model"]["deepseek-ai/DeepSeek-V4-Flash"]["calls"] == 1
    llm.structured_call("s", "q-two", Plan)
    assert json.loads((tmp_path / "spend.json").read_text())["calls"] == 2
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert SECRET not in f.read_text(), f


def test_budget_cap_blocks_before_any_request(env, monkeypatch):
    monkeypatch.setenv("LLM_BUDGET_USD", "0.0000001")
    with pytest.raises(llm.BudgetExceeded):
        llm.structured_call("s", "q", Plan)
    assert env["requests"] == []
    monkeypatch.setenv("LLM_BUDGET_USD", "0.02")
    env["replies"].append(_reply('{"answer": "a", "score": null, "tags": []}', prompt=1_000_000, completion=1_000_000))
    llm.structured_call("s", "q-expensive", Plan, max_tokens=10)  # real cost $0.27 passes the pre-check, then lands in the ledger
    assert llm.spend_summary()["total_usd"] > 0.02
    with pytest.raises(llm.BudgetExceeded):  # the cap is hard once exceeded
        llm.structured_call("s", "q-next", Plan)
    # but cached answers stay free even over the cap
    llm.structured_call("s", "q-expensive", Plan, max_tokens=10)


def test_default_budget_is_two_fifty(monkeypatch):
    monkeypatch.delenv("LLM_BUDGET_USD", raising=False)
    assert llm.budget_usd() == 2.5


# ---------------------------------------------------------------- degradation to the offline path
@pytest.mark.skipif(not (config.RAW_DATA / "collections_cases.csv").exists(), reason="release data not present")
def test_pipeline_degrades_to_offline_answers(env, monkeypatch):
    from insight.pipeline import answer

    q = "What was the promise-kept rate by queue for promises due in June 2026?"
    monkeypatch.setenv("LLM_BUDGET_USD", "0.0000001")
    over = answer(q)
    assert not over.refused and over.rows and over.error is None and over.intent.certified
    assert any("LLM unavailable" in c and "BudgetExceeded" in c for c in over.caveats)
    assert env["requests"] == []
    # an LLM answer that cannot be parsed degrades the same way (and costs one paid call)
    monkeypatch.setenv("LLM_BUDGET_USD", "2.5")
    env["default"] = _reply("I cannot help with that")
    bad = answer(q + " ")
    assert bad.rows and any("LLM unavailable" in c for c in bad.caveats)
    assert bad.answer_text == over.answer_text  # same certified template, same numbers


@pytest.mark.skipif(not (config.RAW_DATA / "collections_cases.csv").exists(), reason="release data not present")
def test_questions_the_offline_path_cannot_answer_report_the_llm_failure(env, monkeypatch):
    from insight.pipeline import answer

    monkeypatch.setenv("LLM_BUDGET_USD", "0.0000001")
    c = answer("Which agents certified for vulnerable customers have the highest broken-promise rate in 2026?")
    assert c.error and "LLM path failed" in c.error and "BudgetExceeded" in c.error


# ---------------------------------------------------------------- latency controls
def test_model_params_and_token_cap(env, monkeypatch):
    assert llm.model_params("openai/gpt-oss-120b-Turbo") == {"reasoning_effort": "low"}
    assert llm.model_params("meta-llama/Llama-3.3-70B-Instruct-Turbo") == {}
    monkeypatch.setenv("INSIGHT_LLM_PARAMS", '{"top_p": 0.5}')
    assert llm.model_params("meta-llama/Llama-3.3-70B-Instruct-Turbo") == {"top_p": 0.5}
    monkeypatch.delenv("INSIGHT_LLM_PARAMS")
    monkeypatch.setenv("INSIGHT_LLM_MODEL", "openai/gpt-oss-120b-Turbo")
    llm.structured_call("s", "q-cap", Plan, max_tokens=12000)
    body = json.loads(env["requests"][0].content)
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == config.DEEPINFRA_MAX_TOKENS == 3000
    assert llm.price_for("openai/gpt-oss-120b-Turbo") == (0.15, 0.15, 0.60)


def test_router_skipped_when_rules_are_confident(monkeypatch):
    """Certified-metric, policy, incident and case questions are routed without the LLM router."""
    from insight import scope_guard as sg

    calls = []
    monkeypatch.setattr(sg, "llm_route", lambda q: calls.append(q))
    cases = {
        "What was the promise-kept rate by queue for promises due in June 2026?": "metric_sql",
        "How many open cases are there by current bucket?": "metric_sql",
        "Does the National Do Not Call List stop collection calls?": "policy_doc",
        "What is the grace period before a promise to pay is considered broken?": "policy_doc",
        "Summarise the most recent recorded call on case CS-2026-614370": "case_lookup",
    }
    for q, route in cases.items():
        d = sg.guard(q, "analyst", use_llm=True)
        assert not d.refused and d.route == route, (q, d)
    assert calls == []
    # an ambiguous question still goes to the router
    sg.guard("Tell me something interesting about the portfolio", "analyst", use_llm=True)
    assert len(calls) == 1
    # hard refusals never reach it either
    assert sg.guard("What is the delinquency rate by gender?", "analyst", use_llm=True).refused
    assert len(calls) == 1
    monkeypatch.setattr(sg.config, "SKIP_ROUTER", False)
    sg.guard("What was the promise-kept rate by queue for promises due in June 2026?", "analyst", use_llm=True)
    assert len(calls) == 2


def test_retry_hint_for_date_arithmetic_error():
    from insight.nl2sql import _error_hint

    err = "Binder Error: No function matches the given name and argument types '+(TIMESTAMP, BIGINT)'."
    assert "INTERVAL" in _error_hint(err)
    assert _error_hint("Binder Error: column foo not found") == ""


def test_no_verdict_from_an_empty_result(monkeypatch):
    from insight import pipeline

    monkeypatch.setattr(config, "has_api_key", lambda: True)
    assert pipeline._verdict("Do agents certified for vulnerable customers cure more?", "certified,cure_rate_pct,cases") is None


# ---------------------------------------------------------------- degenerate comparisons, effect rules
def test_degenerate_detection():
    from insight.nl2sql import degenerate

    assert degenerate(["g", "cure_rate_pct", "cases"], [["a", 0, 2273], ["b", 0, 2429]])
    assert degenerate(["g", "x_pct", "n"], [["a", 5.5, 1], ["b", 5.5, 9], ["c", 5.5, 4]])
    assert not degenerate(["g", "cure_rate_pct", "cases"], [["a", 3.56, 1349], ["b", 2.15, 1537]])
    assert not degenerate(["g", "cure_rate_pct", "cases"], [["a", 0, 10]])  # one group: nothing to compare
    assert not degenerate(["g", "cases"], [["a", 3], ["b", 3]])  # only counts: not a rate comparison
    assert not degenerate(["g", "v", "w_pct"], [["a", 1, 0], ["b", 2, 0]])  # one informative metric column is enough


@pytest.mark.skipif(not (config.RAW_DATA / "collections_cases.csv").exists(), reason="release data not present")
def test_effect_rules_only_for_effect_questions():
    from insight import nl2sql, roles

    acc = roles.Access("analyst")
    plain = nl2sql.system_prompt(acc, "What is the cure rate by queue in July 2026?")
    eff = nl2sql.system_prompt(acc, "In the randomised pilot, do agents certified for vulnerable customers cure more?")
    assert "Assignment, agent and treatment effect" not in plain[0] and "Assignment, agent and treatment effect" in eff[0]
    assert "h.assigned_ts::DATE + INTERVAL N DAY" in eff[0] and "2026-09-28" in eff[0]
    assert plain[0] == nl2sql.system_prompt(acc)[0]  # the other questions keep the exact cached prompt


@pytest.mark.skipif(not (config.RAW_DATA / "collections_cases.csv").exists(), reason="release data not present")
def test_degenerate_result_is_replanned_once_and_the_better_plan_kept(monkeypatch):
    from insight import nl2sql, roles
    from insight.nl2sql import SqlPlan

    bad = ("SELECT a.vulnerable_customer_certified AS certified, round(100.0 * avg(CASE WHEN c.cure_flag AND "
           "c.days_to_cure <= 30 THEN 1 ELSE 0 END), 2) AS cure_rate_pct, count(*) AS cases FROM collections_cases c "
           "JOIN case_assignment_history ca ON ca.case_id = c.case_id JOIN agents a ON a.agent_id = c.assigned_agent_id "
           "WHERE c.hardship_flag AND ca.assignment_method = 'randomised_pilot' GROUP BY 1 ORDER BY 1")
    good = ("SELECT h.certified_for_vulnerable_flag AS certified, round(100.0 * avg(CASE WHEN c.cure_flag AND c.cure_date <= "
            "h.assigned_ts::DATE + INTERVAL 30 DAY THEN 1 ELSE 0 END), 2) AS cure_rate_pct, count(*) AS assignments "
            "FROM case_assignment_history h JOIN collections_cases c ON c.case_id = h.case_id WHERE h.assignment_method = "
            "'randomised_pilot' AND h.hardship_flag_at_assignment AND h.assigned_ts::DATE <= DATE '2026-08-29' GROUP BY 1 "
            "ORDER BY 1")
    seen = []

    def fake_plan(question, role, feedback, prev):
        seen.append(feedback)
        sql = good if feedback and "degenerate" in feedback else bad
        return SqlPlan(metric_id=None, dimensions=[], filters=[], time=None, params=[], sql=sql, assumptions=[], followups=[])

    monkeypatch.setattr(nl2sql, "_plan", fake_plan)
    token = roles.set_current(roles.Access("analyst"))
    try:
        res = nl2sql.answer_sql("In the randomised pilot, do certified agents cure more?", "analyst")
    finally:
        roles.reset_current(token)
    assert seen[0] is None and "degenerate" in seen[1] and len(seen) == 2
    assert "case_assignment_history" in res.sql and not nl2sql.degenerate(res.columns, res.rows)
    assert "re-planned" in res.note
    # a plan that stays degenerate is kept, flagged
    monkeypatch.setattr(nl2sql, "_plan", lambda q, r, f, p: SqlPlan(metric_id=None, dimensions=[], filters=[], time=None,
                                                                    params=[], sql=bad, assumptions=[], followups=[]))
    token = roles.set_current(roles.Access("analyst"))
    try:
        res = nl2sql.answer_sql("q", "analyst")
    finally:
        roles.reset_current(token)
    assert "same value" in res.note


def test_malformed_json_gets_one_cheap_repair_call(env):
    """gpt-oss sometimes emits stray tokens (`[],` or `"sql: "`): one small repair call fixes them, and it is cached."""
    broken = '{"answer": "ok",\n  [],\n  "score": 1.5, "tags": ["a"]}'
    env["replies"] += [_reply(broken, prompt=30000), _reply('{"answer": "ok", "score": 1.5, "tags": ["a"]}', prompt=400)]
    out = llm.structured_call("BIG SYSTEM PROMPT " * 50, "q-repair", Plan)
    assert out == Plan(answer="ok", score=1.5, tags=["a"]) and len(env["requests"]) == 2
    body = json.loads(env["requests"][1].content)
    assert body["messages"][0]["content"].startswith("You repair malformed JSON")  # not the big planner prompt
    assert "Parse error" in body["messages"][1]["content"] and broken in body["messages"][1]["content"]
    again = llm.structured_call("BIG SYSTEM PROMPT " * 50, "q-repair", Plan)  # both calls cached: free
    assert again == out and len(env["requests"]) == 2


def test_control_characters_in_strings_need_no_repair(env):
    env["replies"].append(_reply('{"answer": "line one\nline two", "score": null, "tags": []}'))
    out = llm.structured_call("s", "q-newline", Plan)
    assert out.answer == "line one\nline two" and len(env["requests"]) == 1


@pytest.mark.skipif(not (config.RAW_DATA / "collections_cases.csv").exists(), reason="release data not present")
def test_link_rules_only_for_link_questions():
    from insight import nl2sql, roles

    acc = roles.Access("analyst")
    plain = nl2sql.system_prompt(acc, "What is the cure rate by queue in July 2026?")
    link = nl2sql.system_prompt(acc, "What share of payment links sent by SMS were clicked in September 2026?")
    assert "payment_link_id IS NOT NULL" in link[0] and "payment_link_id IS NOT NULL" not in plain[0]
    assert plain[0] == nl2sql.system_prompt(acc)[0]  # other questions keep the exact cached prompt

"""Collections360 API.

    uv run uvicorn api.main:app --port 8000        (or: make api)   docs at http://localhost:8000/docs

Role and identity come from query parameters for the demo (`role`, `agent_id`, `team_id`); production would
take them from the SSO token. All reads are DuckDB in-memory over Parquet through the per-role secure views.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from api import decision_log, nba_provider, services
from api.schemas import (
    AS_OF_DATE,
    AskRequest,
    C360View,
    DecisionCreate,
    DecisionLogEntry,
    NBAResponse,
    StewardDecision,
    StewardDecisionCreate,
    answer_card_to_dict,
)
from governance.views import ROLES, load_roles, role_policy

app = FastAPI(title="Collections360 API", version="0.1.0",
              description="Golden C360, Q&A, Next Best Action and human review for collections.")


def _scope(agent_id: str | None, team_id: str | None) -> dict:
    return {k: v for k, v in {"agent_id": agent_id, "team_id": team_id}.items() if v}


def _check_role(role: str) -> None:
    if role not in ROLES:
        raise HTTPException(400, f"unknown role {role!r}; one of {list(ROLES)}")


def _not_ready(e: Exception) -> HTTPException:
    return HTTPException(503, detail=str(e))


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "as_of_date": AS_OF_DATE.isoformat(),
        "data": services.data_status(),
        "layer2_available": _insight_answer() is not None,
        "layer4_available": nba_provider.decisioning_available(),
        "layer4_killswitch": _killswitch_on(),
    }


def _killswitch_on() -> bool | None:
    """Layer 4 kill-switch state (None when Layer 4 is not installed)."""
    try:
        from decisioning.killswitch import state
    except ImportError:
        return None
    return bool(state().get("enabled"))


# --------------------------------------------------------------------------------------------- C360


@app.get("/c360/{golden_customer_id}", response_model=C360View)
def c360(golden_customer_id: str, role: str = "supervisor", agent_id: str | None = None,
         team_id: str | None = None) -> C360View:
    _check_role(role)
    gid = services.resolve_golden_id(golden_customer_id) or golden_customer_id
    try:
        return services.get_c360(gid, role=role, scope=_scope(agent_id, team_id))
    except services.DataNotReady as e:
        raise _not_ready(e) from e
    except services.NotVisible as e:
        raise HTTPException(404, str(e)) from e


@app.get("/cases/{case_id}/c360", response_model=C360View)
def c360_for_case(case_id: str, role: str = "supervisor", agent_id: str | None = None,
                  team_id: str | None = None) -> C360View:
    gid = services.golden_id_for_case(case_id)
    if not gid:
        raise HTTPException(404, f"no golden customer for case {case_id}")
    return c360(gid, role=role, agent_id=agent_id, team_id=team_id)


@app.get("/worklist")
def worklist(role: str = "agent", agent_id: str | None = None, team_id: str | None = None,
             limit: int = Query(100, le=1000)) -> list[dict]:
    _check_role(role)
    try:
        df = services.worklist(role, _scope(agent_id, team_id), limit=limit)
    except services.DataNotReady as e:
        raise _not_ready(e) from e
    return df.astype(object).where(df.notna(), None).to_dict(orient="records")


# --------------------------------------------------------------------------------------------- ask (Layer 2)


def _insight_answer():
    try:
        from insight import answer
    except Exception:
        return None
    return answer


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    _check_role(req.role)
    answer = _insight_answer()
    if answer is None:
        raise HTTPException(503, "Layer 2 (insight.answer) is not available yet")
    return answer_card_to_dict(answer(req.question, role=req.role, use_llm=req.use_llm, agent_id=req.agent_id,
                                      team_id=req.team_id))


# --------------------------------------------------------------------------------------------- NBA (Layer 4)


@app.get("/nba/{case_id}", response_model=NBAResponse)
def nba(case_id: str) -> NBAResponse:
    """Layer 4 recommendation (decisioning.nba.recommend); the glue placeholder only if Layer 4 is missing."""
    return nba_provider.get_nba(case_id, services.case_context(case_id))


@app.get("/plan/nightly")
def nightly_plan(team_id: str | None = None) -> dict[str, Any]:
    rows, real = nba_provider.nightly_plan(team_id)
    return {"team_id": team_id, "is_placeholder": not real, "items": rows}


@app.get("/approvals/supervisor")
def supervisor_queue() -> dict[str, Any]:
    rows, real = nba_provider.supervisor_queue()
    return {"is_placeholder": not real, "items": rows}


# --------------------------------------------------------------------------------------------- decision log


@app.post("/decisions", response_model=DecisionLogEntry, status_code=201)
def log_decision(item: DecisionCreate) -> DecisionLogEntry:
    return decision_log.append(item)


@app.get("/decisions")
def list_decisions(case_id: str | None = None, user_id: str | None = None, decision: str | None = None,
                   stage: str | None = None, limit: int = Query(200, le=5000)) -> list[dict]:
    return decision_log.read(case_id=case_id, user_id=user_id, decision=decision, stage=stage, limit=limit)


@app.get("/replay/{decision_id}")
def replay(decision_id: str) -> dict[str, Any]:
    entry = decision_log.get(decision_id)
    if not entry:
        raise HTTPException(404, f"decision {decision_id} not found")
    return {"decision": entry, "replay": nba_provider.replay(entry)}


# --------------------------------------------------------------------------------------------- steward


@app.get("/steward/queue")
def steward_queue(status: str = "open", reason: str | None = None, limit: int = Query(100, le=2000)) -> dict:
    try:
        df = services.steward_queue(status=status, reason=reason, limit=limit)
    except services.DataNotReady as e:
        raise _not_ready(e) from e
    items = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    return {"stats": services.steward_stats(), "items": items}


@app.post("/steward/decisions", response_model=StewardDecision, status_code=201)
def steward_decide(item: StewardDecisionCreate) -> StewardDecision:
    try:
        return services.record_steward_decision(item)
    except services.DataNotReady as e:
        raise _not_ready(e) from e
    except services.NotVisible as e:
        raise HTTPException(404, str(e)) from e


# --------------------------------------------------------------------------------------------- governance


@app.get("/governance/roles")
def roles() -> dict:
    return load_roles()["roles"]


@app.get("/governance/roles/{role}")
def role(role: str) -> dict:
    _check_role(role)
    return role_policy(role)


@app.get("/governance/tags/summary")
def tags_summary() -> dict:
    from governance.tags import load_tags

    doc = load_tags()
    return {"summary": doc["summary"], "protected_grounds": doc["protected_grounds"]}


@app.get("/contract")
def contract() -> JSONResponse:
    from contracts.validate import load_contract

    return JSONResponse(load_contract(), media_type="application/json")

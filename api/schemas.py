"""Shared interfaces (PLAN.md §5): NBAResponse, DecisionLogEntry, C360View, steward decisions, AnswerCard.

Layer 4 (Shardul) returns `NBAResponse` from `decisioning.nba.recommend()`; the API and app render it and log
the human decision as a `DecisionLogEntry`. Layer 2's AnswerCard is re-exported lazily from `insight.models`.
"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

AS_OF_DATE = date(2026, 9, 28)  # release snapshot date: "today" for every as-of computation

Channel = Literal["call", "sms", "email", "push", "letter", "none"]
ReviewDecision = Literal["accept", "modify", "reject"]
Stage = Literal["agent", "team_lead", "supervisor"]
ApprovalLevel = Literal["none", "team_lead", "supervisor"]

# PROPOSED action catalogue (Layer 4 may extend it). pressure: 0 = none ... 5 = most pressure. The hardship
# safeguard's monotone test can use it: flipping a hardship signal on must never raise the pressure.
ACTION_CATALOGUE: dict[str, dict[str, Any]] = {
    "no_contact_wait": {"channel": "none", "pressure": 0, "approval": "none"},
    "stop_contact": {"channel": "none", "pressure": 0, "approval": "supervisor"},
    "refer_hardship_specialist": {"channel": "call", "pressure": 1, "approval": "none"},
    "offer_hardship_plan": {"channel": "call", "pressure": 1, "approval": "supervisor"},
    "push_reminder": {"channel": "push", "pressure": 1, "approval": "none"},
    "email_payment_link": {"channel": "email", "pressure": 1, "approval": "none"},
    "sms_reminder": {"channel": "sms", "pressure": 1, "approval": "none"},
    "sms_payment_link": {"channel": "sms", "pressure": 2, "approval": "none"},
    "send_letter": {"channel": "letter", "pressure": 2, "approval": "none"},
    "offer_payment_plan": {"channel": "call", "pressure": 2, "approval": "none"},
    "call_daytime": {"channel": "call", "pressure": 3, "approval": "none"},
    "call_evening": {"channel": "call", "pressure": 3, "approval": "none"},
    "offer_settlement": {"channel": "call", "pressure": 3, "approval": "supervisor"},
    "escalate_senior_agent": {"channel": "call", "pressure": 4, "approval": "none"},
    "final_demand_letter": {"channel": "letter", "pressure": 5, "approval": "none"},
    "legal_referral": {"channel": "none", "pressure": 5, "approval": "supervisor"},
}

REASON_CODES = ["customer_request", "hardship", "wrong_channel", "wrong_timing", "data_error", "policy",
                "already_paid", "dispute", "other"]


def _now_utc() -> datetime:
    return datetime.now(UTC)


# ------------------------------------------------------------------------------------------------ NBA


class ReasonCode(BaseModel):
    """One of the top-3 reasons, already in plain English (template over a SHAP contribution)."""

    code: str = Field(description="stable reason code, e.g. R_BROKEN_PTP")
    text: str = Field(min_length=3, description="plain-English sentence shown to the agent")
    feature: str | None = Field(default=None, description="feature name from features/feature_list.yaml")
    value: Any = None
    contribution: float | None = Field(default=None, description="SHAP contribution (signed)")


class RuleTraceItem(BaseModel):
    rule_id: str = Field(description="guardrail rule id, e.g. GR-CEASE-01")
    rule_version: str | None = None
    description: str
    outcome: Literal["pass", "blocked", "modified", "not_applicable"]
    columns_read: list[str] = Field(default_factory=list)
    detail: str | None = None


class BlockedAction(BaseModel):
    action: str
    rule_id: str
    reason: str = Field(description="plain English, e.g. 'Customer asked us to stop calling (cease request)'")


class AlternativeAction(BaseModel):
    """'Why not X?' for each option the agent might expect."""

    action: str
    channel: Channel = "none"
    expected_value_cad: float | None = None
    why_not: str


class ContactWindow(BaseModel):
    day: date | None = Field(default=None, description="contact date (customer local)")
    start_local: str | None = Field(default=None, description="HH:MM in the customer's time zone")
    end_local: str | None = None
    time_zone: str | None = None


class HardshipInfo(BaseModel):
    flag: bool = False
    source: Literal["agent_coded", "customer_form", "model", "llm_flag"] | None = None
    evidence_quote: str | None = Field(default=None, description="exact substring of a note/transcript")
    evidence_ref: str | None = Field(default=None, description="note_id / transcript_id of the quote")
    safeguard_applied: bool = False
    specialist_routing: bool = False
    eligible_programs: list[str] = Field(default_factory=list, description="hardship_programs.program_id")
    review_date: date | None = None


class NBAResponse(BaseModel):
    """What /nba/{case_id} returns and the NBA card renders. Implemented by Layer 4 (decisioning.nba)."""

    recommendation_id: str = Field(default_factory=lambda: f"REC-{uuid.uuid4().hex[:12]}")
    case_id: str
    golden_customer_id: str | None = None
    as_of_date: date = AS_OF_DATE
    generated_at_utc: datetime = Field(default_factory=_now_utc)

    action: str = Field(description="key of ACTION_CATALOGUE (or a Layer 4 extension)")
    channel: Channel
    timing: ContactWindow = Field(default_factory=ContactWindow)

    explanation: str = Field(min_length=10, description="plain-English reason shown to the agent (organiser rule 1)")
    reasons: list[ReasonCode] = Field(default_factory=list, max_length=5)
    rule_trace: list[RuleTraceItem] = Field(default_factory=list)
    blocked_actions: list[BlockedAction] = Field(default_factory=list)
    alternatives: list[AlternativeAction] = Field(default_factory=list)
    hardship: HardshipInfo = Field(default_factory=HardshipInfo)

    scores: dict[str, float] = Field(default_factory=dict, description="p_cure, p_roll, p_ptp_kept, p_contact")
    expected_value_cad: float | None = None
    confidence_flag: Literal["high", "low"] = "high"

    requires_approval: ApprovalLevel = "none"
    approval_reason: str | None = None
    review_options: list[ReviewDecision] = Field(default_factory=lambda: ["accept", "modify", "reject"])

    incumbent_action: str | None = Field(default=None, description="collections_cases.nba_recommendation_last")
    model_version: str | None = None
    rule_version: str | None = None
    feature_snapshot_id: str | None = None
    latency_ms: int | None = None
    is_placeholder: bool = Field(default=False, description="True for the glue stub until Layer 4 lands")


# ------------------------------------------------------------------------------------------------ decision log


class DecisionCreate(BaseModel):
    """Body of POST /decisions: a human accept / modify / reject (agent) or approve / reject (lead, supervisor)."""

    stage: Stage = "agent"
    role: str = "agent"
    user_id: str = Field(min_length=1, description="agent_id or reviewer id")
    subject_type: Literal["nba", "nightly_plan", "hardship_plan", "settlement", "legal_referral",
                          "stop_contact"] = "nba"
    case_id: str | None = None
    golden_customer_id: str | None = None
    recommendation_id: str | None = None
    plan_id: str | None = Field(default=None, description="nightly plan id for team-lead approvals")
    decision: ReviewDecision
    reason_code: str | None = Field(default=None, description="one of REASON_CODES")
    reason: str | None = Field(default=None, description="free text; required for modify and reject")
    recommended_action: str | None = None
    recommended_channel: str | None = None
    final_action: str | None = None
    final_channel: str | None = None
    final_timing: str | None = None
    model_version: str | None = None
    rule_version: str | None = None
    feature_snapshot_id: str | None = None
    nba_snapshot: dict[str, Any] | None = Field(default=None, description="full NBAResponse, for replay")
    is_placeholder_recommendation: bool = False
    source: Literal["app", "api", "batch"] = "api"

    @model_validator(mode="after")
    def _reason_rules(self) -> DecisionCreate:
        if self.decision in ("modify", "reject") and not (self.reason and self.reason.strip()):
            raise ValueError("a reason is required to modify or reject a recommendation")
        if self.decision == "modify" and not self.final_action:
            raise ValueError("final_action is required when modifying a recommendation")
        if self.decision == "accept" and not self.final_action:
            self.final_action = self.recommended_action
            self.final_channel = self.final_channel or self.recommended_channel
        return self


class DecisionLogEntry(DecisionCreate):
    """One row of data/decisions/decision_log.jsonl (append-only)."""

    decision_id: str = Field(default_factory=lambda: f"DEC-{uuid.uuid4().hex[:12]}")
    logged_at_utc: datetime = Field(default_factory=_now_utc, description="wall-clock audit time")
    as_of_date: date = AS_OF_DATE
    is_override: bool = False

    @model_validator(mode="after")
    def _override(self) -> DecisionLogEntry:
        self.is_override = self.decision != "accept"
        return self


# ------------------------------------------------------------------------------------------------ C360


class SourceKey(BaseModel):
    system: str
    source_key: str
    record_id: str | None = None
    match_confidence: float | None = None
    match_rule: str | None = None
    is_anchor: bool | None = None
    linked_at: datetime | None = None


class LineageEntry(BaseModel):
    source_table: str | None = None
    source_column: str | None = None
    source_key: str | None = None
    source_extract_ts: datetime | str | None = None


class C360View(BaseModel):
    """Golden customer as served to a role (masking already applied). Mirrors contracts/c360_customer.yaml."""

    model_config = ConfigDict(extra="allow")

    golden_customer_id: str
    as_of_date: date = AS_OF_DATE
    role: str = "supervisor"
    served_from: Literal["gold", "identity_fallback"] = "gold"
    source_keys: list[SourceKey] = Field(default_factory=list)
    source_system_count: int | None = None
    crm_customer_ids: list[str] = Field(default_factory=list)
    min_match_confidence: float | None = None
    match_status: str | None = None
    national_id_conflict: bool | None = None
    open_steward_items: int | None = None

    full_name: str | None = None
    date_of_birth: str | None = None
    primary_phone_e164: str | None = None
    email: str | None = None
    postal_code: str | None = None
    province_code: str | None = None
    preferred_language: str | None = None
    contact_restrictions: list[str] = Field(default_factory=list)

    products_held: list[str] = Field(default_factory=list)
    total_exposure_cad: float | None = None
    total_overdue_cad: float | None = None
    worst_dpd: int | None = None
    worst_dpd_bucket: str | None = None
    open_case_id: str | None = None
    hardship_flag: bool | None = None
    hardship_source: str | None = None

    field_lineage: dict[str, Any] = Field(default_factory=dict)
    dq_status: str | None = None
    masked_fields: list[str] = Field(default_factory=list)
    dropped_fields: list[str] = Field(default_factory=list)


# ------------------------------------------------------------------------------------------------ steward


class StewardDecisionCreate(BaseModel):
    steward_item_id: str
    decision: Literal["same_person", "different_people", "unsure"]
    reviewer: str = Field(min_length=1)
    note: str | None = None


class StewardDecision(StewardDecisionCreate):
    record_id_l: str | None = None
    record_id_r: str | None = None
    golden_l: str | None = None
    golden_r: str | None = None
    match_probability: float | None = None
    reason: str | None = None
    decided_at_utc: datetime = Field(default_factory=_now_utc)


# ------------------------------------------------------------------------------------------------ ask


class AskRequest(BaseModel):
    question: str = Field(min_length=2)
    role: str = "analyst"
    use_llm: bool = True
    agent_id: str | None = None  # agent: case look-ups limited to their own queue
    team_id: str | None = None   # team_lead: limited to their team


def answer_card_model():
    """Layer 2's AnswerCard class (insight.models.AnswerCard), imported lazily. None if Layer 2 is absent."""
    try:
        from insight.models import AnswerCard
    except Exception:  # pragma: no cover - Layer 2 not importable
        return None
    return AnswerCard


def answer_card_to_dict(card: Any) -> dict:
    """AnswerCard (pydantic / dataclass / dict) -> plain dict, with sql_or_sources resolved."""
    if card is None:
        return {}
    if hasattr(card, "model_dump"):
        d = card.model_dump(mode="json")
    elif isinstance(card, dict):
        d = dict(card)
    else:
        d = dict(vars(card))
    if "sql_or_sources" not in d and hasattr(card, "sql_or_sources"):
        try:
            d["sql_or_sources"] = card.sql_or_sources
        except Exception:
            pass
    return d

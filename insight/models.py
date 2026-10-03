"""Pydantic models for Layer 2: the answer card and its editable intent.

`AnswerCard` is what `insight.answer()` returns and what the API/UI render. The benchmark
writer only needs `answer_text`, `sql_or_sources` and `refused`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Route = Literal["metric_sql", "policy_doc", "case_lookup", "ops_incident", "out_of_scope"]


class Filter(BaseModel):
    column: str = Field(description="column (or table.column) the filter applies to")
    op: str = Field(description="one of =, !=, in, not in, >, >=, <, <=, between, is null, is not null")
    value: Any = Field(default=None, description="literal value(s); list for in / between")


class TimeWindow(BaseModel):
    column: str | None = Field(default=None, description="date/timestamp column the window applies to")
    start: str | None = Field(default=None, description="inclusive start date, ISO yyyy-mm-dd")
    end: str | None = Field(default=None, description="inclusive end date, ISO yyyy-mm-dd")
    label: str | None = Field(default=None, description="human label, e.g. 'September 2026'")


class Intent(BaseModel):
    """Editable chips shown in the UI. Editing them recompiles certified metrics without the LLM."""

    metric: str | None = Field(default=None, description="certified metric_id if one applies, else a short name")
    filters: list[Filter] = Field(default_factory=list)
    dimensions: list[str] = Field(default_factory=list, description="group-by columns/expressions")
    time: TimeWindow | None = None
    params: dict[str, Any] = Field(default_factory=dict, description="metric parameters, e.g. cure_within_days")
    certified: bool = Field(default=False, description="SQL compiled from the certified metric template")


class Source(BaseModel):
    kind: Literal["doc", "table", "transcript", "qa_checklist", "hardship_program", "ops_event", "sql"]
    ref: str = Field(description="e.g. 'POL-COLL-001 §5.2', 'transcript 10650', 'promises_to_pay'")
    title: str | None = None
    version: str | None = None
    effective_date: str | None = None
    snippet: str | None = None


class AnswerCard(BaseModel):
    question: str
    role: str = "analyst"
    route: Route
    intent: Intent | None = None
    sql: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    answer_text: str = Field(default="", description="concise, machine-scorable answer (benchmark 'answer')")
    summary: str = Field(default="", description="plain-English narrative for the UI")
    sources: list[Source] = Field(default_factory=list)
    freshness: dict[str, Any] = Field(default_factory=dict)
    followups: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    dq_alternative: dict[str, Any] | None = Field(
        default=None, description="same SQL on DQ-corrected silver when it differs: {source, columns, rows, note}")
    refused: bool = False
    refusal_reason: str | None = None
    refusal_category: str | None = None
    guard_trace: list[str] = Field(default_factory=list, description="which scope-guard rules/LLM decided")
    timings_ms: dict[str, int] = Field(default_factory=dict)
    error: str | None = None

    @property
    def sql_or_sources(self) -> str:
        """Value for the benchmark `sql_or_sources` column."""
        if self.refused:
            return f"scope_guard: {self.refusal_category or 'refused'}"
        refs = [s.ref for s in self.sources if s.kind != "table"]
        parts = []
        if self.sql:
            parts.append(self.sql.strip())
        if refs:
            parts.append("; ".join(dict.fromkeys(refs)))
        return "\n".join(parts)

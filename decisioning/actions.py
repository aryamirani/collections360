"""Layer 4 action space: what the guardrail, safeguard and NBA choose between.

Every design action (TooManyCooks design, Layer 4) maps to one key of `api.schemas.ACTION_CATALOGUE`, and that
key's `pressure` (0 = none ... 5 = most) is the single pressure scale used by the hardship safeguard and its
monotone test. Three internal routing actions the catalogue lacks (dispute investigation, route to the
representative, complaint escalation) are added here and registered into the catalogue at import time
(`register_catalogue_extensions`), so the API, the agent desktop and the review form know them too. Existing
catalogue entries are never changed.

Attributes the rules need:
- `asks_payment`: the action asks the customer for money (paused by a dispute; under hardship only after an
  eligible option was offered, POL-COLL-004 §4.2).
- `customer_contact`: the action reaches the customer directly (stopped by cease / stay / representative rules).
- `counts_toward_cap`: an outbound call attempt, or an automated reminder that asks for payment
  (POL-COLL-001 §5.2).
- `time_band`: daytime / evening / any, used to place the contact window inside the permitted hours.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from api.schemas import ACTION_CATALOGUE, AS_OF_DATE


@dataclass(frozen=True)
class ActionSpec:
    key: str
    label: str
    design_action: str  # the action as named in the system design
    channel: str  # call / sms / email / push / letter / none
    pressure: int  # 0..5, the ACTION_CATALOGUE scale
    approval: str  # none / team_lead / supervisor
    kind: str  # internal (routing, no customer contact) / supportive / collection
    asks_payment: bool
    customer_contact: bool
    counts_toward_cap: bool
    time_band: str | None = None  # daytime / evening / any / None (no contact)
    agent_skill: str | None = None  # standard / senior / hardship


_SPECS: list[ActionSpec] = [
    ActionSpec("no_contact_wait", "Wait (no contact today)", "wait", "none", 0, "none", "internal",
               False, False, False),
    ActionSpec("stop_contact", "Stop contact", "stop contact", "none", 0, "supervisor", "internal",
               False, False, False),
    ActionSpec("route_to_representative", "Route to the customer's representative", "route to the representative",
               "none", 0, "none", "internal", False, False, False),
    ActionSpec("dispute_investigation", "Open / continue the dispute investigation", "dispute investigation",
               "none", 0, "none", "internal", False, False, False),
    ActionSpec("complaint_escalation", "Escalate the complaint to a team lead", "escalation (complaint)",
               "none", 0, "team_lead", "internal", False, False, False),
    ActionSpec("refer_hardship_specialist", "Call by a hardship-skilled agent", "call (hardship-skilled agent)",
               "call", 1, "none", "supportive", False, True, True, "any", "hardship"),
    ActionSpec("offer_hardship_plan", "Hardship review: offer an eligible programme", "hardship review",
               "call", 1, "supervisor", "supportive", False, True, True, "any", "hardship"),
    ActionSpec("push_reminder", "Push notification with a payment link", "push with a payment link",
               "push", 1, "none", "collection", True, True, True, "any"),
    ActionSpec("email_payment_link", "Email with a payment link", "email with a payment link",
               "email", 1, "none", "collection", True, True, True, "any"),
    ActionSpec("sms_reminder", "SMS payment reminder", "SMS reminder", "sms", 1, "none", "collection",
               True, True, True, "any"),
    ActionSpec("sms_payment_link", "SMS with a payment link", "SMS with a payment link", "sms", 2, "none",
               "collection", True, True, True, "any"),
    ActionSpec("send_letter", "Collections letter", "letter", "letter", 2, "none", "collection",
               True, True, False),
    ActionSpec("offer_payment_plan", "Offer a payment plan", "payment plan", "call", 2, "none", "supportive",
               True, True, True, "any", "standard"),
    ActionSpec("call_daytime", "Daytime call by a standard agent", "call (standard agent)", "call", 3, "none",
               "collection", True, True, True, "daytime", "standard"),
    ActionSpec("call_evening", "Evening call by a standard agent", "call (standard agent)", "call", 3, "none",
               "collection", True, True, True, "evening", "standard"),
    ActionSpec("offer_settlement", "Offer a settlement", "settlement", "call", 3, "supervisor", "collection",
               True, True, True, "any", "senior"),
    ActionSpec("escalate_senior_agent", "Call by a senior agent", "call (senior agent)", "call", 4, "none",
               "collection", True, True, True, "any", "senior"),
    ActionSpec("final_demand_letter", "Final demand letter", "letter (final demand)", "letter", 5, "none",
               "collection", True, True, False),
    ActionSpec("legal_referral", "Refer to legal", "escalation (legal)", "none", 5, "supervisor", "collection",
               True, False, False),
]

ACTIONS: dict[str, ActionSpec] = {s.key: s for s in _SPECS}

# The internal routing actions the guardrail can route a case to; never blocked by contact rules.
ROUTE_ACTIONS = ("stop_contact", "route_to_representative", "dispute_investigation", "complaint_escalation")

# Catalogue keys added by Layer 4 (not in api.schemas.ACTION_CATALOGUE).
EXTENSIONS = {k: {"channel": s.channel, "pressure": s.pressure, "approval": s.approval}
              for k, s in ACTIONS.items() if k not in ACTION_CATALOGUE}

APPROVAL_RANK = {"none": 0, "team_lead": 1, "supervisor": 2}


def register_catalogue_extensions() -> None:
    """Add the Layer 4 keys to api.schemas.ACTION_CATALOGUE in place (existing entries are left alone)."""
    for k, v in EXTENSIONS.items():
        ACTION_CATALOGUE.setdefault(k, dict(v))


register_catalogue_extensions()


def _check_catalogue_consistency() -> None:
    for k, s in ACTIONS.items():
        cat = ACTION_CATALOGUE.get(k)
        if cat and (cat["pressure"] != s.pressure or cat["channel"] != s.channel):
            raise ValueError(f"decisioning.actions {k} disagrees with ACTION_CATALOGUE: {cat} vs {s}")


_check_catalogue_consistency()


def pressure(action: str) -> int:
    spec = ACTIONS.get(action)
    if spec is not None:
        return spec.pressure
    return int(ACTION_CATALOGUE.get(action, {}).get("pressure", 5))


def spec(action: str) -> ActionSpec:
    return ACTIONS[action]


def all_actions() -> list[str]:
    return list(ACTIONS)


def max_approval(*levels: str | None) -> str:
    best = "none"
    for lv in levels:
        if lv and APPROVAL_RANK.get(lv, 0) > APPROVAL_RANK[best]:
            best = lv
    return best


# ------------------------------------------------------------------------------------------- channel costs

# Fallback unit costs (CAD) = channel_capacity.unit_cost_cad in the release (constant over Sep-Oct 2026).
DEFAULT_UNIT_COST_CAD = {"call": 2.4, "sms": 0.01, "email": 0.001, "push": 0.001, "letter": 1.1, "none": 0.0}

_REPO = Path(__file__).resolve().parents[1]


def _capacity_path() -> Path:
    data = Path(os.environ.get("C360_DATA_DIR", _REPO / "data"))
    return data / "silver" / "channel_capacity.parquet"


@lru_cache(maxsize=4)
def channel_costs(as_of: str = AS_OF_DATE.isoformat()) -> dict[str, float]:
    """unit_cost_cad per channel from channel_capacity (average over the latest date <= as_of).

    Falls back to DEFAULT_UNIT_COST_CAD when the silver table is absent (CI) or a channel is missing.
    """
    costs = dict(DEFAULT_UNIT_COST_CAD)
    p = _capacity_path()
    if not p.exists():
        return costs
    import duckdb

    src = "read_parquet('" + p.as_posix().replace("'", "''") + "')"
    con = duckdb.connect(":memory:")
    con.execute("SET memory_limit='512MB'; SET threads=2")
    rows = con.execute(
        f"""SELECT channel, avg(unit_cost_cad) FROM {src}
            WHERE date = (SELECT max(date) FROM {src} WHERE date <= ?::DATE)
            GROUP BY channel""", [as_of]).fetchall()
    con.close()
    for ch, c in rows:
        if ch and c is not None:
            costs[str(ch)] = float(c)
    return costs


def channel_cost(channel: str, as_of: str = AS_OF_DATE.isoformat()) -> float:
    return channel_costs(as_of).get(channel, 0.0)


def action_cost(action: str, as_of: str = AS_OF_DATE.isoformat()) -> float:
    return channel_cost(ACTIONS[action].channel, as_of) if action in ACTIONS else 0.0

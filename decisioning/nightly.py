"""Nightly plan (`make nba`): a decision for every open case, then a greedy allocation under capacity.

    uv run python -m decisioning.nightly                 # all open cases -> data/decisions/nightly_plan_<as_of>.parquet
    uv run python -m decisioning.nightly --sample 2000   # dev run (separate file, not used by the app)

1. **Decide.** Every open case goes through the same pipeline as the real-time card (`decisioning.nba.decide`):
   guardrail -> hardship safeguard -> model value scoring -> monotone cap. Contexts come from the set-based loader
   (`context.load_case_contexts`, the same definition as `load_case_context`) and features from the Layer 3 serving
   snapshot (the online store's rows). SHAP reasons are not computed here; the card computes them on open.
2. **Allocate.** Greedy by expected value (net of cost), highest first, under:
   - `channel_capacity` for the plan date: outbound call attempts per time band (08-12, 12-17, 17-21), and SMS /
     email / push / letter message capacity;
   - `agent_shifts` for the plan date: each team's outbound call capacity and evening-slot capacity (agents not
     absent).
   When the chosen call does not fit, another call band inside the customer's permitted window is tried, then the
   case's next allowed action (e.g. a digital one); if nothing fits, the case is deferred to the next day. Routing items (representative, dispute,
   stop contact ...) need no contact capacity. CP-SAT was on the cut list; the greedy is exact per item and runs in
   seconds.
3. **Human review.** Automated messages (SMS, email, push, letter) are `pending_team_lead` until the team lead
   approves the team's plan (`decisioning.plan`); actions that need a supervisor (hardship plans, settlements, legal,
   stop contact) go to the supervisor queue (`decisioning.review`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from api.schemas import AS_OF_DATE
from decisioning.actions import ACTIONS
from decisioning.context import _src, connect, data_dir, paths

CALL_BANDS = (("08-12", "08:00", "12:00"), ("12-17", "12:00", "17:00"), ("17-21", "17:00", "21:00"))
MESSAGE_CHANNELS = ("sms", "email", "push", "letter")
CHUNK = 3000


def out_dir() -> Path:
    return data_dir() / "decisions"


def plan_path(as_of: date = AS_OF_DATE, sample: int | None = None) -> Path:
    return out_dir() / (f"nightly_plan_{as_of:%Y%m%d}" + (f"_sample{sample}" if sample else "") + ".parquet")


def open_case_ids(as_of: date = AS_OF_DATE, sample: int | None = None) -> list[str]:
    con = connect()
    try:
        sql = f"SELECT case_id FROM {_src(paths()['case_360'])} WHERE is_open ORDER BY " + \
            ("hash(case_id) LIMIT " + str(int(sample)) if sample else "case_id")
        return [r[0] for r in con.execute(sql).fetchall()]
    finally:
        con.close()


def _features(case_ids: list[str], as_of: date) -> dict[str, dict]:
    """Layer 3 serving rows (the online store's content) for these cases, if built for this as_of."""
    from features import config as fconfig

    if not fconfig.SERVING_SET.exists():
        return {}
    con = connect()
    try:
        con.execute("CREATE TEMP TABLE _f(case_id VARCHAR)")
        con.executemany("INSERT INTO _f VALUES (?)", [(c,) for c in case_ids])
        df = con.execute(f"""SELECT * FROM {_src(fconfig.SERVING_SET)}
                             WHERE case_id IN (SELECT case_id FROM _f) AND as_of_date = ?::DATE""",
                         [as_of]).df()
    finally:
        con.close()
    df["as_of_date"] = df["as_of_date"].astype(str).str[:10]
    df = df.astype(object).where(pd.notna(df), None)
    return {r["case_id"]: r for r in df.to_dict("records")}


def _row(d, model_version: str | None) -> dict:
    from decisioning.actions import action_cost
    from decisioning.nba import _snapshot_id, explain, incumbent_action_key

    c, ctx = d.chosen, d.ctx
    alts = [{"action": s.action, "channel": s.channel, "day": str(s.window.day) if s.window.day else None,
             "start": s.window.start_local, "end": s.window.end_local, "p": s.p_success, "ev": s.expected_value_cad,
             "pressure": s.pressure}
            for s in d.scored if s.action != c.action and s.pressure <= c.pressure][:4]
    allowed_w = d.guardrail.get(c.action).window if d.guardrail.get(c.action) else None
    inc = incumbent_action_key(ctx.get("incumbent_action"))
    inc_block = next((b for b in d.guardrail.blocked + d.safeguard.blocked if b.action == inc), None) if inc else None
    allowed_now = {a.action for a in d.safeguard.allowed}
    inc_scored = next((s for s in d.scored if s.action == inc), None)
    return {
        "case_id": ctx["case_id"], "golden_customer_id": ctx.get("golden_customer_id"),
        "incumbent_mapped": inc, "incumbent_pressure": ACTIONS[inc].pressure if inc in ACTIONS else None,
        "incumbent_allowed": (inc in allowed_now) if inc else None,
        "incumbent_block_rule": inc_block.rule_id if inc_block else (
            "ROUTED:" + d.routed_by if inc and d.routed_by and inc not in allowed_now else None),
        "incumbent_expected_value_cad": inc_scored.expected_value_cad if inc_scored else None,
        "incumbent_p_response": inc_scored.p_success if inc_scored else None,
        "incumbent_cost_cad": action_cost(inc) if inc in ACTIONS else None,
        "queue": ctx.get("queue"), "current_dpd": ctx.get("current_dpd"), "total_overdue": ctx.get("total_overdue"),
        "action": c.action, "action_label": ACTIONS[c.action].label, "channel": c.channel,
        "pressure": c.pressure, "day": str(c.window.day) if c.window and c.window.day else None,
        "start_local": c.window.start_local if c.window else None,
        "end_local": c.window.end_local if c.window else None,
        "time_zone": c.window.time_zone if c.window else None,
        "allowed_start_local": allowed_w.start_local if allowed_w else None,
        "allowed_end_local": allowed_w.end_local if allowed_w else None,
        "p_response": c.p_success, "expected_value_cad": c.expected_value_cad, "cost_cad": c.cost_cad,
        "method": c.method, "routed_by": d.routed_by, "hardship_safeguard": d.safeguard.active,
        "specialist_routing": bool(d.safeguard.active),
        "requires_approval": d.requires_approval,
        "approval_reason": "; ".join(dict.fromkeys(d.approval_reasons)) or None,
        "explanation": explain(d), "incumbent_action": ctx.get("incumbent_action"),
        "model_version": model_version, "rule_version": f"contact {d.guardrail.rule_version}; "
                                                         f"hardship {d.safeguard.rule_version}",
        "feature_snapshot_id": _snapshot_id(ctx), "alternatives_json": json.dumps(alts, default=str),
    }


def _decide_chunk(args: tuple[list[str], str]) -> list[dict]:
    from decisioning import scorer
    from decisioning.context import load_case_contexts
    from decisioning.nba import decide, killswitch_on
    from decisioning.safeguard import load_programs
    from decisioning.timing import rpc_by_hour

    ids, as_of_s = args
    as_of = date.fromisoformat(as_of_s)
    rates, programs = rpc_by_hour(as_of), load_programs(as_of)
    feats = _features(ids, as_of)
    kill = killswitch_on()
    mv = "killswitch:incumbent" if kill else scorer.model_version()
    out = []
    for cid, ctx in load_case_contexts(ids, as_of).items():
        ctx["_features"] = feats.get(cid)
        if kill:
            ctx["_killswitch"] = True
        d = decide(ctx, programs=programs, rpc_rates=rates)
        out.append(_row(d, mv if ctx["_features"] else None))
    return out


def decide_all(case_ids: list[str], as_of: date = AS_OF_DATE, workers: int | None = None,
               verbose: bool = True) -> pd.DataFrame:
    chunks = [(case_ids[i:i + CHUNK], as_of.isoformat()) for i in range(0, len(case_ids), CHUNK)]
    workers = workers or int(os.environ.get("L4_WORKERS", "4"))
    rows: list[dict] = []
    t0 = time.time()
    if workers <= 1 or len(chunks) == 1:
        for i, ch in enumerate(chunks):
            rows += _decide_chunk(ch)
            if verbose:
                print(f"[nightly] {min((i + 1) * CHUNK, len(case_ids)):,}/{len(case_ids):,} decided "
                      f"({time.time() - t0:.0f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, part in enumerate(ex.map(_decide_chunk, chunks)):
                rows += part
                if verbose and (i % 5 == 4 or i == len(chunks) - 1):
                    print(f"[nightly] {len(rows):,}/{len(case_ids):,} decided ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- capacity


def capacity(as_of: date = AS_OF_DATE) -> dict:
    """Channel capacity (global) and team call capacity (agent shifts) for the plan date."""
    d = data_dir() / "silver"
    con = connect()
    try:
        cap: dict = {"call_band": {}, "message": {}, "team_calls": {}, "team_evening": {}}
        cc = d / "channel_capacity.parquet"
        if cc.exists():
            for ch, band, units, outage in con.execute(
                    f"""SELECT channel, time_band, capacity_units, coalesce(outage_flag, false)
                        FROM {_src(cc)} WHERE date = ?::DATE""", [as_of]).fetchall():
                units = 0 if outage else int(units or 0)
                if ch == "call":
                    cap["call_band"][band] = units
                else:
                    cap["message"][ch] = cap["message"].get(ch, 0) + units
        sh, ag = d / "agent_shifts.parquet", d / "agents.parquet"
        if sh.exists() and ag.exists():
            for team, calls, eve in con.execute(
                    f"""SELECT a.team_id, sum(s.outbound_call_capacity), sum(s.evening_slot_capacity)
                        FROM {_src(sh)} s JOIN {_src(ag)} a USING (agent_id)
                        WHERE s.shift_date = ?::DATE AND NOT coalesce(s.absence_flag, false)
                        GROUP BY 1""", [as_of]).fetchall():
                cap["team_calls"][team] = int(calls or 0)
                cap["team_evening"][team] = int(eve or 0)
        return cap
    finally:
        con.close()


def _teams(case_ids: list[str]) -> pd.DataFrame:
    con = connect()
    try:
        con.execute("CREATE TEMP TABLE _t(case_id VARCHAR)")
        con.executemany("INSERT INTO _t VALUES (?)", [(c,) for c in case_ids])
        return con.execute(f"""SELECT case_id, assigned_team AS team_id, assigned_agent_id AS agent_id
                               FROM {_src(paths()['case_360'])} WHERE case_id IN (SELECT case_id FROM _t)""").df()
    finally:
        con.close()


def _band(start: str | None) -> str:
    s = start or "09:00"
    for band, lo, hi in CALL_BANDS:
        if lo <= s < hi:
            return band
    return "08-12" if s < "08:00" else "17-21"


def _other_slot(r, team, fits) -> tuple[str, str] | None:
    """The first other call band (evening first if it was daytime, else daytime then morning) that overlaps the
    customer's permitted window and has capacity."""
    lo = r.get("allowed_start_local") if isinstance(r.get("allowed_start_local"), str) else "08:00"
    hi = r.get("allowed_end_local") if isinstance(r.get("allowed_end_local"), str) else "21:00"
    current = _band(r["start_local"])
    for band, b_lo, b_hi in sorted(CALL_BANDS, key=lambda b: {"12-17": 0, "08-12": 1, "17-21": 2}[b[0]]):
        if band == current:
            continue
        s, e = max(b_lo, lo), min(b_hi, hi)
        if s < e and fits("call", s, team):
            return s, e
    return None


def allocate(plan: pd.DataFrame, cap: dict) -> pd.DataFrame:
    """Greedy by expected value under channel and team capacity; overflow falls back to the next allowed action."""
    plan = plan.copy()
    band_left = dict(cap["call_band"])
    msg_left = dict(cap["message"])
    team_left, eve_left = dict(cap["team_calls"]), dict(cap["team_evening"])
    have_team = bool(team_left)
    order = plan.assign(_v=plan["expected_value_cad"].fillna(-1e9)).sort_values(
        ["_v", "case_id"], ascending=[False, True]).index
    status, final, fell_back, reslot = {}, {}, {}, {}

    def fits(channel: str, start: str | None, team: str | None) -> bool:
        if channel == "call":
            b = _band(start)
            if band_left and band_left.get(b, 0) <= 0:
                return False
            if have_team and team is not None and team_left.get(team, 0) <= 0:
                return False
            return not (have_team and team is not None and b == "17-21" and eve_left.get(team, 0) <= 0)
        if channel in MESSAGE_CHANNELS:
            return not msg_left or msg_left.get(channel, 0) > 0
        return True

    def take(channel: str, start: str | None, team: str | None) -> None:
        if channel == "call":
            b = _band(start)
            if b in band_left:
                band_left[b] -= 1
            if have_team and team is not None:
                team_left[team] = team_left.get(team, 0) - 1
                if b == "17-21":
                    eve_left[team] = eve_left.get(team, 0) - 1
        elif channel in msg_left:
            msg_left[channel] -= 1

    for i in order:
        r = plan.loc[i]
        team = r.get("team_id") if pd.notna(r.get("team_id")) else None
        if r["channel"] == "none":
            status[i] = "route" if pd.notna(r["routed_by"]) and r["routed_by"] else "no_contact"
            continue
        if fits(r["channel"], r["start_local"], team):
            take(r["channel"], r["start_local"], team)
            status[i] = "planned"
            continue
        if r["channel"] == "call":  # best slot full: another band inside the customer's permitted window
            slot = _other_slot(r, team, fits)
            if slot:
                take("call", slot[0], team)
                status[i] = "planned_other_slot"
                reslot[i] = slot
                continue
        for alt in json.loads(r["alternatives_json"] or "[]"):
            if alt["channel"] == "none" or not fits(alt["channel"], alt["start"], team):
                continue
            take(alt["channel"], alt["start"], team)
            status[i] = "planned_fallback"
            final[i] = alt
            fell_back[i] = r["action"]
            break
        else:
            status[i] = "deferred_capacity"
    plan["allocation"] = pd.Series(status)
    plan["planned_action"] = plan["action"]
    plan["planned_channel"] = plan["channel"]
    plan["capacity_note"] = None
    from decisioning.actions import action_cost, max_approval

    for i, alt in final.items():  # the fallback action's own label, cost, value and approval
        a = alt["action"]
        plan.at[i, "planned_action"] = a
        plan.at[i, "planned_channel"] = alt["channel"]
        plan.at[i, "start_local"], plan.at[i, "end_local"] = alt["start"], alt["end"]
        if "action_label" in plan:
            plan.at[i, "action_label"] = ACTIONS[a].label if a in ACTIONS else a
        if "cost_cad" in plan:
            plan.at[i, "cost_cad"] = action_cost(a) if a in ACTIONS else None
        if "p_response" in plan:
            plan.at[i, "p_response"] = alt.get("p")
        plan.at[i, "expected_value_cad"] = alt.get("ev")
        plan.at[i, "requires_approval"] = max_approval(plan.at[i, "requires_approval"],
                                                       ACTIONS[a].approval if a in ACTIONS else "none")
        plan.at[i, "capacity_note"] = (f"{fell_back[i].replace('_', ' ')} was over capacity; next allowed action "
                                       "used (the explanation describes the original pick)")
    for i, (s, e) in reslot.items():
        plan.at[i, "capacity_note"] = (f"best slot {plan.at[i, 'start_local']}-{plan.at[i, 'end_local']} full; "
                                       f"moved to {s}-{e} (value estimated at the best slot)")
        plan.at[i, "start_local"], plan.at[i, "end_local"] = s, e
    plan.loc[plan["allocation"] == "deferred_capacity", "capacity_note"] = "over capacity today: deferred to tomorrow"
    plan["review_status"] = [
        "deferred" if al == "deferred_capacity"
        else "awaiting_supervisor" if a == "supervisor"
        else "pending_team_lead" if ch in MESSAGE_CHANNELS or a == "team_lead"
        else "ready_for_agent" if ch == "call" else "no_review"
        for a, ch, al in zip(plan["requires_approval"], plan["planned_channel"], plan["allocation"], strict=True)]
    return plan


def build(as_of: date = AS_OF_DATE, sample: int | None = None, workers: int | None = None,
          verbose: bool = True) -> dict:
    t0 = time.time()
    ids = open_case_ids(as_of, sample)
    if verbose:
        print(f"[nightly] {len(ids):,} open cases as of {as_of}")
    plan = decide_all(ids, as_of, workers, verbose)
    plan = plan.merge(_teams(ids), on="case_id", how="left")
    cap = capacity(as_of)
    plan = allocate(plan, cap)
    plan.insert(0, "plan_id", "PLAN-" + plan["team_id"].fillna("UNASSIGNED") + f"-{as_of:%Y%m%d}")
    plan.insert(1, "as_of_date", as_of.isoformat())
    out = plan_path(as_of, sample)
    out.parent.mkdir(parents=True, exist_ok=True)
    plan.to_parquet(out, index=False)
    summary = {
        "as_of_date": as_of.isoformat(), "cases": len(plan), "seconds": round(time.time() - t0, 1),
        "actions": plan["planned_action"].value_counts().to_dict(),
        "allocation": plan["allocation"].value_counts().to_dict(),
        "review_status": plan["review_status"].value_counts().to_dict(),
        "expected_value_cad": round(float(plan["expected_value_cad"].fillna(0).clip(lower=0).sum()), 2),
        "cost_cad": round(float(plan["cost_cad"].fillna(0).sum()), 2),
        "capacity": cap, "file": str(out),
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2, default=str))
    if verbose:
        print(f"[nightly] wrote {out} in {summary['seconds']}s")
        print(f"[nightly] allocation {summary['allocation']}")
        print(f"[nightly] review {summary['review_status']}")
        print(f"[nightly] actions {summary['actions']}")
    return summary


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    return build(sample=args.sample, workers=args.workers)


if __name__ == "__main__":
    main()

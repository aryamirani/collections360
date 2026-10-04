# Demo video script (4:26, real data, captions only)

The video demonstrates the product itself running on the release data (snapshot 28 Sep 2026). There is no
voice-over: a caption at the bottom says what each step shows. A few slides from
`docs/Collections360_pitch_deck.pdf` open and close it. It was recorded from the running Streamlit app on the
full data after `make features && make train && make nba`, with Layer 2 in its offline mode (rules and certified
metrics only) so every answer can be repeated.

## Before recording

```bash
make bootstrap          # once: data in place
make features && make train && make nba
make app                # http://localhost:8501
```

- Use a fresh decision log, so the team-lead plan starts out held (`C360_DECISIONS_DIR` set to an empty folder).
- Start with the kill-switch **off**.
- Use a light theme and a 1600×900 window.

## Timeline

| Time | On screen | Caption |
|---|---|---|
| 0:00 | Slide 1 (cover) | |
| 0:05 | Slide 2 (the problem) | |
| 0:12 | Slide 3 (architecture) | |
| 0:19 | **Home** | Collections360 on the real Maple Bank data (snapshot 28 Sep 2026): one customer view and a next best action with plain-English reasons |
| 0:24 | Home, pipeline status | All four layers are built and connected: data products, Q&A, feature store, decisioning |
| 0:33 | **Agent desktop** (signed in as supervisor) | Agent desktop: worklist and customer look-up through a role-scoped secure view (PII masked) |
| 0:43 | Look up `GC-00002938E115` | Layer 1 · one golden customer ID across all five source systems, each link with a match confidence |
| 0:45 | Source keys expanded | The source keys behind the golden ID: CRM, cards, lending, core banking CIF, collections |
| 0:51 | Field lineage expanded | Field-level lineage: every value traces back to its source system, table and record |
| 1:02 | **Data steward** | Uncertain matches are never auto-linked: a data steward reviews them side by side, and the decision feeds back into matching |
| 1:15 | **Analyst** (strategy analyst) | Layer 2 · plain-English questions over the C360 |
| 1:22 | "How many collections cases are open today, by current bucket?" | Answered by a certified metric: intent chips, the result, and the SQL that produced it |
| 1:39 | "During what hours may we make collection calls, and what applies on Sundays?" | Policy questions are answered from the current policy documents, with the section cited |
| 1:52 | "List the gender and marital status of customers who broke a promise last month." | Out-of-scope questions are refused with a reason: here, protected attributes |
| 2:07 | **Agent desktop**, case `CS-2026-629664` | Layer 4 · next best action for case CS-2026-629664 in about 0.2 s: policy guardrail, then hardship safeguard, then the models |
| 2:13 | Reasons | Every decision has plain-English reasons: the policy reason, the model value comparison and the top drivers (TreeSHAP) |
| 2:23 | Hardship evidence ("evacuated due to wildfire in Sep") | Layer 3 text features found financial hardship in an agent note, with the exact quote: supportive options only, routed to a specialist |
| 2:25 | Rules checked | Every rule checked is traced with its policy citation; blocked options show the rule that blocked them |
| 2:32 | Why not …? | 'Why not X?' for every alternative the agent might expect |
| 2:37 | Modify with a reason, then log it | A person decides: accept, modify or reject; modify and reject need a reason |
| 2:45 | Decision logged | The decision, the full recommendation and the model and rule versions go to the append-only decision log |
| 2:54 | Case `CS-2026-385188` | Another hardship case: a hardship-skilled call in the learned best time slot, served in French |
| 3:05 | **Team lead** (team CGY-EARLY-3) | Team lead: tonight's plan for every open case of the team, allocated under channel and agent-shift capacity |
| 3:09 | Plan table, 557 messages held | SMS, email and letters are held until the team lead approves the plan |
| 3:17 | Approve the plan | Plan approved and logged: the held messages are released |
| 3:26 | **Supervisor** | Supervisor queue: specialist-level hardship programmes, stop-contact, settlements and legal referrals |
| 3:40 | **Audit** (model risk), decision log | Audit (model risk, read-only): every recommendation and human decision, including the one just logged |
| 3:46 | Governance tab | 1,419 columns tagged; protected attributes and their proxies never reach a decision (a CI test blocks the build) |
| 3:52 | Fairness and monitoring tab | Kill-switch back to the incumbent engine; models in service and their calibration |
| 3:57 | Fairness table, backtest metrics | Fairness by protected group (offline, model risk only) and the backtest against the incumbent |
| 4:06 | Replay 10 open cases | Replay re-runs decisions from their logged model and rule versions: every field matches |
| 4:12 | Slide 8 (today's book: incumbent vs Collections360) | |
| 4:21 | Slide 10 (next step: a live randomised trial) | |

## Other cases worth knowing (live Q&A)

- `CS-2026-153817`: a cease case. The recommendation is to stop contact, and it needs supervisor approval.
- `GC-00002938E115` / `CS-2026-629664`: the demo customer, with keys in all five systems. A $235 promise is due
  on 14 Oct, and there is hardship from a note.

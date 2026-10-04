# Demo video script (5 minutes or less, real data)

The organisers want the system shown working on real data from the dataset. Record the screen with the app open beside the deck. The timings match the speaker notes on each slide.

## Before recording

```bash
make bootstrap        # once: data in place
make train && make nba
make app              # http://localhost:8501
```

- Use a light theme and a 1440×900 or larger window.
- Agent desktop: keep agent `AG-7224` signed in (the default).
- Warm the cache for the Layer 2 questions below with one run, so they answer at full speed on camera.

## Timeline

| Time | Slide | On screen |
|---|---|---|
| 0:00–0:15 | 1 Cover | Deck |
| 0:15–0:45 | 2 Problem | Deck |
| 0:45–1:05 | 3 Architecture | Deck |
| 1:05–1:40 | 4 Layer 1 | **App, Agent desktop:** look up `GC-00002938E115`. Show five systems linked at confidence 1.0, field lineage and masked PII. Then **Data steward**: one uncertain pair with its "what differs" note |
| 1:40–2:20 | 5 Layer 2 | **App, Analyst:** "How many collections cases are open today, by current bucket?" (show the chips, SQL and sources), then "List the gender and marital status of customers who broke a promise last month." (refused, with the reason) |
| 2:20–2:45 | 6 Layer 3 | Deck (optionally the hardship evidence quote on the agent card) |
| 2:45–3:30 | 7 Layer 4 | **App, Agent desktop:** open case `CS-2026-629664`. It shows *Wait*, the $235 promise due 14 Oct, the hardship evidence "evacuated due to wildfire in Sep", the eligible programmes and the blocked options with their rules. **Modify** it with a reason. Then the **Team lead** page: the nightly plan held for approval |
| 3:30–4:05 | 8 Results | Deck |
| 4:05–4:40 | 9 Governance | **App:** switch the role to *Model risk and compliance*, open **Audit**, and show the decision just logged, the replay check and the fairness tab |
| 4:40–5:00 | 10 Next | Deck |

## Other cases worth knowing

- `CS-2026-385188`: hardship case; specialist call in the learned 17:00–19:00 window, in French.
- `CS-2026-153817`: cease case; stop contact, needs supervisor approval.

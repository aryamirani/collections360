# Docs handoff: README and architecture diagram

Regenerate the diagram (A4 landscape, PNG at 300 dpi plus vector PDF): `uv run --with matplotlib python docs/architecture_src/draw.py` (matplotlib is not a project dependency; the script exits non-zero if any text leaves its box or overlaps another).
To change it, edit node text, `STATUS` (layer chips: flip Layer 3 or 4 to `("BUILT", "built")` and drop `dashed=True` on its nodes when it lands) and `THEMES` at the top of `docs/architecture_src/draw.py`, then re-run and look at `docs/architecture.png`.
README TODO before submission: (1) Naman and Shardul fill the two AI-tools bullets and "What is built" for Layers 3 and 4, and confirm the Layer 3/4 design-change rows; (2) Arya re-checks the numbers (DQ check count, benchmark score after the LLM run, drift report link) against `docs/data_quality_report.md` and `HANDOFF.md` §5.
Unverified claims to confirm: steward decisions feed back into matching (`identity/overrides.py`, in progress when the README was written) and `docs/drift_report.md` (from `dq/drift.py`) exists.
README rule: commits carry no Claude/AI co-author lines; AI use is disclosed in the README's "AI tools used" section only.

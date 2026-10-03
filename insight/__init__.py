"""Layer 2 (Insight and NLP): plain-English Q&A over the collections data and policies.

    from insight import answer, AnswerCard
    card = answer("What was the promise-kept rate for promises due in August 2026?", role="analyst")
    card.answer_text, card.sql, card.sources, card.refused

See docs/handoff/layer2_insight.md.
"""

from insight.models import AnswerCard, Intent  # noqa: F401


def answer(question: str, role: str = "analyst", use_llm: bool = True) -> AnswerCard:
    """Scope guard -> route (metric SQL / policy RAG / case look-up / incident) -> AnswerCard. Never raises."""
    from insight.pipeline import answer as _answer

    return _answer(question, role=role, use_llm=use_llm)


def recompile(card: AnswerCard) -> AnswerCard:
    """Re-run a metric card after its intent chips were edited (certified template, no LLM)."""
    from insight.pipeline import recompile_card

    return recompile_card(card)


__all__ = ["answer", "recompile", "AnswerCard", "Intent"]

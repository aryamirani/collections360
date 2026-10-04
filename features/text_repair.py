"""Repair of accents lost in an encoding round-trip (cp1252 -> UTF-8) in agent notes.

A few thousand notes (almost all French) reach us with every accented letter replaced by U+FFFD, e.g.
"parl� au client", "n'a pas �t� appliqu�", "apr�s". The repair is data-driven, with no word list typed in:

1. vocabulary: every word (lower case) in the notes that have no U+FFFD, with its frequency;
2. for each damaged word, every U+FFFD is replaced by one of the accented letters below, and the candidate that is the
   most frequent clean word wins ("apr�s" -> "après", "�ch�ance" -> "échéance", "�a" -> "ça");
3. fall-backs: a standalone U+FFFD is the preposition "à"; a word with no clean match gets "é" (the most common lost
   letter) and is counted as unresolved.

Case follows the word: an all-capitals word gets capital letters ("APPEL�" -> "APPELÉ").

    from features.text_repair import TextRepairer
    rep = TextRepairer.from_notes(con, notes_parquet)
    fixed = rep.repair(text)          # -> Repair(text, tokens, from_vocabulary, standalone, unresolved)

Used by features/text.py before rule extraction; text_insights carries `text_repaired`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import product

LOST = "�"
CANDIDATES = "éèêàâçôîûùëï"
STANDALONE = "à"
FALLBACK = "é"
MAX_LOST_PER_TOKEN = 4  # 12**4 candidates; longer runs fall back
TOKEN = re.compile(r"(?:[^\W\d_]|�)+")


@dataclass
class Repair:
    text: str
    tokens: int = 0            # damaged words in the text
    from_vocabulary: int = 0   # repaired from the clean-note vocabulary
    standalone: int = 0        # lone U+FFFD -> "à"
    unresolved: int = 0        # no clean match: fallback "é"

    @property
    def repaired(self) -> bool:
        return self.tokens > 0


def vocabulary_sql(notes_source: str) -> str:
    """Word frequencies over notes with no U+FFFD (DuckDB; `notes_source` is a FROM-able expression)."""
    return (f"SELECT tok, count(*) AS n FROM (SELECT unnest(regexp_extract_all(lower(note_text), '\\pL+')) AS tok "
            f"FROM {notes_source} WHERE note_text IS NOT NULL AND NOT contains(note_text, chr(65533))) GROUP BY 1")


@dataclass
class TextRepairer:
    vocab: dict[str, int]
    _cache: dict[str, tuple[str, str]] = field(default_factory=dict, repr=False)

    @classmethod
    def from_notes(cls, con, notes_parquet: str) -> TextRepairer:
        """Vocabulary from the clean notes in `notes_parquet` (an SQL string literal of the Parquet path)."""
        rows = con.execute(vocabulary_sql(f"read_parquet({notes_parquet})")).fetchall()
        return cls({t: int(n) for t, n in rows})

    def _fix_lower(self, low: str) -> tuple[str, str]:
        """(fixed lower-case word, how) with how in vocabulary | standalone | unresolved."""
        hit = self._cache.get(low)
        if hit:
            return hit
        k = low.count(LOST)
        if low.strip(LOST) == "":
            out = (STANDALONE * len(low) if len(low) == 1 else FALLBACK * len(low), "standalone" if len(low) == 1 else "unresolved")
        else:
            best, best_n = None, 0
            if k <= MAX_LOST_PER_TOKEN:
                parts = low.split(LOST)
                for combo in product(CANDIDATES, repeat=k):
                    cand = parts[0] + "".join(c + p for c, p in zip(combo, parts[1:]))
                    n = self.vocab.get(cand, 0)
                    if n > best_n:
                        best, best_n = cand, n
            out = (best, "vocabulary") if best else (low.replace(LOST, FALLBACK), "unresolved")
        self._cache[low] = out
        return out

    def fix_token(self, tok: str) -> tuple[str, str]:
        fixed, how = self._fix_lower(tok.lower())
        letters = [c for c in tok if c != LOST]
        if letters and all(c.isupper() for c in letters if c.isalpha()):
            return fixed.upper(), how
        # keep the original letters (and their case); only the lost positions take the repaired letter
        return "".join(f if o == LOST else o for o, f in zip(tok, fixed)), how

    def repair(self, text: str | None) -> Repair:
        if not isinstance(text, str) or LOST not in text:
            return Repair(text)
        stats = Repair(text)

        def sub(m: re.Match) -> str:
            tok = m.group(0)
            if LOST not in tok:
                return tok
            fixed, how = self.fix_token(tok)
            stats.tokens += 1
            if how == "vocabulary":
                stats.from_vocabulary += 1
            elif how == "standalone":
                stats.standalone += 1
            else:
                stats.unresolved += 1
            return fixed

        stats.text = TOKEN.sub(sub, text)
        return stats

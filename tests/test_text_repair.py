"""Accent repair of agent notes (features/text_repair.py). Unit tests run without data; the data test skips."""

from __future__ import annotations

import pytest

from features.text_repair import LOST, TextRepairer

VOCAB = {"parlé": 900, "parle": 50, "été": 400, "appliqué": 300, "après": 200, "prévu": 150, "échéance": 80,
         "ça": 60, "août": 40, "fâché": 10, "appelé": 500}
L = LOST


def test_vocabulary_picks_most_frequent_clean_word():
    r = TextRepairer(VOCAB).repair(f"parl{L} au client. n'a pas {L}t{L} appliqu{L}. paiera apr{L}s la paie, rappel pr{L}vu")
    assert r.text == "parlé au client. n'a pas été appliqué. paiera après la paie, rappel prévu"
    assert (r.tokens, r.from_vocabulary, r.unresolved) == (5, 5, 0)


def test_several_lost_letters_and_other_accents():
    rep = TextRepairer(VOCAB)
    assert rep.repair(f"{L}ch{L}ance le 15 {L}a va, ao{L}t").text == "échéance le 15 ça va, août"
    assert rep.repair(f"client f{L}ch{L}").text == "client fâché"


def test_standalone_and_fallback():
    r = TextRepairer(VOCAB).repair(f"paiera {L} la fin du mois, r{L}cet")
    assert r.text == "paiera à la fin du mois, récet"
    assert (r.standalone, r.unresolved) == (1, 1)


def test_case_and_no_op():
    rep = TextRepairer(VOCAB)
    assert rep.repair(f"APPEL{L} - PARL{L}").text == "APPELÉ - PARLÉ"
    assert rep.repair(f"Parl{L} au client").text == "Parlé au client"
    clean = rep.repair("spoke to customer")
    assert clean.text == "spoke to customer" and not clean.repaired
    assert rep.repair(None).text is None


def test_length_is_preserved():
    txt = f"client a appel{L}, promesse 270$ 8 sept. {L} confirmer"
    assert len(TextRepairer(VOCAB).repair(txt).text) == len(txt)


def test_on_silver_notes():
    from features import config

    notes = config.SILVER / "agent_notes.parquet"
    if not notes.exists():
        pytest.skip("silver agent_notes not built")
    from features.text import repairer

    con = config.connect()
    rep = repairer(con)
    rows = con.execute(f"SELECT note_text FROM read_parquet('{notes.as_posix()}'.replace('''', '''''')) "
                       "WHERE contains(note_text, chr(65533)) LIMIT 2000").fetchall() if False else \
        con.execute("SELECT note_text FROM read_parquet(?) WHERE contains(note_text, chr(65533)) LIMIT 2000",
                    [notes.as_posix()]).fetchall()
    assert rows, "expected damaged notes in the release"
    stats = [rep.repair(t) for (t,) in rows]
    assert all(LOST not in r.text for r in stats)
    tokens = sum(r.tokens for r in stats)
    assert sum(r.unresolved for r in stats) <= 0.01 * tokens

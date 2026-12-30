"""Offline unit checks for the auto-romanize pass (worker/app/pipeline/romanize.py, Concern A).

Pure core + an injected fake LLM (no network, no model). Run in the worker venv:
  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_romanize_unit.py
"""

import asyncio
import json
import sys
from types import SimpleNamespace

from app.pipeline.romanize import apply_map, build_map, parse_names, romanize_blocks

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

checks = 0


def ok(cond: bool, label: str) -> None:
    global checks
    assert cond, f"FAIL: {label}"
    checks += 1
    print(f"  ok: {label}")


# --- parse_names: robust to shape ---------------------------------------------------------
ok(parse_names('{"names":[{"cyrillic":"Мэллоу","latin":"Mellow"}]}') == [("Мэллоу", "Mellow")],
   "parse {names:[...]}")
ok(parse_names('[{"cyrillic":"Эйр","latin":"Air"}]') == [("Эйр", "Air")], "parse bare array")
ok(parse_names('junk {"names":[{"cyrillic":"Пичес","latin":"Peaches"}]} tail')
   == [("Пичес", "Peaches")], "parse JSON embedded in prose")
ok(parse_names("not json") == [], "parse junk -> empty")

# --- build_map: only real Cyrillic->Latin substitutions -----------------------------------
m = build_map([("Мэллоу", "Mellow"), ("Достоевский", "Достоевский"), ("", "X"),
               ("Эйр", "Air"), ("Foo", "Bar"), ("Питер", "Питер")])
ok(m == {"Мэллоу": "Mellow", "Эйр": "Air"}, "build_map keeps Cyrillic->Latin only")
ok(build_map([("Хеллфайр", "Хеллфаер")]) == {}, "drop Cyrillic->Cyrillic (LLM echoed back)")
ok(build_map([("Air", "Air")]) == {}, "drop Latin source / equal")

# --- apply_map: word-bounded, longest-first -----------------------------------------------
ok(apply_map("группы «Мэллоу» и «Эйр».", {"Мэллоу": "Mellow", "Эйр": "Air"})
   == "группы «Mellow» и «Air».", "substitute inside guillemets")
ok(apply_map("Мэллоуский проект", {"Мэллоу": "Mellow"}) == "Мэллоуский проект",
   "never substitute inside a longer word")
ok(apply_map("«Крейзи Уорлд» и «Крейзи»", {"Крейзи Уорлд": "Crazy World", "Крейзи": "Crazy"})
   == "«Crazy World» и «Crazy»", "longest-first: multi-word wins over its part")


# --- romanize_blocks end-to-end with a fake LLM -------------------------------------------
class _FakeLLM:
    def __init__(self, names):
        self._raw = json.dumps({"names": names})

    async def generate(self, prompt, system=None, format=None, temperature=0, num_predict=0):
        return self._raw


async def _e2e():
    def sp(text):
        return {"kind": "speech", "t": 0, "end": 10, "text": text, "segment_type": "host_speech"}

    blocks = [
        sp("группы «Мэллоу» с «Дрэгонфлай»"),
        {"kind": "music", "t": 10, "end": 20},
        sp("«ФМ Достоевский» ставит «Мэллоу»"),
    ]
    s = SimpleNamespace(synth_chunk_words=1800)
    llm = _FakeLLM([{"cyrillic": "Мэллоу", "latin": "Mellow"},
                    {"cyrillic": "Дрэгонфлай", "latin": "Dragonfly"}])
    before = [b["text"] for b in blocks if b.get("kind") == "speech"]
    out, n = await romanize_blocks(blocks, s, "ru", llm=llm)
    # the count is SUBSTITUTIONS applied, not names proposed: «Мэллоу» twice + «Дрэгонфлай» once
    ok(n == 3, "e2e: three substitutions applied (not two names mapped)")
    ok(out[0]["text"] == "группы «Mellow» с «Dragonfly»", "e2e: block 1 romanized")
    # same name in a later block is romanized consistently; Russian «ФМ Достоевский» untouched
    ok(out[2]["text"] == "«ФМ Достоевский» ставит «Mellow»",
       "e2e: consistent across blocks, Russian name left alone")
    # COPY-ON-WRITE: the caller's blocks must be untouched, or the announcement recognizer's
    # Phase-C grounding (which runs on this same list) would validate LLM-authored text.
    ok([b["text"] for b in blocks if b.get("kind") == "speech"] == before,
       "e2e: input blocks NOT mutated (announce grounding still sees the DJ's real words)")
    ok(out is not blocks and out[0] is not blocks[0], "e2e: returns a new list + new dicts")
    ok(out[1] is blocks[1], "e2e: unchanged blocks are shared, not copied")

    # language gate: the prompt is Russian-specific, so another Cyrillic language is skipped
    uk = [sp("гурт «Мэллоу»")]
    out_uk, n_uk = await romanize_blocks(uk, s, "uk", llm=llm)
    ok(n_uk == 0 and out_uk[0]["text"] == "гурт «Мэллоу»", "language gate: non-ru left untouched")
    out_none, n_none = await romanize_blocks(uk, s, None, llm=llm)
    ok(n_none == 0, "language gate: unknown language is skipped, not assumed Russian")


asyncio.run(_e2e())

print(f"\nverify_romanize_unit: OK ({checks} checks)")

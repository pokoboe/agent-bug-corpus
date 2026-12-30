"""Offline unit checks for the inline entity anchors (ADR-0033 Phase 3).

Covers the pure read-time matcher: surface-form matching with Slavic inflection
tails, longest-match-first non-overlap, word boundaries, rejected-entity exclusion,
artist handling, and the annotate pass over reading blocks.

Run:  PYTHONPATH="backend;." backend/venv/Scripts/python tooling/verify_entity_anchors_unit.py
"""

import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.entity_anchors import (  # noqa: E402
    _entity_index,
    annotate_anchors,
    find_spans,
)

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{f' — {detail}' if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


P_ID, T_ID, A_ID = str(uuid4()), str(uuid4()), str(uuid4())

PEOPLE = [
    {"id": P_ID, "name": "Тули Купферберг", "status": "proposed", "confidence": 0.7,
     "surface_forms": ["Тули Купферберг"], "hosts": None},
    {"id": str(uuid4()), "name": "Отброшенный", "status": "rejected",
     "surface_forms": ["Отброшенный"], "hosts": None},
]
TOPICS = [
    {"id": T_ID, "status": "confirmed", "confidence": 1.0,
     "surface_forms": ["панк-рок", "панк-рока"],
     "topics": {"name": "punk rock", "slug": "punk-rock"}},
]
TRACKS = [
    {"artist": "The Fugs", "artist_id": A_ID, "artist_slug": "the-fugs"},
    {"artist": "Безымянные", "artist_id": None},  # no canonical -> skipped
]

ENTS = _entity_index(PEOPLE, TOPICS, TRACKS)

print("== entity index ==")
check("rejected person excluded", all(e["entity_id"] != PEOPLE[1]["id"] for e in ENTS))
check("artist without artist_id excluded", sum(1 for e in ENTS if e["kind"] == "artist") == 1)
check("topic carries canonical slug", any(e["slug"] == "punk-rock" for e in ENTS))

print("== find_spans (matcher) ==")
text = "Основатель группы The Fugs Тули Купферберг писал о панк-роке всю жизнь."
spans = find_spans(text, ENTS)
kinds = {s["kind"]: s for s in spans}
check("all three kinds anchored", set(kinds) == {"person", "topic", "artist"}, str(spans))
check("offsets slice the exact surface",
      all(text[s["start"]:s["end"]] == s["text"] for s in spans))
check("inflection tail matched (панк-роке via панк-рок)",
      kinds["topic"]["text"] == "панк-роке", kinds.get("topic", {}).get("text", ""))

# Slavic case tail on the person's name
spans2 = find_spans("Мы говорили о Тули Купферберге вчера.", ENTS)
check("genitive person form matched",
      any(s["text"] == "Тули Купферберге" for s in spans2), str(spans2))

# word boundaries: a form must not match inside another word (short token exact)
short_ent = [{"kind": "person", "entity_id": str(uuid4()), "status": "proposed", "slug": None,
              "confidence": None, "mbid": None, "forms": ["Ted"]}]
check("short token: no match inside 'Teddy'", find_spans("Teddy Roosevelt spoke.", short_ent) == [])
check("short token: exact word matches", len(find_spans("Ted spoke.", short_ent)) == 1)

# longest-match-first: full name beats a single-token sub-form
multi = [
    {"kind": "person", "entity_id": str(uuid4()), "status": "proposed", "slug": None,
     "confidence": None, "mbid": None, "forms": ["Михаил"]},
    {"kind": "person", "entity_id": str(uuid4()), "status": "confirmed", "slug": "kuz",
     "confidence": None, "mbid": None, "forms": ["Михаил Кузьмичев"]},
]
sp = find_spans("Ведущий Михаил Кузьмичев в студии.", multi)
check("longest form wins, no overlap", len(sp) == 1 and sp[0]["slug"] == "kuz", str(sp))

# case-insensitive
check("case-insensitive match", len(find_spans("группа THE FUGS играла", ENTS)) >= 1)

print("== Phase 4: musician hint + artist link on person entries ==")
linked = [{"id": str(uuid4()), "name": "lux interior", "status": "proposed",
           "surface_forms": ["Lux Interior"], "hosts": None, "is_musician": True,
           "artist_id": A_ID, "artists": {"slug": "the-cramps", "mbid": "m-1",
                                          "status": "active"}}]
e4 = _entity_index(linked, [], [])[0]
check("musician hint carried", e4["musician"] is True)
check("active artist link carried",
      e4["artist_id"] == A_ID and e4["artist_slug"] == "the-cramps" and e4["mbid"] == "m-1")
sp4 = find_spans("That was Lux Interior on vocals.", [e4])
check("span carries Phase 4 fields",
      sp4 and sp4[0]["musician"] is True and sp4[0]["artist_slug"] == "the-cramps",
      str(sp4))
merged_canon = [{**linked[0], "artists": {"slug": "x", "mbid": "m-2", "status": "merged"}}]
e5 = _entity_index(merged_canon, [], [])[0]
check("merged/rejected canon suppressed",
      e5["artist_id"] is None and e5["artist_slug"] is None and e5["mbid"] is None)
check("plain person defaults", ENTS[0].get("musician") is False
      and ENTS[0].get("artist_id") is None)

print("== ADR-0036 §2: artist-mention entries ==")
M_ID = str(uuid4())
MENTIONS = [
    {"id": M_ID, "name": "UK Subs", "status": "proposed", "confidence": None,
     "surface_forms": ["UK Subs", "UK Sub's"], "artist_id": None, "artists": None},
    {"id": str(uuid4()), "name": "Junk Band", "status": "rejected",
     "surface_forms": ["Junk Band"], "artist_id": None, "artists": None},
    {"id": str(uuid4()), "name": "The Ramones", "status": "confirmed", "confidence": 0.72,
     "surface_forms": ["The Ramones"], "artist_id": A_ID,
     "artists": {"name": "Ramones", "slug": "ramones", "mbid": "m-r", "status": "active"}},
]
ments = _entity_index([], [], [], MENTIONS)
check("rejected mention excluded", len(ments) == 2)
check("UNLINKED mention still anchors (popover confirms/links it)",
      any(e["entity_id"] == M_ID and e["kind"] == "artist_mention"
          and e["canonical_id"] is None for e in ments))
check("linked mention carries canon slug + mbid",
      any(e["canonical_id"] == A_ID and e["slug"] == "ramones" and e["mbid"] == "m-r"
          and e["artist_slug"] == "ramones" for e in ments))
spm = find_spans("That was the UK Subs, and The Ramones after the break.", ments)
check("mention spans found with kind=artist_mention",
      len(spm) == 2 and all(s["kind"] == "artist_mention" for s in spm), str(spm))
merged_mention = [{**MENTIONS[2],
                   "artists": {"name": "X", "slug": "x", "mbid": "m-2", "status": "merged"}}]
em = _entity_index([], [], [], merged_mention)[0]
check("merged canon suppressed on mention",
      em["canonical_id"] is None and em["slug"] is None and em["mbid"] is None)

print("== annotate_anchors (blocks pass) ==")
blocks = [
    {"t": 0, "end": 5, "kind": "speech", "text": "Тули Купферберг основал The Fugs."},
    {"t": 5, "end": 30, "kind": "music", "track_id": "x"},
    {"t": 30, "end": 40, "kind": "speech", "text": "Ничего именованного здесь нет."},
]
annotate_anchors(blocks, PEOPLE, TOPICS, TRACKS, MENTIONS)
check("speech block with matches gets anchors", len(blocks[0].get("anchors") or []) == 2,
      str(blocks[0].get("anchors")))
check("music block untouched", "anchors" not in blocks[1])
check("no-match block gets no anchors key", "anchors" not in blocks[2])
check("anchors sorted by start",
      [a["start"] for a in blocks[0]["anchors"]]
      == sorted(a["start"] for a in blocks[0]["anchors"]))
annotate_anchors(blocks, [], [], [])
check("no entities -> annotate is a no-op", len(blocks[0]["anchors"]) == 2)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
    sys.exit(1)
print("ALL PASS")

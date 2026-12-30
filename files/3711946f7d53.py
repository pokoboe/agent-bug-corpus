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
    # SPEC-0004: production selects `tracks(*,artists(slug,status))` and `tracks` has no
    # `artist_slug` column, so the embed is where the slug really comes from. The fixture
    # carried a bare `artist_slug` and no embed, which is a shape production never produces —
    # and it meant the E5 guard could be added without a single check noticing.
    {"artist": "The Fugs", "artist_id": A_ID,
     "artists": {"slug": "the-fugs", "status": "active"}},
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

print("== SPEC-0004 / E5: a dead canon row contributes no link ==")
# The artist_mention branch has guarded this since Phase 4, with the comment "merged/rejected
# canon rows still contribute nothing — dead links". The person and track-artist branches did
# not, and could not: `hosts(name,slug)` and `tracks(*,artists(slug))` never fetched `status`.
# `/hosts/:slug` and `/artists/:slug` both resolve through active-only views, so an unguarded
# slug is a public link to a 404.


def _person(host):
    return [{"id": str(uuid4()), "name": "Иван Иванов", "status": "confirmed",
             "surface_forms": ["Иван Иванов"], "host_id": "h-1", "hosts": host}]


def _track(embed):
    return [{"artist": "The Fugs", "artist_id": A_ID, "artists": embed}]


_live = _entity_index(_person({"slug": "ivan", "status": "active"}), [], [])[0]
check("host ACTIVE -> the anchor links", _live["slug"] == "ivan" and _live["canonical_id"],
      str(_live))
for _st in ("merged", "rejected"):
    _dead = _entity_index(_person({"slug": "ivan", "status": _st}), [], [])[0]
    check(f"host {_st.upper()} -> no slug, no canonical id",
          _dead["slug"] is None and _dead["canonical_id"] is None, str(_dead))
    # The anchor itself must survive: the moderator still needs to see the mention, and the
    # reader still gets the name. Only the LINK goes.
    check(f"host {_st.upper()} -> the anchor still exists and still carries the name",
          _dead["kind"] == "person" and _dead["name"] == "Иван Иванов", str(_dead))

# Fail CLOSED. `status` absent means "not selected", and treating that as active is exactly how
# this defect was born — the embed did not fetch the column for a year and nothing complained.
_nostatus = _entity_index(_person({"slug": "ivan"}), [], [])[0]
check("host with NO status key -> fails closed, no slug", _nostatus["slug"] is None,
      str(_nostatus))
_nohost = _entity_index(_person(None), [], [])[0]
check("person with no host row at all -> no slug", _nohost["slug"] is None, str(_nohost))

_ta_live = [e for e in _entity_index([], [], _track({"slug": "fugs", "status": "active"}))
            if e["kind"] == "artist"][0]
check("track artist ACTIVE -> the anchor links",
      _ta_live["slug"] == "fugs" and _ta_live["canonical_id"] == A_ID, str(_ta_live))
_ta_dead = [e for e in _entity_index([], [], _track({"slug": "fugs", "status": "rejected"}))
            if e["kind"] == "artist"][0]
check("track artist REJECTED -> no slug, no canonical id",
      _ta_dead["slug"] is None and _ta_dead["canonical_id"] is None, str(_ta_dead))
check("track artist REJECTED -> the anchor still exists",
      _ta_dead["kind"] == "artist" and _ta_dead["name"] == "The Fugs", str(_ta_dead))
_ta_none = [e for e in _entity_index([], [], _track(None)) if e["kind"] == "artist"][0]
check("track artist with no embed -> fails closed", _ta_none["slug"] is None, str(_ta_none))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
    sys.exit(1)
print("ALL PASS")

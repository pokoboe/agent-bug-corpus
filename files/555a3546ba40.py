"""Offline unit check: the ADR-0033 confidence instrument is EDITOR-ONLY at the column
level (architecture review 2026-07-02).

RLS cannot enforce this — it is row-level, and entity/track rows are public — so
`assemble_recording_detail(editor=...)` is the single gate. This suite feeds one canned
recording row through a fake PostgREST client and asserts the anon payload carries NO
confidence anywhere while the editor payload carries all of it.

Run:  PYTHONPATH="backend;." backend/venv/Scripts/python tooling/verify_editor_gating_unit.py
"""

import re
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.repositories.public_repo import assemble_recording_detail  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{f' — {detail}' if detail and not cond else ''}")
    if not cond:
        FAILURES.append(name)


REC_ID, TRACK_ID, ARTIST_ID = str(uuid4()), str(uuid4()), str(uuid4())
MBID, TRACK2_ID = str(uuid4()), str(uuid4())

_SPK1 = str(uuid4())
_ROW = {
    "id": REC_ID,
    "state": "completed",
    "moderation_status": "clean",
    "source": "manual",
    "created_at": "2026-07-02T00:00:00Z",
    "updated_at": "2026-07-02T00:00:00Z",
    "reading": [
        {"t": 0.0, "end": 10.0, "kind": "speech", "speaker": 1,
         # Every surface an assertion below calls ABSENT must occur here, or the assertion
         # is inert — it passes because nothing could have matched, not because a gate held.
         "text": "привет от Tuli Kupferberg про punk, а с ним Эд Сандерс и Secret Host, "
                 "играли Los Paranderos, а потом MC5 и The Fugs"},
        {"t": 10.0, "end": 40.0, "kind": "music", "track_id": TRACK_ID,
         "artist": "MC5", "title": "Tutti-Frutti"},
        # owner, 2026-09-30: no song lyrics anywhere — the ASR's singing inside a song
        {"t": 12.0, "end": 30.0, "kind": "speech", "speaker": 2, "segment_type": "sung_lyrics",
         "text": "invented words that stand for a song"},
    ],
    # ADR-0036 §2 + ADR-0044: an UNCONFIRMED band named in speech anchors for the editor and
    # must not reach an anonymous reader.
    "recording_artist_mentions": [
        {"id": str(uuid4()), "name": "Los Alegres Paranderos", "status": "proposed",
         "confidence": 0.7, "surface_forms": ["Los Paranderos"], "artist_id": None,
         "artists": None},
        # A CONFIRMED mention WITH an active canon row. Without it the anon set contains only a
        # person whose `host_id` is None, so `canonical_id` was None by construction and the
        # assertion that it is stripped passed on a payload where it could never appear.
        {"id": str(uuid4()), "name": "The Fugs", "status": "confirmed",
         "confidence": 0.95, "surface_forms": ["The Fugs"], "artist_id": ARTIST_ID,
         "artists": {"name": "The Fugs", "slug": "the-fugs", "status": "active",
                     "mbid": MBID}},
    ],
    # An editor JWT sees verbatim segments (anon gets [] via RLS) — model both.
    "transcripts": [
        {"id": str(uuid4()), "recording_id": REC_ID, "created_at": "2026-07-02T00:00:00Z",
         "start_sec": 0.0, "end_sec": 10.0, "content": "привет",
         "confidence": 0.42, "no_speech_prob": 0.9},
    ],
    # SPEC-0017: an editor's name for a voice ("Host") must not reach the public payload; a
    # moderator-verified host link is the only public identity of a voice.
    "speakers": [
        {"id": _SPK1, "recording_id": REC_ID, "host_id": None, "label": "SPEAKER_01",
         "display_name": "Host", "created_at": "2026-07-02T00:00:00Z",
         "updated_at": "2026-07-02T00:00:00Z"},
        {"id": str(uuid4()), "recording_id": REC_ID, "host_id": str(uuid4()),
         "label": "SPEAKER_02", "display_name": "Artemy Troitsky",
         "created_at": "2026-07-02T00:00:00Z", "updated_at": "2026-07-02T00:00:00Z"},
    ],
    "tracks": [
        # E4 / SPEC-0003: `artist_id` is what makes `_entity_index` emit a track-artist
        # entry at all, and "MC5" is in the block text above — both are required or the
        # assertion that anon carries NO artist anchor passes because nothing could match.
        {"id": TRACK_ID, "recording_id": REC_ID, "start_sec": 10.0, "end_sec": 40.0,
         "artist": "MC5", "title": "Tutti-Frutti", "confidence": 0.9,
         # `status` is required or E5's fail-closed guard strips the link and every
         # assertion below passes on a link-dead anchor. Production selects
         # `tracks(*,artists(slug,status))`; a fixture without it models a shape that
         # cannot occur — the same drift this suite's sibling was fixed for in 3355ce4.
         "boundary_confidence": 0.9, "artists": {"slug": "mc5", "status": "active"},
         "artist_id": ARTIST_ID,
         "created_at": "2026-07-02T00:00:00Z"},
        # E5 on the TRACKLIST: a REJECTED canon row keeps its slug (F1/F4's false tracks are
        # exactly this shape on the real archive) and `/artists/:slug` 404s.
        {"id": TRACK2_ID, "recording_id": REC_ID, "start_sec": 40.0, "end_sec": 70.0,
         "artist": "Kohei Tanaka", "title": "Ghost", "confidence": 0.3,
         "boundary_confidence": 0.3, "artist_id": str(uuid4()),
         "artists": {"slug": "kohei-tanaka", "status": "rejected"},
         "created_at": "2026-07-02T00:00:00Z"},
    ],
    "track_overrides": [],
    "reading_overrides": [],
    "recording_topics": [
        {"id": str(uuid4()), "topic_id": str(uuid4()), "status": "confirmed",
         "confidence": 0.87, "surface_forms": ["punk"],
         "topics": {"name": "punk", "slug": "punk"}},
    ],
    "recording_people": [
        {"id": str(uuid4()), "name": "Tuli Kupferberg", "role": "mentioned",
         "host_id": None, "status": "proposed", "source": "extraction",
         "confidence": 0.66, "surface_forms": ["Tuli Kupferberg"], "hosts": None},
        # ADR-0044: a CONFIRMED mention whose stored name differs from the words in the
        # block — the anon reader should see «Ed Sanders», the editor should see both that
        # and the raw surface, and neither should ever see the machine's confidence.
        # `is_musician` is GLiNER's zero-shot guess and rides the anchor for the popover's
        # ordering — set it, or "anon carries no musician hint" passes on a False default.
        # The canon link is what makes the anon NARROWING falsifiable: without an active
        # `artists` embed the anchor carries no mbid/artist_id and "anon carries no internal
        # identifier" passes on a payload where none could exist.
        {"id": str(uuid4()), "name": "Ed Sanders", "role": "mentioned",
         "host_id": None, "status": "confirmed", "source": "extraction",
         "confidence": 0.91, "is_musician": True, "artist_id": ARTIST_ID,
         "artists": {"slug": "the-fugs", "mbid": MBID, "status": "active"},
         "surface_forms": ["Эд Сандерс"], "hosts": None},
        # E5 on the PEOPLE array (not the anchor): a host row later MERGED still has a slug,
        # and `/hosts/:slug` resolves through an active-only view — so it is a 404.
        {"id": str(uuid4()), "name": "Merged Host", "role": "host",
         "host_id": str(uuid4()), "status": "confirmed", "source": "extraction",
         "confidence": 0.95, "surface_forms": ["Merged Host"],
         "hosts": {"name": "Merged Host", "slug": "merged-host", "status": "merged"}},
        {"id": str(uuid4()), "name": "Live Host", "role": "host",
         "host_id": str(uuid4()), "status": "confirmed", "source": "extraction",
         "confidence": 0.95, "surface_forms": ["Live Host"],
         "hosts": {"name": "Live Host", "slug": "live-host", "status": "active"}},
        # An UNCONFIRMED voiceprint-derived host association: the GDPR Art. 9 leak of
        # 2026-09-03. It must not anchor for anon under the new gate either.
        {"id": str(uuid4()), "name": "Secret Host", "role": "host",
         "host_id": str(uuid4()), "status": "proposed", "source": "voiceprint",
         "confidence": 0.8, "surface_forms": ["Secret Host"],
         "hosts": {"name": "Secret Host", "slug": "secret-host"}},
    ],
}


class _FakeQuery:
    def __init__(self, row):
        self._row = row

    def select(self, *_a, **_k):
        return self

    def eq(self, *_a):
        return self

    def limit(self, *_a):
        return self

    def execute(self):
        class R:  # noqa: N801 — mimics postgrest response
            data = [dict(self._row)]
        R.data = [dict(self._row)]
        return R()


class _FakeRows(_FakeQuery):
    """A table that answers with its own rows (speaker_names)."""

    def __init__(self, rows):
        self._rows = rows

    def execute(self):
        class R:  # noqa: N801
            data = []
        R.data = [dict(r) for r in self._rows]
        return R()


# SPEC-0017: the editor-only name table; only the editor path queries it
_SPEAKER_NAMES = [{"speaker_id": _SPK1, "name": "Ведущий"}]


class _FakeClient:
    def __init__(self, row):
        self._row = row

    def table(self, name, *_a):
        if name == "speaker_names":
            return _FakeRows(_SPEAKER_NAMES)
        return _FakeQuery(self._row)


def _detail(editor: bool, transcripts=None):
    row = {**_ROW, "transcripts": transcripts if transcripts is not None else _ROW["transcripts"]}
    return assemble_recording_detail(_FakeClient(row), REC_ID, editor=editor)


print("== SPEC-0004: the production SELECT fetches what the guards read ==")
# Found by mutation: deleting `status` from an embed survived every other check in this repo.
# The E5 guards fail CLOSED, so a missing column does not raise — every slug silently becomes
# None and all anchor links disappear. The unit suites cannot see it because they hand
# `_entity_index` its rows directly and never touch the select; and a missing embed column is
# precisely how E5 was born, `hosts(name,slug)` having never fetched it.
#
# So the select string itself is the thing under test. Not elegant — it IS the contract.
from app.repositories.public_repo import _DETAIL_SELECT  # noqa: E402


# Assert SET MEMBERSHIP of the columns, not a literal substring. PostgREST treats
# `artists(status,slug)` as identical to `artists(slug,status)`, and this project's own
# token-economy rule pushes toward replacing `tracks(*)` with an explicit column list — a
# substring check would go RED on both while still proving nothing about an embed it does
# not spell out. What must not happen is a column DISAPPEARING, so that is what is checked.
def _embed_cols(select: str, embed: str) -> set[str]:
    """The column set inside `embed(...)` in a PostgREST select string."""
    i = select.find(embed + "(")
    if i < 0:
        return set()
    depth, j = 0, i + len(embed)
    for j in range(i + len(embed), len(select)):
        if select[j] == "(":
            depth += 1
        elif select[j] == ")":
            depth -= 1
            if depth == 0:
                break
    inner = select[i + len(embed) + 1:j]
    return {c.strip() for c in re.split(r",(?![^(]*\))", inner) if c.strip()}


# There are FOUR embeds and three of them are spelled `artists(`, so a bare
# `_embed_cols(select, "artists")` always resolves to the first — the one inside `tracks(` —
# and the two under `recording_people` / `recording_artist_mentions` were asserted by nothing.
# Deleting `status` from either makes `_embed_active` fail closed and strips every person to
# artist canon link from BOTH payloads, silently. Each embed is now located inside its own
# parent before its columns are read.
for _parent, _embed, _need, _why in (
    (None, "hosts", "status", "person anchor host slug"),
    ("tracks", "artists", "status", "track-artist canon liveness"),
    ("recording_people", "artists", "status", "person -> artists canon link"),
    ("recording_people", "artists", "mbid", "the editor's Re-link MB state"),
    ("recording_artist_mentions", "artists", "status", "artist-mention canon link"),
):
    _scope = (_DETAIL_SELECT if _parent is None
              else _DETAIL_SELECT[_DETAIL_SELECT.find(_parent + "("):])
    _cols = _embed_cols(_scope, _embed)
    _where = f"{_parent} -> {_embed}" if _parent else _embed
    check(f"select fetches {_where}.{_need} — {_why}", _need in _cols, f"got {sorted(_cols)}")

print("== anon payload (editor=False; transcripts empty as RLS serves them) ==")
anon = _detail(editor=False, transcripts=[])
check("topic confidence stripped", anon.topics[0].confidence is None)
check("person confidence stripped", anon.people[0].confidence is None)
check("no block ASR confidence", all(b.confidence is None for b in anon.reading))
check("no block boundary_confidence", all(b.boundary_confidence is None for b in anon.reading))
check("track row itself still public", anon.tracks[0].title == "Tutti-Frutti")

print("== anon payload even if segments leaked into the response ==")
anon2 = _detail(editor=False)  # transcripts present — gate must still strip
check("block confidence still None", all(b.confidence is None for b in anon2.reading))
check("boundary_confidence still None", all(b.boundary_confidence is None for b in anon2.reading))

print("== no song lyrics (owner, 2026-09-30) ==")
for _who, _p in (("anon", anon), ("editor", _detail(editor=True))):
    check(f"{_who}: no sung_lyrics block in the reading",
          not any(b.segment_type == "sung_lyrics" or "rootie" in (b.text or "")
                  for b in _p.reading),
          str([b.segment_type for b in _p.reading]))

print("== speaker names (SPEC-0017) ==")
check("anon never sees the editor-only name table's value",
      all(sp.display_name != "Ведущий" for sp in anon.speakers),
      str([sp.display_name for sp in anon.speakers]))
_anon_names = {sp.label: sp.display_name for sp in anon.speakers}
check("anon: an editor-typed name without a host link is hidden",
      _anon_names.get("SPEAKER_01") is None, str(_anon_names))
check("anon: a verified host's name stays", _anon_names.get("SPEAKER_02") == "Artemy Troitsky",
      str(_anon_names))

print("== editor payload (editor=True) ==")
ed = _detail(editor=True)
check("editor sees the name from speaker_names (editor-only table)",
      {sp.label: sp.display_name for sp in ed.speakers}.get("SPEAKER_01") == "Ведущий",
      str({sp.label: sp.display_name for sp in ed.speakers}))
check("editor still sees a verified host's name",
      {sp.label: sp.display_name for sp in ed.speakers}.get("SPEAKER_02") == "Artemy Troitsky")
check("topic confidence present", ed.topics[0].confidence == 0.87)
check("person confidence present", ed.people[0].confidence == 0.66)
music = [b for b in ed.reading if b.kind == "music"]
speech = [b for b in ed.reading if b.kind == "speech"]
check("music block has boundary_confidence", music and music[0].boundary_confidence == 0.9)
check("speech block has ASR confidence", speech and speech[0].confidence == 0.42)
check("speech block has no_speech_prob", speech and speech[0].no_speech_prob == 0.9)

print("== entity anchors gating (ADR-0033 Phase 3) ==")
anchor_kinds = {a.kind for b in ed.reading for a in (b.anchors or [])}
check("editor gets inline anchors (person + topic)", {"person", "topic"} <= anchor_kinds,
      str(anchor_kinds))
# ADR-0044 changed this rule: anon DOES get anchors now — for CONFIRMED mentions only, so a
# reader sees «Ed Sanders» where the host said «Эд Сандерс». The gating that matters is what
# rides along with them, and those assertions are strengthened, not relaxed.
anon_anchors = [a for b in anon.reading for a in (b.anchors or [])]
check("anon gets anchors for CONFIRMED mentions (ADR-0044)",
      any(a.kind == "person" for a in anon_anchors), str([a.kind for a in anon_anchors]))
check("anon anchor renders the RESOLVED name, not the words matched",
      any(a.display == "Ed Sanders" and a.text != a.display for a in anon_anchors),
      str([(a.text, a.display) for a in anon_anchors]))
check("anon gets NO anchor for an unconfirmed mention",
      not any(a.display == "Tuli Kupferberg" for a in anon_anchors),
      str([a.display for a in anon_anchors]))
check("anon gets NO anchor for an unconfirmed VOICEPRINT host (GDPR Art. 9)",
      not any((a.display or "") == "Secret Host" for a in anon_anchors),
      str([a.display for a in anon_anchors]))
check("anon anchors carry NO confidence and NO musician hint",
      all(a.confidence is None and not a.musician for a in anon_anchors),
      str([(a.confidence, a.musician) for a in anon_anchors]))
ed_anchors = [a for b in ed.reading for a in (b.anchors or [])]
# E4 / SPEC-0003. A track artist is Shazam's answer, and nothing human ever sets
# `tracks.artist_id` — `fusion.apply_track_overrides` NULLS it the moment a moderator corrects
# the artist, so the one case where a human HAS spoken produces no anchor. Shipping it as
# `verified: true` told an anonymous reader the opposite. `F1` is the cost: `kohei-tanaka`
# entered the canon permanently from one bad probe.
#
# The EDITOR half is what makes the ANON half falsifiable — without it this pair would pass
# on a fixture where no artist anchor was possible at all.
_ed_artist = [a for a in ed_anchors if a.kind == "artist"]
check("editor DOES get the track-artist anchor",
      any(a.display == "MC5" for a in _ed_artist),
      str([(a.kind, a.display) for a in ed_anchors]))
# SPEC-0004's editor counter-example: an ACTIVE canon row must still LINK. Asserting only
# kind/display let the guard be inverted with the suite still green, because the fixture
# carried no `status` and every anchor was link-dead anyway.
check("editor track-artist anchor LINKS (active canon row)",
      all(a.slug == "mc5" and a.canonical_id for a in _ed_artist),
      str([(a.display, a.slug, a.canonical_id) for a in _ed_artist]))
check("editor sees it as UNVERIFIED - nobody confirmed Shazam",
      all(not a.verified for a in ed_anchors if a.kind == "artist"),
      str([(a.display, a.verified) for a in ed_anchors if a.kind == "artist"]))
check("anon gets NO track-artist anchor",
      not any(a.kind == "artist" for a in anon_anchors),
      str([(a.kind, a.display) for a in anon_anchors]))
check("no anon anchor claims verification it does not have",
      all(a.verified for a in anon_anchors),
      str([(a.kind, a.display, a.verified) for a in anon_anchors]))

check("the editor still sees the unconfirmed ones",
      any(a.display == "Tuli Kupferberg" for a in ed_anchors))
# `verified` drives the workspace's «?» marker, so an unconfirmed mention must report False —
# otherwise the moderator is told the machine's guess has been checked by a human.
check("the editor DOES get the musician hint (it orders the MB offer)",
      any(a.musician for a in ed_anchors), str([(a.display, a.musician) for a in ed_anchors]))
check("an unconfirmed anchor is NOT verified",
      all(not a.verified for a in ed_anchors if a.display == "Tuli Kupferberg"),
      str([(a.display, a.verified) for a in ed_anchors]))
check("a confirmed anchor IS verified",
      all(a.verified for a in ed_anchors if a.display == "Ed Sanders"),
      str([(a.display, a.verified) for a in ed_anchors]))
# The GDPR Art. 9 filter is the EDITOR's too — the 2026-09-03 leak was an unconfirmed
# voiceprint identity reaching the inline anchor after the `people` array had withheld it.
# For anon the confirmed-only gate would mask its removal, so assert it where it still bites.
check("anon gets NO anchor for an unconfirmed artist MENTION",
      not any((a.display or "").startswith("Los Alegres") for a in anon_anchors),
      str([a.display for a in anon_anchors]))
check("the editor DOES see that mention",
      any((a.display or "").startswith("Los Alegres") for a in ed_anchors),
      str([a.display for a in ed_anchors]))
check("the editor gets NO anchor for an unconfirmed VOICEPRINT host either",
      not any((a.display or "") == "Secret Host" for a in ed_anchors),
      str([a.display for a in ed_anchors]))

print("== E5 beyond the anchor: the arrays must not hand out dead slugs either ==")
# Three mutations survived the first version of this suite — un-guarding the tracklist slug,
# un-guarding host_slug, and dropping the anon identifier strip — because the fixture could
# not express a merged host, a rejected track artist, or a linked confirmed person.
_by_name = {p.name: p for p in ed.people}
check("a MERGED host contributes no slug, name or host_id",
      _by_name["Merged Host"].host_slug is None
      and _by_name["Merged Host"].host_name is None
      and _by_name["Merged Host"].host_id is None, str(_by_name["Merged Host"]))
check("an ACTIVE host still does (the case this must not break)",
      _by_name["Live Host"].host_slug == "live-host"
      and _by_name["Live Host"].host_id, str(_by_name["Live Host"]))
_tr = {t.title: t for t in ed.tracks}
check("a REJECTED canon row contributes no artist_slug to the tracklist",
      _tr["Ghost"].artist_slug is None, str(_tr["Ghost"]))
check("an ACTIVE one still does",
      _tr["Tutti-Frutti"].artist_slug == "mc5", str(_tr["Tutti-Frutti"]))

# ADR-0044: the public anchor is "position, display name, kind, and the canonical link" —
# `artist_slug` IS that link; `mbid` and `artist_id` are internal ids with no public use, and
# DATA-MODEL-v3.md already claimed they were never projected publicly while they were.
_anon_ed = [a for a in anon_anchors if a.display == "Ed Sanders"]
check("the anon anchor still carries its canonical LINK",
      _anon_ed and _anon_ed[0].artist_slug == "the-fugs", str(_anon_ed))
# `canonical_id` is the SAME uuid as `artist_id` for a mention (`_entity_index` sets both from
# `am["artist_id"]`), so asserting only the two popped keys passed against a payload that still
# shipped the identifier under a third name.
check("the anon anchor carries NO internal identifier (mbid / artist_id / canonical_id)",
      all(a.mbid is None and a.artist_id is None and a.canonical_id is None
          for a in anon_anchors),
      str([(a.display, a.mbid, a.artist_id, a.canonical_id) for a in anon_anchors]))
check("the EDITOR anchor still has them (this is a narrowing, not a deletion)",
      any(a.display == "Ed Sanders" and a.mbid and a.artist_id for a in ed_anchors),
      str([(a.display, a.mbid, a.artist_id) for a in ed_anchors]))

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
    sys.exit(1)
print("ALL PASS")

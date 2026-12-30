"""Offline unit check for the announcement recognizer (Phase A) pure core + orchestration.
No LLM / MB / network — the LLM and resolver are injected. Worker imports only.

  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_announce_unit.py
"""

import asyncio
from types import SimpleNamespace

from app.pipeline.announce import (
    _artist_ok,
    _lucene,
    _norm,
    _title_ok,
    anchor_proposals,
    gap_fill,
    grounded,
    is_recap,
    matches_recognized,
    parse_tracks,
    persist_proposals,
    recognize_announcements,
    resolve_and_anchor,
    skel_words,
    time_chunks,
)


def test_time_chunks():
    segs = [{"start": 0, "end": 2, "content": "a"}, {"start": 3, "end": 5, "content": "b"},
            {"start": 300, "end": 302, "content": "c"}]
    ch = time_chunks(segs, 240)
    assert len(ch) == 2, ch
    assert ch[0][0] == 0 and "a" in ch[0][2] and "b" in ch[0][2]      # within window -> one chunk
    assert ch[1][0] == 300 and ch[1][2] == "c"                        # >window gap -> new chunk
    assert time_chunks([], 240) == []
    assert time_chunks([{"start": 0, "end": 1, "content": "  "}], 240) == []  # blank skipped


def test_parse_tracks():
    assert parse_tracks('{"tracks":[{"artist":"A","title":"T"}]}') == [("A", "T")]
    assert parse_tracks('{"artist":"A","title":"T"}') == [("A", "T")]           # bare object
    assert parse_tracks('[{"artist":"A","title":""},{"artist":"","title":"T2"}]') == [("A", ""),
                                                                                      ("", "T2")]
    assert parse_tracks("not json at all") == []
    assert parse_tracks('prose [{"artist":"X","title":"Y"}] more') == [("X", "Y")]  # embedded
    # both empty dropped
    assert parse_tracks('{"tracks":[{"artist":"","title":""}]}') == []


def test_anchor_proposals():
    tracks = [
        {"start_sec": 0, "end_sec": 100, "artist": None, "title": None},       # unrec A
        {"start_sec": 200, "end_sec": 300, "artist": "Known", "title": "X"},   # recognized -> skip
        {"start_sec": 400, "end_sec": 500, "artist": None, "title": None},     # unrec B
    ]
    items = [(50, 60, {"artist": "P", "title": "Q", "mbid": "m1"}),
             (430, 440, {"artist": "R", "title": "S", "mbid": "m2"})]
    props = anchor_proposals(items, tracks, 30)
    assert [p["start_sec"] for p in props] == [0, 400], props
    assert props[0]["title"] == "Q" and props[0]["mbid"] == "m1"
    # an identity overlapping ONLY the recognized region anchors to no unrecognized track
    assert anchor_proposals([(250, 260, {"title": "W"})], tracks, 30) == []
    # one identity per track (two items, one unrec track -> a single proposal)
    one = anchor_proposals([(10, 20, {"title": "a"}), (30, 40, {"title": "b"})],
                           [{"start_sec": 0, "end_sec": 100, "artist": None, "title": None}], 30)
    assert len(one) == 1


def test_directed_anchoring():
    # An intro names the FOLLOWING track; a recap names the PRECEDING one — neither off-by-one.
    tracks = [
        {"start_sec": 100, "end_sec": 200, "artist": None, "title": None},  # T1
        {"start_sec": 260, "end_sec": 360, "artist": None, "title": None},  # T2
    ]
    # intro in the gap BEFORE T1 (host leads into T1) -> T1, not T2
    intro = anchor_proposals([(40, 90, {"title": "T1song", "recap": False})], tracks, 60)
    assert [p["start_sec"] for p in intro] == [100], intro
    # recap in the gap AFTER T1 ("that was T1song") must anchor BACKWARD to T1, not steal T2
    recap = anchor_proposals([(210, 250, {"title": "T1song", "recap": True})], tracks, 60)
    assert [p["start_sec"] for p in recap] == [100], recap
    # the same gap WITHOUT the recap flag defaults to intro (forward) -> T2
    fwd = anchor_proposals([(210, 250, {"title": "x", "recap": False})], tracks, 60)
    assert [p["start_sec"] for p in fwd] == [260], fwd
    # host talking OVER a track (overlap) wins outright
    over = anchor_proposals([(150, 180, {"title": "x"})], tracks, 60)
    assert [p["start_sec"] for p in over] == [100], over
    # earliest mention first: an intro claims T1 before the same identity's later recap
    assert is_recap("в исполнении группы X") and not is_recap("послушаем X")
    assert is_recap("that was X") and not is_recap("here's X")


def test_title_ok():
    assert _title_ok("Human Fly", "Human Fly")
    # noisy run-on still shares the real words -> accepted (the MB cleaner case)
    assert _title_ok("just a little atom of chlorine",
                     "Living Just a Little, Laughing Just a Little")
    assert not _title_ok("Dez Cadena", "Rise Above")     # MB fuzzy false positive -> rejected
    assert not _title_ok("", "x")


class _FakeLLM:
    def __init__(self, replies):
        self.replies, self.calls = replies, 0

    async def generate(self, prompt, system=None, format=None, **opts):
        r = self.replies[self.calls] if self.calls < len(self.replies) else "{}"
        self.calls += 1
        return r


def test_unresolved_fallback():
    # NEW-2: MB miss on a grounded extraction -> low-confidence proposal (no mbid), not dropped
    tracks = [{"start_sec": 0, "end_sec": 100, "artist": None, "title": None}]
    cands = [(10, 20, "Pepe Barra", "Ballata del Re")]
    s_on = SimpleNamespace(announce_anchor_margin_s=30, announce_unresolved_fallback=True)
    props = resolve_and_anchor(cands, tracks, s_on, resolve=lambda a,
                               t: None)  # MB resolves nothing
    assert (len(props) == 1 and props[0]["title"] == "Ballata del Re"
            and props[0]["mbid"] is None), props
    # fallback OFF -> the same MB miss is dropped (strict gate)
    s_off = SimpleNamespace(announce_anchor_margin_s=30, announce_unresolved_fallback=False)
    assert resolve_and_anchor(cands, tracks, s_off, resolve=lambda a, t: None) == []
    # a junk artist is still rejected even in fallback
    assert resolve_and_anchor([(10, 20, "DJ", "whatever")], tracks, s_on,
                              resolve=lambda a, t: None) == []
    # degenerate extraction (title == artist, the LLM repeated the name) is rejected
    assert resolve_and_anchor([(10, 20, "The Good Life", "the good life!")], tracks, s_on,
                              resolve=lambda a, t: None) == []


def test_recognize_end_to_end():
    s = SimpleNamespace(announce_chunk_s=240, announce_anchor_margin_s=30,
                        announce_unresolved_fallback=False)
    segs = [
        {"start": 50, "end": 55, "content": "that was P with the track Q",
         "segment_type": "host_speech"},
        {"start": 52, "end": 54, "content": "sung words",
         "segment_type": "sung_lyrics"},  # excluded
    ]
    tracks = [{"start_sec": 0, "end_sec": 100, "artist": None, "title": None}]
    llm = _FakeLLM(['{"tracks":[{"artist":"P","title":"Q"},{"artist":"bad","title":"bad"}]}'])
    # only "P" resolves in MB; "bad" is dropped (the MB gate)
    def resolve(a, t):
        return {"artist": a, "title": t.upper(), "mbid": "m"} if a == "P" else None
    props = asyncio.run(recognize_announcements(segs, tracks, s, llm=llm, resolve=resolve))
    assert len(props) == 1 and props[0]["title"] == "Q" and props[0]["mbid"] == "m", props
    assert llm.calls == 1  # one time-chunk -> one LLM call

    # the SAME identity mentioned in two chunks is deduped (not proposed for two tracks)
    s2 = SimpleNamespace(announce_chunk_s=100, announce_anchor_margin_s=30)
    segs2 = [{"start": 10, "end": 12, "content": "here is Pixies with Debaser",
              "segment_type": "host_speech"},
             {"start": 400, "end": 402, "content": "that was Pixies playing Debaser again",
              "segment_type": "host_speech"}]
    tracks2 = [{"start_sec": 0, "end_sec": 100, "artist": None, "title": None},
               {"start_sec": 380, "end_sec": 480, "artist": None, "title": None}]
    r2 = '{"tracks":[{"artist":"Pixies","title":"Debaser"}]}'
    llm2 = _FakeLLM([r2, r2])
    dprops = asyncio.run(recognize_announcements(segs2, tracks2, s2, llm=llm2,
                                                 resolve=lambda a, t: {"artist": a, "title": t,
                                                                       "mbid": "same"}))
    assert len(dprops) == 1, dprops  # deduped (same identity in two chunks)


def test_grounded():
    tn = _norm("we're going to hear Careering by Public Image Limited next on the show")
    assert grounded(tn, "Public Image Limited") and grounded(tn, "Careering")
    assert not grounded(tn, "His Latest Flame")   # hallucinated — not in the words
    assert not grounded(tn, "[unknown]") and not grounded(tn, "")


def test_grounded_cross_script():
    # #3B: a romanized name grounds against the Cyrillic the DJ actually said (phonetic skeleton),
    # so the LLM may output "Mellow"/"Airplane" for «Мэллоу»/«Эйрплейн» and still pass Phase C.
    speech = "французской группы «Мэллоу» вокально-инструментальную пьесу «Эйрплейн»"
    tn, tskel = _norm(speech), skel_words(speech)
    assert grounded(tn, "Mellow", tskel=tskel), "Mellow should ground against «Мэллоу»"
    assert grounded(tn, "Airplane", tskel=tskel), "Airplane should ground against «Эйрплейн»"
    # a genuinely absent act must NOT ground even cross-script (no phonetic twin in the words)
    assert not grounded(tn, "Radiohead", tskel=tskel), "an unspoken act must not ground"
    # WITHOUT tskel the romanized name can't ground against Cyrillic (the old behaviour)
    assert not grounded(tn, "Mellow"), "no cross-script grounding without tskel"


def test_cross_check_recognized():
    # Phase C: a proposal that duplicates an ALREADY-recognized track is dropped (mis-anchored).
    rec = [("Elvis Costello & The Attractions", "I Can't Stand Up For Falling Down")]
    assert matches_recognized({"artist": "Elvis Costello",
                               "title": "I Can't Stand Up for Falling Down"}, rec)
    assert matches_recognized({"artist": "UB40", "title": "Food for Thought"},
                              [("UB40",
                                "Food for Thought (BBC Radio One John Peel Session)")])
    assert not matches_recognized({"artist": "Captain Beefheart", "title": "Mirror Man"}, rec)

    s = SimpleNamespace(announce_anchor_margin_s=30)
    tracks = [
        {"start_sec": 400, "end_sec": 540, "artist": "Elvis Costello & The Attractions",
         "title": "I Can't Stand Up For Falling Down"},                      # recognized
        {"start_sec": 170, "end_sec": 410, "artist": None, "title": None},   # unrec, adjacent
        {"start_sec": 1500, "end_sec": 1800, "artist": None, "title": None}, # unrec
    ]
    cands = [(170, 410, "Elvis Costello", "I Can't Stand Up for Falling Down"),  # dup -> dropped
             (1500, 1800, "Captain Beefheart", "Mirror Man")]                    # new -> kept
    props = resolve_and_anchor(cands, tracks, s, resolve=lambda a, t: {"artist": a, "title": t,
                                                                       "mbid": "m"})
    assert len(props) == 1 and props[0]["title"] == "Mirror Man", props


# --- MB fallback verification (the combined artist+title query is a validator, not a guess) ----
def test_artist_ok():
    # `similarity` returns 0.0 for skeletons under 4 chars, so a short REAL act could never pass
    # a similarity gate — an exact normalized match stands in for it.
    assert _artist_ok("Air", "Air") and _artist_ok("CQ", "CQ") and _artist_ok("Mum", "MUM")
    assert _artist_ok("Mellow", "Mellow")
    assert not _artist_ok("Mellow", "Metallica")      # 0.615 — below MIN_SCORE
    assert not _artist_ok("Peaches", "")              # nothing to verify against
    # a quoted Lucene phrase must survive a stray backslash / collapse to empty when it is junk
    assert _lucene("foo" + chr(92)) == "foo" and _lucene('""') == ""


# --- the overlay's merge policy lives in the writer, so EVERY writer honours it ----------------
class _FakeTable:
    def __init__(self, store):
        self.store, self.op, self.flt, self.rows, self.inlist = store, None, {}, [], None

    def select(self, cols):
        self.op = "select"
        return self

    def upsert(self, rows, on_conflict=None):
        self.op, self.rows = "upsert", rows
        return self

    def delete(self):
        self.op = "delete"
        return self

    def eq(self, k, v):
        self.flt[k] = v
        return self

    def in_(self, k, vals):
        self.inlist = (k, [round(float(v), 2) for v in vals])
        return self

    def execute(self):
        if self.op == "select":
            return SimpleNamespace(data=list(self.store))
        if self.op == "upsert":
            for r in self.rows:
                slot = round(float(r["start_sec"]), 2)
                self.store[:] = [o for o in self.store
                                 if round(float(o["start_sec"]), 2) != slot] + [dict(r)]
            return SimpleNamespace(data=self.rows)
        keep = []
        for o in self.store:
            hit = all(o.get(k) == v for k, v in self.flt.items() if k != "recording_id")
            if self.inlist:
                hit = hit and round(float(o["start_sec"]), 2) in self.inlist[1]
            if not hit:
                keep.append(o)
        self.store[:] = keep
        return SimpleNamespace(data=[])


class _FakeClient:
    def __init__(self, store):
        self.store = store

    def table(self, _name):
        return _FakeTable(self.store)


def _row(start, artist, status="proposed", source="announcement"):
    return {"start_sec": start, "end_sec": start + 100, "artist": artist, "title": "t",
            "mbid": None, "album": None, "status": status, "source": source}


def test_artist_only_fallback():
    """SPEC-0005 / A8: when the pair fails, the ARTIST alone may still be a catalog entity.

    The host introduces a group and translates its name in the next breath, so the gloss lands
    in the title slot and `mb_resolve` finds no recording. Everything here stubs MusicBrainz.
    """
    import app.pipeline.announce as A

    real = A._mb_get
    try:
        def stub(rows):
            return lambda path, params, s: {"count": len(rows), "artists": rows}

        # The real answer for the real query, trimmed to the rows that matter.
        A._mb_get = stub([
            {"id": "mb-lsi", "name": "Le Soldat Inconnu"},
            {"id": "mb-pony", "name": "Le Soldat Pony"},
        ])
        r = A.mb_resolve_artist("Le Soldat Incu Nu", None)
        assert r and r["artist"] == "Le Soldat Inconnu" and r["mbid"] == "mb-lsi", r
        # The gloss must NEVER become a track title: `apply_track_overrides` only assigns a
        # title that is not None, so None leaves the machine's value alone.
        assert r["title"] is None, r

        # ADR-0016 §5. The skeleton drops «& UA», so this scores exactly 1.000 — identity alone
        # would collapse a named act onto a duo credit, the error D4 refuses on the track path.
        A._mb_get = stub([{"id": "mb-tt", "name": "Towa Tei & UA"}])
        assert A.mb_resolve_artist("Towa Tei", None) is None

        # A near miss is not an identity. 0.941 and 0.824 are both refused — and the pair is the
        # reason: at a 0.82 floor the WRONG one (a German actor) is admitted too.
        A._mb_get = stub([{"id": "mb-nn", "name": "Nels Cline"}])
        assert A.mb_resolve_artist("Nils Klain", None) is None
        A._mb_get = stub([{"id": "mb-de", "name": "Nils Nelleßen"}])
        assert A.mb_resolve_artist("Nils Klain", None) is None

        # Two identical names are a homonym set; `images.py` would give the guess a portrait.
        A._mb_get = stub([{"id": "m1", "name": "Venus"}, {"id": "m2", "name": "Venus"}])
        assert A.mb_resolve_artist("Venus", None) is None

        A._mb_get = stub([])
        assert A.mb_resolve_artist("Nobody At All", None) is None
        assert A.mb_resolve_artist("", None) is None

        # A SWALLOWED HTTP failure must not read as "no such artist". `_mb_get` returns {} on
        # any exception, and a genuine miss is `{"count": 0, "artists": []}` — never a bare {}.
        # Measured before this guard: 1 proposal in 3 identical calls against a throttled MB,
        # i.e. a job that randomly did or did not propose.
        calls = {"n": 0}

        def flaky(path, params, s):
            calls["n"] += 1
            return {} if calls["n"] < 3 else {"count": 1, "artists": [
                {"id": "mb-lsi", "name": "Le Soldat Inconnu"}]}

        A._mb_get = flaky
        r = A.mb_resolve_artist("Le Soldat Incu Nu", None)
        assert r and r["mbid"] == "mb-lsi", (r, calls)

        A._mb_get = lambda path, params, s: {}
        assert A.mb_resolve_artist("Le Soldat Incu Nu", None) is None

        # End to end through resolve_and_anchor: the pair fails, the artist carries the slot.
        A._mb_get = stub([{"id": "mb-lsi", "name": "Le Soldat Inconnu"}])
        tracks = [{"id": "t1", "start_sec": 25.04, "end_sec": 190.5,
                   "artist": None, "title": None}]
        props = A.resolve_and_anchor(
            [(4.88, 25.04, "Le Soldat Incu Nu", "Неизвестный солдат", False)],
            tracks, _S(), resolve=lambda a, t: None,
            resolve_artist=lambda a: A.mb_resolve_artist(a, None),
        )
        assert len(props) == 1, props
        assert props[0]["artist"] == "Le Soldat Inconnu", props
        assert props[0]["title"] is None, props
        assert props[0]["start_sec"] == 25.04, props
        # The PRODUCTION wiring: no injection at all, which is how `runner.py` calls it. The
        # end-to-end case above injects BOTH resolvers, so `injected = resolve is not None` and
        # `if resolve_artist is None and not injected:` were dead in this suite — mutate that
        # line to `if False:` and every other assertion still passed while the worker silently
        # lost the fallback. Found by /code-review 2026-09-12.
        A._mb_get = stub([{"id": "mb-lsi", "name": "Le Soldat Inconnu"}])
        props = A.resolve_and_anchor(
            [(4.88, 25.04, "Le Soldat Incu Nu", "Неизвестный солдат", False)],
            [{"id": "t1", "start_sec": 25.04, "end_sec": 190.5, "artist": None, "title": None}],
            _S(),
        )
        assert len(props) == 1 and props[0]["artist"] == "Le Soldat Inconnu", props

        # A resolver that merely FORGOT the title is still a placeholder and must be dropped —
        # the exemption belongs to the artist-only path, not to "title is None".
        props = A.resolve_and_anchor(
            [(4.88, 25.04, "Whoever", "Some Title", False)],
            [{"id": "t1", "start_sec": 25.04, "end_sec": 190.5, "artist": None, "title": None}],
            _S(), resolve=lambda a, t: {"artist": "Whoever", "mbid": "m"},
            resolve_artist=lambda a: None,
        )
        assert props == [], props

        # An already-recognized act must not be re-proposed onto a neighbouring song, and on the
        # artist-only path the artist is the ONLY signal available.
        A._mb_get = stub([{"id": "mb-lsi", "name": "Le Soldat Inconnu"}])
        props = A.resolve_and_anchor(
            [(4.88, 25.04, "Le Soldat Incu Nu", "Неизвестный солдат", False)],
            [{"id": "t1", "start_sec": 25.04, "end_sec": 190.5, "artist": None, "title": None},
             {"id": "t2", "start_sec": 200.0, "end_sec": 400.0,
              "artist": "Le Soldat Inconnu", "title": "Chanson X"}],
            _S(), resolve=lambda a, t: None,
            resolve_artist=lambda a: A.mb_resolve_artist(a, None),
        )
        assert props == [], props

        # The mirror collapse: MusicBrainz naming FEWER acts than the host did.
        A._mb_get = stub([{"id": "mb-tt", "name": "Towa Tei"}])
        assert A.mb_resolve_artist("Towa Tei & UA", None) is None

        # Uniqueness judged inside a relevance window: if MB says there are more matches than it
        # returned, a second identical name may sit outside it.
        A._mb_get = lambda path, params, s: {
            "count": 40, "artists": [{"id": "v1", "name": "Venus"}]}
        assert A.mb_resolve_artist("Venus", None) is None

        # Lucene metacharacters never reach the query, and an all-metacharacter name asks nothing.
        _sent = []
        A._mb_get = lambda path, params, s: (_sent.append(params["query"]),
                                             {"count": 0, "artists": []})[1]
        A.mb_resolve_artist("Sunn O)))", None)
        assert _sent and not set(_sent[0]) & set(r'+-&|!(){}[]^"~*?:\\/'), _sent
        _sent.clear()
        assert A.mb_resolve_artist("!!!", None) is None and not _sent
    finally:
        A._mb_get = real


class _S:
    announce_anchor_margin_s = 120.0
    announce_unresolved_fallback = False


def test_persist_modes():
    # gap_fill: setlist may only add slots nobody claimed; the recognizer's row is left ALONE
    store = [_row(100.0, "Mellow"), _row(500.0, "Kept", status="confirmed")]
    n = persist_proposals(_FakeClient(store), "rec", [
        {"start_sec": 100.0, "end_sec": 200.0, "artist": "Setlist guess", "title": "y"},
        {"start_sec": 300.0, "end_sec": 400.0, "artist": "Trash Palace", "title": "Mary"},
        {"start_sec": 500.0, "end_sec": 600.0, "artist": "Never", "title": "z"},
    ], mode="gap_fill")
    by = {round(float(o["start_sec"]), 2): o for o in store}
    assert n == 1, n                                   # only the empty slot
    assert by[100.0]["artist"] == "Mellow"             # recognizer's #3B identity untouched
    assert by[300.0]["artist"] == "Trash Palace"       # gap filled
    assert by[500.0]["artist"] == "Kept"               # a confirmed override is never touched

    # replace: the recognizer's own re-run replaces ITS stale proposals...
    store = [_row(100.0, "Stale"), _row(300.0, "Gap-filled")]
    persist_proposals(_FakeClient(store), "rec", [
        {"start_sec": 100.0, "end_sec": 200.0, "artist": "Fresh", "title": "t"},
    ], mode="replace")
    by = {round(float(o["start_sec"]), 2): o for o in store}
    assert by[100.0]["artist"] == "Fresh", store
    # ...and its stale rows for slots it no longer proposes DO go (idempotent re-run). That is
    # also why it can't tell another producer's gap-fill from its own stale row — the two are
    # indistinguishable in the table — so `tooling/recognize_announcements.py` defaults to
    # gap_fill and only wipes on an explicit `--replace`.
    assert 300.0 not in by, store


def test_gap_fill_pure():
    exist = [{"start_sec": 100.0}]
    assert gap_fill(exist, [{"start_sec": 100.0}]) == []                      # slot taken
    assert len(gap_fill(exist, [{"start_sec": 300.0}])) == 1                  # slot free
    assert len(gap_fill([], [{"start_sec": 300.0}])) == 1                     # setlist alone


def main():
    test_time_chunks()
    test_parse_tracks()
    test_anchor_proposals()
    test_directed_anchoring()
    test_unresolved_fallback()
    test_title_ok()
    test_grounded()
    test_grounded_cross_script()
    test_artist_ok()
    test_artist_only_fallback()
    test_persist_modes()
    test_gap_fill_pure()
    test_cross_check_recognized()
    test_recognize_end_to_end()
    print("OK  announce unit (time_chunks · parse · anchor · title-guard · cross-script-ground · "
          "recognize end-to-end · MB-fallback verify · overlay merge modes)")


if __name__ == "__main__":
    main()

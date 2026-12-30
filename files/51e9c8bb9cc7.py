"""Offline unit check for the late-fusion read layer (ADR-0025 L3/L4): confidence-aware
track merge + reading-marker reconciliation. Backend module; run in the BACKEND venv:

  $env:PYTHONPATH='backend;.'; backend/venv/Scripts/python tooling/verify_fusion_unit.py
"""

from app.services.fusion import (
    apply_reading_overrides,
    apply_track_overrides,
    compose_reading,
    merge_tracks_for_view,
)


def trk(id_, s, e, title, conf):
    return {"id": id_, "start_sec": s, "end_sec": e, "title": title, "boundary_confidence": conf}


def test_merge():
    # same title across a LOW-confidence boundary (quiet passage) -> merged into one span
    merged, absorbed = merge_tracks_for_view([trk("a", 0, 30, "Excuse Me", 1.0),
                                              trk("b", 30, 60, "Excuse Me", 0.2)])
    assert len(merged) == 1 and merged[0]["end_sec"] == 60, merged
    assert absorbed == {"b": "a"}, absorbed

    # same title across a HIGH-confidence boundary (host announced mid-track) -> kept split
    merged, absorbed = merge_tracks_for_view([trk("a", 0, 30, "Excuse Me", 1.0),
                                              trk("b", 35, 60, "Excuse Me", 0.9)])
    assert len(merged) == 2 and absorbed == {}, (merged, absorbed)

    # ADR-0033: two CONTIGUOUS unrecognized windows cut at an evidence-free boundary (bnd≈0)
    # merge into one "unidentified" stretch (energy splitter cut one song at a fake point).
    merged, absorbed = merge_tracks_for_view([trk("a", 0, 30, None, 0.0), trk("b", 30, 60, None, 0.0)])
    assert len(merged) == 1 and merged[0]["end_sec"] == 60 and merged[0]["title"] is None, merged
    assert absorbed == {"b": "a"}, absorbed
    # ...but a real boundary keeps unrecognized tracks split — a time gap (non-contiguous)...
    merged, _ = merge_tracks_for_view([trk("a", 0, 30, None, 0.0), trk("b", 35, 60, None, 0.0)])
    assert len(merged) == 2, ("gap keeps unrec split", merged)
    # ...or boundary evidence (bnd >= UNREC_MERGE_BELOW; e.g. a talk-island before the 2nd).
    merged, _ = merge_tracks_for_view([trk("a", 0, 30, None, 0.0), trk("b", 30, 60, None, 0.6)])
    assert len(merged) == 2, ("bnd evidence keeps unrec split", merged)


def test_compose_reading():
    merged, absorbed = merge_tracks_for_view([trk("a", 0, 30, "X", 1.0), trk("b", 30, 60, "X", 0.1)])
    reading = [
        {"kind": "music", "t": 0, "end": 30, "track_id": "a"},
        {"kind": "speech", "t": 31, "end": 40, "text": "talk", "segment_type": "host_speech"},
        {"kind": "music", "t": 30, "end": 60, "track_id": "b"},  # absorbed -> dropped
    ]
    out = compose_reading(reading, merged, absorbed)
    music = [b for b in out if b["kind"] == "music"]
    assert len(music) == 1 and music[0]["track_id"] == "a" and music[0]["end"] == 60, music
    # the marker mirrors the track's identity so the reading timeline matches the tracklist
    assert music[0]["title"] == "X", music
    assert any(b["kind"] == "speech" for b in out), out  # speech (tagged) passes through

    # an OVERRIDDEN track propagates its corrected identity onto the reading marker
    tracks2, _ = apply_track_overrides(
        [{"id": "a", "start_sec": 0, "end_sec": 30, "title": None, "artist": None}],
        [{"start_sec": 0, "end_sec": 30, "artist": "The Ruts", "title": "Babylon's Burning",
          "status": "confirmed"}],
    )
    composed2 = compose_reading([{"kind": "music", "t": 0, "end": 30, "track_id": "a"}], tracks2, {})
    assert composed2[0]["artist"] == "The Ruts" and composed2[0]["overridden"] is True, composed2


def test_apply_overrides():
    # confirmed override corrects artist/title and stamps the track (drops the stale wiki link)
    tracks = [{"id": "a", "start_sec": 0, "end_sec": 30, "title": "Wrong", "artist": "WrongArt",
               "artist_id": "x", "artists": {"slug": "wrongart"}}]
    ovr = [{"start_sec": 0, "end_sec": 30, "artist": "The Fall", "title": "Two Librans",
            "status": "confirmed"}]
    out, dropped = apply_track_overrides(tracks, ovr)
    assert dropped == set(), dropped
    assert out[0]["artist"] == "The Fall" and out[0]["title"] == "Two Librans", out
    assert out[0]["overridden"] is True and out[0]["provider"] == "moderator", out
    assert out[0]["artist_id"] is None and out[0]["artists"] is None, out  # stale link dropped

    # NULL field in a confirmed override leaves the machine value for that field
    out, _ = apply_track_overrides(
        [{"id": "a", "start_sec": 0, "end_sec": 30, "title": "Keep", "artist": "Mach"}],
        [{"start_sec": 0, "end_sec": 30, "artist": "Fixed", "title": None, "status": "confirmed"}],
    )
    assert out[0]["title"] == "Keep" and out[0]["artist"] == "Fixed", out

    # Phase A: a PROPOSED override (announcement recognizer) is a SUGGESTION — surfaced on
    # `proposed`, never applied to the public artist/title, never stamped overridden.
    out, _ = apply_track_overrides(
        [{"id": "a", "start_sec": 0, "end_sec": 30, "title": None, "artist": None}],
        [{"start_sec": 0, "end_sec": 30, "artist": "The Cramps", "title": "Human Fly",
          "mbid": "abc", "status": "proposed", "source": "announcement"}],
    )
    assert out[0]["artist"] is None and out[0]["title"] is None, out          # public unchanged
    assert out[0].get("overridden") in (None, False), out
    assert out[0]["proposed"]["artist"] == "The Cramps", out
    assert out[0]["proposed"]["title"] == "Human Fly" and out[0]["proposed"]["source"] == "announcement", out

    # rejected override drops the track from the view + reports its id for marker removal
    out, dropped = apply_track_overrides(
        [{"id": "a", "start_sec": 0, "end_sec": 30, "title": "False match"}],
        [{"start_sec": 0, "end_sec": 30, "status": "rejected"}],
    )
    assert out == [] and dropped == {"a"}, (out, dropped)

    # DURABILITY: a re-run shifted start_sec 0->2 (drift); the override still applies by overlap
    out, _ = apply_track_overrides(
        [{"id": "a2", "start_sec": 2, "end_sec": 31, "title": "raw"}],
        [{"start_sec": 0, "end_sec": 30, "artist": "Keep Me", "status": "confirmed"}],
    )
    assert out[0]["overridden"] is True and out[0]["artist"] == "Keep Me", out

    # no override touches a non-overlapping track
    out, dropped = apply_track_overrides(
        [{"id": "a", "start_sec": 100, "end_sec": 130, "title": "X"}],
        [{"start_sec": 0, "end_sec": 30, "status": "rejected"}],
    )
    assert out[0].get("overridden") is None and dropped == set(), (out, dropped)

    # rejected track's reading marker is dropped via compose_reading's `dropped` set
    reading = [{"kind": "music", "t": 0, "end": 30, "track_id": "a"}]
    assert compose_reading(reading, [], {}, {"a"}) == [], "rejected marker must drop"


def test_track_studio_fields():
    # Studio: album/label/mbid + moved boundaries; override_key = the row's original start
    tracks = [{"id": "a", "start_sec": 10, "end_sec": 40, "title": "T", "artist": "A"}]
    ovr = [{"start_sec": 10, "end_sec": 40, "album": "Alb", "label": "Lbl",
            "mbid": "11111111-1111-1111-1111-111111111111",
            "start_override": 12.5, "end_override": 38.0, "status": "confirmed"}]
    out, _ = apply_track_overrides(tracks, ovr)
    t = out[0]
    assert t["album"] == "Alb" and t["label"] == "Lbl", t
    assert t["start_sec"] == 12.5 and t["end_sec"] == 38.0, t       # moved boundary
    assert t["override_key"] == 10, t                                # stable re-edit key
    # a moved track boundary shifts its reading marker too (compose_reading)
    reading = [{"kind": "music", "t": 10, "end": 40, "track_id": "a"}]
    composed = compose_reading(reading, out, {}, set())
    assert composed[0]["t"] == 12.5 and composed[0]["end"] == 38.0, composed


def spk(t, e, text, **kw):
    return {"kind": "speech", "t": t, "end": e, "text": text, "segment_type": "host_speech", **kw}


def test_reading_overrides():
    reading = [spk(0, 5, "raw one"), {"kind": "music", "t": 5, "end": 9, "track_id": "m"},
               spk(9, 14, "raw two")]
    # text correction + boundary move on the first block; music marker untouched
    out = apply_reading_overrides(reading, [
        {"start_sec": 0, "end_sec": 5, "text": "clean one", "start_override": 0.4,
         "end_override": 4.6, "status": "confirmed"},
    ])
    first = out[0]
    assert first["text"] == "clean one" and first["overridden"] is True, first
    assert first["t"] == 0.4 and first["end"] == 4.6 and first["override_key"] == 0, first
    assert any(b["kind"] == "music" for b in out), out          # music passes through

    # rejected block is dropped
    out = apply_reading_overrides(reading, [{"start_sec": 9, "end_sec": 14, "status": "rejected"}])
    assert all(not (b["kind"] == "speech" and b["text"] == "raw two") for b in out), out

    # DURABILITY: re-run drift (9->10) still matches by overlap
    out = apply_reading_overrides([spk(10, 15, "drifted")], [
        {"start_sec": 9, "end_sec": 14, "text": "fixed", "status": "confirmed"}])
    assert out[0]["text"] == "fixed" and out[0]["override_key"] == 9, out

    # no overrides -> identity (no mutation)
    assert apply_reading_overrides(reading, []) == reading


class _Trk:  # duck-typed Track for the confidence annotator (it reads .id / .boundary_confidence)
    def __init__(self, id_, bc):
        self.id, self.boundary_confidence = id_, bc


def test_block_confidence():
    """ADR-0033: per-block recognition confidence (moderation-only observability)."""
    from app.repositories.public_repo import _annotate_block_confidence

    blocks = [
        {"kind": "speech", "t": 0, "end": 10, "text": "a"},
        {"kind": "music", "t": 10, "end": 20, "track_id": "m1"},
        {"kind": "speech", "t": 100, "end": 110, "text": "b"},  # no overlapping segment
    ]
    transcripts = [
        {"start_sec": 0, "end_sec": 5, "confidence": 0.8, "no_speech_prob": 0.1},
        {"start_sec": 5, "end_sec": 10, "confidence": 0.6, "no_speech_prob": 0.4},
    ]
    _annotate_block_confidence(blocks, transcripts, [_Trk("m1", 0.42)])
    assert blocks[0]["confidence"] == 0.7, blocks[0]          # mean(0.8, 0.6)
    assert blocks[0]["no_speech_prob"] == 0.4, blocks[0]      # max
    assert blocks[1]["boundary_confidence"] == 0.42, blocks[1]
    assert blocks[2].get("confidence") is None, blocks[2]     # no overlap -> untouched

    # Public path: RLS empties `transcripts`, so speech confidence stays None (editor-only).
    pub = [{"kind": "speech", "t": 0, "end": 10, "text": "a"}]
    _annotate_block_confidence(pub, [], [_Trk("m1", 0.42)])
    assert pub[0].get("confidence") is None, pub



def test_verdict_beats_proposal():
    """A human `confirmed` override must win over a machine `proposed` one that merely
    overlaps the track MORE. Ranking every override by raw overlap silently dropped the
    editor's corrected identity and boundaries, so the studio showed the uncorrected machine
    track while anonymous readers (RLS hides proposed rows) saw the corrected one."""
    from app.services.fusion import apply_track_overrides

    tracks = [{"id": "t1", "start_sec": 100.0, "end_sec": 200.0,
               "artist": "Sparky D", "title": "Wrong"}]
    overrides = [
        # the proposal spans MORE of the track (overlap 100 vs 95) but is only a suggestion
        {"start_sec": 100.0, "end_sec": 400.0, "status": "proposed",
         "artist": "Machine Guess", "title": "Machine Title", "mbid": None},
        {"start_sec": 105.0, "end_sec": 200.0, "status": "confirmed",
         "artist": "Prefuse 73", "title": "The End of Biters", "mbid": None},
    ]
    out, _dropped = apply_track_overrides(tracks, overrides)
    assert out[0]["artist"] == "Prefuse 73", out[0]
    assert out[0].get("overridden") is True, out[0]
    assert "proposed" not in out[0] or out[0].get("proposed") is None, out[0]

    # with NO human verdict, the proposal still rides along for the editor to accept
    out2, _ = apply_track_overrides(tracks, [overrides[0]])
    assert out2[0]["artist"] == "Sparky D" and out2[0]["proposed"]["artist"] == "Machine Guess"


def test_title_key_is_the_whole_title():
    """Two different songs whose titles merely START with the same word must not merge."""
    from app.services.fusion import _title_key

    assert _title_key("The Wall") != _title_key("Wall Street Shuffle")
    assert _title_key("Love Me Do") != _title_key("Love Story")
    # ...while the same title in different casing/punctuation still matches
    assert _title_key("The Good Life") == _title_key("good life!")
    assert _title_key(None) == ""


def main():
    test_merge()
    test_compose_reading()
    test_apply_overrides()
    test_track_studio_fields()
    test_reading_overrides()
    test_block_confidence()
    test_verdict_beats_proposal()
    test_title_key_is_the_whole_title()
    print("OK  fusion unit (merge · reconciliation · L5 overrides · studio fields · "
          "block confidence · verdict precedence · title key)")


if __name__ == "__main__":
    main()

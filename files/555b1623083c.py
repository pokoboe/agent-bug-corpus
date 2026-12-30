"""Offline unit check for talk-island boundaries + reading suppression (ADR-0024):
DJ-cue island detection, region subtraction (split + edge-trim), and in-music speech
suppression. Worker-only imports, no GPU/network.

  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_talk_islands_unit.py
"""

from types import SimpleNamespace

import numpy as np
from app.pipeline.reading import classify_block_type, dominant_speaker
from app.pipeline.stages.music import _host_turns, _window_starts
from app.pipeline.structure import detect_talk_islands, subtract_talk_islands
from app.pipeline.tracks import assign_boundary_confidence

S = SimpleNamespace(
    music_talk_gap_s=6.0, music_talk_min_s=9.0, music_talk_cue_min=2, music_talk_host_min_s=4.0,
    music_min_block_s=15.0, music_energy_gap_s=1.0,
)
W = SimpleNamespace(
    music_window_seconds=20.0, music_block_stride_s=60.0, music_block_intro_skip_s=8.0,
    music_min_block_s=15.0, music_max_windows=4,
)


def seg(start, end, text):
    return {"start": start, "end": end, "text": text}


def test_detect_islands():
    # A DJ outro/intro run (strong cues "that was", "from the album", "coming up") -> island.
    djtalk = [
        seg(600, 606, "Okay that was the Stooges doing TV Eye"),
        seg(606, 612, "coming up something from the album by Neil Young"),
    ]
    islands = detect_talk_islands(djtalk, S)
    assert len(islands) == 1 and islands[0]["start"] == 600 and islands[0]["end"] == 612, islands

    # Sung lyrics with NO cues -> never an island, even though continuous and long.
    lyrics = [
        seg(100, 108, "sweet reggae music on sweet reggae music on straight non-stop"),
        seg(108, 116, "ring the alarm whoa all this suffering whoa hey beat em there"),
    ]
    assert detect_talk_islands(lyrics, S) == [], "lyrics must not be flagged as talk"

    # Too short (< talk_min_s) even with a cue -> not an island.
    assert detect_talk_islands([seg(0, 4, "that was great")], S) == []

    # A single weak cue (1 pt < cue_min=2) -> not an island.
    assert detect_talk_islands([seg(0, 12, "the album was nice and warm and the night")], S) == []

    # Russian DJ cues ("прозвучала", "из альбома") -> island.
    ru = [seg(1060, 1070, "прозвучала заглавная песня из альбома Natural Magic")]
    assert len(detect_talk_islands(ru, S)) == 1, "ru cues must be detected"


def test_subtract_islands():
    # One 12-min "music" region with a DJ break in the middle + an outro at the tail:
    #   region 2140-2887 (35:41-48:07); break 2160-2175; outro 2853-2887.
    regions = [{"start": 2140.0, "end": 2887.0, "kind": "music"}]
    islands = [{"start": 2160.0, "end": 2175.0}, {"start": 2853.0, "end": 2887.0}]
    out = subtract_talk_islands(regions, islands, S.music_min_block_s)
    # -> [2140-2160 sliver dropped? 20s >=15 kept][2175-2853 main song]; tail outro trimmed.
    assert [(round(r["start"]), round(r["end"])) for r in out] == [(2140, 2160), (2175, 2853)], out

    # An island that swallows the whole region (a talk-break mislabeled as music) -> region gone.
    assert subtract_talk_islands(
        [{"start": 100.0, "end": 130.0}], [{"start": 95.0, "end": 140.0}], S.music_min_block_s
    ) == []

    # No islands -> regions unchanged.
    assert subtract_talk_islands(regions, [], S.music_min_block_s) == [
        {"start": 2140.0, "end": 2887.0, "kind": "music"}
    ]


def test_window_starts_guarantee():
    # 3 long (100 s) + 3 short (20 s) blocks, budget 4: each of the 3 LONGEST must keep its
    # own probe (talk-island splitting must not let even-subsampling starve a song).
    music = [
        {"start": 0, "end": 100, "kind": "music"}, {"start": 100, "end": 120, "kind": "music"},
        {"start": 120, "end": 220, "kind": "music"}, {"start": 220, "end": 240, "kind": "music"},
        {"start": 240, "end": 340, "kind": "music"}, {"start": 340, "end": 360, "kind": "music"},
    ]
    samples = np.zeros(int(360 * 16000), dtype="float32")
    secs = [b / 16000 for b in _window_starts(samples, W, music)]
    assert len(secs) == 4, secs
    longs = [(0, 100), (120, 220), (240, 340)]
    for ls, le in longs:
        assert any(ls <= t < le for t in secs), (ls, le, secs)  # each long block kept a probe


def test_host_anchor():
    # Diarization is PRIMARY (ADR-0024 amend): a host-covered run with NO cue words is a boundary
    # (>= music_talk_host_min_s), while the SAME run without host coverage and no cues is not.
    run = [seg(100, 112, "sweet sounds for you on this fine evening here with me")]  # 0 cues
    host = [{"start": 98, "end": 114}]
    assert detect_talk_islands(run, S, host_turns=None) == [], "no host, no cues -> not a boundary"
    assert len(detect_talk_islands(run, S, host_turns=host)) == 1, \
        "host covers -> boundary, no cues"
    # A short host interjection (< host_min_s) is still not a boundary.
    short = [seg(100, 102, "next up")]
    assert detect_talk_islands(short, S, host_turns=[{"start": 99, "end": 103}]) == [], "too short"
    # _host_turns picks the dominant speaker's turns from diarization upstream.
    up = {__import__("shared.enums", fromlist=["StageName"]).StageName.DIARIZATION: {"turns": [
        {"start": 0, "end": 100, "speaker": 0}, {"start": 100, "end": 110, "speaker": 1}]}}
    assert _host_turns(up) == [{"start": 0.0, "end": 100.0}], _host_turns(up)  # speaker 0 dominates


def test_classify_block_type():
    spans = [(60.0, 120.0)]  # a recognized song
    assert classify_block_type(
        {"t": 80, "end": 100, "text": "oh yeah"}, spans, 0.6) == "sung_lyrics"
    assert classify_block_type(
        {"t": 10, "end": 40, "text": "hi there"}, spans, 0.6) == "host_speech"
    # head-of-show short block with a frequency/ident -> station_id
    assert classify_block_type(
        {"t": 2, "end": 9, "text": "this is Indy 103.1 FM"}, spans, 0.6) == "station_id"
    # REC-ad3b4040: diarization folded the announcer's call-sign readout into the SAME
    # speaker id as the host (a few-second clip is exactly what a clusterer merges into
    # its nearest neighbour) -> the station_id text signal must win regardless, not be
    # vetoed by the host-speaker gate.
    ident_as_host = {"t": 0, "end": 5, "text": "KDLE Newport Beach Indy 103.1", "speaker": 1}
    assert classify_block_type(ident_as_host, spans, 0.6, host_speaker=1) == "station_id"
    # ADR-0024 amend: the HOST talking INSIDE a song is host_speech, not lyrics; a different
    # (one-off) voice inside the song stays sung_lyrics.
    host_in = {"t": 80, "end": 100, "speaker": 1,
               "text": "those are the police, first from Capital Letters"}
    assert classify_block_type(host_in, spans, 0.6, host_speaker=1) == "host_speech"
    other_in = {"t": 80, "end": 100, "text": "na na na", "speaker": 2}
    assert classify_block_type(other_in, spans, 0.6, host_speaker=1) == "sung_lyrics"
    # dominant_speaker: the recurring host wins on total talk-time.
    assert dominant_speaker([(50.0, 1), (5.0, 2), (40.0, 1), (3.0, None)]) == 1


def test_boundary_confidence():
    def t(s, e, title):
        return {"start_sec": s, "end_sec": e, "title": title}

    islands = [{"start": 200, "end": 215}]  # a host talk-island ends at 215
    tracks = assign_boundary_confidence(
        [t(0, 100, "A"), t(100, 200, "A"), t(215, 300, "A")], islands, S,
    )
    assert tracks[0]["boundary_confidence"] == 1.0   # first track
    assert tracks[1]["boundary_confidence"] < 0.5    # same title, no gap/island -> MERGE
    assert tracks[2]["boundary_confidence"] >= 0.5   # host island before -> keep split


def main():
    test_detect_islands()
    test_subtract_islands()
    test_window_starts_guarantee()
    test_host_anchor()
    test_classify_block_type()
    test_boundary_confidence()
    print("OK  talk-island + layered unit (cues+host-anchor · subtract · probe guarantee · "
          "classify · boundary-confidence)")


if __name__ == "__main__":
    main()

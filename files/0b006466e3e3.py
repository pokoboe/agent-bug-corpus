"""Offline unit check for the music rework (ADR-0022): region refine + candidate
segmentation + multi-chunk voting + concert collapse. Worker-only imports, no GPU/network.

  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_music_rework_unit.py
"""

from types import SimpleNamespace

from app.pipeline.structure import refine_music_regions
from app.pipeline.tracks import (
    build_tracks,
    candidate_support,
    combine_votes,
    vote_offsets,
)

S = SimpleNamespace(
    music_asr_speech_cover=0.15, music_asr_conf_floor=0.3, music_min_block_s=15.0,
    music_min_track_s=30.0, music_vote_min=2, music_gap_merge_s=45.0,
    music_window_seconds=20.0, music_vote_chunks=3, music_vote_budget=24,
)


def m(start, title, artist="x"):
    return {"start": start, "end": start + 20, "title": title, "artist": artist,
            "album": None, "isrc": None, "raw": None}


def test_refine_regions():
    structure = [
        {"start": 0, "end": 100, "kind": "speech"},    # DJ talk (full coverage) -> stays
        {"start": 100, "end": 600, "kind": "speech"},  # 8-min concert (no coverage) -> music
        {"start": 600, "end": 700, "kind": "silence"}, # silence -> never music
    ]
    asr = [{"start": i * 5, "end": i * 5 + 4, "confidence": 0.9} for i in range(20)]  # covers 0..100
    regions = refine_music_regions(structure, asr, S)
    assert len(regions) == 1 and regions[0]["kind"] == "music"
    assert regions[0]["start"] == 100 and regions[0]["end"] == 600, regions

    # confident hallucination must NOT defend a music region: low-conf rows are ignored,
    # and a couple of sparse high-conf rows don't reach the coverage threshold.
    halluc = [{"start": 150, "end": 158, "confidence": 0.1},   # low conf -> ignored
              {"start": 300, "end": 308, "confidence": 0.95}]  # sparse -> coverage ~0.016
    regions = refine_music_regions([{"start": 100, "end": 600, "kind": "speech"}], halluc, S)
    assert len(regions) == 1 and regions[0]["kind"] == "music", regions

    # genuine talk stays speech (no music region emitted)
    assert refine_music_regions([{"start": 0, "end": 100, "kind": "speech"}], asr, S) == []


def test_candidates():
    regions = [{"start": 0, "end": 200, "kind": "music"}]
    # a single MISSED window between two same-title windows must NOT split the track
    cands = build_tracks([m(10, "Alpha"), m(130, "Alpha")], regions, None, 16000, S)
    assert len(cands) == 1 and cands[0]["title"] == "Alpha", cands
    assert cands[0]["start_sec"] == 0 and cands[0]["end_sec"] == 200

    # a real title change -> two contiguous candidates tiling the region
    cands = build_tracks([m(10, "Alpha"), m(150, "Bravo")], regions, None, 16000, S)
    assert [c["title"] for c in cands] == ["Alpha", "Bravo"], cands
    assert cands[0]["end_sec"] == cands[1]["start_sec"]

    # a region with NO match -> one unrecognized candidate spanning it
    cands = build_tracks([], regions, None, 16000, S)
    assert len(cands) == 1 and cands[0]["title"] is None

    assert candidate_support({"start_sec": 0, "end_sec": 200, "title": "Alpha"},
                             [m(10, "Alpha"), m(100, "Alpha"), m(150, "Bravo")]) == 2
    assert candidate_support({"start_sec": 0, "end_sec": 200, "title": None}, [m(10, "Alpha")]) == 0


def test_voting():
    # confirmed: 2 agreeing matches -> recognized
    out = combine_votes([{"start_sec": 0, "end_sec": 200, "title": "Alpha"}],
                        [m(10, "Alpha"), m(100, "Alpha")], S)
    assert len(out) == 1 and out[0]["title"] == "Alpha"

    # one-off spurious (1 match) -> demoted to unrecognized (kept: span >= min_track_s)
    out = combine_votes([{"start_sec": 0, "end_sec": 600, "title": "Spur"}], [m(10, "Spur")], S)
    assert out[0]["title"] is None

    # outlier correction: 2 Alpha + 1 Bravo -> Alpha
    out = combine_votes([{"start_sec": 0, "end_sec": 200, "title": "Alpha"}],
                        [m(10, "Alpha"), m(80, "Bravo"), m(150, "Alpha")], S)
    assert out[0]["title"] == "Alpha"

    # rescue: an unrecognized span the coarse pass missed, confirmed by votes -> recognized
    out = combine_votes([{"start_sec": 0, "end_sec": 200, "title": None}],
                        [m(10, "Gamma"), m(120, "Gamma")], S)
    assert out[0]["title"] == "Gamma"

    # concert collapse: two adjacent unrecognized spans -> ONE continuous track
    out = combine_votes(
        [{"start_sec": 0, "end_sec": 400, "title": None},
         {"start_sec": 400, "end_sec": 5400, "title": None}], [], S)
    assert len(out) == 1 and out[0]["start_sec"] == 0 and out[0]["end_sec"] == 5400
    assert out[0]["title"] is None

    # tiny unrecognized sliver dropped
    assert combine_votes([{"start_sec": 0, "end_sec": 20, "title": None}], [], S) == []


def test_vote_offsets():
    assert vote_offsets(0, 100, 3, 20) == [0.0, 40.0, 80.0]
    assert vote_offsets(0, 10, 3, 20) == [0.0]          # span <= 0 -> single centre
    assert vote_offsets(100, 200, 1, 20) == [140.0]     # n=1 -> centre of [100,180]


def main():
    test_refine_regions()
    test_candidates()
    test_voting()
    test_vote_offsets()
    print("OK  music rework unit (refine regions · candidate segmentation · voting · concert collapse)")


if __name__ == "__main__":
    main()

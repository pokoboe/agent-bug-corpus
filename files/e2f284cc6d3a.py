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
    asr = [{"start": i * 5, "end": i * 5 + 4, "confidence": 0.9}
           for i in range(20)]  # covers 0..100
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


# --- F1: one probe is not evidence -----------------------------------------------------------
# REC-0f9d2aa6: a 48-second block was probed exactly ONCE at stride 60 s, that single window
# said *Kohei Tanaka — Tatakainokizuato* (a Japanese game-soundtrack composer) inside El Tangao
# on a broadcast from 2000, and it became a track row plus a permanent `kohei-tanaka` artist.
# Measured afterwards: nine probes across that song all return El Tangao, and so do both probes
# of that very block. Two belts: a block that can hold two windows now gets two, and inside one
# region a single-window identity loses to one with more evidence.
def test_two_probes_per_block():
    from app.pipeline.stages.music import _window_starts

    class _S:
        music_min_block_s = 15.0
        music_block_stride_s = 60.0
        music_block_intro_skip_s = 8.0
        music_window_seconds = 20.0
        music_max_windows = 60

    samples = [0.0] * (16000 * 700)
    block = [{"start": 618.8, "end": 666.8, "kind": "music"}]   # the real one, 48 s
    starts = _window_starts(samples, _S(), block)
    assert len(starts) == 2, f"a 48 s block must be probed twice, got {len(starts)}"
    assert starts[0] != starts[1], "the two probes must not be the same window"
    assert starts[-1] / 16000 + 20 <= 666.9, "the second probe must stay inside the block"

    # A block too short for two non-overlapping windows still gets exactly one.
    short = _window_starts(samples, _S(), [{"start": 100.0, "end": 125.0, "kind": "music"}])
    assert len(short) == 1, f"a 25 s block cannot hold two 20 s windows, got {len(short)}"

    # A long block is untouched by the new rule (stride still governs).
    long_b = _window_starts(samples, _S(), [{"start": 0.0, "end": 300.0, "kind": "music"}])
    assert len(long_b) >= 4, f"a 300 s block should still stride-probe, got {len(long_b)}"


def test_single_window_identity_loses_the_region():
    from app.pipeline.tracks import assign_region_tracks

    region = [{"start": 600.0, "end": 700.0, "kind": "music"}]
    runs = [
        {"start_sec": 610.0, "end_sec": 630.0, "title": "El Tangao",
         "artist": "Martires Del Compas", "n_windows": 3},
        {"start_sec": 640.0, "end_sec": 660.0, "title": "Tatakainokizuato",
         "artist": "Kohei Tanaka", "n_windows": 1},
    ]
    out = assign_region_tracks(runs, region, 15.0)
    titles = [t.get("title") for t in out]
    assert titles == ["El Tangao"], f"the one-window outlier must not survive: {titles}"
    assert out[0]["start_sec"] == 600.0 and out[0]["end_sec"] == 700.0, (
        "the winner takes the whole region, leaving no gap for the outlier")

    # Equal evidence is NOT a vote — both stay, and the tiler splits the region as before.
    tie = [dict(runs[0], n_windows=2), dict(runs[1], n_windows=2)]
    assert len(assign_region_tracks(tie, region, 15.0)) == 2, "a tie must not drop either side"

    # A lone run in its own region is still a track: this rule needs a rival to fire.
    solo = [dict(runs[1])]
    solo_titles = [t.get("title") for t in assign_region_tracks(solo, region, 15.0)]
    assert solo_titles == ["Tatakainokizuato"], "a single run with no rival is left alone"


def test_n_windows_never_persists():
    from app.pipeline.tracks import build_tracks

    class _S:
        music_min_block_s = 15.0
        music_min_track_s = 15.0

    matches = [{"start": 610.0, "end": 630.0, "title": "El Tangao",
                "artist": "Martires Del Compas"}]
    out = build_tracks(matches, [{"start": 600.0, "end": 700.0, "kind": "music"}], None, 16000,
                       _S())
    assert out and "n_windows" not in out[0], (
        "`n_windows` is vote evidence, not a column - it must not reach the insert")


def main():
    test_refine_regions()
    test_candidates()
    test_voting()
    test_vote_offsets()
    test_two_probes_per_block()
    test_single_window_identity_loses_the_region()
    test_n_windows_never_persists()
    print("OK  music rework unit (refine regions - candidates - voting - "
          "concert collapse - F1 probe density + region vote)")


if __name__ == "__main__":
    main()

"""Offline unit check for the reading view (ADR-0021): block building + marker round-trip.

Worker-only imports (no backend, no LLM, no .env). Run with the worker venv:
  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_reading_unit.py
"""

import asyncio
import re
from types import SimpleNamespace

import app.pipeline.synthesis as syn
from app.pipeline.reading import build_reading_blocks, chunk_speech_texts, refine_blocks
from app.pipeline.synthesis import split_markers
from app.pipeline.tracks import assign_region_tracks, build_tracks

S = SimpleNamespace(
    reading_block_gap_s=12.0, reading_block_max_words=220, reading_suppress_frac=0.6,
    synth_chunk_words=1800, synth_stitch_words=120,
)


def seg(start, end, text):
    return {"start": start, "end": end, "text": text}


def speech(blocks):
    return [b for b in blocks if b["kind"] == "speech"]


def test_build() -> None:
    # speaker change -> split into two blocks
    b = build_reading_blocks([seg(0, 2, "a"), seg(2, 4, "b"), seg(4, 6, "c")], [1, 1, 2], [], S)
    sp = speech(b)
    assert [x["speaker"] for x in sp] == [1, 2], sp
    assert [x["text"] for x in sp] == ["a b", "c"], sp

    # single speaker -> labels suppressed, one block
    b = build_reading_blocks([seg(0, 2, "a"), seg(2, 4, "b")], [1, 1], [], S)
    assert len(speech(b)) == 1 and speech(b)[0]["speaker"] is None

    # silence gap > reading_block_gap_s -> split
    b = build_reading_blocks([seg(0, 2, "a"), seg(20, 22, "b")], [1, 1], [], S)
    assert len(speech(b)) == 2, b

    # word cap -> navigation split
    s2 = SimpleNamespace(reading_block_gap_s=12.0, reading_block_max_words=2,
                         reading_suppress_frac=0.6,
                         synth_chunk_words=1800, synth_stitch_words=120)
    b = build_reading_blocks([seg(0, 1, "one two"), seg(1, 2, "three four")], [1, 1], [], s2)
    assert len(speech(b)) == 2, b

    # music interleave (ADR-0025 + ADR-0024 amend): WHO speaks decides. A NON-host voice inside
    # a track (the singer) is TAGGED sung_lyrics; the HOST stays host_speech even mid-track
    # (naming the track) — never hidden. Non-destructive: every block is kept + ordered.
    tracks = [{"start_sec": 10, "end_sec": 50, "track_id": "T1", "artist": "Iggy", "title": "Lust"}]
    b = build_reading_blocks(
        [seg(0, 5, "a"), seg(20, 25, "lyrics inside"), seg(30, 35, "host mid-track"), seg(60, 65, "b")],
        [1, 2, 1, 1], tracks, S,  # speaker 1 = the host (dominant); speaker 2 = the singer
    )
    kinds = [(x["kind"], round(x["t"])) for x in b]
    assert kinds == [("speech", 0), ("music", 10), ("speech", 20), ("speech", 30), ("speech", 60)], kinds
    types = {round(x["t"]): x.get("segment_type") for x in b if x["kind"] == "speech"}
    # 20 = singer inside the song -> sung_lyrics; 30 = host inside the song -> host_speech (kept!)
    assert types == {0: "host_speech", 20: "sung_lyrics", 30: "host_speech", 60: "host_speech"}, types
    music = [x for x in b if x["kind"] == "music"][0]
    assert music["artist"] == "Iggy" and music["track_id"] == "T1"

    # empty speech (pure music) / no music
    assert speech(build_reading_blocks([], [], tracks, S)) == []
    assert [x["kind"] for x in build_reading_blocks([], [], tracks, S)] == ["music"]
    assert all(x["kind"] == "speech" for x in build_reading_blocks([seg(0, 1, "x")], [1], [], S))


def test_split_markers() -> None:
    assert split_markers("[[0]] hello [[1]] world") == {0: "hello", 1: "world"}
    assert split_markers("preamble [[3]] only this") == {3: "only this"}
    assert split_markers("no markers here") == {}


class FakeLLM:
    """Echoes each [[N]] marker with deterministic 'CLEANn' text; can DROP one marker."""

    def __init__(self, drop=None):
        self.drop = drop

    async def generate(self, prompt, system=None):
        nums = re.findall(r"\[\[(\d+)\]\]", prompt)
        return "\n\n".join(
            f"[[{n}]] CLEAN{n}" for n in nums if self.drop is None or int(n) != self.drop
        )


async def test_refine() -> None:
    blocks = build_reading_blocks(
        [seg(0, 2, "raw a"), seg(2, 4, "raw b"), seg(4, 6, "raw c")], [1, 1, 2], [], S
    )
    idxs = [i for i, b in enumerate(blocks) if b["kind"] == "speech"]

    syn.get_llm = lambda: FakeLLM()  # patch the module-level factory
    out, article = await refine_blocks([dict(b) for b in blocks], S, "en")
    assert [out[i]["text"] for i in idxs] == [f"CLEAN{i}" for i in idxs], out
    assert article == "\n\n".join(f"CLEAN{i}" for i in idxs)

    # dropped marker -> that block keeps its raw text, others cleaned
    drop = idxs[1]
    syn.get_llm = lambda: FakeLLM(drop=drop)
    fresh = build_reading_blocks(
        [seg(0, 2, "raw a"), seg(2, 4, "raw b"), seg(4, 6, "raw c")], [1, 1, 2], [], S
    )
    raw_text = fresh[drop]["text"]
    out2, _ = await refine_blocks(fresh, S, "en")
    assert out2[drop]["text"] == raw_text, out2[drop]
    assert out2[idxs[0]]["text"] == f"CLEAN{idxs[0]}"

    # chunk_speech_texts groups under the word cap
    assert chunk_speech_texts(out, S.synth_chunk_words) == ["\n\n".join(out[i]["text"] for i in idxs)]


def _run(s, e, title, artist):
    return {"start_sec": s, "end_sec": e, "title": title, "artist": artist,
            "album": None, "isrc": None, "raw": None}


def test_tracks() -> None:
    # one recognized run tiles its whole music region (real span, not the matched window)
    out = assign_region_tracks([_run(330, 410, "Harmony", "Buzzcocks")],
                               [{"start": 325, "end": 505}], 30)
    assert len(out) == 1 and out[0]["start_sec"] == 325 and out[0]["end_sec"] == 505, out

    # two runs in one region split at the midpoint of their matched windows
    out = assign_region_tracks([_run(330, 410, "A", "AA"), _run(460, 500, "B", "BB")],
                               [{"start": 325, "end": 505}], 30)
    assert [round(o["start_sec"]) for o in out] == [325, 435], out
    assert [round(o["end_sec"]) for o in out] == [435, 505], out

    # music region with no match (>= min) -> an unrecognized placeholder; short one skipped
    unrec = assign_region_tracks([], [{"start": 600, "end": 700}], 30)
    assert len(unrec) == 1 and unrec[0]["title"] is None and unrec[0]["artist"] is None
    assert assign_region_tracks([], [{"start": 600, "end": 615}], 30) == []

    # build_tracks: window matches -> dedup -> tiled to the region; no-structure fallback
    s = SimpleNamespace(music_min_block_s=15.0, music_min_track_s=30.0)
    matches = [
        {"start": 330, "end": 342, "title": "Harmony", "artist": "Buzzcocks",
         "album": None, "isrc": None, "raw": None},
        {"start": 390, "end": 402, "title": "Harmony", "artist": "Buzzcocks",
         "album": None, "isrc": None, "raw": None},
    ]
    out = build_tracks(matches, [{"start": 325, "end": 505, "kind": "music"}], None, 16000, s)
    assert len(out) == 1 and out[0]["artist"] == "Buzzcocks", out
    assert out[0]["start_sec"] == 325 and out[0]["end_sec"] == 505, out
    assert build_tracks([], None, None, 16000, s) == []


def main() -> None:
    test_build()
    test_split_markers()
    test_tracks()
    asyncio.run(test_refine())
    print("OK  reading unit (blocks · markers · refine · region-tiled tracks + unrecognized)")


if __name__ == "__main__":
    main()

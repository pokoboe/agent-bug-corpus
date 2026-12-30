"""Offline unit check for the reading view (ADR-0021): block building + marker round-trip.

Worker-only imports (no backend, no LLM, no .env). Run with the worker venv:
  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_reading_unit.py
"""

import asyncio
from types import SimpleNamespace

import app.pipeline.synthesis as syn
from app.pipeline.reading import (
    _FRAGMENT_MAX_DUR,
    backextend_speech_starts,
    build_reading_blocks,
    chunk_speech_texts,
    refine_blocks,
)
from app.pipeline.synthesis import split_markers
from app.pipeline.tracks import assign_region_tracks, build_tracks

S = SimpleNamespace(
    reading_block_gap_s=12.0, reading_block_max_words=220, reading_suppress_frac=0.6,
    synth_chunk_words=1800, synth_stitch_words=120, synth_refine_min_overlap=0.4,
    reading_lyric_suspect_conf=0.6, reading_lyric_suspect_min_words=8,
    synth_text_engine="llm",  # this suite exercises the legacy LLM refine path
)


def seg(start, end, text):
    return {"start": start, "end": end, "text": text}


def seg2(start, end, text, conf):
    return {"start": start, "end": end, "text": text, "confidence": conf}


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
    tracks = [{"start_sec": 10, "end_sec": 50, "track_id": "T1",
               "artist": "Iggy", "title": "Lust"}]
    b = build_reading_blocks(
        [seg(0, 5, "a"), seg(20, 25, "lyrics inside"),
         seg(30, 35, "host mid-track"), seg(60, 65, "b")],
        [1, 2, 1, 1], tracks, S,  # speaker 1 = the host (dominant); speaker 2 = the singer
    )
    kinds = [(x["kind"], round(x["t"])) for x in b]
    assert kinds == [("speech", 0), ("music", 10), ("speech", 20),
                     ("speech", 30), ("speech", 60)], kinds
    types = {round(x["t"]): x.get("segment_type") for x in b if x["kind"] == "speech"}
    # 20 = singer inside the song -> sung_lyrics; 30 = host inside the song -> host_speech (kept!)
    assert types == {0: "host_speech", 20: "sung_lyrics",
                     30: "host_speech", 60: "host_speech"}, types
    music = [x for x in b if x["kind"] == "music"][0]
    assert music["artist"] == "Iggy" and music["track_id"] == "T1"

    # empty speech (pure music) / no music
    assert speech(build_reading_blocks([], [], tracks, S)) == []
    assert [x["kind"] for x in build_reading_blocks([], [], tracks, S)] == ["music"]
    assert all(x["kind"] == "speech" for x in build_reading_blocks([seg(0, 1, "x")], [1], [], S))


def test_build_ident() -> None:
    # REC-ad3b4040: a mid-show station-ident line detected by inserts.detect_insert_spans
    # (position-independent) must survive as its OWN block — not swallowed into the giant
    # surrounding host_speech block it would otherwise merge into (same speaker, contiguous,
    # well under the gap/word caps) — and must classify station_id unconditionally, even
    # though its diarized speaker is the SAME id as the host (a diarization mismatch, not
    # counter-evidence: a few-second clip is exactly what a clusterer folds into its
    # nearest neighbour). t=1010 is far past head_s=30 and the text carries no frequency/FM
    # cue, so classify_block_type's OWN station_id path can't be responsible here — only the
    # ident_idx isolation + force-tag is.
    ident_segs = [seg(1000, 1010, "host talk one"), seg(1010, 1015, "some ident phrase here"),
                  seg(1015, 1025, "host talk two")]
    without = speech(build_reading_blocks(ident_segs, [1, 1, 1], [], S, host_speaker=1))
    assert len(without) == 1, without  # baseline: same speaker + contiguous -> one block

    b = build_reading_blocks(ident_segs, [1, 1, 1], [], S, host_speaker=1, ident_idx={1})
    sp = speech(b)
    assert [x["text"] for x in sp] == [
        "host talk one", "some ident phrase here", "host talk two"
    ], sp
    assert [x.get("segment_type") for x in sp] == [
        "host_speech", "station_id", "host_speech"
    ], sp


def test_build_head_ident() -> None:
    # REC-ad3b4040: the show's literal opening line is a station-ID readout that runs
    # STRAIGHT into the host's live monologue with no gap at all (same speaker) — Whisper
    # never gives classify_block_type a short, isolated block to see, so build_reading_blocks
    # must isolate a head-of-show `_STATION_RE` match itself, per raw segment.
    head_segs = [
        seg(0.2, 5.0, "KDLE Newport Beach The Independent FM Indy 103.1"),
        seg(5.9, 14.0, "All right folks my name is Henry and I am your guest DJ tonight"),
        # regression: an ORDINARY mid-monologue mention of the frequency, well past the
        # tight head window, must NOT be isolated/mistagged (observed false positive when
        # the window was 30s instead of 6s: this exact line came back `station_id`).
        seg(14.6, 19.3, "and the folks who run 103.1 they asked me"),
        seg(19.4, 30.0, "how would you like to have a radio show"),
    ]
    b = build_reading_blocks(head_segs, [1, 1, 1, 1], [], S, host_speaker=1)
    sp = speech(b)
    assert len(sp) == 2, sp  # [0] isolated ident; [1] the rest, merged (same speaker, no gap)
    assert sp[0]["text"] == "KDLE Newport Beach The Independent FM Indy 103.1", sp
    assert sp[0]["segment_type"] == "station_id", sp
    assert "103.1" in sp[1]["text"] and sp[1]["segment_type"] == "host_speech", sp


def test_fold_fragments() -> None:
    # 3b-i: a 1-word ~0-duration fragment stranded just before a track is folded FORWARD into
    # the post-track block (no 0-duration orphan); crosses_music also flushes when a track
    # starts exactly at the previous block's end (60 == intro end).
    tracks = [{"start_sec": 60, "end_sec": 120, "track_id": "T", "artist": "A", "title": "B"}]
    b = build_reading_blocks(
        [seg(50, 58, "intro words here long enough to keep"), seg(60.0, 60.0, "И"),
         seg(120, 128, "запись лидера continuation block")],
        [1, 1, 1], tracks, S,
    )
    sp = speech(b)
    # no degenerate orphan: every speech block is long enough OR multi-word
    assert all((x["end"] - x["t"]) > _FRAGMENT_MAX_DUR or len(x["text"].split()) > 1
               for x in sp), sp
    assert any(x["text"].startswith("И запись лидера") for x in sp), sp   # fragment folded forward
    assert any(x["text"].startswith("intro words") for x in sp), sp       # pre-track block intact


def test_split_markers() -> None:
    assert split_markers("[[0]] hello [[1]] world") == {0: "hello", 1: "world"}
    assert split_markers("preamble [[3]] only this") == {3: "only this"}
    assert split_markers("no markers here") == {}


class FakeLLM:
    """Realistic refine stub: parses the `[[N]] body` prompt and echoes each block's OWN
    body back, lightly 'cleaned' (trailing ' .'). `drop` omits one marker. `mode='shift'`
    rotates bodies so each surviving marker carries the NEXT block's body — the exact
    small-model failure NEW-3 guards against (valid marker, wrong body)."""

    def __init__(self, mode="clean", drop=None):
        self.mode = mode
        self.drop = drop

    async def generate(self, prompt, system=None):
        # LLM hiccup — reclassify must keep the heuristic tag (safe default)
        if self.mode == "boom":
            raise RuntimeError("llm down")
        pairs = sorted(split_markers(prompt).items())
        idxs = [i for i, _ in pairs]
        bodies = [b for _, b in pairs]
        if self.mode == "shift":  # each surviving marker carries the NEXT block's body
            bodies = bodies[1:] + bodies[:1]
            return "\n\n".join(f"[[{i}]] {b}" for i, b in zip(idxs, bodies))
        if self.mode == "append":  # each marker ABSORBS the next block's body (merge)
            merged = [f"{b} {bodies[(k + 1) % len(bodies)]}" for k, b in enumerate(bodies)]
            return "\n\n".join(f"[[{i}]] {m}" for i, m in zip(idxs, merged))
        return "\n\n".join(f"[[{i}]] {b} ." for i, b in pairs if i != self.drop)


async def test_refine() -> None:
    # distinct content words per block (>=4 chars) so the overlap guard can tell them apart;
    # silence gaps force three separate speech blocks.
    segs = [seg(0, 2, "alpha bravo charlie"), seg(20, 22, "delta echo foxtrot"),
            seg(40, 42, "golf hotel india")]
    spk = [1, 1, 1]
    blocks = build_reading_blocks(segs, spk, [], S)
    idxs = [i for i, b in enumerate(blocks) if b["kind"] == "speech"]
    raws = {i: blocks[i]["text"] for i in idxs}
    assert len(idxs) == 3, blocks

    # faithful clean (body preserved) -> applied
    syn.get_llm = lambda: FakeLLM()  # patch the module-level factory
    out, article = await refine_blocks(build_reading_blocks(segs, spk, [], S), S, "en")
    assert [out[i]["text"] for i in idxs] == [raws[i] + " ." for i in idxs], out
    assert article == "\n\n".join(raws[i] + " ." for i in idxs)

    # dropped marker -> that block keeps its raw text, others cleaned
    drop = idxs[1]
    syn.get_llm = lambda: FakeLLM(drop=drop)
    out2, _ = await refine_blocks(build_reading_blocks(segs, spk, [], S), S, "en")
    assert out2[drop]["text"] == raws[drop], out2[drop]
    assert out2[idxs[0]]["text"] == raws[idxs[0]] + " ."

    # NEW-3 (failure mode A — shift): bodies rotated under VALID markers -> guard reverts every
    # block to its own raw text (no cross-block bleed / duplicated blocks).
    syn.get_llm = lambda: FakeLLM(mode="shift")
    out3, _ = await refine_blocks(build_reading_blocks(segs, spk, [], S), S, "en")
    assert [out3[i]["text"] for i in idxs] == [raws[i] for i in idxs], out3

    # NEW-3 (failure mode B — append/merge): a marker absorbs a neighbour's body (block balloons)
    # -> growth guard reverts to raw, so the neighbour isn't duplicated across two blocks.
    syn.get_llm = lambda: FakeLLM(mode="append")
    out4, _ = await refine_blocks(build_reading_blocks(segs, spk, [], S), S, "en")
    assert [out4[i]["text"] for i in idxs] == [raws[i] for i in idxs], out4

    # Solo-retry (2026-07-02): a model that mangles markers ONLY in multi-block chunks (the
    # chronic real-world failure) gets every rejected block recovered by the standalone retry.
    class SoloFix(FakeLLM):
        async def generate(self, prompt, system=None):
            if len(split_markers(prompt)) > 1:
                return await FakeLLM(mode="shift").generate(prompt, system)
            return await FakeLLM().generate(prompt, system)

    syn.get_llm = lambda: SoloFix()
    out5, art5 = await refine_blocks(build_reading_blocks(segs, spk, [], S), S, "en")
    assert [out5[i]["text"] for i in idxs] == [raws[i] + " ." for i in idxs], out5
    assert art5 == "\n\n".join(raws[i] + " ." for i in idxs)

    # Self-duplication guard: a solo retry that echoes the body TWICE has an identical token
    # SET (set-based growth can't see it) — the word-count growth cap must reject it.
    class EchoTwice(FakeLLM):
        async def generate(self, prompt, system=None):
            pairs = sorted(split_markers(prompt).items())
            if len(pairs) > 1:
                return await FakeLLM(mode="shift").generate(prompt, system)
            i, b = pairs[0]
            return f"[[{i}]] {b} {b}"

    syn.get_llm = lambda: EchoTwice()
    out6, _ = await refine_blocks(build_reading_blocks(segs, spk, [], S), S, "en")
    assert [out6[i]["text"] for i in idxs] == [raws[i] for i in idxs], out6

    # chunk_speech_texts groups under the word cap
    assert chunk_speech_texts(out, S.synth_chunk_words) == [
        "\n\n".join(out[i]["text"] for i in idxs)
    ]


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


def test_refine_prompt_caps() -> None:
    # P2-A (ADR-0033): the refine prompt must SCOPE capitalization to sentence-start + proper
    # nouns — an unscoped "add capitalization" over-capitalized ordinary mid-sentence words
    # ("…что Тут мы…", "…песен Лаурида Которая"). Guard both languages against a revert.
    ru = syn._RU.refine_system
    en = syn._EN.refine_system
    assert "ТОЛЬКО в начале предложения" in ru and "именах" in ru, "RU caps rule not scoped"
    assert "со строчной" in ru, "RU should tell the model to lowercase mid-sentence words"
    assert "ONLY the first word of a sentence" in en and "proper nouns" in en, "EN caps not scoped"
    assert "mid-sentence" in en, "EN should forbid mid-sentence caps"


async def test_lyric_reclassify() -> None:
    # P2-C (ADR-0033): a vocal song with NO recognized track is tagged host_speech by the
    # geometry heuristic (no track to overlap). The LLM pass-2 catches it via LOW ASR confidence.
    segs = [
        seg2(0, 8, "we love mud we love filth we love mud we want to eat we are the fugs", 0.45),
        seg2(40, 50, "and now a word about the upcoming concert next weekend here in moscow", 0.93),
        seg2(80, 84, "hello there", 0.40),  # low conf but too short -> not a candidate
    ]
    spk = [2, 1, 1]
    blocks = build_reading_blocks(segs, spk, [], S)  # no tracks -> all host_speech heuristically
    assert all(b["segment_type"] == "host_speech" for b in speech(blocks)), blocks
    assert speech(blocks)[0].get("conf") == 0.45, speech(blocks)[0]  # per-block mean ASR conf

    syn.get_llm = lambda: FakeLLM()  # clean mode echoes every marker -> picks every candidate
    changed = await syn.reclassify_lyric_blocks(blocks, syn.prompts_for("en"), S)
    types = {round(b["t"]): b["segment_type"] for b in speech(blocks)}
    assert types[0] == "sung_lyrics", types     # low-conf, long -> flipped to lyrics
    assert types[40] == "host_speech", types    # high-conf host announcement -> NOT a candidate
    assert types[80] == "host_speech", types    # too short -> not a candidate
    assert changed == 1, changed

    # SAFE DEFAULT: an LLM error must leave the suspect as host_speech (never silently hide it).
    blocks2 = build_reading_blocks(segs, spk, [], S)
    syn.get_llm = lambda: FakeLLM(mode="boom")
    await syn.reclassify_lyric_blocks(blocks2, syn.prompts_for("en"), S)
    assert speech(blocks2)[0]["segment_type"] == "host_speech", "LLM error must not flip"


def test_set_reading_strips_conf() -> None:
    """Regression (arch review 2026-07-02): the pipeline-internal `conf` key (the P2-C
    reclassifier input) must NOT reach `recordings.reading` — and the caller's dicts
    must KEEP it, because the raw persist runs before the reclassifier consumes it."""
    from app.repositories.results_repo import ResultsRepository

    captured: dict = {}

    class FakeQ:
        def update(self, payload):
            captured.update(payload)
            return self

        def eq(self, *_a):
            return self

        def execute(self):
            return None

    class FakeClient:
        def table(self, *_a):
            return FakeQ()

    blocks = [
        {"t": 0.0, "end": 5.0, "kind": "speech", "text": "hi", "conf": 0.42, "bleed": True,
         "ident": True},
        {"t": 5.0, "end": 9.0, "kind": "music", "track_id": "x"},
    ]
    ResultsRepository(FakeClient()).set_reading("rid", blocks)
    assert all("conf" not in b for b in captured["reading"]), captured["reading"]
    # NEW-6: the performance marker is pipeline-internal too (Pass-1 exemption input).
    assert all("bleed" not in b for b in captured["reading"]), captured["reading"]
    # NEW-4: the ident block-isolation marker is pipeline-internal too (its job — setting
    # segment_type — is already done by build time).
    assert all("ident" not in b for b in captured["reading"]), captured["reading"]
    assert captured["reading"][0]["text"] == "hi"
    assert blocks[0]["conf"] == 0.42, "caller's blocks must keep conf for the reclassifier"
    assert blocks[0]["bleed"] is True, "caller's blocks must keep bleed for Pass-1 exemption"


def test_backextend_starts() -> None:
    """A speech block's start is its first TRANSCRIBED word, which lags the true onset when the
    DJ talks over a track's outro (Whisper drops the over-music words). backextend_speech_starts
    snaps it back to the diarization VAD onset. Measured on REC-0bfb5676: recovers the owner's 13
    hand-corrected boundaries to ±0.2s. These guard the mechanics that made that work."""
    def blk(t, end, kind="speech"):
        return {"t": t, "end": end, "kind": kind}

    def turn(s, e, spk=0):
        return {"start": s, "end": e, "speaker": spk}

    # 1. basic: first word at 100 inside VAD turn [95,130] -> start snaps back to 95
    b = [blk(100.0, 120.0)]
    backextend_speech_starts(b, [turn(95, 130)], 20.0)
    assert b[0]["t"] == 95.0, b

    # 2. chain across a zero-gap SAME-speaker split (the pyannote 452.03 artifact): the first
    #    word sits in the 2nd piece, but the utterance really began at 95
    b = [blk(105.0, 140.0)]
    backextend_speech_starts(b, [turn(95, 99, 0), turn(99, 130, 0)], 20.0)
    assert b[0]["t"] == 95.0, b

    # 3. a DIFFERENT speaker before the split is a REAL boundary -> never chain past it
    b = [blk(105.0, 140.0)]
    backextend_speech_starts(b, [turn(95, 99, 7), turn(99, 130, 0)], 20.0)
    assert b[0]["t"] == 99.0, b

    # 4. cap: a long merged turn can't drag the start more than max_backextend_s earlier
    b = [blk(100.0, 120.0)]
    backextend_speech_starts(b, [turn(50, 200, 0)], 20.0)
    assert b[0]["t"] == 80.0, b

    # 5. the previous speech block bounds the reach (never overlap an earlier utterance)
    b = [blk(30.0, 96.0), blk(100.0, 130.0)]
    backextend_speech_starts(b, [turn(90, 130, 0)], 20.0)
    assert b[1]["t"] == 96.0, b

    # 6. never moves LATER: a word with no turn covering it is left exactly where it was
    b = [blk(100.0, 120.0)]
    backextend_speech_starts(b, [turn(102, 130, 0)], 20.0)
    assert b[0]["t"] == 100.0, b

    # 7. no turns / disabled cap -> no-op; a music marker is never touched
    b = [blk(100.0, 120.0), blk(50.0, 60.0, "music")]
    backextend_speech_starts(b, [], 20.0)
    backextend_speech_starts(b, [turn(80, 130, 0)], 0.0)
    assert b[0]["t"] == 100.0 and b[1]["t"] == 50.0, b

    # 8. a sub-0.25s nudge is ignored (no churn from VAD jitter)
    b = [blk(100.0, 120.0)]
    backextend_speech_starts(b, [turn(99.9, 130, 0)], 20.0)
    assert b[0]["t"] == 100.0, b

    # 9. an intervening short MUSIC marker bounds the reach (guardrail 2026-07-24): a speech
    #    block may overlap a track's SPAN (talk-over-outro) but its start must never precede the
    #    preceding block's own t, or the persisted `reading` array stops being sorted by time.
    b = [blk(455.0, 470.0, "music"), blk(460.0, 500.0)]
    backextend_speech_starts(b, [turn(450, 500, 0)], 20.0)
    assert b[1]["t"] == 455.0, b   # VAD onset 450 clamped UP to the preceding marker's t=455
    assert b[0]["t"] == 455.0, b   # the music marker itself is untouched


def test_fold_dangling_articles() -> None:
    """REC-fa8b0fc9: the DJ names an act ("…The") then its track cuts in and he finishes
    ("Good Life…") after it, splitting the band name across two blocks. A lone trailing Latin
    article before a track folds forward into the next speech block so the name reads whole."""
    from app.pipeline.reading import _fold_dangling_articles

    def sp(t, e, text, spk=None):
        return {"kind": "speech", "t": t, "end": e, "text": text, "speaker": spk}

    def mu(t, e):
        return {"kind": "music", "t": t, "end": e}

    # the core case: "«The" | [track] | "Good Life»" -> reunited in the second block
    b = [sp(228, 260, "«пустая постель» «The"), mu(262, 418), sp(419, 450, "Good Life» – группа")]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "«пустая постель»", b[0]
    assert b[2]["text"] == "«The Good Life» – группа", b[2]
    # a DIFFERENT speaker after the track (a guest) -> never inherit the host's dangling article
    b = [sp(228, 260, "…the", 1), mu(262, 418), sp(419, 450, "band plays on", 2)]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "…the" and b[2]["text"] == "band plays on", b
    # an indefinite/homograph token ("an") is not in the definite-only set -> untouched
    b = [sp(0, 10, "here is an", 1), mu(11, 20), sp(21, 30, "apple", 1)]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "here is an", b
    # a Cyrillic sentence-ending word is never an article (Latin-only) -> untouched
    b = [sp(0, 10, "послушаем спасибо"), mu(11, 20), sp(21, 30, "Дальше")]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "послушаем спасибо" and b[2]["text"] == "Дальше", b
    # an article NOT followed by a track (ordinary following speech) -> left alone
    b = [sp(0, 10, "here is the"), sp(11, 20, "band")]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "here is the", b
    # a SENTENCE-FINAL article-lookalike is a finished sentence, not a dangling name-start:
    # "die"/"la" are in the closed set, but a trailing "." says the DJ was not cut off (folding
    # would also have eaten the block's own full stop)
    b = [sp(0, 10, "мы слушали Die."), mu(11, 20), sp(21, 30, "Дальше")]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "мы слушали Die." and b[2]["text"] == "Дальше", b
    # reach is bounded: the resumed name must be the FIRST speech after the track run, and within
    # the gap cap — a show-closing "...the" must not land in a sign-off three tracks later
    b = [sp(0, 10, "and now the", 1), mu(11, 400), mu(401, 900), sp(1200, 1260, "спасибо", 1)]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "and now the" and b[3]["text"] == "спасибо", b
    # ...but a normal single track in between still folds (same speaker, within the cap)
    b = [sp(0, 10, "and now the", 1), mu(11, 200), sp(201, 260, "Good Life", 1)]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "and now" and b[2]["text"] == "the Good Life", b
    # a lone-article block is never emptied to nothing
    b = [sp(0, 10, "The"), mu(11, 20), sp(21, 30, "Band")]
    _fold_dangling_articles(b)
    assert b[0]["text"] == "The" and b[2]["text"] == "Band", b


def main() -> None:
    test_build()
    test_build_ident()
    test_build_head_ident()
    test_fold_fragments()
    test_fold_dangling_articles()
    test_backextend_starts()
    test_split_markers()
    test_tracks()
    test_refine_prompt_caps()
    test_set_reading_strips_conf()
    asyncio.run(test_refine())
    asyncio.run(test_lyric_reclassify())
    print("OK  reading unit (blocks · ident-isolation · onset-backextend · markers · refine · "
          "caps-scope · lyric-reclassify · tracks · persist-strip)")


if __name__ == "__main__":
    main()

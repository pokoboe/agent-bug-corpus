"""Offline unit checks for the transcribe FINALIZER — the point where a defect corrupts
stored data irreversibly.

Until 2026-09-03 no suite imported `finalize.py` at all (13% coverage, measured), and the
review of it found exactly the class of defect that implies: it cleared a published
recording's results before checking it had anything to replace them with, it deleted the
moderator's verified host link on every re-run, it paired music markers to track rows by
row order, and a short speaker insert passed silently. These are the guards for that.

No network, no DB: a fake PostgREST client records what would be written.

  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_finalize_unit.py
"""

import sys
from types import SimpleNamespace

from app.pipeline.finalize import (
    _relink_confirmed_hosts,
    finalize_transcribe,
    pair_tracks,
    restrand_gap_splits,
)

checks = 0
FAILURES: list[str] = []


def ok(cond: bool, label: str) -> None:
    global checks
    checks += 1
    if cond:
        print(f"  ok: {label}")
    else:
        FAILURES.append(label)
        print(f"  FAIL: {label}")


# --- a minimal PostgREST double ------------------------------------------------------------
class _Q:
    def __init__(self, store, table, log):
        self.store, self.table, self.log = store, table, log
        self.op = None
        self.payload = None
        self._count = False

    def select(self, *a, **kw):
        self.op = "select"
        self._count = kw.get("count") == "exact"
        return self

    def insert(self, rows):
        self.op, self.payload = "insert", rows
        return self

    def upsert(self, row, **kw):
        self.op, self.payload = "upsert", row
        return self

    def update(self, patch):
        self.op, self.payload = "update", patch
        return self

    def delete(self):
        self.op = "delete"
        return self

    def eq(self, *a):
        return self

    def in_(self, *a):
        return self

    def not_(self):
        return self

    def is_(self, *a):
        return self

    def limit(self, *a):
        return self

    def order(self, *a, **kw):
        return self

    def range(self, *a):
        return self

    def execute(self):
        self.log.append((self.table, self.op, self.payload))
        rows = self.store.get(self.table, [])
        if self.op == "insert":
            # echo the rows back with ids, DELIBERATELY REVERSED — nothing may depend on
            # the order a multi-row INSERT ... RETURNING happens to come back in.
            out = [{**r, "id": f"{self.table}-{i}"} for i, r in enumerate(self.payload)][::-1]
            return type("R", (), {"data": out, "count": len(out)})()
        return type("R", (), {"data": list(rows), "count": len(rows)})()


class _Client:
    def __init__(self, store=None):
        self.store = store or {}
        self.log: list = []

    def table(self, name):
        q = _Q(self.store, name, self.log)
        # `.not_.is_(...)` chains as an attribute, not a call
        q.not_ = q
        return q

    def rpc(self, *a, **kw):
        raise RuntimeError("no host store in this test")  # degrades to None by design


# --- pair_tracks: keyed on the window, never on row order ----------------------------------
print("pair_tracks (a marker must point at ITS OWN track row):")
spans = [
    {"start_sec": 10.0, "end_sec": 200.0, "artist": "Swayzak", "title": "Snowblind"},
    {"start_sec": 210.0, "end_sec": 400.0, "artist": "Mellow", "title": "Airplane"},
]
inserted = [  # returned in the opposite order, as a real INSERT ... RETURNING may
    {"id": "t-2", "start_sec": 210.0, "end_sec": 400.0},
    {"id": "t-1", "start_sec": 10.0, "end_sec": 200.0},
]
paired = pair_tracks(spans, inserted)
ok(paired[0]["track_id"] == "t-1" and paired[1]["track_id"] == "t-2",
   "row order reversed -> each marker still keys to its own track")
ok(all(p["artist"] == s["artist"] for p, s in zip(paired, spans)),
   "the span's own artist/title ride along unchanged")
short = pair_tracks(spans, inserted[:1])
ok(short[0]["track_id"] is None and short[1]["track_id"] == "t-2",
   "a SHORT insert response leaves the unpaired marker explicit (was silently truncated)")

# --- the empty-payload guard ---------------------------------------------------------------
print("\nempty ASR payload:")
c = _Client({"transcripts": [{"id": "x"}]})           # the recording HAS a stored result
try:
    finalize_transcribe(c, "rec-1", {}, {}, {})
    ok(False, "refuses to clear a real result for an empty payload")
except ValueError as exc:
    ok("refusing to clear" in str(exc), "refuses to clear a real result for an empty payload")
ok(not any(op == "delete" for _t, op, _p in c.log), "...and nothing was deleted")

c2 = _Client({})                                       # a first run / speech-free recording
try:
    counts, blocks = finalize_transcribe(c2, "rec-2", {"duration": 0.0}, {}, {})
    ok(counts["segment_count"] == 0, "an empty FIRST run is still allowed (no results to lose)")
except Exception as exc:  # noqa: BLE001
    ok(False, f"an empty FIRST run is still allowed (raised {exc!r})")


# --- the moderator's host link ---------------------------------------------------------------
print("\nmoderator host link across a re-finalize:")
class _Repo:
    def __init__(self):
        self.relinked = []

    def relink_speaker(self, speaker_id, host_id, display_name):
        self.relinked.append((speaker_id, host_id, display_name))


links = [{"label": "SPEAKER_00", "display_name": "A.K. Troitsky", "host_id": "h-1"}]
r = _Repo()
res = _relink_confirmed_hosts(r, links, {"host_id": "h-1"}, "spk-new")
ok(res["restored"] == 1 and r.relinked == [("spk-new", "h-1", "A.K. Troitsky")],
   "voiceprint still names the same host -> the human link is re-applied")

r2 = _Repo()
res2 = _relink_confirmed_hosts(r2, links, {"host_id": "h-OTHER"}, "spk-new")
ok(res2["restored"] == 0 and res2["needs_relink"] == 1 and not r2.relinked,
   "voiceprint names a DIFFERENT host -> reported, never guessed onto the wrong voice")

r3 = _Repo()
res3 = _relink_confirmed_hosts(r3, links, None, None)
ok(res3["restored"] == 0 and res3["needs_relink"] == 1 and not r3.relinked,
   "no match at all -> the moderator is told, not silently un-linked")

ok(_relink_confirmed_hosts(_Repo(), [], {"host_id": "h-1"}, "spk") == {"restored": 0,
                                                                      "needs_relink": 0},
   "a recording with no human link needs nothing")

# --- SPEC-0011 (A10): a word is published where it was spoken -------------------------------
# The fixture is the REAL case, not an invented one. `tooling/probe_strand_origin.py` re-decoded
# 0-480 s of `79f9308a` with the production settings on 2026-09-18 and reproduced the published
# rows to the centisecond, so these numbers are what Whisper actually emits:
#
#   [2] 15.69-37.94  «Еще раз всю почтеннейшую публику приветствуем»
#       CUT: word gap 17.95s at 16.53 -> 34.48   (> whisper_split_gap_s = 5.0)
#
# ONE segment. `_segment_rows` cut it at the gap and the head landed inside Deep Purple — Lazy,
# where the singing cluster owns the voice: the archive published «Еще» as a singer's lyric at
# 15.69 and started the host's sentence mid-phrase at 34.48.
#
# These drive the WHOLE finalizer rather than the pure rule, because the repair has to happen
# before `_assign_speakers` to fix the speaker too — placement is half the behaviour, and a
# check on the pure function alone cannot see it.
print("\nSPEC-0011 restranding (the real 79f9308a case, re-decoded):")

_SONG = {"start_sec": 14.20, "end_sec": 34.00, "title": "Lazy", "artist": "Deep Purple"}


def _strand_rows():
    """The first five rows of the real decode. `utt`/`utt_part` are what `_segment_rows`
    records for a segment it CUT — rows 2 and 3 are the two halves of segment [2]."""
    return [
        {"start": 0.0, "end": 3.42, "text": "В эфире 120 минут классики",
         "confidence": 0.9, "no_speech_prob": 0.077},
        {"start": 11.33, "end": 14.05, "text": "120 минут классики рока",
         "confidence": 0.9, "no_speech_prob": 0.077},
        {"start": 15.69, "end": 16.53, "text": "Еще",
         "confidence": 0.9, "no_speech_prob": 0.077, "utt": "2", "utt_part": 0},
        {"start": 34.48, "end": 37.94, "text": "раз всю почтеннейшую публику приветствуем",
         "confidence": 0.9, "no_speech_prob": 0.077, "utt": "2", "utt_part": 1},
        {"start": 37.94, "end": 40.34, "text": "Один час пять минут и вот небольшие копеечки",
         "confidence": 0.9, "no_speech_prob": 0.077},
    ]


def _run_finalize(segments, *, regions=True, engine="vad", extra_regions=()):
    """Finalize one minute of the real show; return (transcript rows, counts)."""
    # The REGION is the segmenter's (stored: 15.98-34.33 on `79f9308a`) and the TRACK SPAN is
    # Shazam's (14.20-34.00). They are different objects and the geometry between them is the
    # whole discriminator, so the fixture keeps them apart instead of reusing one number.
    spans = [{"start": 15.98, "end": 34.33, "kind": "music"}] if regions else []
    spans += [{"start": a, "end": b, "kind": "music"} for a, b in extra_regions]
    seg = {"engine": engine, "regions": spans, "blocks": [], "islands": []}
    music = {"tracks": [dict(_SONG)] + [{"start_sec": a, "end_sec": b, "title": "B-side",
                                         "artist": "Deep Purple"} for a, b in extra_regions],
             "segmentation": seg}
    turns = [                                   # the singer holds 14.5-33.0, the host the rest
        {"start": 0.0, "end": 14.05, "speaker": 0},
        {"start": 14.50, "end": 33.00, "speaker": 1},
        {"start": 34.48, "end": 40.34, "speaker": 0},
    ]
    client = _Client({})
    counts, _blocks = finalize_transcribe(
        client, "rec-strand",
        {"duration": 480.0, "language": "ru", "segments": segments},
        {"turns": turns, "speaker_count": 2}, music,
    )
    rows = next((p for t, op, p in client.log if t == "transcripts" and op == "insert"), [])
    speakers = next((p for t, op, p in client.log if t == "speakers" and op == "insert"), [])
    return rows, counts, speakers


def _words(rows, key="content"):
    return sum(len((r[key] or "").split()) for r in rows)


rows, counts, speakers = _run_finalize(_strand_rows())
ok(not any(abs(r["start_sec"] - 15.69) < 0.01 for r in rows),
   "the stranded head is no longer published inside the song")
moved = next((r for r in rows if abs(r["start_sec"] - 34.48) < 0.01), None)
ok(moved is not None and moved["content"] == "Еще раз всю почтеннейшую публику приветствуем",
   "the host's sentence is published whole, at the time he spoke it")
ok(moved is not None and moved["start_sec"] == 34.48,
   "...and it keeps its OWN start, not the stranded word's")
# The speaker is the point of doing this before `_assign_speakers`: the singing cluster no
# longer owns any part of the host's sentence. Compared against the UNTOUCHED next row rather
# than against a hardcoded id — same speaker as the sentence that follows, whatever it is.
host_row = next((r for r in rows if abs(r["start_sec"] - 37.94) < 0.01), None)
ok(moved is not None and host_row is not None
   and moved["speaker_id"] == host_row["speaker_id"]
   and moved["segment_type"] == "host_speech",
   "the moved words belong to the HOST, not to the voice that was singing over them")
ok(len(speakers) == 1 and speakers[0]["label"] == "SPEAKER_00",
   "the singing cluster earns no speaker row once it holds none of the host's words")
ok(_words(rows) == _words(_strand_rows(), "text"),
   "the recording's word count is invariant — this rule may only re-anchor")

# A head joined to a successor that opens with an attaching character is ONE word, not two.
# «Секс» + «-шоу в дневное время» is «Секс-шоу…» on the real N176, and the space version
# published a typo. Found by replaying the rule over that show's stored rows, not by a fixture.
hyphen = _strand_rows()
hyphen[2] = {**hyphen[2], "text": "Секс"}
hyphen[3] = {**hyphen[3], "text": "-шоу в дневное время"}
rows_h, _c, _s = _run_finalize(hyphen)
ok(any(r["content"].startswith("Секс-шоу") for r in rows_h),
   "a successor opening with a hyphen is joined without a space")
ok(counts.get("n_restranded") == 1 and counts.get("restranded_words") == 1,
   "the finalizer counts what it moved (1 row, 1 word)")

# --- and every case it must REFUSE ----------------------------------------------------------
# Counter-example 1 (A3): a DJ shouting over a track outro is real speech and belongs where it
# is. It is its own Whisper segment, so it carries no `utt` pairing — the same-segment test is
# the whole difference between a decapitated sentence and an independent interjection.
a3 = _strand_rows()
a3[2] = {k: v for k, v in a3[2].items() if k not in ("utt", "utt_part")}
a3[3] = {k: v for k, v in a3[3].items() if k not in ("utt", "utt_part")}
rows_a3, counts_a3, _s = _run_finalize(a3)
ok(any(abs(r["start_sec"] - 15.69) < 0.01 for r in rows_a3) and counts_a3.get("n_restranded") == 0,
   "A3: an independent utterance over the outro stays where it was spoken")

# ...and the same refusal where it is HARDER: both rows are pieces of cut segments, so both
# carry the fields — they just came from DIFFERENT utterances. Mutation testing put this case
# here: with the fixture above, deleting the `utt` equality test broke no check, because the
# "has a pairing at all" clause was catching it. A guard that is never the one that fires is
# not a guard.
a3b = _strand_rows()
a3b[2] = {**a3b[2], "utt": "2", "utt_part": 0}
a3b[3] = {**a3b[3], "utt": "5", "utt_part": 1}
_r, counts_a3b, _s = _run_finalize(a3b)
ok(counts_a3b.get("n_restranded") == 0,
   "A3: two pieces of DIFFERENT Whisper segments are never joined")

# Counter-example 2: more than a few words is a sentence, not a stranded head. This is
# defect B1's fabricated «История о любви невозможно.» (4 words), which layer B owns —
# moving invented text onto a real sentence would be worse than leaving it.
long_head = _strand_rows()
long_head[2] = {**long_head[2], "text": "История о любви невозможно."}
rows_b1, counts_b1, _s = _run_finalize(long_head)
ok(any(abs(r["start_sec"] - 15.69) < 0.01 for r in rows_b1) and counts_b1.get("n_restranded") == 0,
   "B1: a four-word fragment is not a stranded head and is left for the hallucination filter")

# Counter-example 3: the successor must begin OUTSIDE the music. Two fragments inside the same
# song are a lyric being transcribed, not a sentence that lost its head.
inside = _strand_rows()
inside[3] = {**inside[3], "start": 20.0, "end": 24.0}   # inside 15.98-34.33
rows_in, counts_in, _s = _run_finalize(inside)
ok(counts_in.get("n_restranded") == 0,
   "a successor that is ALSO inside the song is not a sentence to be rejoined")

# THE CASE THE OWNER REPORTED ON 2026-09-20, and the one this check used to get backwards.
# It asserted that a successor BEGINNING inside the song must never be rejoined. That is false
# and it cost a real repair: the region's end is the segmenter's estimate of where the song
# stops, and it overshoots. On the re-processed N175 the title «Just You and Me Dancing» was
# torn in half by the song it names — «Just» stranded at 1110.77 (region 1111.05-1182.74) and
# «You and Me Dancing…» resuming at 1182.63, i.e. 0.11 s BEFORE the region closes. Four of the
# five real successors on that show have this shape. What matters is how much of the successor
# is music (0.011 here), not which side of an estimated edge its first instant falls on.
tail_clip = _strand_rows()                      # resumes 1 s before the song's region closes
tail_clip[3] = {**tail_clip[3], "start": 33.00, "end": 40.00}
rows_tc, counts_tc, _s = _run_finalize(tail_clip)
ok(counts_tc.get("n_restranded") == 1,
   "a successor that merely clips the song's tail IS the sentence resuming, and is rejoined")
ok(any(r["content"].startswith("Еще раз") for r in rows_tc),
   "...and it is the whole sentence that gets published")

mostly_in = _strand_rows()                      # begins in the gap, then spends itself in the
mostly_in[3] = {**mostly_in[3], "start": 39.50, "end": 55.00}   # NEXT song: a lyric, not a head
_r, counts_mi, _s = _run_finalize(mostly_in, extra_regions=((40.0, 60.0),))
ok(counts_mi.get("n_restranded") == 0,
   "a successor that spends itself inside the next song is a lyric, not a decapitated sentence")
# Measured on the real show: the successors of genuine strandings lie 0.000-0.137 inside music,
# a row that IS the song lies 1.000 inside. This is the quantity the rule turns on.

# Counter-example 4: the pieces must be adjacent within their segment. A gap in `utt_part`
# means something between them was dropped (the hallucination filter runs first), and rejoining
# across a deletion would glue text that was never adjacent.
gapped = _strand_rows()
gapped[3] = {**gapped[3], "utt_part": 2}
rows_gap, counts_gap, _s = _run_finalize(gapped)
ok(counts_gap.get("n_restranded") == 0, "non-adjacent pieces of one segment are never rejoined")

# Counter-example 5: no regions, no rule. The engine gate matters because under
# `segmentation_engine=structure` a host talking over a bed routinely falls inside a "music"
# region, so "inside music" would not mean what this rule needs it to mean.
_r, counts_noreg, _s = _run_finalize(_strand_rows(), regions=False)
ok(counts_noreg.get("n_restranded") == 0
   and counts_noreg.get("restrand_skipped") == "no-music-regions",
   "a run with no music regions does not guess — and says why")
_r, counts_eng, _s = _run_finalize(_strand_rows(), engine="structure")
ok(counts_eng.get("n_restranded") == 0 and counts_eng.get("restrand_skipped") == "engine-not-vad",
   "a non-VAD segmentation does not drive this rule — and says why")

# Counter-example 6: an ordinary PAUSE. The host stops for six seconds mid-sentence with no
# music anywhere near — the gap split fired, but the head is exactly where it was spoken, so
# there is nothing to repair. Without the "inside music" test this rule would start rewriting
# every long pause in the archive into a single row.
pause = _strand_rows()
pause[2] = {**pause[2], "start": 5.0, "end": 5.84}      # outside the 14.20-34.00 region
pause[3] = {**pause[3], "start": 11.0, "end": 14.00}
rows_p, counts_p, _s = _run_finalize(pause)
ok(counts_p.get("n_restranded") == 0,
   "a plain pause outside the music is not a stranding — the split stands")

# Counter-example 7: the head must PRECEDE its successor. Nothing in the pipeline produces an
# out-of-order pair today (the merge sorts by start), but "prepend" is meaningless otherwise
# and a rule that silently reorders a reader's sentence would be invisible in review.
# Every OTHER condition is satisfied here — the head is inside the song, the successor starts
# outside it and is short — and only the order is wrong, which is what makes this the case that
# pins the clause rather than one the music tests would have caught anyway.
swapped = _strand_rows()
swapped[3] = {**swapped[3], "start": 5.00, "end": 8.00}                     # EARLIER in time
_r, counts_sw, _s = _run_finalize(swapped)
ok(counts_sw.get("n_restranded") == 0, "a pair that is not in time order is never merged")

# Counter-example 8 — WHAT SEPARATES A STRANDED HEAD FROM A LYRIC, and the two answers this
# repository tried before the right one. /code-review was right that "the head is inside a music
# region" admits more than strandings: the regions are the COMPLEMENT of the talk runs over
# `segmentation_min_talk_s = 12.0`, and this rule REMOVES a row, so being wrong deletes real
# speech from where it was spoken. The first remedy — the head must straddle the region's leading
# edge — fitted five samples and then refused four real repairs on the very next show, because a
# stranded head can land 138 s inside a song. The rows that looked like lyrics were tagged
# `sung_lyrics` BECAUSE they were mis-placed: «Афро» + «-кубинская группа…» is the host.
#
# What actually separates them was measured, not reasoned: a stranded head is ALONE in its song
# (all fourteen of them, across both hand-split shows), while a genuinely transcribed song is a
# crowd (seventeen rows in Zoopark on N176). Nothing lies between one and seventeen.
deep = _strand_rows()                           # «Афро»: 9 s into the song, and still the host
deep[2] = {**deep[2], "start": 25.00, "end": 25.82, "text": "Афро"}
_r, counts_deep, _s = _run_finalize(deep)
ok(counts_deep.get("n_restranded") == 1,
   "a head deep inside a song it is ALONE in is a stranding, not a lyric")

# ...and the crowd. A song whose lyrics Whisper transcribed holds many rows; a head among them
# is one of them. This is the case the rule must refuse, and the only one the archive shows.
crowd = _strand_rows()
crowd[2] = {**crowd[2], "start": 25.00, "end": 25.82, "text": "Всегда"}
# The rest of the sung lines, EARLIER in the same song — the list stays in time order and the
# head keeps its successor next to it, so this fixture tests the crowd and nothing else.
crowd[2:2] = [{"start": 17.00, "end": 20.00, "text": "Тут слова, тут придуманные слова",
               "confidence": 0.9, "no_speech_prob": 0.077},
              {"start": 21.00, "end": 24.00, "text": "тут или не тут",
               "confidence": 0.9, "no_speech_prob": 0.077}]
_r, counts_crowd, _s = _run_finalize(crowd)
ok(counts_crowd.get("n_restranded") == 0,
   "a head in a song that is being SUNG through is a lyric, and stays in the song")
ok(counts_crowd.get("restrand_near_miss") == 1,
   "...and that refusal is counted, so 'nothing to repair' and 'this show sings' differ")

# A malformed pairing must REFUSE, not raise. `utt_part` arrives through JSON from a stage row a
# retro tool may also have written, and an exception here lands after `clear_results` has already
# emptied the recording — the finalizer's worst failure mode, and the one its own guards exist
# for. (Found by mutation testing: the isinstance clause was pinned by nothing.)
malformed = _strand_rows()
malformed[2] = {**malformed[2], "utt_part": "0"}
malformed[3] = {**malformed[3], "utt_part": "1"}
try:
    _r, counts_mal, _s = _run_finalize(malformed)
    ok(counts_mal.get("n_restranded") == 0, "a non-integer `utt_part` is refused, not obeyed")
except Exception as exc:  # noqa: BLE001 — the point of the check
    ok(False, f"a non-integer `utt_part` raised inside the finalizer: {exc!r}")

# `bool` IS an `int` in Python, and `False + 1 == 1 == True`, so a JSON `utt_part: true` would
# sail through a plain isinstance check and look adjacent. (/code-review round 2.)
boolish = _strand_rows()
boolish[2] = {**boolish[2], "utt_part": False}
boolish[3] = {**boolish[3], "utt_part": True}
_r, counts_bool, _s = _run_finalize(boolish)
ok(counts_bool.get("n_restranded") == 0, "a boolean `utt_part` is not an ordinal")

# A run that repaired its one stranding and met no crowded song reports no near-miss at all —
# the counter has to be able to read zero as well as one.
ok(counts.get("restrand_near_miss") == 0,
   "a run with nothing ambiguous in it reports no near-miss")

# Every reason for standing down is its own string, INCLUDING the two settings that switch the
# rule off — collapsing those onto one word is the ambiguity the 2026-09-16 review removed from
# `not_measured`, and an operator has to know which knob is at zero. Driven through the pure
# function because `finalize_transcribe` reads the real settings.
ok(counts_noreg.get("restrand_skipped") == "no-music-regions"
   and _run_finalize(_strand_rows(), engine="structure")[1]["restrand_skipped"] == "engine-not-vad",
   "each reason for standing down is its own string")

_MUSIC = {"segmentation": {"engine": "vad", "blocks": [], "islands": [],
                           "regions": [{"start": 15.98, "end": 34.33, "kind": "music"}]}}
_S = dict(asr_strand_in_music_frac=0.25, asr_strand_max_words=3)
_off_frac = restrand_gap_splits(_strand_rows(), _MUSIC,
                                SimpleNamespace(**{**_S, "asr_strand_in_music_frac": 0.0}))[1]
_off_over = restrand_gap_splits(_strand_rows(), _MUSIC,
                                SimpleNamespace(**{**_S, "asr_strand_in_music_frac": 1.4}))[1]
_off_words = restrand_gap_splits(_strand_rows(), _MUSIC,
                                 SimpleNamespace(**{**_S, "asr_strand_max_words": 0}))[1]
ok(_off_frac["skipped"] == "in-music-frac-disabled"
   and _off_words["skipped"] == "max-words-disabled",
   "...and every setting that disables the rule names itself apart")
ok(_off_over["skipped"] == "in-music-frac-disabled",
   "...a fraction outside (0, 1] REFUSES instead of quietly meaning something")
ok(_off_frac["n_restranded"] == 0 and _off_over["n_restranded"] == 0
   and _off_words["n_restranded"] == 0,
   "...a threshold meaning 'do not look' never means 'move everything'")

# A malformed segmentation payload REPORTS rather than raises. The rule made this the first
# reader of `data.segmentation` in the finalizer, and the finalizer's first act is
# `clear_results` — a raise here would leave a published recording with nothing at all.
bad_seg = _Client({})
try:
    counts_bad, _b = finalize_transcribe(
        bad_seg, "rec-badseg",
        {"duration": 480.0, "language": "ru", "segments": _strand_rows()},
        {"turns": [{"start": 0.0, "end": 40.0, "speaker": 0}], "speaker_count": 1},
        {"tracks": [dict(_SONG)],
         "segmentation": {"engine": "vad", "blocks": [], "islands": [],
                          "regions": [{"start": "oops"}]}},
    )
    ok(counts_bad.get("restrand_skipped") == "malformed-regions",
       "a malformed regions payload stands the rule down instead of emptying the recording")
    ok(any(t == "transcripts" and op == "insert" for t, op, _p in bad_seg.log),
       "...and the transcript is still written")
except Exception as exc:  # noqa: BLE001 — the point of the check
    ok(False, f"a malformed regions payload raised after clear_results: {exc!r}")
    ok(False, "...and the transcript is still written")

# Counter-example 12: a real lyric line inside a song, with no same-segment successor, is the
# song. It must survive untouched — this is defect C2's territory, and a rule that moved it
# would publish a singer's words as the host's.
lyric = _strand_rows()
lyric[2] = {**{k: v for k, v in lyric[2].items() if k not in ("utt", "utt_part")},
            "text": "Тара рам тара рам"}
rows_lyr, counts_lyr, _s = _run_finalize(lyric)
ok(counts_lyr.get("n_restranded") == 0
   and any(r["content"] == "Тара рам тара рам" for r in rows_lyr),
   "C2: sung lyrics inside the song stay inside the song")

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print(f"verify_finalize_unit: OK ({checks} checks)")

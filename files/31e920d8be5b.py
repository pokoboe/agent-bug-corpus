"""SPEC-0020 step 2a — checks on the corpus's STORED rows (no GPU, needs the stack).

The acceptance of step 2a is the e2e scorecard (`e2e_corpus.py`). These are its regression
guards, and two of the three run on real data rather than on cases written for the code:

  T1  `is_decoder_loop` over every host row of the seven corpus shows flags EXACTLY the two
      loops the scorecard found (N540 0 s «Экс-экс-…», rock120 4005 s «…термин термин…») and
      nothing else. "A filter may only remove what it recognises": any other hit is a real
      sentence this rule would delete, and is printed for a human to read.
  T2  `talk_spans` on each hand-split show's stored segmentation + diarization reproduces the
      Phase 1 measurement it was built from: onsets within a median 0.5 s of the owner's
      marks on N175, N176 and N236 (N540's split is untrusted at its edges — F1-7).
  T3  `decode_talk_spans` replacement, with a stub decoder (the merge logic, not the model):
      rows inside a span are replaced, rows in the music are kept, a failed span keeps its
      rows, and a loop row is withheld.

    $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_timeline_unit.py [--live]

Without `--live` only T3 runs (pure, in preflight); `--live` adds T1, T2 and T4 on the corpus.
"""

import io
import json
import os
import statistics
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):  # pragma: no cover
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "worker"))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tooling"))

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}" + (f" — {detail}" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def t1_loops(c, shows, s) -> None:
    from app.pipeline.stages.asr import is_decoder_loop
    from e2e_corpus import _all

    print("T1 decoder loops on the corpus's host rows")
    # The two loops as the v1 pipeline published them (`runs/baseline-1.json`, X5). Literal on
    # purpose: once v2 has re-processed the corpus they are no longer in the database — which is
    # the point — so the rule is held to the texts that exist only in the record.
    for txt in ("Экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-экс-",
                "слушаю слушай ну нравится хорошо еще раз доброй ночи лев термин термин термин "
                "термин термин термин"):
        check(f"the published loop «{txt[:28]}…» is caught",
              is_decoder_loop(txt, int(s.timeline_loop_min)))
    hits = []
    for sh in shows:
        rows = _all(lambda sh=sh: c.table("transcripts").select("start_sec, content, segment_type")
                    .eq("recording_id", sh["recording_id"]).order("start_sec"))
        for r in rows:
            if r.get("segment_type") == "host_speech" and is_decoder_loop(
                    r.get("content") or "", int(s.timeline_loop_min)):
                hits.append((sh["key"], round(float(r["start_sec"])), (r["content"] or "")[:70]))
    known = {("fmd540", 0), ("rock120", 4005)}
    found = {(k, t) for k, t, _ in hits}
    for k, t, txt in hits:
        print(f"      {k:<10} {t:6}s  {txt}")
    check("no host row in the database trips the rule except a known loop "
          "(any other would be a deleted sentence)", found <= known, str(sorted(found - known)))


def t2_onsets(c, shows, s) -> None:
    from app.pipeline.stages.asr import talk_spans
    from e2e_corpus import _stage_data, fetch, truth_for

    print("T2 talk-span onsets against the owner's marks")
    for sh in shows:
        if sh["key"] not in ("fmd175", "fmd176", "fmd236"):
            continue
        d = fetch(c, sh["recording_id"])
        rows = c.table("pipeline_stages").select("name, data").eq("job_id", d["job"]["id"]) \
            .in_("name", ["diarization", "music_recognition"]).execute().data
        by = {r["name"]: r["data"] or {} for r in rows}
        dur = float(d["recording"]["duration_sec"])
        spans = talk_spans(by.get("music_recognition"), (by.get("diarization") or {})
                           .get("turns") or [], dur, s)
        truth = truth_for(sh, dur)["events"]
        order = sorted(truth, key=lambda e: float(e["start"]))
        onsets = [float(e["start"]) for i, e in enumerate(order) if e["kind"] == "speech"
                  and float(e["end"]) - float(e["start"]) >= 2.0
                  and (i == 0 or order[i - 1]["kind"] == "music")]
        errs = [min(abs(sp["start"] - t) for sp in spans) for t in onsets if spans]
        med = statistics.median(errs) if errs else None
        _ = _stage_data  # the same source the scorecard reads
        check(f"{sh['key']}: {len(spans)} spans, onset median {med:.2f} s ≤ 0.5 s",
              med is not None and med <= 0.5, f"errors {sorted(round(e, 2) for e in errs)}")


def t4_no_host(c, shows, s) -> None:
    """Step 2b on the stored rows: which host rows the rule would take, and was any of them
    real talk by the owner's hand split? Loss beats invention only where there IS a loss to
    weigh; a rule that takes a single true host row on these shows is wrong."""
    from app.pipeline.stages.asr import deep_music_ranges
    from e2e_corpus import _all, _ov, fetch, truth_for

    print("T4 step 2b — host rows deep inside a song, against the owner's labels")
    for sh in shows:
        d = fetch(c, sh["recording_id"])
        rows = c.table("pipeline_stages").select("name, data").eq("job_id", d["job"]["id"]) \
            .in_("name", ["diarization", "music_recognition"]).execute().data
        by = {r["name"]: r["data"] or {} for r in rows}
        dur = float(d["recording"]["duration_sec"])
        ranges = deep_music_ranges(by.get("music_recognition") or {},
                                   (by.get("diarization") or {}).get("turns") or [], dur, s)
        host = [x for x in _all(lambda sh=sh: c.table("transcripts")
                                .select("start_sec, end_sec, content, segment_type")
                                .eq("recording_id", sh["recording_id"]))
                if x.get("segment_type") == "host_speech"]
        taken = [x for x in host
                 if sum(_ov(float(x["start_sec"]), float(x["end_sec"]), r0, r1)
                        for r0, r1 in ranges)
                 > 0.5 * max(1e-6, float(x["end_sec"]) - float(x["start_sec"]))]
        tr = truth_for(sh, dur)
        speech = [(float(e["start"]), float(e["end"])) for e in (tr["events"] or [])
                  if e["kind"] == "speech"]
        win = tr["window"]
        lost = [x for x in taken if float(x["start_sec"]) < win[1] and sum(
            _ov(float(x["start_sec"]), float(x["end_sec"]), a, b) for a, b in speech)
            > 0.5 * max(1e-6, float(x["end_sec"]) - float(x["start_sec"]))]
        print(f"      {sh['key']:<10} host rows {len(host):4}  taken {len(taken):3}  "
              f"of them real talk by the truth {len(lost)}")
        for x in lost[:3]:
            print(f"         LOST {float(x['start_sec']):7.1f}s {(x['content'] or '')[:60]}")
        if tr["events"] is not None:
            check(f"{sh['key']}: no real host talk is taken", not lost, str(len(lost)))
        if (sh.get("facts") or {}).get("all") == "music":
            # On v1 rows the rule takes most of the singer's "host" rows; on rows a v2 run
            # already published, few are left to take — either way, few may remain.
            check(f"{sh['key']}: a music-only show keeps few 'host' rows outside the rule",
                  len(taken) >= 0.8 * max(1, len(host)) or len(host) - len(taken) <= 10,
                  f"{len(taken)}/{len(host)}")


def t3_merge(s) -> None:
    from app.pipeline.stages import asr

    print("T3 replacement logic (stub decoder)")

    class _W:
        def __init__(self, word, start, end):
            self.word, self.start, self.end = word, start, end

    class _Seg:
        def __init__(self, words):
            self.words = words
            self.text = "".join(w.word for w in words)
            self.start, self.end = words[0].start, words[-1].end
            self.avg_logprob, self.no_speech_prob = -0.2, 0.0

    class _Model:
        fail_at: float | None = None
        foreign = False  # True: decode something unrelated — the control must refuse it

        def transcribe(self, clip, **_kw):
            n = len(clip) / 16000
            if self.fail_at is not None and abs(n - self.fail_at) < 0.6:
                raise RuntimeError("decode failed")
            if self.foreign:
                return [_Seg([_W(" редактор", 0.5, 1.0), _W(" субтитров", 1.1, 1.5)])], None
            # A real decode puts each word where it was SAID, whatever the clip's start; the
            # stub must too, or a clip that starts earlier (it now reaches back to the rows it
            # touches) moves the words. Span 1 is the clip 0-20 s; every other clip ends at 60.
            if abs(n - 20.0) < 0.05:
                base, at = 0.0, [(" потерянное", 0.5), (" старое", 1.5), (" начало", 2.5)]
            else:
                base = 60.0 - n
                at = [(" потерянное", 39.8), (" старый", 45.2), (" конец", 46.0)]
            return [_Seg([_W(w, t - base, t - base + 0.4) for w, t in at])], None

    model = _Model()
    saved = asr._get_model
    asr._get_model = lambda: model
    try:
        import numpy as np

        samples = np.zeros(60 * 16000, dtype=np.float32)
        music = {"segmentation": {"engine": "vad", "regions": [{"start": 20.0, "end": 40.0}]}}
        asr_data = {"segments": [
            {"start": 2.0, "end": 5.0, "text": "старое начало"},
            {"start": 25.0, "end": 28.0, "text": "песня поётся"},
            {"start": 45.0, "end": 47.0, "text": "старый конец"},
            {"start": 50.0, "end": 52.0, "text": "экс экс экс экс экс экс экс"},
        ]}
        info = asr.decode_talk_spans(samples, asr_data, music, {"turns": []}, s, "ru")
        texts = [r["text"] for r in info["segments"]]
        check("two talk spans decoded", info["n_spans"] == 2 and info["n_decoded"] == 2,
              str(info))
        check("rows inside a span are replaced by the span decode",
              "старое начало" not in texts and "потерянное старое начало" in texts, str(texts))
        check("a row in the music is kept", "песня поётся" in texts, str(texts))
        check("decoded rows are at absolute time",
              any(abs(float(r["start"]) - 40.2) < 0.6 for r in info["segments"]),
              str([r["start"] for r in info["segments"]]))
        model.fail_at = 20.3
        info2 = asr.decode_talk_spans(samples, asr_data, music, {"turns": []}, s, "ru")
        texts2 = [r["text"] for r in info2["segments"]]
        check("a failed span keeps its original rows", "старое начало" in texts2, str(texts2))
        model.fail_at = None
        model.foreign = True
        info4 = asr.decode_talk_spans(samples, asr_data, music, {"turns": []}, s, "ru")
        texts4 = [r["text"] for r in info4["segments"]]
        check("a decode that cannot reproduce the known text is refused (the credit-line case)",
              info4["rejected_control"] == 2 and "старое начало" in texts4
              and not any("субтитр" in t for t in texts4), str(info4))
        model.foreign = False
        # A span decode that agrees with the span AS A WHOLE (so the span-level control passes)
        # and silently loses one row — rock120: the first 26 s of a 262-s span fell to the
        # no-speech filter and 26 of 262 still cleared 0.6. The lost row must be KEPT.
        two = {"segments": [
            {"start": 2.0, "end": 5.0, "text": "старое начало"},
            {"start": 12.0, "end": 16.0, "text": "потерял"},
        ]}
        info5 = asr.decode_talk_spans(samples, two, music, {"turns": []}, s, "ru")
        texts5 = [r["text"] for r in info5["segments"]]
        check("a row the span decode did not reproduce is kept, not lost",
              "потерял" in texts5 and "старое начало" not in texts5
              and info5["rows_kept"] == 1, str(info5))
        # A row that only TOUCHES the span (it starts over the outgoing track) and that the span
        # decode repeats must not survive beside it: N175's «Тоже жестокая песня… тоже жестокая
        # песня…». One the span decode does not repeat (a lyric) stays.
        edge = {"segments": [
            {"start": 37.0, "end": 40.6, "text": "потерянное старый"},   # 3.0 s outside, 0.6 in
            {"start": 30.0, "end": 39.9, "text": "песня поётся дальше"},  # in the music only
            {"start": 45.0, "end": 47.0, "text": "старый конец"},
        ]}
        info6 = asr.decode_talk_spans(samples, edge, music, {"turns": []}, s, "ru")
        texts6 = [r["text"] for r in info6["segments"]]
        check("a touching row the span decode repeats is removed (no seam duplicate)",
              "потерянное старый" not in texts6
              and sum(t.count("старый конец") for t in texts6) == 1, str(texts6))
        check("a music row the window does not touch stays", "песня поётся дальше" in texts6,
              str(texts6))
        # A stranded head (SPEC-0011): Whisper put the utterance's first word seconds early,
        # inside the song, as its own row; its successor lies in the span. Once the span decode
        # replaces the successor the head has no sibling to be re-anchored to — it must be
        # judged with it (N176 «Афро.» at 350.6 s under v2).
        strand = {"segments": [
            {"start": 25.0, "end": 26.0, "text": "потерянное", "utt": "9", "utt_part": 0},
            {"start": 41.0, "end": 47.0, "text": "старый конец", "utt": "9", "utt_part": 1},
        ]}
        info7 = asr.decode_talk_spans(samples, strand, music, {"turns": []}, s, "ru")
        texts7 = [(r["start"], r["text"]) for r in info7["segments"]]
        check("a stranded head whose utterance the span decode repeats is not left in the song",
              not any(float(st_) < 30.0 and t == "потерянное" for st_, t in texts7),
              str(texts7))
        # A 4-s jingle between two talk spans: span 2's onset may not reach back into span 1,
        # or both decodes publish the overlap (/code-review, 2026-10-04).
        jingle = {"segmentation": {"engine": "vad", "regions": [{"start": 20.0, "end": 24.0}]}}
        host = [{"start": 2.0, "end": 19.5, "speaker": 0},
                {"start": 16.0, "end": 40.0, "speaker": 0}]
        sp = asr.talk_spans(jingle, host, 60.0, s)
        check("a jingle shorter than the lead cannot make two talk spans overlap",
              len(sp) == 2 and sp[1]["start"] >= 20.0 and sp[1]["start"] >= sp[0]["end"],
              str(sp))
        # The A11 guard's input: where a span's decode heard nothing between the onset and its
        # first word, that interval is reported empty (v2 had set the list to [] — /code-review).
        late = {"segmentation": {"engine": "vad", "regions": [{"start": 20.0, "end": 35.0}]}}
        info8 = asr.decode_talk_spans(samples, {"segments": []}, late, {"turns": []}, s, "ru")
        check("a span whose decode starts late reports its silent head as empty",
              any(e[0] == 35.0 and e[1] > 35.4 for e in info8["empty"]), str(info8["empty"]))
        # The reverse: a LATER part of an utterance whose head touches an earlier span must not
        # be pulled into that span (N175 1182 s: «Just» stranded at 1110.77 dragged the real
        # sentence at 1182.63 into the first span, where identical words got it deleted).
        rev = {"segments": [
            {"start": 18.5, "end": 19.0, "text": "потерянное", "utt": "7", "utt_part": 0},
            # Says what span 1 says (the host repeats the title after the song), and what the
            # span-2 stub decode does NOT say — so only the old, wrong pull can delete it.
            {"start": 41.0, "end": 44.0, "text": "старое начало", "utt": "7", "utt_part": 1},
        ]}
        info9 = asr.decode_talk_spans(samples, rev, music, {"turns": []}, s, "ru")
        texts9 = [(float(r["start"]), r["text"]) for r in info9["segments"]]
        check("a later part of an utterance is never pulled back into an earlier span",
              any(st_ == 41.0 and t == "старое начало" for st_, t in texts9), str(texts9))
        loop = {"segments": [{"start": 50.0, "end": 52.0, "text": "экс экс экс экс экс экс экс"}]}
        music_all = {"segmentation": {"engine": "vad", "regions": [{"start": 0.0, "end": 60.0}]}}
        info3 = asr.decode_talk_spans(samples, loop, music_all, {"turns": []}, s, "ru")
        check("a loop row is withheld even outside any span", info3["loops_dropped"] == 1
              and not info3["segments"], str(info3))
    finally:
        asr._get_model = saved


def main() -> int:
    from app.core.config import get_settings
    from app.core.supabase import get_service_client

    s = get_settings()
    # Offline by default — T3 is pure (stub decoder) and runs in preflight, which has no stack.
    # T1, T2 and T4 read the corpus's stored rows and run with `--live` (/code-review: the
    # guards the spec names were in no gate at all).
    t3_merge(s)
    if "--live" in sys.argv:
        with io.open(os.path.join(_ROOT, "tests", "corpus", "corpus.json"),
                     encoding="utf-8") as f:
            shows = json.load(f)["shows"]
        c = get_service_client()
        t1_loops(c, shows, s)
        t2_onsets(c, shows, s)
        t4_no_host(c, shows, s)
    else:
        print("(T1, T2, T4 read the corpus from the live stack — run with --live)")
    print("\nOK" if not FAILURES else f"\nFAILED: {FAILURES}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())

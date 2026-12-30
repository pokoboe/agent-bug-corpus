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


def t5_track_edges_offline() -> None:
    from app.pipeline.tracks import timeline_track_edges
    from app.pipeline.types import MusicRegion

    print("T5 step 2c-1 — track edges from the timeline (pure)")
    tracks = [{"start_sec": 50.3, "end_sec": 120.0, "title": "a"},   # head pushed +10 s (F5)
              {"start_sec": 120.0, "end_sec": 205.0, "title": "b"},  # second song, same region
              {"start_sec": 300.0, "end_sec": 420.0, "title": "c"}]  # outside every region
    out = timeline_track_edges(tracks, [MusicRegion(40.1, 205.8)], [204.9, 230.0])
    check("the first track in a region starts at the region start", out[0]["start_sec"] == 40.1,
          str(out[0]))
    check("an edge between two songs inside a region is not moved",
          out[0]["end_sec"] == 120.0 and out[1]["start_sec"] == 120.0, str(out[:2]))
    check("the last track ends at the next talk span's voice onset", out[1]["end_sec"] == 204.9,
          str(out[1]))
    check("a track outside every region keeps its span",
          out[2]["start_sec"] == 300.0 and out[2]["end_sec"] == 420.0, str(out[2]))
    # A track starting a beat BEFORE its region and running into it belongs to that region
    # (the first cut keyed on the start, so it fell in no region and got no edge at all).
    early = [{"start_sec": 37.0, "end_sec": 180.0, "title": "a"}]
    out2 = timeline_track_edges(early, [MusicRegion(40.1, 205.8)], [204.9])
    check("a track entering its region from before is that region's track",
          out2[0]["start_sec"] == 40.1 and out2[0]["end_sec"] == 204.9, str(out2))
    try:
        timeline_track_edges(tracks, [(40.1, 205.8)], [204.9])
        typed = False
    except TypeError:
        typed = True
    check("bare (start, end) tuples are refused — regions are MusicRegion", typed)


def t7_artist_match() -> None:
    """The scorecard's artist match: the catalog's spellings are one act, real neighbours not —
    a looser T2 would hide phantom tracks (/code-review, 2026-10-06)."""
    from e2e_corpus import _norm, artist_fits

    print("T7 scorecard artist matching")
    same = [("Pert Nikl & Lakomé Barky", "Petr Nikl & Lakome Barky"), ("RinneRadio", "Rinne Radio"),
            ("Satanicpornocultshop", "Satanic Porn Cultshop")]
    apart = [("Moloko", "Molotov"), ("The Stooges", "The Strokes"), ("Sand", "Sun"),
             ("Jah levi & The Higher Reasoning", "Girlfrendo"), ("Sterac", "Pierre Bastien"),
             ("Ladytron", "Lady Gaga"), ("Kraftwerk", "Krafty Kuts")]
    for a, b in same:
        check(f"«{a}» is «{b}»", artist_fits(a, [_norm(b)]))
    for a, b in apart:
        check(f"«{a}» is NOT «{b}»", not artist_fits(a, [_norm(b)]))


def t6_track_edges_live(c, shows, s) -> None:
    """2c-1 on the stored rows: the edge rule must reproduce the simulation it was built on —
    first-track start error p90 well under the published one on the three trusted splits."""
    from app.pipeline.stages.asr import timeline_for
    from app.pipeline.tracks import timeline_track_edges
    from e2e_corpus import fetch, truth_for

    print("T6 step 2c-1 — first-track starts against the owner's marks")
    for sh in shows:
        if sh["key"] not in ("fmd175", "fmd176", "fmd236"):
            continue
        d = fetch(c, sh["recording_id"])
        rows = c.table("pipeline_stages").select("name, data").eq("job_id", d["job"]["id"]) \
            .in_("name", ["diarization", "music_recognition"]).execute().data
        by = {r["name"]: r["data"] or {} for r in rows}
        dur = float(d["recording"]["duration_sec"])
        edges, _no_host = timeline_for(by["music_recognition"],
                                       by["diarization"].get("turns") or [], dur, s)
        regions = [(r.start, r.end) for r in edges.regions]
        new = timeline_track_edges(d["tracks"], edges.regions, edges.talk_onsets)
        songs = [e for e in truth_for(sh, dur)["events"] if e["kind"] == "music"]

        def p90(tracks):
            errs = []
            for e in songs:
                a, b = float(e["start"]), float(e["end"])
                r = max(regions, key=lambda x: min(b, x[1]) - max(a, x[0]))
                if abs(r[0] - a) < 20:
                    t = max(tracks, key=lambda x: min(b, float(x["end_sec"]))
                            - max(a, float(x["start_sec"])))
                    errs.append(abs(float(t["start_sec"]) - a))
            errs.sort()
            return errs[int(0.9 * (len(errs) - 1))] if errs else 0.0
        before, after = p90(d["tracks"]), p90(new)
        print(f"      {sh['key']}: start p90 {before:.2f} s -> {after:.2f} s")
        check(f"{sh['key']}: the timeline edges are no worse at the start than what is published",
              after <= before + 0.05 and after <= 2.5, f"{before:.2f} -> {after:.2f}")


def t8_arbiter_live(c, shows, s) -> None:
    """The arbiter on the case that made it: N236 1517.6-1549.1 s, where the main decode held a
    17-s fluent invention and the control refused the true span decode. Real audio, real
    oracle (GPU, ~1 min): only that one talk span is decoded."""
    from app.core.supabase import download_to_tempfile
    from app.pipeline.stages import asr
    from e2e_corpus import fetch
    from faster_whisper.audio import decode_audio

    print("T8 the arbiter on N236 1517 s (real decode)")
    sh = next(x for x in shows if x["key"] == "fmd236")
    d = fetch(c, sh["recording_id"])
    rows = c.table("pipeline_stages").select("name, data").eq("job_id", d["job"]["id"]) \
        .in_("name", ["diarization"]).execute().data
    turns = (rows[0]["data"] or {}).get("turns") or []
    src = d["job"]["payload"]["source"]
    samples = decode_audio(download_to_tempfile(c, src["bucket"], src["path"]), sampling_rate=16000)
    dur = len(samples) / 16000
    # One talk span only: the music regions on either side of it, as the segmenter drew them.
    music = {"segmentation": {"engine": "vad", "regions": [
        {"start": 0.0, "end": 1517.6}, {"start": 1549.1, "end": dur}]}}
    main = {"segments": [
        {"start": 1525.2, "end": 1542.5,
         "text": "Передвиньте этих людей, у них тоже есть расписание."},
        {"start": 1542.6, "end": 1546.0, "text": "В исполнении группы Телек"},
        {"start": 1546.0, "end": 1547.5, "text": "Вот с него послушаем песенку"},
        {"start": 1547.5, "end": 1548.8, "text": "Тутана Кураип"}]}
    info = asr.decode_talk_spans(samples, main, music, {"turns": turns}, s, "ru")
    text = " ".join(r["text"] for r in info["segments"])
    print(f"      arbitrated {info['arbitrated']}, invented rows dropped "
          f"{info['invented_dropped']}, refused {info['rejected_control']}")
    print(f"      published: {text[:160]}")
    check("the true text reaches the archive", "quasimodo" in text.lower(), text[:120])
    check("the invention does not", "передвиньте этих людей" not in text.lower(), text[:120])
    check("the real tail the main decode had is kept", "телек" in text.lower(), text[:120])


def t9_contested_offline() -> None:
    """2c-2's two pure rules on the windows the corpus actually produced."""
    from app.pipeline.tracks import contested_blocks, settle_block
    from app.pipeline.types import SongBlock, WindowMatch

    print("T9 step 2c-2 — contested blocks and the dense majority (pure)")

    def wm(t, artist, title="x"):
        return WindowMatch(start=t, end=t + 20, title=title, artist=artist, album=None,
                           isrc=None, raw=None)

    prod = [wm(1857, "Sterac aka Steve Rachmad"), wm(1917, "Douglas Lohn"),
            wm(1965, "Pierre Bastien", "Mouvement"), wm(2050, "Wafir")]
    blocks = [SongBlock(1849.0, 1985.3), SongBlock(2040.0, 2170.0)]
    cb = contested_blocks(prod, blocks, 300.0)
    check("a block whose windows name three artists is contested; a one-artist block is not",
          cb == [SongBlock(1849.0, 1985.3)], str(cb))
    pb = [wm(1849 + 10 * i, "Pierre Bastien", "Mouvement") for i in range(12)]
    v = settle_block(pb, 0.6, 3, 2)
    check("12 of 12 dense probes settle the block on that artist",
          v is not None and {m.artist for m in v} == {"Pierre Bastien"}, str(v))
    gf = [wm(461, "Jah levi & The Higher Reasoning")] + [wm(471 + 10 * i, "Girlfrendo")
                                                         for i in range(10)]
    v2 = settle_block(gf, 0.6, 3, 2)
    check("10 of 11 settle on Girlfrendo; the lone Jah levi probe is gone",
          v2 is not None and {m.artist for m in v2} == {"Girlfrendo"}, str(v2))
    montage = [wm(3347, "MC5"), wm(3357, "The Stooges"), wm(3367, "New York Dolls"),
               wm(3377, "New York Dolls"), wm(3387, "The Clash"), wm(3397, "The Clash")]
    check("a montage with no majority (33 %) is left alone",
          settle_block(montage, 0.6, 3, 2) is None)
    check("too few matched probes decide nothing",
          settle_block([wm(1, "A"), wm(11, "A")], 0.6, 3, 2) is None)
    # The review's segue: two real songs with no energy gap, 65/35 — the second must survive.
    segue = [wm(10 * i, "A") for i in range(7)] + [wm(70 + 10 * i, "B") for i in range(4)]
    check("a segue (another artist on 2+ consecutive probes) is not collapsed",
          settle_block(segue, 0.6, 3, 2) is None)
    gap = [wm(0, "A"), wm(10, "A"), wm(20, "B"), None, wm(40, "B"), wm(50, "A"), wm(60, "A")]
    check("a no-match breaks a run: two lone dissenting probes do not veto",
          settle_block(gap, 0.6, 3, 2) is not None)
    long_block = [SongBlock(998.2, 2217.4)]
    many = [wm(1000, "X"), wm(1200, "Y"), wm(1400, "Z")]
    check("a block too long to be one song is never contested (music-only: 430 calls, v2h)",
          contested_blocks(many, long_block, 300.0) == [])


def t10_arbiter_offline() -> None:
    """The review's deletion guard, pure."""
    from app.pipeline.stages.asr import arbiter_drops

    print("T10 the arbiter's drop rule (pure)")
    check("a row the oracle is SILENT about is never dropped",
          not arbiter_drops(["потерянное", "слово"], [], 3)
          and not arbiter_drops(["потерянное", "слово"], [("шум", 1.0), ("гул", 2.0)], 3))
    check("a row where the oracle heard OTHER speech is dropped (N236's invention)",
          arbiter_drops(["уберите", "парней", "ограничения"],
                        [("американская", 1.0), ("группа", 2.0), ("quasimodo", 3.0)], 3))
    check("a row the oracle confirms stays",
          not arbiter_drops(["группа", "quasimodo"],
                            [("американская", 1.0), ("группа", 2.0), ("quasimodo", 3.0)], 3))


def t12_repeats_offline() -> None:
    """v2i N175 27.4 s, verbatim: the kept main row and the span row that repeated its head."""
    from app.pipeline.stages.asr import trim_repeated

    print("T12 a kept main row loses only the stretch a span row already says")
    main = {"start": 27.4, "end": 33.42, "text": "Ну а теперь ТОВТ живет у себя в Японии и "
            "выпускает высокотехнологичные сольные пластинки."}
    span = [{"start": 25.22, "end": 27.3, "text": "Где, кстати, был русский человек Дима Бриль."},
            {"start": 27.9, "end": 30.1, "text": "Ну, а теперь Того Тэй живет у себя в Японии."}]
    out = trim_repeated(main, span)
    check("the repeated head goes, the half only the main decode heard stays",
          out is not None and out["text"] == "и выпускает высокотехнологичные сольные пластинки."
          and out["start"] == 30.1, str(out))
    mid = {"start": 10.0, "end": 20.0, "text": "сначала длинное вступление потом Того Тэй живет "
           "у себя в Японии и затем длинное окончание"}
    check("a repeat in the MIDDLE of a row leaves the row whole",
          trim_repeated(mid, [{"start": 13.0, "end": 16.0,
                               "text": "Того Тэй живет у себя в Японии"}]) is mid)
    later = [{"start": 120.0, "end": 123.0, "text": "Ну, а теперь Того Тэй живет у себя в Японии."}]
    check("the same words said at ANOTHER moment touch nothing", trim_repeated(main, later) is main)


def t13_host_over_music_offline(s) -> None:
    """fmd2005's two shapes on a synthetic clock: the host talking 16 s over an outro, and a
    27-s DJ break inside a region the segmenter left as music — and their counter-examples."""
    from app.pipeline.stages.asr import deep_music_ranges, talk_spans, timeline_for

    print("T13 a talky voice over the music: straddled edges and inner breaks (pure)")
    music = {"segmentation": {"engine": "vad", "regions": [
        {"start": 0.0, "end": 100.0}, {"start": 160.0, "end": 400.0}]}}
    host = [{"start": 84.0, "end": 130.0, "speaker": 0},      # straddles the 100 s edge, 16 s
            {"start": 250.0, "end": 277.0, "speaker": 0},     # 27 s inside region 160-400
            {"start": 405.0, "end": 460.0, "speaker": 0}]
    sp = talk_spans(music, host, 460.0, s)
    first = next(x for x in sp if x["edge"] == 100.0)
    check("a host turn straddling the edge from 16 s before it sets the onset",
          first["start"] == 84.0, str(sp))
    inner = [x for x in sp if x.get("inner")]
    check("a 27-s host turn inside a region becomes an inner span",
          [(x["start"], x["end"]) for x in inner] == [(250.0, 277.0)], str(sp))
    edges, _nh = timeline_for(music, host, 460.0, s)
    check("an inner span ends no track (not a talk onset)", 250.0 not in edges.talk_onsets,
          str(edges.talk_onsets))
    deep = deep_music_ranges(music, host, 460.0, s)
    check("an inner span is never a no-host range",
          not any(a < 277.0 and 250.0 < b for a, b in deep), str(deep))
    singer = host + [{"start": 170.0, "end": 380.0, "speaker": 1}]  # mostly in music: not talky
    sp2 = talk_spans(music, [{"start": 84.0, "end": 101.5, "speaker": 1},
                             {"start": 101.5, "end": 130.0, "speaker": 0},
                             {"start": 170.0, "end": 380.0, "speaker": 1}], 460.0, s)
    check("a SINGER's turn straddling the edge sets nothing (only a talky voice does)",
          next(x for x in sp2 if x["edge"] == 100.0)["start"] >= 100.0, str(sp2))
    check("a singer's long turn inside a region is no inner span",
          not any(x.get("inner") for x in talk_spans(music, singer[3:], 460.0, s)))
    short = [{"start": 250.0, "end": 262.0, "speaker": 0},
             {"start": 405.0, "end": 460.0, "speaker": 0}]
    check("a host remark under 15 s inside a region is no inner span",
          not any(x.get("inner") for x in talk_spans(music, short, 460.0, s)))


def t14_host_over_music_live(c, shows, s) -> None:
    """The two rules on the stored timelines of the whole corpus, as a FULL comparison: the span
    list with both rules switched off must equal today's on every show but fmd2005, and on
    fmd2005 differ in exactly five onsets (13-21 s back) and one inner span (/code-review:
    counting only moved-past-the-lead spans could miss a smaller shift)."""
    from app.pipeline.stages.asr import talk_spans
    from e2e_corpus import fetch

    print("T14 straddled edges and inner breaks on the corpus (stored timelines, full lists)")
    off = s.model_copy(update={"timeline_onset_straddle_max_s": 0.0,
                               "timeline_inner_turn_min_s": 1e9})
    for sh in shows:
        d = fetch(c, sh["recording_id"])
        by = {r["name"]: r["data"] for r in c.table("pipeline_stages").select("name, data")
              .eq("job_id", d["job"]["id"]).in_("name", ["music_recognition", "diarization"])
              .execute().data}
        args = (by.get("music_recognition") or {},
                (by.get("diarization") or {}).get("turns") or [],
                float(d["recording"]["duration_sec"]))
        now, before = talk_spans(*args, s), talk_spans(*args, off)
        inner = [x for x in now if x.get("inner")]
        regular = [x for x in now if not x.get("inner")]
        moved = [(x["start"], y["start"]) for x, y in zip(before, regular) if x != y]
        same_frame = [(x["edge"], x["end"]) for x in before] == [(y["edge"], y["end"])
                                                               for y in regular]
        if sh["key"] == "fmd2005":
            ok = (same_frame and len(moved) == 5 and len(inner) == 1
                  and all(13.0 <= b_ - a_ <= 22.0 for b_, a_ in moved))
            want = "5 onsets 13-21 s back, 1 inner span, nothing else"
        else:
            ok, want = now == before, "identical to the rules switched off"
        check(f"{sh['key']}: {len(moved)} onsets moved, {len(inner)} inner", ok, want)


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
    # The stub decoder places words by clip LENGTH, not by absolute time, so the real two-grid
    # oracle run over it would judge nonsense. Offline, the oracle has no evidence unless a
    # check gives it some (the arbiter's own checks below); its real decode is T8 (`--live`).
    saved_oracle_default = asr._oracle_words
    asr._oracle_words = lambda *a_, **k_: []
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
        # THE ARBITER (N236 1517 s): the main decode is a fluent invention, so the control
        # refuses the true span decode; an oracle that hears the span decode's words overrules
        # it, and the invented main row goes. With an oracle that backs the MAIN decode the
        # refusal stands and nothing changes. The oracle is stubbed here — its decode is checked
        # on the real show (`--live`, T8).
        invented = {"segments": [
            {"start": 3.0, "end": 9.0, "text": "передвиньте этих людей расписание"}]}
        saved_oracle = asr._oracle_words
        try:
            asr._oracle_words = lambda *a_, **k_: [("потерянное", 0.5), ("старое", 1.5),
                                                   ("начало", 2.5)]
            info10 = asr.decode_talk_spans(samples, invented, music, {"turns": []}, s, "ru")
            t10 = [r["text"] for r in info10["segments"]]
            check("the oracle overrules a refusal when it backs the span decode, and the invented "
                  "row goes", info10["arbitrated"] >= 1 and "потерянное старое начало" in t10
                  and "передвиньте этих людей расписание" not in t10, str(info10))
            asr._oracle_words = lambda *a_, **k_: [("уберите", 3.2), ("этих", 4.0),
                                                   ("парней", 5.0), ("ограничения", 8.0)]
            info11 = asr.decode_talk_spans(samples, invented, music, {"turns": []}, s, "ru")
            t11 = [r["text"] for r in info11["segments"]]
            check("when the oracle backs the MAIN decode the refusal stands",
                  info11["arbitrated"] == 0 and "передвиньте этих людей расписание" in t11,
                  str(info11))
            # The review's cost cap: a refused span longer than `timeline_arbiter_max_s` is not
            # arbitrated at all — the refusal stands even where the oracle would overrule it.
            asr._oracle_words = lambda *a_, **k_: [("потерянное", 0.5), ("старое", 1.5),
                                                   ("начало", 2.5)]
            short = s.model_copy(update={"timeline_arbiter_max_s": 5.0})
            info12 = asr.decode_talk_spans(samples, invented, music, {"turns": []}, short, "ru")
            t12 = [r["text"] for r in info12["segments"]]
            check("a refused span over the arbiter's length cap keeps its refusal",
                  info12["arbitrated"] == 0 and info12["rejected_control"] >= 1
                  and "передвиньте этих людей расписание" in t12, str(info12))
        finally:
            asr._oracle_words = lambda *a_, **k_: []
            _ = saved_oracle
        # BEST OF N (v2n N175: one sampled decode of the opening came back as «ХХХХ…» and the
        # paragraph was lost). A decoder that fails the first time and succeeds the second: the
        # retry keeps the good attempt; with retries off, the loss is what gets published.
        class _Flaky:
            calls = 0

            def transcribe(self, clip, **_kw):
                _Flaky.calls += 1
                if _Flaky.calls == 1:
                    loop = [_W(" ххх", 0.5 + 0.3 * i, 0.7 + 0.3 * i) for i in range(8)]
                    return [_Seg(loop)], None
                return [_Seg([_W(" добрый", 1.0, 1.4), _W(" вечер", 1.5, 1.9),
                              _W(" парни", 6.0, 6.4), _W(" девушки", 12.0, 12.5)])], None

        voice = {"turns": [{"start": 0.5, "end": 13.0, "speaker": 0}]}
        one = {"segmentation": {"engine": "vad", "regions": [{"start": 20.0, "end": 60.0}]}}
        for retries, want in ((2, True), (0, False)):
            _Flaky.calls = 0
            asr._get_model = lambda: _Flaky()
            cfg = s.model_copy(update={"timeline_span_retries": retries})
            inf = asr.decode_talk_spans(samples, {"segments": []}, one, voice, cfg, "ru")
            kept_text = " ".join(r["text"] for r in inf["segments"])
            check(f"a decode that loses the voice is retried (retries={retries}) -> "
                  f"{'kept' if want else 'lost'}",
                  ("добрый" in kept_text) == want and (inf["retried"] == 1) == want,
                  str(inf))
        asr._get_model = lambda: model
        loop_row = {"start": 0.5, "end": 3.0, "text": " ".join(["ххх"] * 7)}
        cov_bad = asr.voice_cover([loop_row], voice["turns"], 0.0, 20.0, 6)
        cov_good = asr.voice_cover([{"start": 1.0, "end": 12.5, "text": "добрый вечер парни"}],
                                   voice["turns"], 0.0, 20.0, 6)
        check("a loop covers no voice; real text covers it", cov_bad == 0.0 and cov_good > 0.9,
              f"{cov_bad} {cov_good}")
        # The review's loop filter, on the REAL oracle with a decoder that loops on every clip:
        # both grids agree on the loop, and still only the real word is evidence.
        class _Loop:
            def transcribe(self, clip, **_kw):
                ws = [_W(" привет", 0.5, 0.9)] + [_W(" экс", 1.0 + 0.3 * i, 1.2 + 0.3 * i)
                                                  for i in range(8)]
                return [_Seg(ws)], None

        heard = saved_oracle_default(_Loop(), samples, 0.0, 20.0, "ru", s)
        check("a decoder loop both grids repeat is not evidence for the oracle",
              [w for w, _t in heard] == ["привет"], str(heard))
        loop = {"segments": [{"start": 50.0, "end": 52.0, "text": "экс экс экс экс экс экс экс"}]}
        music_all = {"segmentation": {"engine": "vad", "regions": [{"start": 0.0, "end": 60.0}]}}
        info3 = asr.decode_talk_spans(samples, loop, music_all, {"turns": []}, s, "ru")
        check("a loop row is withheld even outside any span", info3["loops_dropped"] == 1
              and not info3["segments"], str(info3))
    finally:
        asr._get_model = saved
        asr._oracle_words = saved_oracle_default


def main() -> int:
    from app.core.config import get_settings
    from app.core.supabase import get_service_client

    s = get_settings()
    # Offline by default — T3 is pure (stub decoder) and runs in preflight, which has no stack.
    # T1, T2 and T4 read the corpus's stored rows and run with `--live` (/code-review: the
    # guards the spec names were in no gate at all).
    t3_merge(s)
    t5_track_edges_offline()
    t7_artist_match()
    t9_contested_offline()
    t10_arbiter_offline()
    t12_repeats_offline()
    t13_host_over_music_offline(s)
    if "--live" in sys.argv:
        with io.open(os.path.join(_ROOT, "tests", "corpus", "corpus.json"),
                     encoding="utf-8") as f:
            shows = json.load(f)["shows"]
        c = get_service_client()
        t1_loops(c, shows, s)
        t2_onsets(c, shows, s)
        t4_no_host(c, shows, s)
        t6_track_edges_live(c, shows, s)
        t8_arbiter_live(c, shows, s)
        t14_host_over_music_live(c, shows, s)
    else:
        print("(T1, T2, T4 read the corpus from the live stack — run with --live)")
    print("\nOK" if not FAILURES else f"\nFAILED: {FAILURES}")
    return 0 if not FAILURES else 1


if __name__ == "__main__":
    raise SystemExit(main())

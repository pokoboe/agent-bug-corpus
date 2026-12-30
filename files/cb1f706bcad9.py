"""SPEC-0020 end-to-end scorecard — every defect dimension, every corpus show, one table.

Why this exists. Each `eval_*` tool here scores ONE dimension and was run by hand on the show a
fix was about, so a fix that moved its own number and broke another show's could pass. The
register's history is that failure repeated (SPEC-0020 *Why*). This tool re-processes the golden
corpus — real broadcasts, hand-labelled by the owner — through the REAL stack and scores all of
it at once. Nothing synthetic enters it: the audio is the upload, the pipeline is the worker,
the numbers come from the stored rows.

    $env:PYTHONPATH='worker;.'
    worker/venv/Scripts/python tooling/e2e_corpus.py bind      # resolve + hash the corpus
    worker/venv/Scripts/python tooling/e2e_corpus.py score [keys] [--gpu] [--out F]
    worker/venv/Scripts/python tooling/e2e_corpus.py snapshot [keys]
    worker/venv/Scripts/python tooling/e2e_corpus.py run [keys] --write   # re-process, SERIAL
    worker/venv/Scripts/python tooling/e2e_corpus.py diff A.json B.json

`keys` default to the whole corpus (`tests/corpus/corpus.json`).

* `bind` downloads each show's upload, records sha256 + bytes, re-resolves `recording_id` when
  the cached one is gone (a re-upload), and checks a local truth copy hashes the same. Writes
  only `corpus.json`.
* `score` is READ-ONLY. `--gpu` adds X2 (the block-open audit, `eval_block_starts.py`, ~1 min
  of GPU per show — it re-decodes the audio at every published block, the audio is the oracle).
* `snapshot` saves every derived row of a show (not voice embeddings — Art. 9 data stays in the
  database) to `tests/corpus/runs/snapshots/<stamp>/`, gitignored. It is the restore material.
* `run` re-processes shows IN PLACE (owner's consent, 2026-09-30) — dry run unless `--write`.
  It refuses to start while any job is queued or running, snapshots first, enqueues a full
  transcribe with `force_music_recognition` (without it the stored tracks are REUSED and the
  segmentation comes back byte-identical whatever changed), waits for the job AND the entity
  resolution it spawns, and only then moves to the next show. Serial on purpose: SPEC-0019
  measured concurrent shows at RTF 0.6-1.08 against 0.25 alone. Free RAM is recorded per show.
* `diff` compares two score files metric by metric and marks every row that got WORSE.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
from datetime import datetime, timezone

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except (AttributeError, OSError):  # pragma: no cover
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "worker"))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "tooling"))

CORPUS = os.path.join(_ROOT, "tests", "corpus", "corpus.json")
RUNS = os.path.join(_ROOT, "tests", "corpus", "runs")
_TERMINAL = {"completed", "failed", "cancelled"}
_DEEP_S = 15.0  # S2: further than this from any truth talk edge = inside the song proper
_BUSY = ("queued", "running", "retrying")
_PAGE = 1000  # PostgREST's max-rows; a two-hour show has more transcript rows than that

# Direction of every metric: +1 higher is better, -1 lower is better, 0 informational.
# `diff` flags a move against the direction. A metric missing here is informational.
DIRECTION = {
    "S1.breaks_kept": +1, "S1.speech_recall": +1, "S1.speech_precision": +1,
    "S2.host_s_in_music": -1, "S2.host_rows_in_music": -1, "S2.speech_s_hidden_as_lyrics": -1,
    "S2.host_rows_deep_in_music": -1, "S2.host_s_deep_in_music": -1,
    "S3.start_err_median": -1, "S3.start_err_p90": -1, "S3.events_without_block": -1,
    "S4.block_s_in_music": -1, "S4.blocks_over_3s_in_music": -1,
    "S5.torn_blocks": -1,
    "T1.named_correct": +1, "T2.phantom_tracks": -1, "T3.split_songs": -1,
    "T4.count_error_abs": -1,
    "X1.wer": -1, "X1.cer": -1,
    "X2.ok": +1, "X2.lost_opening": -1, "X2.displaced_head": -1, "X2.phantom_head": -1,
    "X2.a11": -1,
    "X3.lost_words": -1, "X3.lost_rate": -1, "X3.holes": -1,
    "X3.holes_at_onset": -1, "X3.holes_mid_span": -1,
    "X4.latin_majority_rows": -1, "X5.loop_rows": -1, "X5.loop_s": -1,
    "P1.people_error_abs": -1, "P2.host_attributed": +1, "P2.host_min_recall": +1,
    "Z1.tracks_on_talk_only": -1, "Z1.talk_s_hidden_on_talk_only": -1,
    "Z1.host_words_on_music_only": -1, "Z1.speakers_on_music_only": -1,
    "E1.people_from_titles": -1,
    "H1.completed": +1, "H1.asr_degraded": -1, "H1.whisper_recorded": +1, "H1.music_errors": -1,
    "H1.turns_recorded": +1, "H1.regions_recorded": +1,
}


# ----------------------------------------------------------------------------- plumbing
def _client():
    from app.core.supabase import get_service_client
    return get_service_client()


def load_corpus() -> dict:
    with io.open(CORPUS, encoding="utf-8") as f:
        return json.load(f)


def _select(keys: list[str]) -> list[dict]:
    shows = load_corpus()["shows"]
    if not keys:
        return shows
    by = {s["key"]: s for s in shows}
    missing = [k for k in keys if k not in by]
    if missing:
        raise SystemExit(f"not in the corpus: {missing}; known: {sorted(by)}")
    return [by[k] for k in keys]


def _all(build) -> list[dict]:
    """Every row of a PostgREST query, paged — `build()` must return a fresh query builder."""
    out, start = [], 0
    while True:
        chunk = build().range(start, start + _PAGE - 1).execute().data or []
        out += chunk
        if len(chunk) < _PAGE:
            return out
        start += _PAGE


def _free_ram_gb() -> float | None:
    if os.name != "nt":
        return None

    class _MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    ms = _MS()
    ms.dwLength = ctypes.sizeof(_MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return round(ms.ullAvailPhys / 2**30, 2)


def _sha256_file(path: str) -> tuple[str, int]:
    h, n = hashlib.sha256(), 0
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
            n += len(block)
    return h.hexdigest(), n


def _latest_transcribe_job(c, rid: str) -> dict | None:
    rows = (c.table("jobs").select("id, status, attempts, payload, result, created_at, "
                                   "started_at, finished_at, user_id, source")
            .eq("recording_id", rid).eq("type", "transcribe_broadcast")
            .order("created_at", desc=True).limit(1).execute().data)
    return rows[0] if rows else None


# ----------------------------------------------------------------------------- bind
def cmd_bind(_args) -> int:
    from app.core.supabase import download_to_tempfile

    c = _client()
    doc = load_corpus()
    ok = True
    for s in doc["shows"]:
        rid = s.get("recording_id")
        exists = bool(rid) and bool(c.table("recordings").select("id").eq("id", rid)
                                    .limit(1).execute().data)
        st = s["storage"]
        path = download_to_tempfile(c, st["bucket"], st["path"])
        sha, n = _sha256_file(path)
        if s.get("sha256") and s["sha256"] != sha:
            print(f"  {s['key']:<11} STORAGE HASH CHANGED — was {s['sha256'][:12]}, now {sha[:12]}")
            ok = False
        s["sha256"], s["bytes"] = sha, n
        if not exists:
            # A re-upload: find the recording whose latest upload carries the same audio.
            print(f"  {s['key']:<11} recording {str(rid)[:8]} is gone — searching by audio hash")
            rid = _find_by_hash(c, sha, n)
            s["recording_id"] = rid
        local = s.get("local_audio")
        note = ""
        if local:
            lp = os.path.expanduser(local)
            if os.path.exists(lp):
                lsha, _ = _sha256_file(lp)
                note = "local copy identical" if lsha == sha else "LOCAL COPY DIFFERS"
                ok &= lsha == sha
            else:
                note = "local copy missing"
        print(f"  {s['key']:<11} {str(s['recording_id'])[:8]}  {n / 2**20:7.1f} MB  "
              f"sha256 {sha[:12]}  {note}")
        if not s["recording_id"]:
            ok = False
    with io.open(CORPUS, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
    print(f"\n{'bound' if ok else 'bound WITH PROBLEMS'} -> {os.path.relpath(CORPUS, _ROOT)}")
    return 0 if ok else 1


def _find_by_hash(c, sha: str, n: int) -> str | None:
    from app.core.supabase import download_to_tempfile

    for r in c.table("recordings").select("id").execute().data or []:
        job = _latest_transcribe_job(c, r["id"])
        src = ((job or {}).get("payload") or {}).get("source") or {}
        if src.get("bytes") not in (None, n) or not src.get("path"):
            continue
        p = download_to_tempfile(c, src.get("bucket") or "raw-audio", src["path"])
        if _sha256_file(p)[0] == sha:
            return r["id"]
    return None


# ----------------------------------------------------------------------------- fetch
def fetch(c, rid: str, with_words: bool = False) -> dict:
    """Everything the scorecard reads about one recording, via PostgREST."""
    rec = (c.table("recordings").select("id, title, duration_sec, language, reading, state")
           .eq("id", rid).limit(1).execute().data or [None])[0]
    cols = "id, speaker_id, start_sec, end_sec, content, segment_type, confidence"
    if with_words:
        cols += ", words, no_speech_prob"
    tr = _all(lambda: c.table("transcripts").select(cols).eq("recording_id", rid)
              .order("start_sec"))
    tracks = _all(lambda: c.table("tracks").select(
        "id, start_sec, end_sec, title, artist, album, isrc, provider, mbid, artist_id, "
        "boundary_confidence, match_windows").eq("recording_id", rid).order("start_sec"))
    speakers = c.table("speakers").select("id, label, display_name, host_id") \
        .eq("recording_id", rid).execute().data or []
    people = _all(lambda: c.table("recording_people").select(
        "id, name, role, status, source, is_musician, artist_id, host_id")
        .eq("recording_id", rid))
    job = _latest_transcribe_job(c, rid)
    stages = []
    if job:
        stages = c.table("pipeline_stages").select("name, status, metrics, started_at, "
                                                   "finished_at").eq("job_id", job["id"]) \
            .execute().data or []
    return {"recording": rec, "transcripts": tr, "tracks": tracks, "speakers": speakers,
            "people": people, "job": job, "stages": stages}


# ----------------------------------------------------------------------------- truth
def truth_for(show: dict, duration: float) -> dict:
    """{events: [{start, end, kind, ...}], window: (a, b), named: bool} or events=None."""
    t = show.get("truth") or {}
    facts = show.get("facts") or {}
    if t.get("segmentation"):
        with io.open(os.path.join(_ROOT, t["segmentation"]), encoding="utf-8") as f:
            seg = json.load(f)
        return {"events": seg["events"], "window": (0.0, float(seg["duration_s"])),
                "n_music": seg["n_music"], "named": any(e.get("artist") for e in seg["events"])}
    if t.get("speakers"):
        with io.open(os.path.join(_ROOT, t["speakers"]), encoding="utf-8") as f:
            spk = json.load(f)
        a, b = spk["covers_s"]
        ev = [{"start": x["start"], "end": x["end"], "kind": x["kind"],
               "name": x.get("note") or x["kind"], "speaker": x.get("speaker")}
              for x in spk["segments"]]
        return {"events": ev, "window": (float(a), float(b)),
                "n_music": sum(1 for e in ev if e["kind"] == "music"), "named": False,
                "hosts": spk.get("hosts") or {}}
    if facts.get("all") in ("speech", "music"):
        return {"events": [{"start": 0.0, "end": duration, "kind": facts["all"],
                            "name": "whole show"}],
                "window": (0.0, duration), "n_music": 1 if facts["all"] == "music" else 0,
                "named": False}
    return {"events": None, "window": (0.0, duration), "n_music": None, "named": False}


# ----------------------------------------------------------------------------- geometry
def _ov(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _inside(a0: float, a1: float, ivs: list[tuple[float, float]]) -> float:
    return sum(_ov(a0, a1, b0, b1) for b0, b1 in ivs)


def _ivs(events, kind: str) -> list[tuple[float, float]]:
    return [(float(e["start"]), float(e["end"])) for e in events if e["kind"] == kind]


def _clip(ivs, window) -> list[tuple[float, float]]:
    a, b = window
    return [(max(x, a), min(y, b)) for x, y in ivs if min(y, b) > max(x, a)]


def _norm(s) -> str:
    folded = unicodedata.normalize("NFKD", s or "")
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", "".join(ch if ch.isalnum() else " " for ch in folded.lower())
                  ).strip()


# How alike two artist spellings must be, spaces ignored, to be ONE artist: N540's «Pert Nikl»
# vs «Petr Nikl» (0.89) and «RinneRadio» vs «Rinne Radio» (1.0) are the catalog's spelling, and
# were scored as phantom tracks. Different acts with similar names stay apart — the check in
# `verify_timeline_unit.py` T7 holds real near-misses below it.
ARTIST_SAME_RATIO = 0.85


def artist_fits(name: str | None, keys: list[str]) -> bool:
    """Is `name` one of the truth's artist `keys` (already `_norm`-ed)?"""
    from difflib import SequenceMatcher

    g = _norm(name)
    return bool(g) and any(
        g == k or (len(g) > 3 and (g in k or k in g))
        or SequenceMatcher(None, g.replace(" ", ""), k.replace(" ", "")).ratio()
        >= ARTIST_SAME_RATIO
        for k in keys)


def _semi_global(truth: list, got: list) -> int:
    """Edit distance of `truth` against the best-matching CONTIGUOUS stretch of `got`: skipping
    `got`'s leading and trailing items is free, everything else costs one. Used for excerpts."""
    if not truth:
        return 0
    prev = [0] * (len(got) + 1)          # free start anywhere in `got`
    for i, x in enumerate(truth, 1):
        cur = [i]
        for j, y in enumerate(got, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return min(prev)                     # free end anywhere in `got`


_LOOP_MIN = 6  # X5: one token repeated this many times in a row is a decoder loop, not speech


def _is_loop(text: str) -> bool:
    toks = [t for t in re.split(r"[^\w]+", (text or "").lower()) if t]
    run = best = 1
    for a, b in zip(toks, toks[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return len(toks) >= _LOOP_MIN and best >= _LOOP_MIN


def _pct(x: float) -> float:
    return round(100.0 * x, 1)


def _p(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 2)


# ----------------------------------------------------------------------------- scoring
def score_show(show: dict, d: dict) -> dict:  # noqa: C901 — one row family per block
    rec = d["recording"] or {}
    dur = float(rec.get("duration_sec") or 0.0)
    truth = truth_for(show, dur)
    ev, win = truth["events"], truth["window"]
    reading = rec.get("reading") or []
    speech_blocks = [b for b in reading if b.get("kind") == "speech"
                     and (b.get("text") or "").strip()]
    host_blocks = [b for b in speech_blocks if b.get("segment_type", "host_speech")
                   == "host_speech"]
    tracks = d["tracks"]
    tr = d["transcripts"]
    m: dict = {"_recording": rec.get("id"), "_title": rec.get("title"),
               "_language": rec.get("language"), "_duration_s": dur}

    # --- S: where the talk is ----------------------------------------------------------
    if ev is not None:
        t_music = _clip(_ivs(ev, "music"), win)
        t_speech = _clip(_ivs(ev, "speech"), win)
        p_music = _clip([(float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"]))
                         for t in tracks], win)
        breaks = [e for e in ev if e["kind"] == "speech"
                  and _ov(float(e["start"]), float(e["end"]), *win) > 0]
        kept = 0
        for e in breaks:
            a, b = max(float(e["start"]), win[0]), min(float(e["end"]), win[1])
            free = 1.0 - _inside(a, b, p_music) / max(1e-6, b - a)
            kept += free >= 0.5
        sp_total = sum(b - a for a, b in t_speech)
        sp_free = sum((b - a) - _inside(a, b, p_music) for a, b in t_speech)
        called_speech = (win[1] - win[0]) - sum(b - a for a, b in p_music)
        m["S1.breaks_kept"] = kept
        m["S1.breaks_total"] = len(breaks)
        m["S1.speech_recall"] = _pct(sp_free / sp_total) if sp_total else None
        m["S1.speech_precision"] = _pct(sp_free / called_speech) if called_speech > 0 else None

        host_rows = [x for x in tr if x.get("segment_type") == "host_speech"]
        in_music = [(x, _inside(float(x["start_sec"]), float(x["end_sec"]), t_music))
                    for x in host_rows]
        m["S2.host_s_in_music"] = round(sum(s for _x, s in in_music), 1)
        m["S2.host_rows_in_music"] = sum(
            1 for x, s in in_music
            if s > 0.5 * max(1e-6, float(x["end_sec"]) - float(x["start_sec"])))
        # Split by distance from the nearest truth talk edge. A host announcing a track over its
        # first bars sits in the owner's MUSIC span and is real host speech — a boundary
        # disagreement (S3/S4's family), measured on N540 where most S2 rows were exactly that.
        # Deep inside a song, host-tagged text is a singer published as the host: C2/B3.
        edges = [float(e[k]) for e in ev if e["kind"] == "speech" for k in ("start", "end")]
        deep = [(x, s) for x, s in in_music
                if s > 0.5 * max(1e-6, float(x["end_sec"]) - float(x["start_sec"]))
                and min((abs(0.5 * (float(x["start_sec"]) + float(x["end_sec"])) - t)
                         for t in edges), default=1e9) > _DEEP_S]
        m["S2.host_rows_deep_in_music"] = len(deep)
        m["S2.host_s_deep_in_music"] = round(sum(s for _x, s in deep), 1)
        # HIDDEN means hidden: only `sung_lyrics` is dropped from the page (owner's no-lyrics
        # rule). A first version counted every non-host type, and a host greeting the ident
        # heuristic labels `station_id` — shown, as «Station ident» — read as 5.2 s lost on N176.
        hidden = [x for x in tr if x.get("segment_type") == "sung_lyrics"]
        m["S2.speech_s_hidden_as_lyrics"] = round(sum(
            _inside(float(x["start_sec"]), float(x["end_sec"]), t_speech) for x in hidden), 1)

        errs, missing = [], 0
        for e in breaks:
            a, b = float(e["start"]), float(e["end"])
            if b - a < 2.0:
                continue
            hit = [x for x in speech_blocks
                   if _ov(float(x["t"]), float(x.get("end") or x["t"]), a, b) > 0]
            if not hit:
                missing += 1
                continue
            errs.append(abs(float(min(hit, key=lambda x: float(x["t"]))["t"]) - a))
        m["S3.start_err_median"] = round(statistics.median(errs), 2) if errs else None
        m["S3.start_err_p90"] = _p(errs, 0.9)
        m["S3.events_without_block"] = missing

        over = [_inside(float(x["t"]), float(x.get("end") or x["t"]), t_music)
                for x in host_blocks]
        m["S4.block_s_in_music"] = round(sum(over), 1)
        m["S4.blocks_over_3s_in_music"] = sum(1 for s in over if s > 3.0)

    torn = 0
    prev = None
    for b in speech_blocks:
        text = (b.get("text") or "").strip()
        if text[:1] in "-–" and len(text) > 1 and text[1:2] != " ":
            torn += 1
        elif prev is not None and text[:1].islower() \
                and (prev.get("text") or "").rstrip()[-1:] not in ".!?…»\"" \
                and float(b["t"]) - float(prev.get("end") or prev["t"]) < 30.0:
            torn += 1
        prev = b
    m["S5.torn_blocks"] = torn

    # --- T: the tracklist ----------------------------------------------------------------
    if ev is not None and truth.get("named"):
        songs = [e for e in ev if e["kind"] == "music" and e.get("artist")]

        def keys_of(e):
            return [_norm(x) for x in (e["artist"], *e.get("artist_aliases", ())) if x]

        def fits(t, keys):
            return artist_fits(t.get("artist"), keys)

        correct = 0
        for e in songs:
            ks = keys_of(e)
            if any(fits(t, ks) and _ov(float(t["start_sec"]), float(t.get("end_sec") or 0),
                                       float(e["start"]), float(e["end"])) > 0 for t in tracks):
                correct += 1
        phantom = 0
        for t in tracks:
            if not t.get("artist"):
                continue
            t0, t1 = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
            under = [e for e in songs if _ov(t0, t1, float(e["start"]), float(e["end"])) > 0]
            if under and not any(fits(t, keys_of(e)) for e in under):
                phantom += 1
        split = sum(1 for e in songs if sum(
            1 for t in tracks if _ov(float(t["start_sec"]), float(t.get("end_sec") or 0),
                                     float(e["start"]), float(e["end"])) > 10.0) > 1)
        m["T1.named_correct"] = correct
        m["T1.songs_total"] = len(songs)
        m["T2.phantom_tracks"] = phantom
        m["T3.split_songs"] = split
    # Only against a hand split that covers the whole show: a whole-show FACT ("all music")
    # says nothing about how many songs there are, and a partial label cannot count them.
    # 10 s of slack because the owner's exported parts sum a few seconds short of the file.
    if (show.get("truth") or {}).get("segmentation") and truth["window"][1] >= dur - 10:
        m["T4.tracks"] = len(tracks)
        m["T4.count_error_abs"] = abs(len(tracks) - int(truth["n_music"]))

    # --- X: the text ---------------------------------------------------------------------
    sp = (show.get("truth") or {}).get("speech")
    if sp:
        from eval_speech import blocks_for, edit_distance, words
        with io.open(os.path.join(_ROOT, sp), encoding="utf-8") as f:
            st = json.load(f)
        wd = we = cd = ce = 0
        for seg in st["segments"]:
            got = " ".join((b.get("text") or "").strip()
                           for b in blocks_for(reading, seg["start"], seg["end"]))
            tw, gw = words(seg["text"]), words(got)
            # A FRAGMENT (an excerpt the owner stopped mid-span) is aligned to its best stretch
            # of the archive: archive words before and after it cost nothing.
            dist = _semi_global if seg.get("fragment") else edit_distance
            wd, we = wd + len(tw), we + dist(tw, gw)
            tc, gc = list(" ".join(tw)), list(" ".join(gw))
            cd, ce = cd + len(tc), ce + dist(tc, gc)
        m["X1.wer"] = _pct(we / max(1, wd))
        m["X1.cer"] = _pct(ce / max(1, cd))
    # X5 — a decoder loop published as speech (N540's opening: «Экс-экс-экс-…» over 30 s of
    # calm host talk). The hallucination filter catches a repeated single CHARACTER only, on
    # purpose («нет, нет» is real speech); six of one token in a row is not.
    loops = [x for x in tr if x.get("segment_type") == "host_speech" and _is_loop(x.get("content"))]
    m["X5.loop_rows"] = len(loops)
    m["X5.loop_s"] = round(sum(float(x["end_sec"]) - float(x["start_sec"]) for x in loops), 1)
    if (show.get("language") or rec.get("language")) == "ru":
        lat = 0
        for x in tr:
            if x.get("segment_type") != "host_speech":
                continue
            letters = [ch for ch in (x.get("content") or "") if ch.isalpha()]
            if len(letters) >= 12 and sum(ch.isascii() for ch in letters) > 0.5 * len(letters):
                lat += 1
        m["X4.latin_majority_rows"] = lat

    # --- P: people -----------------------------------------------------------------------
    res = ((d["job"] or {}).get("result") or {})
    if show.get("people_on_air") is not None:
        m["P1.people_published"] = res.get("speaker_count")
        if res.get("speaker_count") is not None:
            m["P1.people_error_abs"] = abs(int(res["speaker_count"]) - int(show["people_on_air"]))
    if ev is not None and truth.get("hosts"):
        m.update(_score_two_hosts(ev, win, tr))
    elif ev is not None and show.get("people_on_air") == 1:
        t_speech = _clip(_ivs(ev, "speech"), win)
        by_spk: dict = {}
        for x in tr:
            s = _inside(float(x["start_sec"]), float(x["end_sec"]), t_speech)
            if s > 0:
                by_spk[x.get("speaker_id")] = by_spk.get(x.get("speaker_id"), 0.0) + s
        tot = sum(by_spk.values())
        m["P2.host_attributed"] = _pct(max(by_spk.values()) / tot) if tot else None

    # --- Z: whole-show facts ---------------------------------------------------------------
    facts = (show.get("facts") or {}).get("all")
    if facts == "speech":
        m["Z1.tracks_on_talk_only"] = len(tracks)
        m["Z1.talk_s_hidden_on_talk_only"] = round(sum(
            float(x["end_sec"]) - float(x["start_sec"]) for x in tr
            if x.get("segment_type") not in ("host_speech", None)), 1)
    elif facts == "music":
        m["Z1.host_words_on_music_only"] = sum(
            len((x.get("content") or "").split()) for x in tr
            if x.get("segment_type") == "host_speech")
        m["Z1.speakers_on_music_only"] = res.get("speaker_count")

    # --- E: entities -----------------------------------------------------------------------
    titles = {_norm(t.get("title")) for t in tracks if t.get("title")}
    title_words = {w for t in titles for w in t.split() if len(w) > 3}
    show_words = {w for w in _norm(rec.get("title")).split() if len(w) > 3}
    bad = [p["name"] for p in d["people"] if p.get("role") != "host" and (
        _norm(p["name"]) in titles
        or (len(_norm(p["name"]).split()) == 1
            and (_norm(p["name"]) in title_words or _norm(p["name"]) in show_words)))]
    m["E1.people_from_titles"] = len(bad)
    m["E1._names"] = bad[:8]
    m["E1.people_total"] = len(d["people"])

    # --- H: job health ---------------------------------------------------------------------
    job = d["job"] or {}
    m["H1.completed"] = int(job.get("status") == "completed")
    m["H1.attempts"] = job.get("attempts")
    if job.get("started_at") and job.get("finished_at"):
        t0 = datetime.fromisoformat(job["started_at"].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(job["finished_at"].replace("Z", "+00:00"))
        m["H1.wall_min"] = round((t1 - t0).total_seconds() / 60.0, 1)
    stages = {s["name"]: (s.get("metrics") or {}) for s in d["stages"]}
    asr = stages.get("asr_transcription") or {}
    m["H1.asr_rtf"] = asr.get("rtf") or asr.get("asr_rtf_max")  # linear | chunked
    m["H1.asr_degraded"] = int(bool(asr.get("asr_degraded")))
    mus = stages.get("music_recognition") or {}
    m["H1.segmentation_recorded"] = int("n_talk_runs" in mus)
    # Music recognition that could not reach Shazam still finishes the job green
    # (`best_effort`). On v2c N176, 26 of 37 windows failed with «Cannot connect to host
    # amp.shazam.com» and T1 fell 12 -> 4 — a network outage that reads like a code regression
    # unless the row says so. A diff that moves T1 with this row non-zero is not evidence.
    m["H1.music_errors"] = mus.get("n_errors")
    m["H1.music_windows"] = mus.get("n_windows")
    m["_timeline"] = ((job.get("payload") or {}).get("pipeline_timeline")) or "worker-default"
    for k in ("n_restranded", "onsets_recovered", "hallucinations_dropped", "performing_clusters",
              "timeline_n_spans", "timeline_n_decoded", "timeline_rows_replaced",
              "timeline_rows_added", "timeline_rows_kept", "timeline_loops_dropped",
              "timeline_rejected_control", "timeline_no_host", "timeline_arbitrated",
              "timeline_invented_dropped", "timeline_repeats_trimmed", "timeline_retried"):
        if k in res:
            m[f"H1.{k}"] = res[k]

    # --- alignment probe (does the truth still describe THIS audio?) ------------------------
    probe = show.get("alignment_probe")
    if probe:
        hits = [float(x["start_sec"]) for x in tr
                if probe["text"] in (x.get("content") or "").lower()]
        near = [h for h in hits if abs(h - probe["at_s"]) <= probe["tolerance_s"] + 30.0]
        m["_alignment"] = {"expected_s": probe["at_s"], "found_s": near[:3] or hits[:3]}
    return m


def _score_two_hosts(ev, win, tr) -> dict:
    """Per-host recall under the best one-to-one host -> published-speaker mapping."""
    a, b = win
    lab: dict = {}
    for x in tr:
        s0, s1 = float(x["start_sec"]), float(x["end_sec"])
        for e in ev:
            if e["kind"] != "speech" or e.get("speaker") not in ("K", "I"):
                continue
            ov = _ov(s0, s1, float(e["start"]), float(e["end"]))
            if ov > 0:
                key = (e["speaker"], x.get("speaker_id"))
                lab[key] = lab.get(key, 0.0) + ov
    tot = {h: sum(float(e["end"]) - float(e["start"]) for e in ev
                  if e.get("speaker") == h and _ov(float(e["start"]), float(e["end"]), a, b))
           for h in ("K", "I")}
    spk = {s for _h, s in lab}
    best, best_map = -1.0, None
    for sk in spk:
        for si in spk:
            if sk == si:
                continue
            v = lab.get(("K", sk), 0.0) + lab.get(("I", si), 0.0)
            if v > best:
                best, best_map = v, (sk, si)
    out = {"P2.hosts_separated": int(best_map is not None and best > 0)}
    if best_map:
        rk = lab.get(("K", best_map[0]), 0.0) / max(1e-6, tot["K"])
        ri = lab.get(("I", best_map[1]), 0.0) / max(1e-6, tot["I"])
        out["P2.host_K_recall"] = _pct(rk)
        out["P2.host_I_recall"] = _pct(ri)
        out["P2.host_min_recall"] = _pct(min(rk, ri))
        out["P2.host_attributed"] = _pct(best / max(1e-6, tot["K"] + tot["I"]))
    else:
        out["P2.host_min_recall"] = 0.0
    return out


# The two-grid oracle (clip length 20 s — eval_block_starts proved a 2-3 s clip invents — and
# 1.5 s agreement) is defined ONCE, in the worker: `asr.oracle_grids` + `asr.oracle_agree`. The
# pipeline's arbiter uses the same one, so the audit and the code it judges cannot drift apart.
_X3_ROW = 8.0       # a published row holds the word if it runs within this of the word
_X3_CONTROL = 0.5   # the oracle must reproduce this share of the span's KNOWN text


def _coverage_audit(show: dict, d: dict) -> dict:
    """X3 — words the audio says inside a talk span that the archive has nowhere near (A9, A3).

    The oracle is the audio, decoded twice over each span on two 20-s grids offset by 10 s. A
    word counts only when BOTH grids hear it at the same second: a window edge truncates a word
    on one grid and not the other, and an invention over a bed is rarely repeated. Then the
    SPEC-0012 pass-4 rule, applied to the probe itself: a span whose decode cannot reproduce at
    least `_X3_CONTROL` of the text the archive already has there is not believed about the text
    it lacks, and is reported as unreadable instead of as a loss.
    """
    from difflib import SequenceMatcher

    from app.core.config import get_settings
    from app.core.supabase import download_to_tempfile
    from app.pipeline.hallucinations import is_hallucination
    from app.pipeline.stages.asr import _get_model, oracle_agree, oracle_grids
    from faster_whisper.audio import decode_audio

    rec = d["recording"] or {}
    dur = float(rec.get("duration_sec") or 0.0)
    truth = truth_for(show, dur)
    if truth["events"] is not None:
        spans = [(max(float(e["start"]), truth["window"][0]),
                  min(float(e["end"]), truth["window"][1]))
                 for e in truth["events"] if e["kind"] == "speech"]
    else:
        spans = [(float(b["t"]), float(b.get("end") or b["t"])) for b in rec.get("reading") or []
                 if b.get("kind") == "speech" and b.get("segment_type", "host_speech")
                 == "host_speech"]
    spans = [(a, b) for a, b in spans if b - a >= 5.0]
    if not spans:
        return {"X3._note": "no talk span to audit"}

    def norm(w: str) -> str:
        return re.sub(r"[^\w]+", "", (w or "").lower().replace("ё", "е"))

    def like(a: str, b: str) -> bool:
        return a == b or SequenceMatcher(None, a, b).ratio() >= 0.8

    s = get_settings()
    lang = rec.get("language") or show.get("language")
    src = ((d["job"] or {}).get("payload") or {}).get("source") or show["storage"]
    samples = decode_audio(download_to_tempfile(_client(), src.get("bucket") or "raw-audio",
                                                src["path"]), sampling_rate=16000)
    model = _get_model()

    def decode(a: float, b: float) -> list[tuple[str, float]]:
        clip = samples[int(a * 16000):int(b * 16000)]
        if len(clip) < 16000:
            return []
        segs, _ = model.transcribe(
            clip, language=lang, vad_filter=True,
            vad_parameters={"max_speech_duration_s": s.whisper_max_speech_s},
            word_timestamps=True, condition_on_previous_text=False,
            beam_size=s.whisper_beam_size, temperature=0.0)
        heard = [(w.word, a + w.start) for sg in segs for w in (getattr(sg, "words", None) or [])]
        text = "".join(w for w, _t in heard).lower()
        if is_hallucination(text) or any(x in text for x in ("субтитр", "subtitle", "amara.org")):
            return []
        return [(norm(w), t) for w, t in heard if len(norm(w)) >= 3]

    rows = [(float(x["start_sec"]), float(x["end_sec"]),
             [norm(w) for w in (x.get("content") or "").split() if len(norm(w)) >= 3])
            for x in d["transcripts"]]

    confirmed = lost = unreadable = holes = 0
    examples: list[str] = []
    hole_list: list[dict] = []  # every hole: where it is, and how far into its talk span

    def close(run_: list[tuple[str, float]], span_a: float) -> None:
        nonlocal holes
        if len(run_) < 3:
            return
        holes += 1
        at = run_[0][1]
        hole_list.append({"at": round(at, 1), "into_span_s": round(at - span_a, 1),
                          "words": len(run_), "text": " ".join(w for w, _t in run_[:12])})
        if len(examples) < 5:
            examples.append(f"{at:.0f}s (+{at - span_a:.0f}s into span): "
                            f"{' '.join(w for w, _t in run_[:10])}")
    for a, b in spans:
        clips_a, clips_b = oracle_grids(a, b)
        grid_a = [w for x0, x1 in clips_a for w in decode(x0, x1)]
        grid_b = [w for x0, x1 in clips_b for w in decode(x0, x1)]
        oracle = oracle_agree(grid_a, grid_b, like)
        # control: does the probe hear what the archive already says inside this span?
        known = [(w, r0) for r0, r1, ws in rows if _ov(r0, r1, a, b) > 0 for w in ws]
        heard_any = grid_a + grid_b
        hit = sum(1 for w, r0 in known
                  if any(like(w, h) and abs(th - r0) <= 60.0 for h, th in heard_any))
        if known and hit / len(known) < _X3_CONTROL:
            unreadable += 1
            continue
        run: list[tuple[str, float]] = []
        for w, tw in oracle:
            confirmed += 1
            present = any(r0 - _X3_ROW <= tw <= r1 + _X3_ROW and any(like(w, x) for x in ws)
                          for r0, r1, ws in rows)
            if present:
                close(run, a)
                run = []
            else:
                lost += 1
                run.append((w, tw))
        close(run, a)
    # A3 vs A9: a hole in the first 30 s of a talk span is an opening lost over the outgoing
    # track; deeper in, it is a mid-block loss.
    at_onset = sum(1 for h in hole_list if h["into_span_s"] <= 30.0)
    return {"X3.confirmed_words": confirmed, "X3.lost_words": lost,
            "X3.lost_rate": _pct(lost / confirmed) if confirmed else None,
            "X3.holes": holes, "X3.holes_at_onset": at_onset,
            "X3.holes_mid_span": holes - at_onset,
            "X3.spans_unreadable": unreadable, "X3.spans": len(spans),
            "X3._examples": examples, "X3._holes": hole_list}


def _block_audit(show: dict) -> dict:
    """X2 — the block-open audit, re-decoding the audio at every published block (GPU)."""
    rid = show["recording_id"][:8]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.join(_ROOT, "worker"), _ROOT])}
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "tooling", "eval_block_starts.py"),
                        rid], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, cwd=_ROOT)
    out = r.stdout or ""
    m: dict = {}
    head = re.search(r"(\d+) of (\d+) blocks start with what the audio says", out)
    if head:
        m["X2.ok"], m["X2.blocks"] = int(head.group(1)), int(head.group(2))
    for name, key in (("LOST OPENING", "lost_opening"), ("DISPLACED HEAD", "displaced_head"),
                      ("PHANTOM HEAD", "phantom_head"), ("NO MATCH", "no_match"),
                      ("DRIFT", "drift"), ("UNREADABLE CLIP", "unreadable")):
        g = re.search(re.escape(name) + r"=(\d+)", out)
        m[f"X2.{key}"] = int(g.group(1)) if g else 0
    a11 = re.search(r"A11 \(anchor[^:]*: (\d+)", out)
    m["X2.a11"] = int(a11.group(1)) if a11 else None
    if not head:
        m["X2._error"] = (r.stderr or out)[-400:]
    return m


# ----------------------------------------------------------------------------- commands
def cmd_score(args) -> int:
    from _safe_write import Writer

    Writer.read_only("scoring the stored results of the corpus against the owner's labels")
    c = _client()
    shows = _select(args.keys)
    out = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "git": _git_head(), "free_ram_gb": _free_ram_gb(), "shows": {}}
    for s in shows:
        d = fetch(c, s["recording_id"])
        if d["recording"] is None:
            print(f"  {s['key']}: recording {s['recording_id'][:8]} not found — run `bind`")
            continue
        m = score_show(s, d)
        if d["job"]:
            clocks = _stage_data(c, d["job"]["id"])
            # All four clocks must be on record, or Phase 1 cannot place an instance on a seam.
            # RED on every chunked show before `runner.py` stored the merged ASR segments.
            m["H1.whisper_recorded"] = int(bool(clocks["whisper"]))
            m["H1.turns_recorded"] = int(bool(clocks["turns"]))
            m["H1.regions_recorded"] = int(bool(clocks["regions"]))
        if args.gpu:
            print(f"  {s['key']}: block-open audit (GPU)…")
            m.update(_block_audit(s))
            print(f"  {s['key']}: coverage audit (GPU)…")
            try:
                m.update(_coverage_audit(s, d))
            except Exception as exc:  # noqa: BLE001 — a probe failure must not lose the table
                m["X3._error"] = f"{type(exc).__name__}: {exc}"[:300]
        out["shows"][s["key"]] = m
    _print_table(out)
    path = args.out or os.path.join(
        RUNS, f"score-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(f"\nscore -> {os.path.relpath(path, _ROOT)}")
    return 0


def _git_head() -> str | None:
    r = subprocess.run(["git", "-C", _ROOT, "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", _ROOT, "status", "--porcelain", "--", "worker"],
                           capture_output=True, text=True).stdout.strip()
    return (r.stdout.strip() + ("+worker-dirty" if dirty else "")) if r.returncode == 0 else None


def _print_table(out: dict) -> None:
    keys = list(out["shows"])
    metrics = sorted({k for m in out["shows"].values() for k in m if not k.split(".")[-1]
                      .startswith("_") and not k.startswith("_")})
    w = max([12] + [len(k) for k in keys])
    print(f"\n{'metric':<34}" + "".join(f"{k:>{w + 2}}" for k in keys))
    for name in metrics:
        row = ""
        for k in keys:
            v = out["shows"][k].get(name)
            row += f"{'—' if v is None else v!s:>{w + 2}}"
        arrow = {1: "↑", -1: "↓"}.get(DIRECTION.get(name, 0), " ")
        print(f"{arrow} {name:<32}{row}")
    for k in keys:
        extra = {x: out["shows"][k][x] for x in ("_alignment", "E1._names", "X2._error",
                                                 "X3._examples", "X3._error", "X3._note")
                 if out["shows"][k].get(x)}
        if extra:
            print(f"  {k}: {json.dumps(extra, ensure_ascii=False)}")


def _stage_data(c, job_id: str) -> dict:
    """The four clocks as the pipeline produced them, before finalize reconciled them."""
    rows = c.table("pipeline_stages").select("name, data").eq("job_id", job_id) \
        .in_("name", ["asr_transcription", "diarization", "music_recognition"]).execute().data
    by = {r["name"]: (r.get("data") or {}) for r in rows or []}
    seg = (by.get("music_recognition") or {}).get("segmentation") or {}
    return {
        "whisper": [(float(x["start"]), float(x["end"]), x.get("text") or "")
                    for x in (by.get("asr_transcription") or {}).get("segments") or []],
        "turns": [(float(x["start"]), float(x["end"]), x.get("speaker"))
                  for x in (by.get("diarization") or {}).get("turns") or []],
        "regions": [(float(x["start"]), float(x["end"])) for x in seg.get("regions") or []],
        "windows": (by.get("music_recognition") or {}).get("matches") or [],
    }


def attribute_show(show: dict, d: dict, clocks: dict) -> dict:  # noqa: C901
    """Phase 1: put every failing instance on the seam where two clocks disagreed.

    Seams (SPEC-0020 *How it works now*):
      segmenter      the segmenter's own boundary is wrong against the owner's truth
      whisper/seg    Whisper decoded text inside a region the segmenter called music
      label          segmenter said music, the row/block was still published as host speech
      diar/seg       a block anchor came from a diarization turn, not from a segmenter boundary
      edge-moved     a published track edge is not the segmenter's (snap passes)
      shazam/seg     identity decided a boundary INSIDE one segmenter region
    An instance that fits none is printed as UNPLACED — a finding before any code.
    """
    rec = d["recording"] or {}
    dur = float(rec.get("duration_sec") or 0.0)
    truth = truth_for(show, dur)
    ev, win = truth["events"], truth["window"]
    regions = clocks["regions"]
    out: list[tuple[str, str, str]] = []  # (metric, seam, detail)
    if ev is None:
        return {"instances": out}
    t_music = _clip(_ivs(ev, "music"), win)
    t_speech = _clip(_ivs(ev, "speech"), win)

    def seg_music(a: float, b: float) -> float:
        return _inside(a, b, regions) / max(1e-6, b - a)

    # S2 — host rows inside truth music
    for x in d["transcripts"]:
        if x.get("segment_type") != "host_speech":
            continue
        a, b = float(x["start_sec"]), float(x["end_sec"])
        if _inside(a, b, t_music) <= 0.5 * max(1e-6, b - a):
            continue
        snippet = (x.get("content") or "")[:48]
        if seg_music(a, b) > 0.5:
            out.append(("S2", "label", f"{a:7.1f}s segmenter said music, row still host: "
                                       f"{snippet}"))
        else:
            out.append(("S2", "segmenter", f"{a:7.1f}s segmenter called this music TALK: "
                                           f"{snippet}"))
    # S2b — truth speech hidden as lyrics
    for x in d["transcripts"]:
        if x.get("segment_type") in ("host_speech", None):
            continue
        a, b = float(x["start_sec"]), float(x["end_sec"])
        if _inside(a, b, t_speech) > 0.5 * max(1e-6, b - a):
            seam = "label" if seg_music(a, b) <= 0.5 else "segmenter"
            out.append(("S2b", seam, f"{a:7.1f}s host words tagged {x.get('segment_type')}: "
                                     f"{(x.get('content') or '')[:40]}"))
    # S3 — block starts more than 2 s from the truth talk start
    speech_blocks = [b for b in rec.get("reading") or [] if b.get("kind") == "speech"]
    # S3 — every music -> talk onset in the truth, and where EACH clock puts it. Only real
    # onsets: a speech event preceded by music (or the show start). A speaker change inside a
    # talk span (rock120's K/I alternations) is a different question — P2's.
    order = sorted(ev, key=lambda e: float(e["start"]))
    onset_err: dict = {"published": [], "segmenter": [], "whisper": [], "diar": []}

    def nearest(values: list[float], at: float, within: float = 30.0) -> float | None:
        best_v = min(values, key=lambda v: abs(v - at), default=None)
        return best_v if best_v is not None and abs(best_v - at) <= within else None

    seg_ends = [r1 for _r0, r1 in regions]
    d_starts = [t0 for t0, _t1, _s in clocks["turns"]]
    for i, e in enumerate(order):
        if e["kind"] != "speech" or float(e["end"]) - float(e["start"]) < 2.0:
            continue
        if i > 0 and order[i - 1]["kind"] != "music":
            continue
        a, b = float(e["start"]), float(e["end"])
        if _ov(a, b, *win) <= 0:
            continue
        hit = [x for x in speech_blocks if _ov(float(x["t"]), float(x.get("end") or x["t"]), a, b)]
        bt = float(min(hit, key=lambda x: float(x["t"]))["t"]) if hit else None
        # Whisper's clock is the FIRST decoded word of this span — when the text begins.
        w_in = [w0 for w0, w1, _t in clocks["whisper"] if w1 > a - 2.0 and w0 < b]
        clock = {"published": bt, "segmenter": nearest(seg_ends, a) if a > 1.0 else 0.0,
                 "whisper": min(w_in) if w_in else None, "diar": nearest(d_starts, a)}
        for k, v in clock.items():
            if v is not None:
                onset_err[k].append(v - a)
        if bt is None or abs(bt - a) <= 2.0:
            continue
        # Which clock did the block take? The one closest to the BLOCK's start.
        took = min(((abs(v - bt), k) for k, v in clock.items()
                    if k != "published" and v is not None), default=(99.0, "?"))
        best = min(((abs(v - a), k) for k, v in clock.items()
                    if k != "published" and v is not None), default=(99.0, "?"))
        seam = {"diar": "diar/seg", "whisper": "whisper/seg", "segmenter": "segmenter"}.get(
            took[1], "UNPLACED") if took[0] <= 1.0 else "UNPLACED"
        out.append(("S3", seam, f"{a:7.1f}s block at {bt:.1f} ({bt - a:+.1f}s) took the "
                                f"{took[1]} clock; nearest to truth: {best[1]} "
                                f"({best[0]:.1f}s off)"))
    onset_summary = {}
    for k, errs in onset_err.items():
        if errs:
            onset_summary[k] = {"n": len(errs),
                                "median_abs": round(statistics.median(abs(x) for x in errs), 2),
                                "p90_abs": _p([abs(x) for x in errs], 0.9),
                                "bias": round(statistics.median(errs), 2)}
    # T — track edges and identities against the segmenter's regions
    for t in d["tracks"]:
        t0, t1 = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
        host = [r for r in regions if _ov(t0, t1, *r) > 0.5 * max(1e-6, t1 - t0)]
        if not host:
            out.append(("T", "segmenter", f"{t0:7.1f}s track {t.get('artist')!r} lies in no "
                                          "segmenter region"))
            continue
        r0, r1 = host[0]
        if abs(t0 - r0) > 2.0 and not any(abs(t0 - float(u.get("end_sec") or 0)) < 0.5
                                          for u in d["tracks"] if u is not t):
            out.append(("T", "edge-moved", f"{t0:7.1f}s track start is {t0 - r0:+.1f}s from its "
                                           f"region ({t.get('artist')!r})"))
    for r0, r1 in regions:
        inside = [t for t in d["tracks"] if _ov(float(t["start_sec"]),
                                                float(t.get("end_sec") or 0), r0, r1) > 10.0]
        if len(inside) > 1:
            names = [f"{(t.get('artist') or '—')[:18]}" for t in inside]
            out.append(("T", "shazam/seg", f"{r0:7.1f}s one region, {len(inside)} tracks: "
                                           f"{' | '.join(names)}"))
    # whisper/seg — decoded text inside a segmenter music region (the input the labels then fight)
    decoded_in_music = sum(1 for w0, w1, _t in clocks["whisper"] if seg_music(w0, w1) > 0.5)
    counts: dict = {}
    for metric, seam, _ in out:
        counts[f"{metric}:{seam}"] = counts.get(f"{metric}:{seam}", 0) + 1
    return {"instances": out, "counts": counts, "whisper_segments_in_music": decoded_in_music,
            "whisper_segments": len(clocks["whisper"]), "onset_clocks": onset_summary}


def cmd_attribute(args) -> int:
    from _safe_write import Writer

    Writer.read_only("placing every failing instance on the seam where two clocks disagreed")
    c = _client()
    total: dict = {}
    for s in _select(args.keys):
        d = fetch(c, s["recording_id"])
        job = d["job"] or {}
        if job.get("status") != "completed":
            print(f"\n== {s['key']}: latest job is {job.get('status')!r} — skipped")
            continue
        r = attribute_show(s, d, _stage_data(c, job["id"]))
        print(f"\n== {s['key']}  (Whisper segments decoded inside segmenter music: "
              f"{r.get('whisper_segments_in_music')} of {r.get('whisper_segments')})")
        for k, v in (r.get("onset_clocks") or {}).items():
            print(f"  onset clock {k:<10} n={v['n']:<3} median |err| {v['median_abs']:>6}s  "
                  f"p90 {v['p90_abs']:>6}s  bias {v['bias']:+.2f}s")
        for metric, seam, detail in r["instances"][: args.limit]:
            print(f"  {metric:<4} {seam:<12} {detail}")
        if len(r["instances"]) > args.limit:
            print(f"  … {len(r['instances']) - args.limit} more")
        for k, v in (r.get("counts") or {}).items():
            total[k] = total.get(k, 0) + v
    print("\n== corpus total, by metric:seam")
    for k, v in sorted(total.items(), key=lambda kv: -kv[1]):
        print(f"  {v:5}  {k}")
    return 0


def cmd_span_decode(args) -> int:  # noqa: C901 — a probe, read top to bottom
    """SPEC-0020 Phase 2 gate: decode every talk span from its DIARIZATION onset, two ways.

    (a) `vad_filter=True` — production; (b) `vad_filter=False` — the segmenter already said it
    is talk, so Whisper's own VAD has nothing left to decide. For each span: how many of the
    words the two-grid oracle confirms and the ARCHIVE lacks come back (recovery), and how many
    words the decode emits that the oracle never heard at that second (possible invention —
    loss beats invention, so this number decides as much as the first).
    """
    from difflib import SequenceMatcher

    from _safe_write import Writer
    from app.core.config import get_settings
    from app.core.supabase import download_to_tempfile
    from app.pipeline.stages.asr import _get_model, oracle_agree, oracle_grids
    from faster_whisper.audio import decode_audio

    Writer.read_only("decoding each talk span from its voice onset, with and without Whisper VAD")
    c = _client()
    s = get_settings()
    model = _get_model()

    def norm(w: str) -> str:
        return re.sub(r"[^\w]+", "", (w or "").lower().replace("ё", "е"))

    def like(a: str, b: str) -> bool:
        return a == b or SequenceMatcher(None, a, b).ratio() >= 0.8

    total: dict = {}
    for show in _select(args.keys):
        d = fetch(c, show["recording_id"])
        rec = d["recording"] or {}
        truth = truth_for(show, float(rec.get("duration_sec") or 0))
        if truth["events"] is None or not show.get("truth", {}).get("segmentation"):
            print(f"  {show['key']}: no hand split — skipped")
            continue
        clocks = _stage_data(c, d["job"]["id"])
        src = (d["job"].get("payload") or {}).get("source") or show["storage"]
        samples = decode_audio(download_to_tempfile(c, src.get("bucket") or "raw-audio",
                                                    src["path"]), sampling_rate=16000)
        lang = rec.get("language") or show.get("language")

        def dec(a: float, b: float, vad: bool) -> list[tuple[str, float]]:
            clip = samples[int(max(0.0, a) * 16000):int(b * 16000)]
            if len(clip) < 16000:
                return []
            kw = ({"vad_filter": True,
                   "vad_parameters": {"max_speech_duration_s": s.whisper_max_speech_s}}
                  if vad else {"vad_filter": False})
            segs, _ = model.transcribe(clip, language=lang, word_timestamps=True,
                                       condition_on_previous_text=False,
                                       beam_size=s.whisper_beam_size, temperature=0.0, **kw)
            return [(norm(w.word), max(0.0, a) + w.start) for sg in segs
                    if float(getattr(sg, "no_speech_prob", 0) or 0) < s.whisper_max_no_speech
                    for w in (getattr(sg, "words", None) or []) if len(norm(w.word)) >= 3]

        rows = [(float(x["start_sec"]), float(x["end_sec"]),
                 [norm(w) for w in (x.get("content") or "").split() if len(norm(w)) >= 3])
                for x in d["transcripts"]]
        seg_ends = [r1 for _r0, r1 in clocks["regions"]]
        res = {"spans": 0, "missing": 0, "rec_a": 0, "rec_b": 0, "words_a": 0, "words_b": 0,
               "unconf_a": 0, "unconf_b": 0}
        for e in truth["events"]:
            if e["kind"] != "speech" or float(e["end"]) - float(e["start"]) < 5.0:
                continue
            ta, tb = float(e["start"]), float(e["end"])
            # The onset from PIPELINE clocks only: the segmenter's music end nearest this span,
            # pulled back to the first diarization turn starting within 10 s before it.
            edge = min(seg_ends, key=lambda v: abs(v - ta), default=ta) if ta > 1 else 0.0
            near = [t0 for t0, t1, _sp in clocks["turns"] if edge - 10.0 <= t0 <= edge + 5.0]
            onset = min(near) if near else edge
            a, b = max(0.0, onset - 0.3), tb
            clips_a, clips_b = oracle_grids(a, b)
            grid_a = [w for x0, x1 in clips_a for w in dec(x0, x1, True)]
            grid_b = [w for x0, x1 in clips_b for w in dec(x0, x1, True)]
            heard = grid_a + grid_b
            oracle = oracle_agree(grid_a, grid_b, like)
            missing = [(w, tw) for w, tw in oracle if not any(
                r0 - _X3_ROW <= tw <= r1 + _X3_ROW and any(like(w, x) for x in ws)
                for r0, r1, ws in rows)]
            res["spans"] += 1
            res["missing"] += len(missing)
            for tag, vad in (("a", True), ("b", False)):
                out = dec(a, b, vad)
                res[f"words_{tag}"] += len(out)
                res[f"rec_{tag}"] += sum(1 for w, tw in missing
                                         if any(abs(tw - to) <= 3.0 and like(w, wo)
                                                for wo, to in out))
                res[f"unconf_{tag}"] += sum(1 for wo, to in out
                                            if not any(abs(to - th) <= 3.0 and like(wo, wh)
                                                       for wh, th in heard))
            if missing and args.verbose:
                print(f"    {show['key']} {ta:7.1f}s onset {onset:7.1f} · missing "
                      f"{len(missing)}: {' '.join(w for w, _t in missing[:8])}")
        total[show["key"]] = res
        print(f"  {show['key']:<8} spans {res['spans']:3} · archive lacks {res['missing']:4} "
              f"confirmed words · recovered (a) VAD on {res['rec_a']:4}  (b) VAD off "
              f"{res['rec_b']:4} · unconfirmed words emitted (a) {res['unconf_a']}/"
              f"{res['words_a']}  (b) {res['unconf_b']}/{res['words_b']}")
    path = os.path.join(RUNS, f"span-decode-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(total, ensure_ascii=False, indent=2) + "\n")
    print(f"-> {os.path.relpath(path, _ROOT)}")
    return 0


def cmd_replay_2a(args) -> int:
    """Step 2a replayed on a show's STORED stage rows — real audio, real clocks, no DB write.

    For iterating on the pass between full e2e runs: the main decode, the turns and the
    segmentation of the latest completed job go through `decode_talk_spans` as the runner
    would call it, and the result is scored on the axes the first e2e run of 2a failed —
    WER against the owner's verified text, host separation on rock120, loops, control refusals.
    The acceptance is still the full `run` + `score`; this only says whether to start one.
    """
    from _safe_write import Writer
    from app.core.config import get_settings
    from app.core.supabase import download_to_tempfile
    from app.pipeline.finalize import _assign_speakers
    from app.pipeline.stages.asr import decode_talk_spans
    from eval_speech import edit_distance, words
    from faster_whisper.audio import decode_audio

    Writer.read_only("replaying the talk-span pass on stored stage rows")
    c = _client()
    s = get_settings()
    for show in _select(args.keys):
        d = fetch(c, show["recording_id"])
        job = d["job"] or {}
        rows = c.table("pipeline_stages").select("name, data").eq("job_id", job["id"]) \
            .in_("name", ["asr_transcription", "diarization", "music_recognition"]).execute().data
        by = {r["name"]: r.get("data") or {} for r in rows or []}
        asr_d = by.get("asr_transcription") or {}
        if not asr_d.get("segments"):
            print(f"  {show['key']}: no stored main decode — skipped")
            continue
        src = (job.get("payload") or {}).get("source") or show["storage"]
        samples = decode_audio(download_to_tempfile(c, src.get("bucket") or "raw-audio",
                                                    src["path"]), sampling_rate=16000)
        info = decode_talk_spans(samples, asr_d, by.get("music_recognition") or {},
                                 by.get("diarization") or {}, s, asr_d.get("language"))
        before, after = asr_d["segments"], info.get("segments") or asr_d["segments"]
        line = (f"  {show['key']:<10} spans {info['n_decoded']}/{info['n_spans']} · rows "
                f"{info['rows_replaced']}->{info['rows_added']} (kept {info['rows_kept']})"
                f" · loops {info['loops_dropped']}"
                f" · refused by control {info['rejected_control']}")
        sp = (show.get("truth") or {}).get("speech")
        if sp:
            with io.open(os.path.join(_ROOT, sp), encoding="utf-8") as f:
                st = json.load(f)
            for tag, segs in (("main", before), ("2a", after)):
                wd = we = 0
                for seg in st["segments"]:
                    got = " ".join(r.get("text") or "" for r in segs
                                   if _ov(float(r["start"]), float(r["end"]),
                                          float(seg["start"]), float(seg["end"])) > 0)
                    dist = _semi_global if seg.get("fragment") else edit_distance
                    tw = words(seg["text"])
                    wd, we = wd + len(tw), we + dist(tw, words(got))
                line += f" · WER {tag} {_pct(we / max(1, wd))}%"
        truth = truth_for(show, float((d["recording"] or {}).get("duration_sec") or 0))
        if truth.get("hosts"):
            turns = (by.get("diarization") or {}).get("turns") or []
            for tag, segs in (("main", before), ("2a", after)):
                spk = _assign_speakers(segs, turns)
                pseudo = [{"start_sec": r["start"], "end_sec": r["end"], "speaker_id": k}
                          for r, k in zip(segs, spk)]
                h = _score_two_hosts(truth["events"], truth["window"], pseudo)
                line += f" · hosts {tag} {h.get('P2.host_K_recall')}/{h.get('P2.host_I_recall')}"
        print(line)
    return 0


def cmd_coverage(args) -> int:
    """X3 alone, with every hole listed — the A3-vs-A9 question without a whole score run."""
    from _safe_write import Writer

    Writer.read_only("re-decoding every talk span on two grids and listing what the archive lacks")
    c = _client()
    for s in _select(args.keys):
        d = fetch(c, s["recording_id"])
        r = _coverage_audit(s, d)
        print(f"\n== {s['key']}: {r.get('X3.lost_words')} of {r.get('X3.confirmed_words')} "
              f"confirmed words missing · holes {r.get('X3.holes')} "
              f"(onset {r.get('X3.holes_at_onset')}, mid-span {r.get('X3.holes_mid_span')})")
        for h in r.get("X3._holes") or []:
            print(f"  {h['at']:8.1f}s  +{h['into_span_s']:6.1f}s into span  "
                  f"{h['words']:3} words  {h['text']}")
    return 0


def _floor(name: str) -> float:
    """The smallest move `diff` treats as real, whatever two runs happened to agree on. Two
    samples cannot estimate a spread, so a metric that did not move between them still gets a
    floor: one unit for a count, a second for a time, a point for a percentage — all 1.0 in
    the units each metric is stored in — and 0.2 for an RTF."""
    return 0.2 if name == "H1.asr_rtf" else 1.0


def cmd_noise(args) -> int:
    """Tolerances from two runs of the SAME code: per show and metric, the larger of the
    observed move and the floor. A show whose job did not complete in a run is skipped."""
    runs = []
    for p in args.runs:
        with io.open(p, encoding="utf-8") as f:
            runs.append(json.load(f))
    tol: dict = {}
    for show in sorted(set().union(*[r["shows"] for r in runs])):
        ok = [r["shows"][show] for r in runs
              if show in r["shows"] and r["shows"][show].get("H1.completed") == 1]
        tol[show] = {}
        for name in sorted(set().union(*[set(m) for m in ok]) if ok else []):
            vals = [m[name] for m in ok if isinstance(m.get(name), (int, float))
                    and not isinstance(m.get(name), bool)]
            if name.startswith("_") or not vals:
                continue
            tol[show][name] = round(max(max(vals) - min(vals), _floor(name)), 2)
        print(f"  {show:<11} {len(ok)} usable run(s); widest: " + ", ".join(
            f"{k}±{v}" for k, v in sorted(tol[show].items(), key=lambda kv: -kv[1])[:4]))
    with io.open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(tol, ensure_ascii=False, indent=2) + "\n")
    print(f"noise -> {args.out}")
    return 0


def cmd_diff(args) -> int:
    with io.open(args.a, encoding="utf-8") as f:
        a = json.load(f)
    with io.open(args.b, encoding="utf-8") as f:
        b = json.load(f)
    tol = {}
    if args.noise:
        with io.open(args.noise, encoding="utf-8") as f:
            tol = json.load(f)
    worse = better = 0
    print(f"A = {args.a}  ({a.get('git')})\nB = {args.b}  ({b.get('git')})\n")
    for show in sorted(set(a["shows"]) | set(b["shows"])):
        ma, mb = a["shows"].get(show, {}), b["shows"].get(show, {})
        lines = []
        for name in sorted(set(ma) | set(mb)):
            if name.startswith("_") or name.split(".")[-1].startswith("_"):
                continue
            va, vb = ma.get(name), mb.get(name)
            if va == vb or not all(isinstance(v, (int, float)) for v in (va, vb)):
                if va != vb:
                    lines.append(f"    {name:<34} {va!s:>10} -> {vb!s:<10}")
                continue
            d = DIRECTION.get(name, 0)
            delta = vb - va
            noise = float((tol.get(show) or {}).get(name, 0.0))
            if d and abs(delta) > noise:
                good = (delta > 0) == (d > 0)
                worse += not good
                better += good
                mark = "better" if good else "WORSE"
            else:
                mark = "" if d else "info"
            lines.append(f"    {name:<34} {va!s:>10} -> {vb!s:<10} {mark}")
        if lines:
            print(f"  {show}")
            print("\n".join(lines))
    print(f"\n{better} better, {worse} WORSE (beyond noise)")
    return 1 if worse else 0


def cmd_snapshot(args) -> int:
    c = _client()
    stamp = args.stamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    for s in _select(args.keys):
        _snapshot_one(c, s, stamp)
    return 0


def _snapshot_one(c, show: dict, stamp: str) -> str:
    rid = show["recording_id"]
    d = fetch(c, rid, with_words=True)
    rec_full = (c.table("recordings").select("id, title, article, summary, reading, language, "
                                             "duration_sec, loudness, metadata")
                .eq("id", rid).limit(1).execute().data or [None])[0]
    d["recording"] = rec_full
    for table in ("reading_overrides", "track_overrides"):
        d[table] = _all(lambda t=table: c.table(t).select("*").eq("recording_id", rid))
    path = os.path.join(RUNS, "snapshots", stamp, f"{show['key']}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"  snapshot {show['key']:<11} {len(d['transcripts'])} rows, {len(d['tracks'])} tracks,"
          f" {len(d['reading_overrides'])}+{len(d['track_overrides'])} overrides -> "
          f"{os.path.relpath(path, _ROOT)}")
    return path


def cmd_run(args) -> int:
    from _safe_write import Writer

    w = Writer(sys.argv)
    c = _client()
    shows = _select(args.keys)
    busy = c.table("jobs").select("id, recording_id, type, status").in_("status", list(_BUSY)) \
        .execute().data or []
    if busy:
        print("REFUSED — the worker is not idle (serial runs only, SPEC-0020 Part 1):")
        for j in busy:
            print(f"    {j['type']:<22} {j['status']:<9} recording {str(j['recording_id'])[:8]}")
        return 2
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = {"stamp": stamp, "git": _git_head(), "timeline": args.timeline, "shows": {}}
    for s in shows:
        if not w.enabled:
            w.skipped(f"re-process {s['key']} ({s['recording_id'][:8]}) in place",
                      "full transcribe, force_music_recognition, then entity resolution")
            continue
        _snapshot_one(c, s, stamp)
        ram = _free_ram_gb()
        job = _enqueue(c, s["recording_id"], args.timeline)
        print(f"  {s['key']:<11} job {job['id'][:8]} queued · free RAM {ram} GB")
        t0 = time.time()
        final = _wait(c, job["id"], timeout_s=max(3600.0, 3.0 * float(
            (fetch(c, s["recording_id"])["recording"] or {}).get("duration_sec") or 0)))
        er = _wait_entity_resolution(c, s["recording_id"], job["created_at"])
        log["shows"][s["key"]] = {"job": job["id"], "status": final, "entity_resolution": er,
                                  "free_ram_gb_at_start": ram,
                                  "wall_min": round((time.time() - t0) / 60.0, 1)}
        print(f"  {s['key']:<11} {final} in {log['shows'][s['key']]['wall_min']} min "
              f"(entity resolution: {er})")
        if final != "completed":
            print("  stopping: a failed show is a finding, not something to run past")
            break
    w.summary()
    if w.enabled:
        path = os.path.join(RUNS, f"run-{stamp}.json")
        with io.open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(log, ensure_ascii=False, indent=2) + "\n")
        print(f"run log -> {os.path.relpath(path, _ROOT)}")
    return 0


def _enqueue(c, rid: str, timeline: str | None = None) -> dict:
    import asyncio

    from arq import create_pool
    from arq.connections import RedisSettings

    from shared.contracts.job import CURRENT_PAYLOAD_VERSION

    prev = _latest_transcribe_job(c, rid)
    if not prev:
        raise SystemExit(f"{rid[:8]}: no prior transcribe job — no upload payload to reuse")
    payload = {**(prev["payload"] or {}), "force_music_recognition": True}
    # SPEC-0020: the arm under test, per job; absent = the worker's own setting. Always written,
    # so a re-run never inherits the previous run's arm from the copied payload.
    payload["pipeline_timeline"] = timeline
    job = c.table("jobs").insert({
        "recording_id": rid, "type": "transcribe_broadcast", "status": "queued",
        "payload": payload, "payload_version": CURRENT_PAYLOAD_VERSION,
        "user_id": prev.get("user_id"), "source": prev.get("source") or "manual",
    }).execute().data[0]

    async def _signal():
        pool = await create_pool(RedisSettings.from_dsn(
            os.environ.get("REDIS_URL", "redis://localhost:6397")))
        await pool.enqueue_job("process_job", str(job["id"]))
        await pool.aclose()

    asyncio.run(_signal())
    return job


def _wait(c, job_id: str, timeout_s: float) -> str:
    t_end = time.time() + timeout_s
    last = None
    while time.time() < t_end:
        row = c.table("jobs").select("status").eq("id", job_id).limit(1).execute().data[0]
        if row["status"] != last:
            last = row["status"]
            print(f"      {datetime.now().strftime('%H:%M:%S')} {last}")
        if last in _TERMINAL:
            return last
        time.sleep(20)
    return f"timeout({last})"


def _wait_entity_resolution(c, rid: str, after: str, timeout_s: float = 1800.0) -> str:
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        rows = c.table("jobs").select("status").eq("recording_id", rid) \
            .eq("type", "entity_resolution").gt("created_at", after) \
            .order("created_at", desc=True).limit(1).execute().data
        if rows and rows[0]["status"] in _TERMINAL:
            return rows[0]["status"]
        if not rows and time.time() > t_end - timeout_s + 300:
            return "none enqueued"
        time.sleep(15)
    return "timeout"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("bind")
    p = sub.add_parser("score")
    p.add_argument("keys", nargs="*")
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--out")
    p = sub.add_parser("snapshot")
    p.add_argument("keys", nargs="*")
    p.add_argument("--stamp")
    p = sub.add_parser("run")
    p.add_argument("keys", nargs="*")
    p.add_argument("--write", action="store_true")
    p.add_argument("--timeline", choices=["v1", "v2"],
                   help="SPEC-0020 arm for these jobs; omitted = the worker's setting")
    p = sub.add_parser("attribute")
    p.add_argument("keys", nargs="*")
    p.add_argument("--limit", type=int, default=40)
    p = sub.add_parser("span-decode")
    p.add_argument("keys", nargs="*")
    p.add_argument("--verbose", action="store_true")
    p = sub.add_parser("replay-2a")
    p.add_argument("keys", nargs="*")
    p = sub.add_parser("coverage")
    p.add_argument("keys", nargs="*")
    p = sub.add_parser("noise")
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--noise", help="json {show: {metric: tolerance}} from two baseline runs")
    args = ap.parse_args()
    return {"bind": cmd_bind, "score": cmd_score, "snapshot": cmd_snapshot, "run": cmd_run,
            "attribute": cmd_attribute, "coverage": cmd_coverage, "noise": cmd_noise,
            "span-decode": cmd_span_decode, "replay-2a": cmd_replay_2a,
            "diff": cmd_diff}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())

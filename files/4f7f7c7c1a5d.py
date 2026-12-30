"""Transcribe finalizer (P4 + P5 + P6).

Persists the full transcribe result: real ASR segments (`stages/asr.py`) each assigned
to the diarized speaker who spoke it (`stages/diarization.py`, by max temporal
overlap), the distinct anonymous `speakers` (`SPEAKER_00..`), and the recognized music
`tracks` (`stages/music.py`, consecutive identical matches deduped into timecoded
spans). Idempotent: `clear_results` runs first, so retries / re-runs never duplicate.
"""

from app.core.config import get_settings
from app.pipeline.assemble import assemble_blocks, classify_for_reading
from app.pipeline.hallucinations import drop_hallucinations
from app.pipeline.host import (
    mean_embedding,
    merge_similar_speakers,
    resolve_host_match,
)
from app.pipeline.inserts import (
    promo_covered_track_indexes,
)
from app.pipeline.tracks import dedup_tracks
from app.pipeline.types import (
    WindowMatch,
    inside_frac,
    music_regions,
    music_turn_stats,
)
from app.repositories.results_repo import ResultsRepository
from supabase import Client


def _assign_speakers(asr_segments: list[dict], turns: list[dict]) -> list[int | None]:
    """For each ASR segment, the diarized speaker int with the greatest temporal
    overlap with the segment's [start, end] — or None if no turn overlaps it."""
    assigned: list[int | None] = []
    for seg in asr_segments:
        s_start = float(seg.get("start") or 0.0)
        s_end = float(seg.get("end") or 0.0)
        best_spk: int | None = None
        best_overlap = 0.0
        for turn in turns:
            overlap = min(s_end, turn["end"]) - max(s_start, turn["start"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_spk = turn["speaker"]
        assigned.append(best_spk)
    return assigned


def _vector_literal(vec: list) -> str:
    """pgvector text input format: '[f1,f2,...]' (guaranteed-castable via PostgREST)."""
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _match_host_voiceprint(client, recording_id, host_int, remap, voice, settings) -> dict | None:
    """host-identification-plan Phase 3: match the picked host's voiceprint against known hosts
    (`match_speaker_hosts` kNN over `hosts.centroid`) and, on a confident match, PROPOSE it as
    the recording's host (`recording_people`, status='proposed', source='voiceprint'). The
    public link (`speakers.host_id`) stays moderator-gated. Best-effort — an empty host store or
    a missing voice stage yields None and never fails finalize. Returns the match for telemetry.
    """
    if host_int is None:
        return None
    vecs = [
        e["vector"]
        for e in ((voice or {}).get("embeddings") or [])
        if e.get("vector") and remap.get(int(e["speaker"]), int(e["speaker"])) == host_int
    ]
    vp = mean_embedding(vecs)
    if vp is None:
        return None
    try:
        cands = (
            client.rpc(
                "match_speaker_hosts",
                {"query_embedding": _vector_literal(vp), "match_count": 5},
            ).execute().data
            or []
        )
    except Exception:  # noqa: BLE001 — no host store / RPC absent: degrade, never fail finalize
        return None
    match = resolve_host_match(
        cands, max_distance=settings.host_match_max_distance, margin=settings.host_match_margin
    )
    if match is None or not match.host_id:
        return None
    # A PostgREST upsert is ON CONFLICT DO UPDATE over every column supplied, so writing
    # status='proposed' unconditionally reset a row a moderator had CONFIRMED (and replaced
    # their host_id with this run's guess). `hosts_repo.confirm_voiceprint_proposal` guards
    # exactly this; finalize did not. Read the verdict first — a human decision outranks a
    # re-run of the machine that proposed it.
    try:
        existing = (
            client.table("recording_people").select("status")
            .eq("recording_id", recording_id).eq("name", match.name or "Host")
            .eq("role", "host").limit(1).execute().data or []
        )
        if existing and (existing[0].get("status") or "") in ("confirmed", "rejected"):
            return {"host_id": match.host_id, "name": match.name,
                    "distance": round(match.distance, 4), "kept_human_verdict": True}
        client.table("recording_people").upsert(
            {
                "recording_id": recording_id, "name": match.name or "Host", "role": "host",
                "host_id": match.host_id, "source": "voiceprint", "status": "proposed",
            },
            on_conflict="recording_id,name",
        ).execute()
    except Exception:  # noqa: BLE001 — the docstring promises best-effort; the write sat
        return None    # OUTSIDE the try, so a PostgREST hiccup aborted finalize mid-way
    return {"host_id": match.host_id, "name": match.name, "distance": round(match.distance, 4)}


def performing_clusters(turns, music, settings, host_int=None) -> tuple[set, dict]:
    """SPEC-0010: the diarization clusters that are a PERFORMER, not a person on the show. Pure.

    Measured non-music air-time per cluster on every recording that has ground truth — the
    quantity this rule turns on:

        humans   760.8s  3585.8s  540.0s  643.7s      share of turns inside a region  0-23%
        songs     99.2s     7.7s    0.0s    8.2s ...  share                          88-100%

    Nothing lies between. A cluster is a performer when ALL of these hold:

      * its share of turns inside a music region is at least `speaker_music_cluster_frac` (0.80);
      * it holds less than `speaker_music_max_open_s` (120 s) OUTSIDE the regions — the measured
        gap is 99 s against 540 s, so this is a separator, not a tuned number;
      * it has at least 5 turns and 30 s of air-time. **A small cluster is not judged at all.**
        Music regions are the COMPLEMENT of the talk runs that survived
        `segmentation_min_talk_s = 12.0`, so a cluster of three 6-second turns is 100 % "inside
        music" BY CONSTRUCTION — a brief guest, a phone-in or a jingle voice looks exactly like a
        song to this signal. The smallest measured song cluster is 8 turns / 56 s, so the floor
        costs nothing real and buys the one case the signal cannot see. (/code-review, 2026-09-17.)
      * it is not the cluster `pick_host` chose.

    **The unit is the CLUSTER, not the turn**, and that is the whole difference from the withdrawn
    SPEC-0008. A host's short back-announce inside a song belongs to the HOST's cluster, which
    measures 0-23 %, so this never touches it — where removing TURNS deleted exactly those and made
    `classify_block_type` publish host speech as lyrics. Nothing here modifies `turns`.

    A first version kept exactly ONE cluster (the largest non-music) instead of using an absolute
    ceiling. Review found both ways it fails: a second real voice over the same beds is suppressed
    because only one is protected, and a fuzzily-segmented song cluster can BE the largest and turn
    the guard into a no-op. An absolute ceiling has neither shape.

    Known limitation, registered rather than fixed: two hosts who BOTH hold under 120 s outside the
    music for a whole show would both be suppressed. `performing_s` and `n_performing` in the job
    result are how that becomes visible.
    """
    info = {"n_clusters": 0, "n_performing": 0, "performing_s": 0.0,
            "kept_open_s": 0.0, "skipped": ""}
    by: dict[int, list] = {}
    for t in turns or []:
        spk = t.get("speaker")
        if spk is not None:
            by.setdefault(int(spk), []).append(t)
    info["n_clusters"] = len(by)
    frac = float(settings.speaker_music_cluster_frac)
    if not 0.0 < frac <= 1.0:
        # `music_turn_stats` grew this refusal after review found that a threshold meaning "do not
        # look" instead reported the whole show as singing. The same hole, one import away.
        info["skipped"] = "threshold-disabled"
        return set(), info
    if len(by) < 2:
        info["skipped"] = "fewer-than-two-clusters"
        return set(), info

    open_s: dict[int, float] = {}
    out: set[int] = set()
    perf_s: dict[int, float] = {}
    for spk, ts in by.items():
        st = music_turn_stats(ts, music, settings)
        if st["not_measured"]:
            info["skipped"] = st["not_measured"]
            return set(), info
        open_s[spk] = st["total_s"] - st["music_turns_s"]
        perf_s[spk] = st["music_turns_s"]
        if (st["n_music_turns"] / len(ts) >= frac
                and open_s[spk] < settings.speaker_music_max_open_s
                and len(ts) >= 5 and st["total_s"] >= 30.0
                and spk != host_int):
            out.add(spk)
    if len(out) == len(by):
        # Nobody left. A recorded concert or a continuous mix has no host to protect and must
        # publish what it has.
        info["skipped"] = "every-cluster-is-a-performer"
        return set(), info
    info["n_performing"] = len(out)
    info["performing_s"] = round(sum(perf_s[s] for s in out), 1)
    info["kept_open_s"] = round(max((v for k, v in open_s.items() if k not in out), default=0.0), 1)
    return out, info


# Characters that never take a space before them, so a stranded head joined to a successor
# opening with one is a single word Whisper split, not two words. Deliberately short: a dash
# («—») DOES take a space in Russian and is not here.
_ATTACHING = frozenset("-‑,.;:!?)»")


def _is_part(v) -> bool:
    """A usable `utt_part`: a real integer. `bool` is an `int` in Python and must not pass —
    `utt_part: true` in a hand-written stage row would make `False + 1 == True` look adjacent."""
    return isinstance(v, int) and not isinstance(v, bool)


def restrand_gap_splits(segments: list[dict], music, settings) -> tuple[list[dict], dict]:
    """SPEC-0011 (defect A10): publish a word where it was spoken. Pure.

    `AsrTranscription` decodes with `vad_filter=True`, so faster-whisper hands Whisper the audio
    with the silences removed and maps the timestamps back. A word decoded immediately after a
    long removed silence can be mapped onto the END of the previous speech region — 18 seconds
    early on `79f9308a`. `_segment_rows` then splits the segment at that word gap, which is what
    stops the WHOLE sentence from being dated at the early time, and leaves its first word there:

        15.69 - 16.53  «Еще»                                  inside Deep Purple — Lazy
        34.48 - 37.94  «раз всю почтеннейшую публику приветствуем»

    One row of the host's sentence published inside a song and attributed to a singer, and a
    sentence that starts mid-phrase. **The stranded row is the product of that mitigation, not a
    failure of it** — and everything downstream is correct on a wrong input: the row sits in a
    track span so `classify_block_type` answers `sung_lyrics`, it overlaps the singing cluster so
    `_assign_speakers` gives it that speaker.

    The fact that makes this a RULE and not a guess: the two rows came from ONE Whisper segment.
    Re-decoded from the real audio with the production settings, segment [2] is 15.69-37.94 and
    reads «Еще раз всю почтеннейшую публику приветствуем» with a single 17.95 s word gap inside
    it (`tooling/probe_strand_origin.py`). Whisper believed they were one utterance and was right;
    only its timestamps were wrong. So `_segment_rows` records the cut (`utt`, `utt_part`) and
    this pass undoes it where the evidence says it hurt.

    A row moves onto its successor when ALL of these hold:

      * both came from the same Whisper segment and are ADJACENT within it (`utt_part` + 1) and
        adjacent in the list — a hallucination dropped between them breaks both, and rejoining
        across a deletion would glue text that was never adjacent;
      * they are in time order, and the earlier row is at most `asr_strand_max_words` words;
      * the earlier row sits in a music region and is the ONLY row that lives in it. That
        isolation is what separates a mis-mapped word from a lyric, and it is measured, not
        reasoned: across the two hand-split shows every one of the fourteen stranded heads is
        alone in its song, while the one genuinely transcribed song holds seventeen rows;
      * the successor lies less than `asr_strand_in_music_frac` inside music. NOT "starts
        outside every region": the region's end is the segmenter's estimate of where the song
        stops and it overshoots, so four of the five real successors on one show begin a tenth
        of a second before their region closes.

    The text is prepended to the successor, which keeps its own start; the stranded row is
    dropped. **Words are only re-anchored, never invented or deleted** — the recording's word
    count is invariant, which `verify_text_properties` asserts over generated input.

    What it must refuse, and why each refusal is load-bearing:

      * **A3's case.** A DJ shouting over a track outro is real speech and belongs where it is.
        An independent utterance is its own Whisper segment, so it carries no pairing and this
        never sees it. A3 is about such text being LOST; this must not start deleting the cases
        where it survived.
      * **Real sung lyrics** (defect C2's territory). A lyric line is not the head of the next
        segment, so the pairing test excludes it.
      * **Acting blind.** No segmentation payload, a non-`vad` engine or no regions means the
        rule does not run, and `info["skipped"]` says which.

    Returns `(rows, info)` with `info = {n_restranded, restranded_words, near_miss, skipped}`.
    `near_miss` counts pairs that satisfied everything EXCEPT the isolation test, so a show that
    transcribes its songs is distinguishable from a show with nothing to repair — both otherwise
    report zero, which is defect G4's shape. The input
    dicts are never mutated: the merged row is a copy, so the stage payload this reads stays
    exactly what the ASR stage produced and a second finalize of the same job is identical.
    """
    info = {"n_restranded": 0, "restranded_words": 0, "near_miss": 0, "skipped": ""}
    regions, why = music_regions(music)
    if why:
        info["skipped"] = why
        return list(segments), info
    frac = float(settings.asr_strand_in_music_frac)
    max_words = int(settings.asr_strand_max_words)
    if not 0.0 < frac <= 1.0 or max_words <= 0:
        # A threshold meaning "do not look" must not act on everything. `music_turn_stats` grew
        # the same refusal after review found a 0 threshold reporting a whole show as singing.
        # The two settings name themselves apart: an operator has to know which knob is at zero.
        info["skipped"] = ("in-music-frac-disabled" if not 0.0 < frac <= 1.0
                           else "max-words-disabled")
        return list(segments), info

    # Which rows LIVE in each song, computed once. A row belongs to a region when at least
    # `frac` of it is inside — the same notion used for the successor below, one threshold with
    # one meaning. This is the measurement the whole rule turns on (see the docstring): a
    # stranded head is ALONE in its song, transcribed singing arrives as a crowd.
    residents: list[int] = [0] * len(regions)
    for seg in segments:
        s0, s1 = float(seg.get("start") or 0.0), float(seg.get("end") or 0.0)
        for k, reg in enumerate(regions):
            if inside_frac(s0, s1, [reg]) >= frac:
                residents[k] += 1

    out: list[dict] = []
    i = 0
    while i < len(segments):
        a = segments[i]
        b = segments[i + 1] if i + 1 < len(segments) else None
        text = (a.get("text") or "").strip()
        a0, a1 = float(a.get("start") or 0.0), float(a.get("end") or 0.0)
        # (1) Do these two rows come from ONE cut utterance, in order, with a short head?
        paired = (
            b is not None
            and a.get("utt") is not None
            and a.get("utt") == b.get("utt")
            # Typed, not merely present, and `bool` is not an integer here however much
            # Python says it is: these come back through JSON from a stage row a retro tool
            # may also have written. `"0" + 1` would raise AFTER `clear_results` has emptied
            # the recording, and `utt_part: true` would make `False + 1 == True` look adjacent.
            and _is_part(a.get("utt_part"))
            and _is_part(b.get("utt_part"))
            and b["utt_part"] == a["utt_part"] + 1
            and 0 < len(text.split()) <= max_words
            and a1 <= float(b.get("start") or 0.0)
        )
        # (2) Does the head sit in a song, while its own sentence resumes in the OPEN?
        #     The successor is judged by how much of it is music and NOT by whether it starts
        #     outside every region: the region's end is the segmenter's estimate of where the
        #     song stops and it overshoots, so four of the five real successors on N175 begin a
        #     tenth of a second before their region closes. An earlier point-test refused every
        #     one of them, «Just You and Me Dancing» included.
        b0 = float((b or {}).get("start") or 0.0)
        b1 = float((b or {}).get("end") or 0.0)
        touched = [k for k, reg in enumerate(regions) if inside_frac(a0, a1, [reg]) > 0.0]
        placed = paired and touched and inside_frac(b0, b1, regions) < frac
        # (3) Is the head ALONE in that song? This is what separates a mis-mapped word from a
        #     lyric, and it was measured rather than reasoned: across the two hand-split shows,
        #     all fourteen stranded heads are the ONLY row that lives in their region, while the
        #     one genuinely transcribed song (Zoopark on N176) holds seventeen. Nothing lies
        #     between one and seventeen.
        #
        #     It replaced a geometric test — that the head must straddle the region's leading
        #     edge — which looked right on five samples and refused four real repairs on the
        #     very next show: «Афро» sits 138 s inside its region and is still the host saying
        #     «Афро-кубинская группа». The lesson is in the spec; the short version is that the
        #     rows tagged `sung_lyrics` were tagged that way BECAUSE they were mis-placed, so
        #     using that tag as evidence of singing argued in a circle.
        alone = placed and all(residents[k] - (1 if inside_frac(a0, a1, [regions[k]]) >= frac
                                               else 0) == 0 for k in touched)
        if alone:
            merged = dict(b)
            tail = (b.get("text") or "").strip()
            # A space, EXCEPT where the successor opens with a character that attaches to the
            # word before it. Found on the real N176: «Секс» + «-шоу в дневное время» is the
            # one word «Секс-шоу», and joining it with a space published a typo into the
            # archive. This rule may re-anchor text; it may not damage it on the way.
            sep = "" if tail[:1] in _ATTACHING else " "
            merged["text"] = f"{text}{sep}{tail}".strip()
            info["n_restranded"] += 1
            info["restranded_words"] += len(text.split())
            out.append(merged)
            i += 2            # `a` is consumed INTO `b`; `b` is not in the music, so it can
            continue          # never itself be a stranded head and needs no second look
        if placed:
            # Everything matched except the isolation test: the head sits in a song that also
            # holds other rows. Counted, because "nothing to repair" and "this show transcribes
            # its songs" must not report the same zero — that is defect G4's shape.
            info["near_miss"] += 1
        out.append(a)
        i += 1
    return out, info


def pair_tracks(track_spans: list[dict], inserted_tracks: list[dict]) -> list[dict]:
    """Pair each music span with the track row that was inserted for it, keyed on the TIME
    WINDOW rather than row order.

    Pure. SQL gives no ordering guarantee for a multi-row INSERT ... RETURNING, and a short
    representation made the old positional `zip` truncate in silence — so a reader clicking
    the marker labelled "Swayzak" could land on a different song, and tail markers could
    vanish from the reading while `track_count` still reported them all. `insert_speakers`
    already returns a keyed map for exactly this reason.
    """
    id_by_window = {
        (round(float(r.get("start_sec") or 0.0), 2), round(float(r.get("end_sec") or 0.0), 2)):
            r.get("id")
        for r in inserted_tracks
    }
    return [
        {
            "start_sec": span["start_sec"], "end_sec": span["end_sec"],
            "track_id": id_by_window.get(
                (round(float(span["start_sec"]), 2),
                 round(float(span.get("end_sec") or span["start_sec"]), 2))
            ),
            "artist": span["artist"], "title": span["title"],
        }
        for span in track_spans
    ]


def _relink_confirmed_hosts(repo, human_links: list[dict], host_match: dict | None,
                            host_speaker_id: str | None) -> dict:
    """Re-apply a moderator's public host link after `clear_results` deleted the row holding it.

    ONLY when the machine independently agrees: the voiceprint match computed for this run
    must name the same `host_id` the human had linked. A speaker LABEL is not a stable key
    (SPEAKER_00.. is assigned in first-appearance order and can land on another voice next
    run), and silently re-attaching a host identity to the wrong voice is a worse failure
    than asking the moderator to link it again — so anything unconfirmed is reported, not
    guessed. Returns `{restored, needs_relink}` for the job counts.
    """
    if not human_links:
        return {"restored": 0, "needs_relink": 0}
    want = {str(link.get("host_id")) for link in human_links if link.get("host_id")}
    got = str((host_match or {}).get("host_id") or "")
    if host_speaker_id and got and got in want:
        link = next(x for x in human_links if str(x.get("host_id")) == got)
        repo.relink_speaker(host_speaker_id, got, link.get("display_name"))
        return {"restored": 1, "needs_relink": len(want) - 1}
    print(f"finalize: WARNING {len(want)} moderator host link(s) could NOT be restored — the "
          "voiceprint no longer identifies the same host. Re-link them in the studio.")
    return {"restored": 0, "needs_relink": len(want)}


def finalize_transcribe(
    client: Client,
    recording_id: str,
    asr: dict,
    diar: dict,
    music: dict,
    voice: dict | None = None,
    timeline: str = "v1",
) -> tuple[dict, list[dict]]:
    """Persist real ASR + diarization + music results; return (counts, labelled_segments).

    `counts` feeds the JobResult; `labelled_segments` = [{label, content}] in time order,
    handed to the synthesis step (M1). Does NOT mark the recording completed — the runner
    does that AFTER synthesis so the product article is ready when the record goes live.

    `asr`  — `{language, language_probability, duration, segments:[{start,end,text,confidence}]}`.
    `diar` — `{turns:[{start,end,speaker}], speaker_count}`.
    `music`— `{matches:[{start,end,title,artist,album,isrc,raw}], engine}`.
    `voice`— `{embeddings:[{speaker:int, vector:[...192], ...}], dim}` (internal-only).
    """
    repo = ResultsRepository(client)
    asr_segments = [
        seg for seg in (asr.get("segments") or []) if (seg.get("text") or "").strip()
    ]
    # An ASR stage that COMPLETED but produced nothing (a decode that yielded silence, a
    # failed chunk merge) used to reach here as `{}` and still clear everything, then report
    # duration 0.0 / language 'und' over the recording's real values — destroying a published
    # transcript, tracklist and reading, and calling it success. A genuinely speech-free
    # recording is still allowed: refuse only when there IS something to lose.
    if not asr_segments and repo.has_results(recording_id):
        raise ValueError(
            f"ASR produced no segments for {recording_id}, which already has stored results — "
            "refusing to clear. Re-run the ASR stage or pass the real payload."
        )
    # `clear_results` deletes the speakers rows, and those carry the moderator's verified
    # public host link. Snapshot before clearing; re-applied below only when the voiceprint
    # still agrees (see `_relink_confirmed_hosts`).
    human_links = repo.human_speaker_links(recording_id)
    repo.clear_results(recording_id)  # idempotent: safe on retry / re-run
    # Whisper recites subtitle-credit boilerplate over music/silence ("Субтитры сделал
    # DimaTorzok"). Drop it HERE — before speakers, transcripts rows and reading blocks —
    # so it can neither reach the page nor merge into the following real utterance and make
    # the show's first paragraph open mid-sentence (REC-0bfb5676).
    asr_segments, _hallucinated = drop_hallucinations(asr_segments)
    turns = (diar or {}).get("turns") or []

    settings = get_settings()
    # SPEC-0011 (A10): a word is published where it was spoken. HERE — after the hallucination
    # filter, so a dropped invention breaks the adjacency instead of being glued onto a real
    # sentence, and BEFORE `_assign_speakers`, which is the point: moving the text before the
    # speakers are assigned is what also repairs the speaker, so the host's first word stops
    # being published as a singer's lyric. The ASR stage cannot do this itself — it decodes
    # before (or, on the chunked `vad` path, beside — SPEC-0019 §4) music recognition, so the
    # regions do not exist yet when it decodes.
    asr_segments, restrand_info = restrand_gap_splits(asr_segments, music, settings)
    # host-identification-plan Phase 2: merge speaker clusters the diarizer over-split — a
    # near-identical voice embedding is one person (often the host, fragmented by music bleed).
    # Remap turns BEFORE assignment so the host's fragments count as one everywhere downstream.
    emb_by_speaker = {
        int(e["speaker"]): e["vector"]
        for e in ((voice or {}).get("embeddings") or []) if e.get("vector")
    }
    remap = (
        merge_similar_speakers(emb_by_speaker, settings.host_merge_sim) if emb_by_speaker else {}
    )
    if any(k != v for k, v in remap.items()):
        for t in turns:
            if t.get("speaker") in remap:
                t["speaker"] = remap[t["speaker"]]

    # Assign every transcript segment to the speaker who spoke it (max overlap).
    assigned = _assign_speakers(asr_segments, turns)


    # One speaker row per distinct *assigned* speaker, in first-appearance order, as
    # anonymous SPEAKER_00.. labels (no orphan speakers without any transcript line).
    order: list[int] = []
    for spk in assigned:
        if spk is not None and spk not in order:
            order.append(spk)
    label_by_int = {spk: f"SPEAKER_{i:02d}" for i, spk in enumerate(order)}
    id_by_label = (
        repo.insert_speakers(recording_id, list(label_by_int.values())) if order else {}
    )
    id_by_int = {
        spk: id_by_label[label]
        for spk, label in label_by_int.items()
        if label in id_by_label
    }
    # An empty/short representation (Prefer: return=minimal, a partial insert) used to pass
    # silently: every transcript row got speaker_id=None, no voice embeddings were stored at
    # all, speaker_count reported 0 — and the reading still showed Speaker 1/2/3, because it
    # is numbered from `order`. The job finished green.
    if order and len(id_by_int) != len(order):
        raise RuntimeError(
            f"insert_speakers returned {len(id_by_int)} of {len(order)} speaker rows for "
            f"{recording_id} — refusing to persist a transcript with no speaker links"
        )

    # ADR-0025 L2 + NEW-4/5/6/7 + host-identification Phase 1. The ORDER of these passes is
    # load-bearing and lives in ONE place (`assemble.classify_for_reading`), because the
    # hand-typed duplicate in `tooling/resynthesize.py` had already drifted from it and was
    # silently re-tagging published recordings.
    # Matches come back off the stage row as dicts (the DTO edge) — re-shape them before
    # the pure pass, which now names what it takes.
    raw_spans = (music or {}).get("tracks") or dedup_tracks(
        [WindowMatch.from_dict(m) for m in ((music or {}).get("matches") or [])]
    )
    # SPEC-0020 step 2b: under the v2 timeline, deep inside a song nobody is the host.
    # SPEC-0020 v2: the timeline's verdicts, computed once — the outer track edges (2c-1) and
    # where no host is speaking (2b). Without a `vad` segmentation both stay off and the v1
    # track passes run, which is the intended fallback, not an accident.
    track_edges, no_host = None, None
    if timeline == "v2":
        from app.pipeline.stages.asr import timeline_for

        track_edges, no_host = timeline_for(music or {}, turns,
                                            float(asr.get("duration") or 0.0), settings)
    _cls = classify_for_reading(
        asr_segments, assigned, turns, raw_spans, settings,
        total_duration=float(asr.get("duration") or 0.0) or None,
        no_host_ranges=no_host or None,
        timeline_edges=track_edges,
    )
    track_spans = _cls["track_spans"]
    host_pick, host_int = _cls["host_pick"], _cls["host_int"]
    seg_types = _cls["seg_types"]
    insert_spans, ident_idx = _cls["insert_spans"], _cls["ident_idx"]

    rows = [
        {
            "recording_id": recording_id,
            "speaker_id": id_by_int.get(spk) if spk is not None else None,
            "start_sec": seg["start"],
            "end_sec": seg["end"],
            "content": (seg.get("text") or "").strip(),
            "confidence": seg.get("confidence"),
            "no_speech_prob": seg.get("no_speech_prob"),
            "segment_type": stype,
        }
        for seg, spk, stype in zip(asr_segments, assigned, seg_types)
    ]
    if rows:
        repo.insert_transcripts(rows)

    # SPEC-0010: which clusters are a PERFORMER rather than a person on the show. Placed HERE,
    # after `classify_for_reading`, purely so `host_int` exists: the pipeline already elects a
    # host and the rule must not invent a second answer to that question. Its results are first
    # read below, at the embeddings and the count, so nothing above depends on it.
    #
    # They stay in `order`, and that is deliberate. A first version dropped them, which made
    # their transcript rows `speaker_id = NULL` and their reading blocks `speaker = None` — and
    # `None` already means "nothing overlapped this segment" to five other readers. /code-review
    # reproduced four separate harms from that overload: the NEW-6b `bleed` flag vanished (so the
    # LLM could flip sung lyrics back to host speech, the exact defect SPEC-0008 round 4 shipped),
    # `host_ordinal` fell back to `dominant_speaker`, two different songs merged into one block,
    # and a moderator's confirmed host link could be destroyed. What the reader actually sees was
    # fixed where it lived instead: the Voices panel now skips lyrics blocks (`48fa61c`).
    #
    # What remains here is the DATA: a singer must not leave a stored voiceprint, and must not be
    # counted as one of the show's speakers.
    performing, perf_info = performing_clusters(turns, music, settings, host_int)

    # Per-speaker voice embeddings (INTERNAL-ONLY, GDPR Art. 9). Map each diarization
    # cluster int -> its persisted speaker_id; skip clusters that never got a speaker
    # row (no overlapping transcript line). Never exposed via any public read path.
    # Map each cluster int -> its persisted speaker_id, applying the Phase 2 merge remap so a
    # merged cluster's embedding lands on the surviving speaker.
    embedding_rows = [
        {
            "recording_id": recording_id,
            "speaker_id": id_by_int[remap.get(int(emb["speaker"]), int(emb["speaker"]))],
            "embedding": _vector_literal(emb["vector"]),
        }
        for emb in ((voice or {}).get("embeddings") or [])
        if remap.get(int(emb["speaker"]), int(emb["speaker"])) in id_by_int and emb.get("vector")
        # SPEC-0010: never store a PERFORMER's voiceprint. On N176 six of seven clusters are
        # songs, and each one left an Art. 9 special-category vector for a studio singer on a
        # commercial record — data this archive has no reason to hold and no way to use.
        and remap.get(int(emb["speaker"]), int(emb["speaker"])) not in performing
    ]
    if embedding_rows:
        repo.insert_speaker_embeddings(embedding_rows)

    # host-identification-plan Phase 3: match this recording's host voiceprint against known
    # hosts (`hosts.centroid`) and PROPOSE the match (status='proposed', source='voiceprint').
    # The public link (`speakers.host_id`) stays moderator-gated — only a human-confirmed host
    # link is ever public (ADR-0007/0016). Internal kNN; service-role only.
    host_match = _match_host_voiceprint(client, recording_id, host_int, remap, voice, settings)
    host_links = _relink_confirmed_hosts(
        repo, human_links, host_match, id_by_int.get(host_int) if host_int is not None else None
    )

    # NEW-4: an unrecognized "track" that is really a promo's music bed is an insert,
    # not a tracklist row — drop it before persisting (recognized tracks never match).
    promo_idx = promo_covered_track_indexes(track_spans, insert_spans)
    if promo_idx:
        track_spans = [t for i, t in enumerate(track_spans) if i not in promo_idx]

    # Music tracklist (ADR-0025 L1): persist the RAW per-region tracks (no destructive merge —
    # that is a confidence-aware read-layer decision), each carrying its boundary_confidence.
    track_rows = [
        {
            "recording_id": recording_id,
            "start_sec": t["start_sec"],
            "end_sec": t["end_sec"],
            "title": t.get("title"),
            "artist": t.get("artist"),
            "album": t.get("album"),
            "isrc": t.get("isrc"),
            "confidence": None,  # Shazam exposes no numeric score (see ADR-0012)
            "boundary_confidence": t.get("boundary_confidence"),
            # How many probes agreed (migration 20260908120000). The artists pass runs in a
            # separate job and reads tracks back out of the DB, so this is the only way the
            # evidence reaches the decision to mint a canonical artist (F4).
            "match_windows": t.get("n_windows"),
            # An unrecognized music region (no title) is a placeholder for manual ID.
            "provider": "shazam" if t.get("title") else "unrecognized",
            "provider_payload": t.get("raw"),
            # Album art (2026-07-19): promote Shazam's coverart URL out of the payload
            # blob so the read layer never has to touch provider_payload for it.
            "cover_url": (((t.get("raw") or {}).get("images") or {}).get("coverart")
                          if isinstance(t.get("raw"), dict) else None),
        }
        for t in track_spans
    ]
    inserted_tracks = repo.insert_tracks(track_rows)

    duration = float(asr.get("duration") or 0.0)
    language = asr.get("language") or "und"

    # Reading view (ADR-0021): timecoded, speaker-tagged blocks + inline music markers.
    # Built RAW here (no LLM) so the page works even if synthesis is later skipped; the
    # runner refines the text in place. Music markers reference the just-inserted tracks.
    ordinal_by_int = {spk: i + 1 for i, spk in enumerate(order)}
    seg_ordinals = [ordinal_by_int.get(spk) for spk in assigned]
    music_spans = pair_tracks(track_spans, inserted_tracks)
    _unpaired = sum(1 for m in music_spans if not m["track_id"])
    if _unpaired:
        print(f"finalize: WARNING {_unpaired} music marker(s) could not be paired to a track row")
    host_ordinal = ordinal_by_int.get(host_int)

    blocks = assemble_blocks(
        asr_segments, seg_ordinals, music_spans, settings, host_ordinal, ident_idx,
        insert_spans, turns, bleed_ranges=_cls["bleed_ranges"],
        # SPEC-0020 phase 3: RETIRED from v2 (v2m: N175 1 better / 0 worse). A span is decoded
        # from its voice onset, so its first word is where the host began; moving the anchor
        # further would open a block on text that is not there (A11). Under v2 the A11 guard's
        # input (`onset_empty_spans`, written only by the v1 onset repair) is therefore unused.
        # The flag goes when v1 does. v1 unchanged.
        backextend=timeline != "v2",
        # SPEC-0012 part 2: spans the onset recovery decoded and found silent. The anchor may
        # not move into one on the diarizer's word alone.
        empty_spans=(asr or {}).get("onset_empty_spans"),
    )
    repo.set_reading(recording_id, blocks)

    counts = {
        "duration_seconds": duration,
        "language": language,
        "segment_count": len(rows),
        # Observable, so a spike in Whisper boilerplate is visible in stage metrics
        # rather than only in a reader's complaint.
        "hallucinations_dropped": len(_hallucinated),
        # SPEC-0011: rows re-anchored onto the utterance they belong to, and the words they
        # carried. Counted ALWAYS — a rule that silently does nothing (no regions, a non-VAD
        # engine) is indistinguishable from a rule that found nothing to do, and this register
        # has paid for that confusion once already (G4).
        "n_restranded": restrand_info["n_restranded"],
        "restranded_words": restrand_info["restranded_words"],
        "restrand_skipped": restrand_info["skipped"],
        "restrand_near_miss": restrand_info["near_miss"],
        # PEOPLE, not performers. The `speakers` rows still exist for a singing cluster — a
        # moderator verifying the verbatim text should see that a different voice sang there —
        # but a song is not one of the show's speakers and is not counted as one.
        "speaker_count": len([spk for spk in id_by_int if spk not in performing]),
        # SPEC-0010: so an operator can see the rule act, or see why it did not.
        # Counted at the point of ACTION, not of verdict: a cluster with no `speakers` row was
        # already excluded from both by the pre-existing `in id_by_int` test, so reporting the
        # verdict count would claim the rule withheld more than it did.
        "performing_clusters": len([spk for spk in performing if spk in id_by_int]),
        "performing_s": perf_info["performing_s"],
        "performing_skipped": perf_info["skipped"],
        "track_count": len(track_rows),
        "embedding_count": len(embedding_rows),
        "host_confidence": host_pick.confidence,  # host-identification-plan (diagnostic)
        "host_match": host_match,                 # Phase 3: proposed voiceprint host (or None)
        # `clear_results` deletes the speakers rows that carry the moderator's public host
        # link; these say how many survived the round trip and how many a human must re-link.
        # SPEC-0020 step 2b: segments taken off the host because the timeline puts them deep
        # inside a song (None under v1, where the rule does not run).
        "timeline_no_host": _cls["n_no_host"] if timeline == "v2" else None,
        "host_links_restored": host_links["restored"],
        "host_links_needing_relink": host_links["needs_relink"],
    }
    return counts, blocks

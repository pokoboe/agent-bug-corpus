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
from app.pipeline.types import WindowMatch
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
    _cls = classify_for_reading(
        asr_segments, assigned, turns, raw_spans, settings,
        total_duration=float(asr.get("duration") or 0.0) or None,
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
    )
    repo.set_reading(recording_id, blocks)

    counts = {
        "duration_seconds": duration,
        "language": language,
        "segment_count": len(rows),
        # Observable, so a spike in Whisper boilerplate is visible in stage metrics
        # rather than only in a reader's complaint.
        "hallucinations_dropped": len(_hallucinated),
        "speaker_count": len(id_by_int),
        "track_count": len(track_rows),
        "embedding_count": len(embedding_rows),
        "host_confidence": host_pick.confidence,  # host-identification-plan (diagnostic)
        "host_match": host_match,                 # Phase 3: proposed voiceprint host (or None)
        # `clear_results` deletes the speakers rows that carry the moderator's public host
        # link; these say how many survived the round trip and how many a human must re-link.
        "host_links_restored": host_links["restored"],
        "host_links_needing_relink": host_links["needs_relink"],
    }
    return counts, blocks

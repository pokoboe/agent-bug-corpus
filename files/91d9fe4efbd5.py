"""PipelineRunner — the job state machine.

Owns ALL persistence and orchestration so stages stay pure:

  for each stage in the job's pipeline:
      get_or_create pipeline_stages row -> mark running
      assemble StageInput from upstream artifacts + payload
      run the stage
        success -> persist data/artifact, mark stage completed
        failure -> mark stage failed, mark job failed/retrying, stop
  all stages done -> mark job completed with a result

Authoritative state lives in Supabase; Redis/arq is only the wake-up signal.
"""

import asyncio
import contextlib
import os
import re
import time
from datetime import datetime, timedelta, timezone

from app.core.config import get_settings
from app.core.gpu import gpu_lock, vram_used_mb
from app.core.retry import retry_transient
from app.core.supabase import download_to_tempfile
from app.llm import get_llm
from app.pipeline.announce import extract_candidates, persist_proposals, resolve_and_anchor
from app.pipeline.base import Stage
from app.pipeline.chunked import run_chunked
from app.pipeline.chunking import plan_chunks
from app.pipeline.entities import (
    canonicalize_people,
    contested_identities,
    extract_entities,
    gate_people,
    link_people_to_tracks,
    mention_display,
    normalize_key,
    person_occurrences,
    slugify,
    topic_is_name,
)
from app.pipeline.finalize import finalize_transcribe
from app.pipeline.images import enrich_artist_images
from app.pipeline.mbid import enrich_entity_mbids, enrich_recording_mbids
from app.pipeline.metadata import compose_title, extract_audio_metadata
from app.pipeline.namefix_apply import apply_name_proposals
from app.pipeline.reading import chunk_speech_texts, refine_blocks
from app.pipeline.romanize import romanize_blocks
from app.pipeline.setlist import fuse_setlist_sync
from app.pipeline.stages.asr import detect_language
from app.pipeline.stages.asr import unload_model as unload_whisper
from app.pipeline.stages.asr import warm_model as warm_whisper
from app.pipeline.synthesis import llm_available, summarize_article
from app.repositories.chunk_results_repo import ChunkResultsRepository
from app.repositories.entities_repo import EntitiesRepository
from app.repositories.jobs_repo import JobsRepository
from app.repositories.recordings_repo import RecordingsRepository
from app.repositories.results_repo import ResultsRepository
from app.repositories.stages_repo import StagesRepository
from shared.contracts.job import (
    CURRENT_PAYLOAD_VERSION,
    EntityResolutionPayload,
    EntityResolutionResult,
    IngestCrawledSourceResult,
    Job,
    SpeakerResolutionResult,
    TranscribeBroadcastResult,
)
from shared.contracts.pipeline import StageArtifactRef, StageInput, StageOutput
from shared.enums import JobType, StageName

# Stages that should consume the isolated VOCALS stem when source_separation produced
# one (better speech-over-music coverage). Music recognition keeps the RAW mix.
_SPEECH_STAGES = {
    StageName.ASR_TRANSCRIPTION,
    StageName.DIARIZATION,
    StageName.VOICE_EMBEDDING,
}


# Stage exceptions can embed the local temp audio path (e.g. faster-whisper's
# "Error opening 'C:\\...\\rt-audio-XXXX.wav'") or the HF model-cache path. That
# would leak the worker's OS user + filesystem layout into jobs.error, which is
# owner-readable via GET /jobs/{id}. Redact absolute paths before persisting, but
# keep the rest of the message so CUDA/decode failures stay diagnosable.
_PATH_RE = re.compile(r"""[A-Za-z]:\\[^\s'"]+|(?:/[\w.\-]+){2,}""")


def _safe_error(exc: Exception) -> str:
    """Stage error message with absolute filesystem paths redacted, length-capped."""
    return _PATH_RE.sub("<path>", str(exc))[:500]


async def _watchdog(coro, budget_s: float, label: str):
    """Run `coro` under a hard budget that can survive an UNCANCELLABLE hang.

    `asyncio.wait_for` cancels the inner task and then AWAITS the cancellation —
    a task wedged in an await that swallows cancellation hangs the timeout itself
    (observed live: jobs frozen at 0% CPU with every thread idle). This watchdog
    abandons the task instead: cancel best-effort, raise immediately. The orphaned
    task dies with the process; idempotent finalizers tolerate any late writes."""
    task = asyncio.ensure_future(coro)
    done, _ = await asyncio.wait({task}, timeout=budget_s)
    if done:
        return task.result()
    task.cancel()
    raise TimeoutError(f"{label} exceeded its {budget_s:.0f}s watchdog budget")


def _stage_budget_s(audio_samples) -> float:
    """Watchdog budget scaled to the audio length (floor covers short files)."""
    s = get_settings()
    audio_s = (len(audio_samples) / 16000) if audio_samples is not None else 0.0
    return max(s.stage_watchdog_floor_s, s.stage_watchdog_factor * audio_s)


def _speech_segs(blocks) -> list[dict]:
    """Reading speech blocks -> the {start,end,content,segment_type} shape the announcement
    recognizer consumes (music markers excluded)."""
    return [
        {"start": b.get("t"), "end": b.get("end"), "content": b.get("text"),
         "segment_type": b.get("segment_type")}
        for b in (blocks or []) if b.get("kind") == "speech"
    ]


class PipelineRunner:
    def __init__(
        self,
        client,
        pipelines: dict[JobType, list[StageName]],
        registry: dict[StageName, Stage],
    ) -> None:
        self._client = client
        self._jobs = JobsRepository(client)
        self._stages = StagesRepository(client)
        self._recordings = RecordingsRepository(client)
        self._results = ResultsRepository(client)
        self._chunk_results = ChunkResultsRepository(client)
        self._pipelines = pipelines
        self._registry = registry

    async def run(self, job: Job) -> None:
        """Execute a claimed job under a lease heartbeat (ADR-0017): jobs.updated_at
        is touched every job_heartbeat_s so the recovery cron can tell a live run
        from a wedged/dead one and reclaim the latter."""
        hb = asyncio.create_task(self._heartbeat_loop(job.id))
        try:
            await self._run_inner(job)
        finally:
            hb.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hb

    async def _heartbeat_loop(self, job_id) -> None:
        s = get_settings()
        while True:
            await asyncio.sleep(s.job_heartbeat_s)
            try:
                # to_thread: supabase-py is sync; a slow beat must not stall the loop.
                # retry_transient: ride out a Kong keep-alive ReadError so a healthy long run
                # isn't falsely reclaimed by the lease cron over one dropped socket.
                await asyncio.to_thread(retry_transient, self._jobs.heartbeat, job_id)
            except Exception:  # noqa: BLE001 — a missed beat never kills the job;
                pass  # the lease holds 5 beats of margin for transient DB errors

    async def _run_inner(self, job: Job) -> None:
        # ENTITY_RESOLUTION is not a pipeline of pure stages — resolution is
        # DB-coupled by design (ADR-0016 §5) and handled by a dedicated branch.
        if job.type is JobType.ENTITY_RESOLUTION:
            await self._resolve_entities(job)
            return

        stage_names = self._pipelines.get(job.type)
        if not stage_names:
            self._jobs.mark_failed(
                job.id,
                {
                    "code": "no_pipeline",
                    "message": f"no pipeline registered for job type {job.type}",
                },
                retry=False,
            )
            return

        artifacts: dict[StageName, StageArtifactRef] = {}
        outputs: dict[StageName, StageOutput] = {}
        params = job.payload.model_dump(mode="json")

        # The runner owns I/O: fetch + decode the source audio ONCE so stages stay
        # pure AND don't each re-decode the compressed source (saves ~Nx decode).
        audio_path = self._download_source(params)
        # #5b: read embedded tags (best-effort) -> upgrade title + persist metadata.
        if job.type is JobType.TRANSCRIBE_BROADCAST and job.recording_id is not None:
            self._apply_embedded_metadata(
                str(job.recording_id), audio_path, bool(params.get("title_locked"))
            )
        audio_samples = await self._decode_samples(audio_path)
        structure = await self._analyze_structure(audio_samples)
        speech_samples = None  # set by source_separation (vocals stem) if it runs

        # Decide the transcription language ONCE (upload hint > one-shot detect on a speech
        # window) and force it on every chunk. Per-chunk auto-detect drifts to the wrong
        # language on music-heavy sections and wrecks the transcript (seen live: a BBC
        # English show detected as 'nn', leaving 21 segments for a 114-min show).
        if job.type is JobType.TRANSCRIBE_BROADCAST:
            forced_lang = params.get("language_hint") or await detect_language(
                audio_samples, structure
            )
            if forced_lang:
                params = {**params, "language": forced_lang}

        # Long TRANSCRIBE files take the chunk-parallel path (ADR-0014): run only the
        # gate stages (fingerprint/dedup) linearly, then process heavy stages chunked.
        s = get_settings()
        chunked = (
            job.type is JobType.TRANSCRIBE_BROADCAST
            and s.transcribe_chunked
            and audio_samples is not None
            and len(audio_samples) / 16000 > s.chunk_engage_s
        )
        loop_stages = (
            [n for n in stage_names if n in (StageName.FINGERPRINT, StageName.DEDUP_LOOKUP)]
            if chunked else stage_names
        )
        try:
            for name in loop_stages:
                stage = self._registry.get(name)
                if stage is None:
                    self._jobs.mark_failed(
                        job.id,
                        {
                            "code": "stage_not_registered",
                            "message": f"no implementation for stage {name}",
                            "stage": name.value,
                        },
                        retry=False,
                    )
                    return

                stage_row = self._stages.get_or_create(job.id, name)
                self._stages.mark_running(stage_row.id)
                # Speech stages get the vocals stem when available; everything else
                # (music recognition) gets the raw mix.
                stage_samples = (
                    speech_samples
                    if name in _SPEECH_STAGES and speech_samples is not None
                    else audio_samples
                )
                # Dedup gate: the runner (not the stage) supplies fingerprint-overlap
                # candidates from the DB for dedup_lookup to judge. Best-effort — a
                # dedup-lookup failure must never crash the job (dedup is an
                # optimization); on error we proceed as "no candidates" => transcribe.
                stage_params = params
                if name is StageName.DEDUP_LOOKUP and job.recording_id is not None:
                    fp_out = outputs.get(StageName.FINGERPRINT)
                    fps = (fp_out.data.get("fingerprints") if fp_out else None) or []
                    try:
                        candidates = (
                            self._recordings.find_fp_candidates(fps, str(job.recording_id))
                            if fps else []
                        )
                    except Exception:  # noqa: BLE001 — dedup is additive, never fatal
                        candidates = []
                    stage_params = {**params, "dedup_candidates": candidates}
                # Cache-on-rerun (ADR-0031): feed existing tracks so music skips Shazam on a re-run.
                if name is StageName.MUSIC_RECOGNITION:
                    reuse = self._reuse_music_tracks(job.recording_id, params)
                    if reuse is not None:
                        stage_params = {**stage_params, "reuse_tracks": reuse}

                stage_input = StageInput(
                    job_id=job.id,
                    recording_id=job.recording_id,
                    stage=name,
                    artifacts=artifacts,
                    params=stage_params,
                    audio_path=audio_path,
                    audio_samples=stage_samples,
                    upstream={n: o.data for n, o in outputs.items()},
                    structure=structure,
                )

                try:
                    output = await _watchdog(
                        stage.run(stage_input), _stage_budget_s(stage_samples), name.value
                    )
                except Exception as exc:  # noqa: BLE001
                    msg = _safe_error(exc)
                    self._stages.mark_failed(
                        stage_row.id,
                        {"code": "stage_error", "message": msg, "stage": name.value,
                         "best_effort": stage.best_effort},
                        attempts=stage_row.attempts + 1,
                    )
                    # best-effort (enhancement) stage: tolerate — substitute an empty output
                    # and keep going so the core transcript still persists (P1). Core stages
                    # fail the job.
                    if stage.best_effort:
                        print(f"stage {name.value} failed (best-effort, tolerated): {msg}")
                        outputs[name] = StageOutput()
                        continue
                    self._jobs.mark_failed(
                        job.id,
                        {"code": "stage_failed", "message": msg, "stage": name.value},
                        retry=job.attempts < job.max_attempts,
                    )
                    return

                self._stages.mark_completed(
                    stage_row.id, data=output.data, metrics=output.metrics
                )
                outputs[name] = output
                if output.artifact is not None:
                    artifacts[name] = output.artifact
                if output.audio_override is not None:  # source_separation vocals stem
                    speech_samples = output.audio_override

                # Dedup gate decision: short-circuit on a match (skip heavy stages),
                # else persist this recording's fingerprints for future matches.
                if name is StageName.DEDUP_LOOKUP and job.recording_id is not None:
                    if output.data.get("deduplicated"):
                        matched = output.data.get("matched_recording_id")
                        if matched:
                            self._recordings.mark_duplicate(str(job.recording_id), matched)
                        self._jobs.mark_completed(job.id, self._dedup_result(job, matched))
                        return
                    fp_out = outputs.get(StageName.FINGERPRINT)
                    fps = (fp_out.data.get("fingerprints") if fp_out else None) or []
                    if fps:
                        try:
                            self._recordings.set_fingerprints(str(job.recording_id), fps)
                        except Exception:  # noqa: BLE001 — persist is best-effort
                            pass

            if chunked:
                self._jobs.mark_completed(
                    job.id,
                    await self._run_chunked(
                        job, audio_samples, structure, s, params.get("language")),
                )
            else:
                self._jobs.mark_completed(job.id, await self._finalize(job, outputs))
        finally:
            if audio_path:
                try:
                    os.remove(audio_path)
                except OSError:
                    pass

    def _apply_embedded_metadata(
        self, rid: str, audio_path: str | None, title_locked: bool = False
    ) -> None:
        """Read embedded ID3/Vorbis/MP4 tags and persist them on the recording, upgrading
        the filename-derived title to "Artist — Title" when the file carries one. Fully
        best-effort: never fails the job (metadata is additive). `title_locked` (ADR-0037):
        the editor typed their own title in the upload form — tags never overwrite it."""
        if not audio_path:
            return
        try:
            meta = extract_audio_metadata(audio_path)
            if not meta:
                return
            fields: dict = {"metadata": meta}
            new_title = None if title_locked else compose_title(meta)
            if new_title:
                fields["title"] = new_title
            self._recordings.update_recording(rid, fields)
        except Exception:  # noqa: BLE001 — additive; the transcribe job proceeds
            pass

    def _download_source(self, params: dict) -> str | None:
        """Download the job's source audio to a temp file (audio jobs only).

        TRANSCRIBE_BROADCAST carries a `source` StageArtifactRef; crawler jobs use
        `source_url` instead and download inside their own ingest stage.
        """
        source = params.get("source")
        if not isinstance(source, dict) or not source.get("path"):
            return None
        bucket = source.get("bucket") or "raw-audio"
        return download_to_tempfile(self._client, bucket, source["path"])

    @staticmethod
    async def _analyze_structure(audio_samples):
        """Compute the speech/music/silence structure map ONCE (ADR-0014), off the event
        loop. Best-effort — on failure stages fall back to their non-structured path."""
        if audio_samples is None:
            return None
        try:
            from app.pipeline.structure import analyze_structure

            return await asyncio.to_thread(analyze_structure, audio_samples)
        except Exception:  # noqa: BLE001 — structure is advisory; never fail the job
            return None

    @staticmethod
    async def _decode_samples(audio_path: str | None):
        """Decode the source to 16 kHz mono float32 ONCE (off the event loop).

        Returned to every audio stage via `StageInput.audio_samples` so they reuse it
        instead of re-decoding. Best-effort — on failure the stages fall back to
        decoding `audio_path` themselves (and surface any real error there)."""
        if not audio_path:
            return None
        try:
            from faster_whisper.audio import decode_audio

            return await asyncio.to_thread(decode_audio, audio_path, 16000)
        except Exception:  # noqa: BLE001 — stages fall back to path decode
            return None

    async def _finalize(self, job: Job, outputs: dict[StageName, StageOutput]) -> dict:
        """On completion: for transcribe jobs, persist the real ASR output, synthesize
        the article, and mark the recording completed; otherwise a minimal valid result."""
        if job.type is JobType.TRANSCRIBE_BROADCAST and job.recording_id is not None:
            asr = outputs.get(StageName.ASR_TRANSCRIPTION)
            diar = outputs.get(StageName.DIARIZATION)
            music = outputs.get(StageName.MUSIC_RECOGNITION)
            voice = outputs.get(StageName.VOICE_EMBEDDING)
            return await self._finish_transcribe(
                job,
                asr.data if asr else {},
                diar.data if diar else {},
                music.data if music else {},
                voice.data if voice else {},
            )
        return self._build_result(job)

    async def _finish_transcribe(
        self, job: Job, asr_d: dict, diar_d: dict, music_d: dict, voice_d: dict
    ) -> dict:
        """Persist the transcript, run synthesis (article + summary), then complete the
        recording. Shared by the linear and chunked paths so the product surface and the
        completion ordering are identical. Synthesis is best-effort; the recording always
        completes (with its transcript) even if the LLM is down."""
        rid = str(job.recording_id)
        counts, blocks = finalize_transcribe(self._client, rid, asr_d, diar_d, music_d, voice_d)
        candidates = await self._synthesize(job, rid, blocks, counts.get("language"))
        self._results.complete_recording(rid, counts["duration_seconds"], counts["language"])
        if candidates and (candidates.people or candidates.topics or candidates.music):
            self._enqueue_entity_resolution(job, rid, candidates)
        return TranscribeBroadcastResult(
            recording_id=job.recording_id, **counts
        ).model_dump(mode="json")

    async def _resolve_entities(self, job: Job) -> None:
        """Run an ENTITY_RESOLUTION job (M2, ADR-0016 §5): link the payload's extracted
        candidates to canonical entities. Topics auto-link (slug -> trigram -> create);
        people only get PROPOSALS against `hosts` (moderator confirms); music mentions
        are counted against the recording's ISRC-canonical tracks. Idempotent: the
        clear-pass removes prior unconfirmed machine links, confirmations survive."""
        s = get_settings()
        row = self._stages.get_or_create(job.id, StageName.ENTITY_RESOLUTION)
        self._stages.mark_running(row.id)
        rid = str(job.payload.recording_id)
        t0 = datetime.now(timezone.utc)
        try:
            counts = await asyncio.to_thread(
                self._resolve_entities_sync, EntitiesRepository(self._client), rid,
                job.payload.candidates, s,
            )
        except Exception as exc:  # noqa: BLE001 — fail the job; cron retries it
            self._stages.mark_failed(
                row.id,
                {"code": "stage_error", "message": _safe_error(exc),
                 "stage": StageName.ENTITY_RESOLUTION.value},
                attempts=row.attempts + 1,
            )
            self._jobs.mark_failed(
                job.id,
                {"code": "stage_failed", "message": _safe_error(exc),
                 "stage": StageName.ENTITY_RESOLUTION.value},
                retry=job.attempts < job.max_attempts,
            )
            return
        # Setlist fusion (ADR-0036 §1): music candidates -> proposed identities for the
        # tracks Shazam missed (human-gated track_overrides). Best-effort — MB network.
        try:
            setlist_counts = await asyncio.to_thread(
                fuse_setlist_sync, self._client, rid, job.payload.candidates.music, s,
            )
        except Exception:  # noqa: BLE001 — fusion is additive
            setlist_counts = {"setlist_errors": 1}
        # MBID enrichment (ADR-0018): ISRC -> canonical MusicBrainz recording, through
        # the lifetime isrc_mbid_cache. Best-effort — a MusicBrainz outage costs only
        # this pass's uncached ISRCs (errors are NOT cached) and never fails the job.
        try:
            mbid_counts = await asyncio.to_thread(enrich_recording_mbids, self._client, rid, s)
            # RC-3: link what the ISRC path cannot. Measured on N175 before it was
            # written — 12 of 13 hand-verified entities are in the text and MB
            # resolves 11 of them by name, while the archive linked 0. Runs AFTER the
            # ISRC pass so the stricter answer always wins.
            mbid_counts.update(
                await asyncio.to_thread(enrich_entity_mbids, self._client, rid, s))
        except Exception:  # noqa: BLE001 — enrichment is additive
            mbid_counts = {"mbid_errors": 1}
        # Phase-2 (ADR-0029): best-effort artist images from open sources (MusicBrainz->
        # Wikidata/Commons -> Discogs -> Shazam coverart). Additive; never fails the job.
        try:
            img_counts = await asyncio.to_thread(enrich_artist_images, self._client, rid, s)
        except Exception:  # noqa: BLE001 — additive
            img_counts = {"art_img_errors": 1}
        # ADR-0040: recover canonical names ASR garbled ("Пичес" -> Peaches) against this
        # recording's own recognized tracklist + the artists canon. Runs AFTER MBID/canon
        # enrichment so it matches the best names we have. Proposals only — a human
        # confirms them; nothing reaches the public reading unconfirmed.
        try:
            name_counts = await asyncio.to_thread(
                apply_name_proposals, self._client, rid
            )
        except Exception:  # noqa: BLE001 — additive
            name_counts = {"name_prop_errors": 1}
        self._stages.mark_completed(
            row.id, data={},
            metrics={**counts, **setlist_counts, **mbid_counts, **img_counts, **name_counts},
            started_at=t0.isoformat(), finished_at=datetime.now(timezone.utc).isoformat(),
        )
        self._jobs.mark_completed(
            job.id,
            EntityResolutionResult(
                recording_id=job.payload.recording_id, **counts,
                mbid_resolved=int(mbid_counts.get("mbid_resolved") or 0),
            ).model_dump(mode="json"),
        )

    @staticmethod
    def _resolve_entities_sync(repo: EntitiesRepository, rid: str, cand, s) -> dict:
        """Blocking resolution pass (PostgREST + trigram RPCs; run via to_thread)."""
        repo.clear_llm_links(rid)
        counts = {"topics_linked": 0, "topics_created": 0,
                  "people_proposed": 0, "music_matched": 0}

        # Re-apply the artist-as-topic filter against the REAL tracklist (artist/title/album),
        # which catches album names of unrecognized tracks the extractor never saw as music.
        tracks_now = repo.get_tracks(rid)
        track_names = [
            v for t in tracks_now
            for v in (t.get("artist"), t.get("title"), t.get("album")) if v
        ]
        for surface in cand.topics:
            slug = slugify(surface)
            if not slug or topic_is_name(surface, track_names):
                continue
            confidence: float | None = None  # canonical-match trigram sim (editor-only signal)
            topic = repo.find_topic_by_slug(slug)
            if topic is not None:
                confidence = 1.0  # exact slug hit = the canonical entity itself
            else:
                matches = repo.match_topics(surface)
                best = matches[0] if matches else None
                if best and float(best.get("sim") or 0) >= s.entity_topic_sim_threshold:
                    topic = best
                    confidence = float(best.get("sim") or 0)
                else:
                    topic = repo.create_topic(surface, slug)
                    counts["topics_created"] += 1  # confidence stays None (freshly created)
            repo.link_topic(rid, topic["id"], [surface], confidence)
            counts["topics_linked"] += 1

        # RC-4: gate what may become a PERSON before anything is written. The same filter
        # already guards TOPICS (`topic_is_name` above) and was never applied here, which is
        # how the show's own name, two track titles and eight words sung inside songs became
        # `recording_people` rows on the two hand-split shows. Every drop carries the rule
        # that justifies it — see `gate_people`.
        gate_titles = [
            v for t in tracks_now for v in (t.get("title"), t.get("album")) if v
        ]
        gate_spans = [
            (float(t["start_sec"]), float(t["end_sec"])) for t in tracks_now
            if t.get("start_sec") is not None and t.get("end_sec") is not None
        ]
        # One trigram lookup per candidate, done ONCE and reused by the person loop below -
        # it used to run there and only there, so the gate could not see that a candidate is a
        # known host. That matters because a show can be named after its host, and `show_name`
        # would otherwise gate that host out of his own archive.
        host_matches = {p.name: repo.match_hosts_by_name(p.name) for p in cand.people}
        gated_people, gate_dropped = gate_people(
            cand.people,
            show_name=repo.get_recording_title(rid),
            titles=gate_titles,
            artists=[t["artist"] for t in tracks_now if t.get("artist")],
            host_names=[
                (m[0].get("name") or "") for m in host_matches.values()
                if m and float(m[0].get("sim") or 0) >= s.entity_person_sim_threshold
            ],
            music_spans=gate_spans,
            occurrences=person_occurrences(cand.people, repo.get_transcript_spans(rid)),
        )
        counts["people_gated"] = len(gate_dropped)
        for _p, _rule in gate_dropped:
            counts[f"gated_{_rule}"] = counts.get(f"gated_{_rule}", 0) + 1

        # E3 + A1's remainder: one person, one row. The hosts canon (the same trigram match
        # that decides `host_id` below) says which candidate IS the host, so «Ага Троицкой»
        # stops being a second person; the rest collapse only when one is a spelling,
        # inflection or run-on of another AND the transcript says which form was used more.
        # Nothing is deleted — every spoken form stays in `surface_forms`, which is what
        # anchors the name in the text.
        person_occ = person_occurrences(cand.people, repo.get_transcript_spans(rid))
        gated_people, folded = canonicalize_people(
            gated_people,
            host_of={
                p.name: (m[0].get("name") or "")
                for p, m in ((p, host_matches.get(p.name) or []) for p in gated_people)
                if m and float(m[0].get("sim") or 0) >= s.entity_person_sim_threshold
            },
            occurrences=person_occ,
            # This recording's own tracklist: the only thing that can say whether «Рикардо»
            # or «Рикардо Лембо» is the person.
            authority=[v for t in tracks_now for v in (t.get("artist"), t.get("title")) if v],
        )
        counts["people_folded"] = len(folded)

        for person in gated_people:
            matches = host_matches.get(person.name) or []
            best = matches[0] if matches else None
            best_sim = float(best.get("sim") or 0) if best else None
            host_id = (
                best["id"]
                if best and best_sim is not None and best_sim >= s.entity_person_sim_threshold
                else None
            )
            # Persist the match confidence (whether or not it cleared the threshold) so the
            # moderation view can show "host match: 0.62 (below threshold)". surface_forms keeps
            # the extracted form for the inline proper-noun link.
            repo.insert_person(
                rid, person.name, person.role, host_id,
                confidence=best_sim,
                # NER-provided in-text forms when present (ADR-0035 Phase B); the
                # extracted name alone otherwise (pre-Phase-B behavior).
                surface_forms=person.surface_forms or [person.name],
                is_musician=person.musician,
            )
            counts["people_proposed"] += 1

        track_keys = {
            (normalize_key(t.get("artist") or ""), normalize_key(t.get("title") or ""))
            for t in tracks_now
        }
        for m in cand.music:
            if (normalize_key(m.artist), normalize_key(m.title)) in track_keys:
                counts["music_matched"] += 1

        # Artists canon (M3a, ADR-0019): one entity per canonical Shazam artist
        # string — slug match -> trigram -> create; never heuristic "&/feat." splits.
        counts["artists_linked"] = 0
        counts["artists_created"] = 0
        counts["artists_uncanonised"] = 0
        # F4: a track whose identity is contested by a better-corroborated abutting
        # neighbour does not become a canonical artist. Narrowest possible point - the
        # track row keeps its name either way.
        #
        # Scored against the WHOLE tracklist, not just the unlinked rows: after the retro
        # cleanup a contested track is unlinked while its better-backed neighbour is still
        # linked, so `tracks_missing_artist` alone leaves the contested row with no
        # neighbour, no contest, and the phantom is re-minted on the next run.
        #
        # Skipped per TRACK, not per slug: an artist with three tracks, one contested, is
        # still a real act and the other two must link.
        contested = contested_identities(tracks_now)
        by_artist: dict[str, list[str]] = {}
        artist_surface: dict[str, str] = {}
        for t in repo.tracks_missing_artist(rid):
            surface = (t.get("artist") or "").strip()
            slug = slugify(surface)
            if not slug:
                continue
            if str(t.get("id")) in contested:
                counts["artists_uncanonised"] += 1
                continue
            artist_surface.setdefault(slug, surface)
            by_artist.setdefault(slug, []).append(t["id"])
        for slug, track_ids in by_artist.items():
            surface = artist_surface[slug]
            artist = repo.find_artist_by_slug(slug)
            if artist is None:
                matches = repo.match_artists(surface)
                best = matches[0] if matches else None
                if best and float(best.get("sim") or 0) >= s.entity_artist_sim_threshold:
                    artist = best
                else:
                    artist = repo.create_artist(surface, slug)
                    counts["artists_created"] += 1
            for tid in track_ids:
                repo.set_track_artist(tid, artist["id"])
                counts["artists_linked"] += 1

        # D4: a person the host names who IS one of this recording's acts gets linked to
        # the canon row the track already made. Match-only, non-contested tracks only, never
        # onto a collaboration credit, never over a moderator's choice — and it publishes
        # nothing, so it is a better proposal rather than an unreviewed claim.
        counts["people_artist_linked"] = 0
        # Re-read: the canon loop above has just set `artist_id` on tracks that `tracks_now`
        # still shows as bare, and a track with no canon row links nobody.
        tracks_linked = repo.get_tracks(rid)
        for _p, _aid, _who in link_people_to_tracks(
            repo.people_for_linking(rid),
            tracks_linked,
            contested_identities(tracks_linked),
        ):
            repo.set_person_artist(_p["id"], _aid)
            counts["people_artist_linked"] += 1

        # SPEC-0002 is written, tested and NOT wired, on a measurement: across the three
        # recordings' 26 unlinked mentions MusicBrainz would link ZERO. The names are
        # Cyrillic and MB is Latin-indexed — `Pierre Bastien` resolves, «Пьер Бастиен» does
        # not — so the pass would spend 26 gated requests (~30 s a job) to change nothing.
        # It needs the romanization step #3B already uses for announcements; until then the
        # decision (`entities.accept_person_mb`) and the repository writes stand ready and the
        # loop stays out. See docs/specs/0002-*.md for the per-outcome numbers.

        # Artist mentions (ADR-0036 §2): bands NAMED IN SPEECH. A mention matching the
        # REAL tracklist (artist/title/album) is dropped — that act already surfaces
        # through the track and its anchor. Canon linking is match-only (slug ->
        # trigram, active rows): speech NEVER creates artists canon; an unmatched
        # mention stays unlinked for the moderator to MB-link or reject.
        counts["artist_mentions_proposed"] = 0
        pending: dict[str, dict] = {}
        track_name_keys = {k for k in (normalize_key(n) for n in track_names) if k}
        for mention in getattr(cand, "artist_mentions", None) or []:
            mkey = normalize_key(mention.name)
            if not mkey or mkey in track_name_keys:
                continue
            artist_id: str | None = None
            confidence: float | None = None
            canon_name: str | None = None
            artist = repo.find_artist_by_slug(slugify(mention.name))
            if artist is not None and artist.get("status") == "active":
                artist_id, confidence = artist["id"], 1.0
                canon_name = artist.get("name")
            else:
                matches = repo.match_artists(mention.name)  # active canon only (RPC)
                best = matches[0] if matches else None
                if best and float(best.get("sim") or 0) >= s.entity_artist_sim_threshold:
                    artist_id, confidence = best["id"], float(best.get("sim") or 0)
                    canon_name = best.get("name")
            # E1: a linked mention is stored under the CANON name, with the spoken form kept
            # in surface_forms (that is what anchors it in the text). Letting the label and
            # the mbid disagree is the defect, not a safeguard.
            display, forms = mention_display(
                mention.name, mention.surface_forms, canon_name)
            # `insert_artist_mention` upserts on (recording_id, name) with
            # ignore_duplicates, so once E1 stores the CANON name two spoken variants of
            # one band — the exact REC-0f9d2aa6 pattern — collapse onto one key and the
            # second row's surface_forms vanish. Merge here instead: one row per canon
            # name, carrying every spoken form, so each variant still anchors in the text.
            prev = pending.get(display)
            if prev is None:
                pending[display] = {"forms": list(forms), "artist_id": artist_id,
                                    "confidence": confidence}
            else:
                for f in forms:
                    if f not in prev["forms"]:
                        prev["forms"].append(f)
                if prev["artist_id"] is None and artist_id is not None:
                    prev["artist_id"], prev["confidence"] = artist_id, confidence
        for name, row in pending.items():
            repo.insert_artist_mention(
                rid, name, row["forms"], row["artist_id"], row["confidence"])
            counts["artist_mentions_proposed"] += 1
        return counts

    def _enqueue_entity_resolution(self, job: Job, rid: str, candidates) -> None:
        """Create the follow-up ENTITY_RESOLUTION job (M2, ADR-0016 §5). Best-effort —
        entity links are additive. `user_id`/`source` are inherited from the parent
        transcribe job (satisfies jobs_owner_by_source for editor AND crawler paths).
        No direct arq signal needed: the recovery cron re-enqueues `queued` ≤ 3 min."""
        try:
            existing = (
                self._client.table("jobs")
                .select("id")
                .eq("recording_id", rid)
                .eq("type", JobType.ENTITY_RESOLUTION.value)
                .in_("status", ["queued", "running", "retrying"])
                .limit(1)
                .execute()
                .data
            )
            if existing:
                return
            payload = EntityResolutionPayload(
                recording_id=job.recording_id, candidates=candidates
            )
            self._client.table("jobs").insert(
                {
                    "user_id": str(job.user_id) if job.user_id else None,
                    "recording_id": rid,
                    "source": job.source.value,
                    "type": JobType.ENTITY_RESOLUTION.value,
                    "payload": payload.model_dump(mode="json"),
                    "payload_version": CURRENT_PAYLOAD_VERSION,
                }
            ).execute()
        except Exception:  # noqa: BLE001 — additive; the transcribe result stands
            pass

    async def _synthesize(self, job: Job, rid: str, blocks: list[dict],
                          language: str | None = None):
        """Refine the raw transcript into a readable article + summary (M1, ADR-0015),
        then extract entity candidates (M2) — all in one LLM-resident window. Returns
        the EntityCandidates (or None). Recorded as stage rows for progress. Fully
        isolated: an unavailable or failing LLM leaves the recording with its transcript.

        Model-lifecycle (M1.1, ADR-0016 §1): Whisper int8 (~1.6 GB) + 7B-Q4 (~4.7 GB)
        can't co-reside on the 6 GB GPU, so under the GPU single-flight lock we free the
        cached CTranslate2 Whisper model, run the whole synthesis with the LLM resident
        (positive keep_alive), then unload the LLM and re-warm Whisper — even when
        synthesis fails (try/finally), so the next transcribe job finds a warm model."""
        s = get_settings()
        has_speech = any(b.get("kind") == "speech" for b in (blocks or []))
        if not has_speech or not await llm_available(s):
            return None
        lifecycle = bool(s.synth_gpu_lifecycle) and s.whisper_device == "cuda"
        candidates = None
        announce_raw: list = []
        async with gpu_lock():
            life: dict = {}
            if lifecycle:
                life["vram_before_mb"] = vram_used_mb()
                unload_whisper()
                life["vram_whisper_freed_mb"] = vram_used_mb()
            try:
                candidates = await self._run_synthesis(
                    job, rid, blocks, s, life, lifecycle, language)
                # Announcement recognizer (Phase A) — LLM EXTRACT only, while the LLM is resident
                # (the MB resolve + persist run OFF this lock below). Additive + isolated.
                if s.announce_enabled:
                    try:
                        announce_raw = await extract_candidates(_speech_segs(blocks), s)
                    except Exception as exc:  # noqa: BLE001
                        print(f"announcement extract skipped: {_safe_error(exc)}")
            except Exception as exc:  # noqa: BLE001 — synthesis is ADDITIVE: even an
                # infra error outside the per-stage handlers (e.g. the stage-row insert
                # itself) must not wedge or fail the job; the recording still completes.
                print(f"synthesis skipped on error: {_safe_error(exc)}")
            finally:
                if lifecycle:
                    await get_llm().unload()  # best-effort; hands the GPU back
                    t0 = time.perf_counter()
                    try:
                        await asyncio.to_thread(warm_whisper)
                    except Exception:  # noqa: BLE001 — lazy-load covers a failed re-warm
                        pass
                    print(
                        f"model-lifecycle: whisper re-warmed in "
                        f"{time.perf_counter() - t0:.1f}s, vram {vram_used_mb()} MiB"
                    )
        # MB resolve + persist OFF the GPU lock (network only, no model) — run in a thread so the
        # blocking httpx/throttle never stalls the event loop. Best-effort.
        if announce_raw:
            try:
                n = await asyncio.to_thread(self._persist_announcements, rid, announce_raw, s)
                if n:
                    print(f"announcement recognizer: {n} proposed identities")
            except Exception as exc:  # noqa: BLE001
                print(f"announcement recognizer skipped: {_safe_error(exc)}")
        return candidates

    def _persist_announcements(self, rid: str, raw: list, s) -> int:
        """MB-resolve the extracted announcements + write proposed track_overrides (sync; called
        via to_thread off the GPU lock)."""
        tracks = (
            self._client.table("tracks").select("id,start_sec,end_sec,artist,title")
            .eq("recording_id", rid).execute().data or []
        )
        proposals = resolve_and_anchor(raw, tracks, s)
        return persist_proposals(self._client, rid, proposals)

    async def _run_synthesis(
        self, job: Job, rid: str, blocks: list[dict], s, life: dict, lifecycle: bool,
        language: str | None = None,
    ):
        """The LLM steps (refine -> summary -> entity extraction), run while the LLM
        owns the GPU. Returns the merged EntityCandidates (or None on any early exit)."""
        # text_refinement -> cleaned recordings.reading (blocks) + recordings.article
        r1 = self._stages.get_or_create(job.id, StageName.TEXT_REFINEMENT)
        self._stages.mark_running(r1.id)
        t0 = datetime.now(timezone.utc)
        try:
            blocks, article = await refine_blocks(blocks, s, language)
        except Exception as exc:  # noqa: BLE001 — synthesis is additive, never fails the job
            self._stages.mark_failed(
                r1.id,
                {"code": "synthesis_error", "message": _safe_error(exc),
                 "stage": StageName.TEXT_REFINEMENT.value},
                attempts=r1.attempts + 1,
            )
            return
        speech = sum(1 for b in blocks if b["kind"] == "speech")
        self._stages.mark_completed(
            r1.id, data={},
            metrics={"chars": len(article), "blocks": len(blocks), "speech_blocks": speech, **life},
            started_at=t0.isoformat(), finished_at=datetime.now(timezone.utc).isoformat(),
        )
        if not article:
            return
        # Proper-noun canonicalization Concern A: auto-romanize foreign proper nouns to Latin
        # («Мэллоу»→Mellow) directly in the block text, then re-derive the article from the
        # romanized blocks so reading + article + summary + entities all read Latin. Best-effort.
        # `romanize_blocks` returns COPIES — the caller's `blocks` (which `_synthesize` also hands
        # to the announcement recognizer's Phase-C grounding) must keep the DJ's real words.
        _romanized = 0
        if s.romanize_enabled:
            try:
                blocks, _romanized = await romanize_blocks(blocks, s, language)
                if _romanized:
                    print(f"romanize: {_romanized} substitution(s) -> Latin")
            except Exception as exc:  # noqa: BLE001 — additive; leaves the text as-is
                print(f"romanize skipped: {_safe_error(exc)}")
        self._results.set_reading(rid, blocks)  # overwrite the raw reading with cleaned text
        parts = chunk_speech_texts(blocks, s.synth_chunk_words)  # one pass, reused below
        if _romanized:  # only then does the refine-built article need re-deriving
            article = "\n\n".join(parts) or article
        self._results.set_article(rid, article)

        # summary -> recordings.summary (map-reduce over the refined parts, ADR-0016 §2)
        r2 = self._stages.get_or_create(job.id, StageName.SUMMARY)
        self._stages.mark_running(r2.id)
        t1 = datetime.now(timezone.utc)
        try:
            summary = await summarize_article(parts, s, language)
        except Exception as exc:  # noqa: BLE001 — summary is additive
            self._stages.mark_failed(
                r2.id,
                {"code": "synthesis_error", "message": _safe_error(exc),
                 "stage": StageName.SUMMARY.value},
                attempts=r2.attempts + 1,
            )
            return
        m2 = {"chars": len(summary)}
        if lifecycle:
            m2["vram_llm_mb"] = vram_used_mb()  # while the LLM is still resident
        self._stages.mark_completed(
            r2.id, data={}, metrics=m2,
            started_at=t1.isoformat(), finished_at=datetime.now(timezone.utc).isoformat(),
        )
        if summary:
            self._results.set_summary(rid, summary)

        # entity_extraction -> candidates for the ENTITY_RESOLUTION job (M2).
        # Third LLM step in the same resident window — zero extra model thrash.
        if not s.entity_extraction_enabled:
            return
        r3 = self._stages.get_or_create(job.id, StageName.ENTITY_EXTRACTION)
        self._stages.mark_running(r3.id)
        t2 = datetime.now(timezone.utc)
        try:
            candidates = await extract_entities(parts, s)
        except Exception as exc:  # noqa: BLE001 — extraction is additive
            self._stages.mark_failed(
                r3.id,
                {"code": "synthesis_error", "message": _safe_error(exc),
                 "stage": StageName.ENTITY_EXTRACTION.value},
                attempts=r3.attempts + 1,
            )
            return
        self._stages.mark_completed(
            r3.id, data=candidates.model_dump(mode="json"),
            metrics={"people": len(candidates.people), "topics": len(candidates.topics),
                     "music": len(candidates.music)},
            started_at=t2.isoformat(), finished_at=datetime.now(timezone.utc).isoformat(),
        )
        return candidates

    def _reuse_music_tracks(self, recording_id, params) -> list[dict] | None:
        """Cache-on-rerun (ADR-0031): if music-reuse is on and this recording already has tracks
        (a prior run), return them reshaped for the music stage so a RE-transcribe makes ZERO
        Shazam calls (every re-run otherwise re-hammers the IP rate-limit → connection aborts).
        None ⇒ recognize fresh. A job payload `force_music_recognition: true` opts out."""
        s = get_settings()
        if (
            not s.music_reuse_existing_tracks
            or recording_id is None
            or (params or {}).get("force_music_recognition")
        ):
            return None
        try:
            rows = (
                self._client.table("tracks")
                .select("start_sec,end_sec,title,artist,album,isrc,provider_payload,boundary_confidence")
                .eq("recording_id", str(recording_id)).order("start_sec").execute().data
                or []
            )
        except Exception:  # noqa: BLE001 — reuse is an optimization; on any error recognize fresh
            return None
        if not rows:
            return None
        from app.pipeline.stages.music import reuse_tracks_from_db
        return reuse_tracks_from_db(rows)

    async def _run_chunked(self, job: Job, audio_samples, structure, s, language=None) -> dict:
        """Chunk-parallel heavy-stage processing for long TRANSCRIBE files (ADR-0014).
        Records standard heavy-stage rows (so the progress UI is unchanged) with aggregate
        metrics, then finalizes from the merged result."""
        chunks = plan_chunks(
            structure, len(audio_samples) / 16000, s.chunk_target_s, s.chunk_min_s, s.chunk_max_s
        )
        heavy = [
            StageName.SOURCE_SEPARATION, StageName.ASR_TRANSCRIPTION, StageName.DIARIZATION,
            StageName.VOICE_EMBEDDING, StageName.MUSIC_RECOGNITION,
        ]
        rows = {n: self._stages.get_or_create(job.id, n) for n in heavy}
        for n in heavy:
            self._stages.mark_running(rows[n].id)

        # Cache-on-rerun (ADR-0031): reuse existing tracks so the chunked music step skips Shazam.
        reuse_tracks = self._reuse_music_tracks(
            job.recording_id, job.payload.model_dump(mode="json"))
        t0 = datetime.now(timezone.utc)
        asr_d, diar_d, music_d, voice_d, m = await _watchdog(
            run_chunked(
                audio_samples, structure, job.id, job.recording_id, s, chunks,
                resume=self._chunk_results, language=language, reuse_tracks=reuse_tracks,
            ),
            _stage_budget_s(audio_samples),
            "chunked_transcribe",
        )
        # The heavy stages run CONCURRENTLY inside run_chunked, so record each one's true
        # COMPUTE window [t0, t0 + its_seconds] rather than the shared wall (which would
        # make every stage show the whole run). source_separation is off (chunked).
        ts = t0.isoformat()

        def fin(secs) -> str:
            return (t0 + timedelta(seconds=float(secs or 0))).isoformat()

        self._stages.mark_completed(rows[StageName.SOURCE_SEPARATION].id,
                                    data={"separated": False, "reason": "chunked-off"},
                                    metrics={"skipped": True}, started_at=ts, finished_at=fin(0))
        self._stages.mark_completed(rows[StageName.ASR_TRANSCRIPTION].id, data={},
                                    metrics={"segment_count": m["segment_count"],
                                             "chunk_count": m["chunk_count"],
                                             "chunk_wall_s": m["chunk_wall_s"],
                                             # ADR-0034 degradation trace — the queryable
                                             # side of the per-chunk RTF watchdog.
                                             **{k: m[k] for k in
                                                ("asr_rtf_mean", "asr_rtf_max", "asr_degraded")
                                                if k in m}},
                                    started_at=ts, finished_at=fin(m.get("asr_pipeline_s")))
        self._stages.mark_completed(rows[StageName.DIARIZATION].id, data={},
                                    metrics={"speaker_count": m["speaker_count"]},
                                    started_at=ts, finished_at=fin(m.get("diar_pipeline_s")))
        self._stages.mark_completed(rows[StageName.VOICE_EMBEDDING].id, data={},
                                    metrics={"embedded": len(voice_d.get("embeddings") or [])},
                                    started_at=ts, finished_at=fin(m.get("merge_s")))
        if m.get("music_failed"):  # best-effort: tolerated, the job still completes (P1)
            self._stages.mark_failed(
                rows[StageName.MUSIC_RECOGNITION].id,
                {"code": "stage_error", "message": m["music_failed"],
                 "stage": StageName.MUSIC_RECOGNITION.value, "best_effort": True},
                attempts=1,
            )
        else:
            self._stages.mark_completed(rows[StageName.MUSIC_RECOGNITION].id, data={},
                                        metrics={"track_count": m["track_count"]},
                                        started_at=ts, finished_at=fin(m.get("music_s")))

        result = await self._finish_transcribe(job, asr_d, diar_d, music_d, voice_d)
        # Finalized successfully — drop the chunk-resume cache for this job.
        try:
            self._chunk_results.clear(str(job.id))
        except Exception:  # noqa: BLE001 — cache cleanup is best-effort (cascades on job delete)
            pass
        return result

    @staticmethod
    def _dedup_result(job: Job, matched_recording_id) -> dict:
        """Result for a job that the dedup gate short-circuited (no transcription)."""
        return TranscribeBroadcastResult(
            recording_id=job.recording_id,
            duration_seconds=0.0,
            deduplicated=True,
            matched_recording_id=matched_recording_id,
        ).model_dump(mode="json")

    @staticmethod
    def _build_result(job: Job) -> dict:
        """Minimal valid JobResult for the job type.

        Stages don't yet populate rich results; the runner emits a schema-valid
        skeleton result so the row round-trips through the JobResult union.
        """
        if job.type is JobType.INGEST_CRAWLED_SOURCE:
            return IngestCrawledSourceResult(
                recording_id=job.recording_id
            ).model_dump(mode="json")
        if job.type is JobType.TRANSCRIBE_BROADCAST:
            return TranscribeBroadcastResult(
                recording_id=job.recording_id, duration_seconds=0.0
            ).model_dump(mode="json")
        return SpeakerResolutionResult(recording_id=job.recording_id).model_dump(
            mode="json"
        )

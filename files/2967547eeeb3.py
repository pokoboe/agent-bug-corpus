"""Worker settings (pydantic-settings).

Loaded from the process environment and/or `worker/.env` (copied from
`infra/.env.example`). The worker uses the **service-role** key — it bypasses
RLS and is the only component besides the crawler/backend-admin allowed to.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# worker/app/core/config.py -> parents[2] == worker/
_WORKER_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_WORKER_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Supabase (service-role; bypasses RLS) ---
    supabase_url: str
    supabase_service_role_key: str

    # --- Redis / arq signal transport ---
    redis_url: str = "redis://localhost:6379"

    # --- Worker runtime ---
    # Which stage class this process may run: 'cpu' | 'gpu'. The GPU/CPU queue
    # split is a locked decision; the skeleton ships only CPU stages
    # (fingerprint, dedup_lookup, ingest) and a single arq queue. Routing GPU
    # stages (Demucs/Whisper/pyannote) to a dedicated queue is a later step.
    worker_queue: str = "cpu"
    worker_max_jobs: int = 4
    # Windows: use SelectorEventLoop instead of the default Proactor (ADR-0031) so an aiohttp
    # connection abort (Shazam throttle → WinError 10053) can't corrupt the loop into "10038 not a
    # socket". SAFE here because our only subprocess (Demucs) uses sync subprocess.run, not
    # asyncio.create_subprocess_*. Set False only if an asyncio subprocess is ever added.
    worker_selector_event_loop: bool = True
    # Outer arq bound only. Protection layering (ADR-0017): per-phase hangs -> the
    # stage watchdog (3x audio); worker death -> the lease/heartbeat flip; this value
    # just caps a runaway job. 3600 killed legitimate 2 h shows (observed live:
    # heavy ~30 min + per-chunk LLM synthesis 60-90 min > 1 h; synthesis has no
    # resume, so every arq timeout restarted it from scratch until attempts ran out).
    worker_job_timeout_seconds: int = 21600
    # Job lease via heartbeat (ADR-0017): the runner touches jobs.updated_at every
    # heartbeat_s while running; the recovery cron flips a running job whose
    # updated_at is older than lease_s to retrying/failed (5 missed beats of margin).
    job_heartbeat_s: int = 60
    job_lease_s: int = 300
    # Exponential retry backoff (P1): the recovery cron re-enqueues a 'retrying' job only after
    # delay = min(base * factor^(attempts-1), cap) has elapsed since its last attempt, so 3 fast
    # retries can't burn through a transient outage (e.g. a flaky network) in a couple of minutes.
    job_retry_base_s: int = 120
    job_retry_factor: int = 3
    job_retry_cap_s: int = 1800
    # Per-stage / chunked-phase watchdog: budget = max(floor, factor * audio seconds).
    # Observed twice live (2026-06-10): an await that never resolves (hung socket the
    # task-level timeout can't cancel) froze jobs at 0% CPU forever. The watchdog
    # ABANDONS the hung task (doesn't await its cancellation) and raises, so the job
    # fails -> retrying -> cron re-enqueues -> chunk-resume completes it.
    stage_watchdog_floor_s: float = 1800.0
    stage_watchdog_factor: float = 3.0
    # Load the Whisper + diarization models at worker startup so the FIRST job
    # doesn't pay the cold-load (~tens of seconds). Best-effort. Set false on
    # CPU-only/dev hosts that should boot fast and lazy-load on demand.
    worker_warm_models: bool = True

    # --- Storage bucket names (created by migrations) ---
    supabase_bucket_raw_audio: str = "raw-audio"
    supabase_bucket_artifacts: str = "artifacts"

    # --- ASR (P4): faster-whisper / CTranslate2 ---
    # large-v3 @ int8_float16 fits the 6 GB RTX 2060 (validated). On a host without
    # CUDA set WHISPER_DEVICE=cpu + WHISPER_COMPUTE_TYPE=int8.
    whisper_model: str = "large-v3"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "int8_float16"
    # Skip the startup model warm-up when the GPU already has this much VRAM in use (ADR-0030):
    # a 2nd worker process on the same 6 GB GPU must NOT also warm a resident Whisper (they'd
    # overcommit). The first worker warms; others lazy-load behind the cross-process gpu_lock.
    gpu_warm_skip_used_mb: int = 2000
    whisper_beam_size: int = 5
    # Cap VAD speech-segment length so a long music/speech bridge doesn't collapse
    # into one giant segment that anchors its text at the wrong (early) timecode.
    whisper_max_speech_s: float = 30.0
    # With word_timestamps on, split a transcript segment wherever the gap between
    # consecutive words exceeds this (a music/silence bridge) so text is anchored to
    # where it's actually spoken, not the segment's early start.
    whisper_split_gap_s: float = 5.0
    # SPEC-0011 (defect A10). The gap split above is a mitigation, and it leaves a residue: a
    # word decoded right after a long silence that faster-whisper's VAD removed can be mapped
    # back onto the END of the previous speech region, so the split strands the FIRST words of
    # an utterance inside the previous song («Еще» at 15.69 s, published as a singer's lyric,
    # while the host's sentence starts mid-phrase at 34.48 s). `finalize.restrand_gap_splits`
    # re-anchors such a head onto its own utterance. At most this many words: more than a few
    # is a sentence, not a stranded head, and this rule does not get to rewrite sentences — a
    # four-word fragment is where defect B1's fabricated text lives and layer B owns it.
    asr_strand_max_words: int = 3
    # When a transcript row BELONGS to a song, for SPEC-0011's two questions: does this row
    # live in the music, and does anything else live in the same song as the stranded head?
    # One threshold, one meaning. Measured on the two hand-split shows: a row that is genuinely
    # transcribed singing lies ~1.00 inside its region, a host sentence clipping the song's
    # tail lies 0.000-0.137 inside, so anything between those is the same answer.
    #
    # This replaced two geometric tests that both measured the wrong thing. A share-of-the-head
    # floor depended on how long the word happens to be (0.25-0.61 across five real strandings
    # of one show, and «Just» landed on 0.5000 exactly). A straddle-the-leading-edge test looked
    # exact on those five and then refused four real repairs on the next show, where the head
    # sits up to 138 s inside the song. What actually separates the two populations is whether
    # the head is ALONE in that song: fourteen real strandings are, the one transcribed song
    # holds seventeen rows. (The owner's «Just You and Me Dancing», 2026-09-20.)
    asr_strand_in_music_frac: float = 0.25
    # SPEC-0012 (defect A3). `vad_filter=True` never decodes the words a host speaks over a
    # track's fading outro, so a block opens mid-phrase — measured against the audio on the two
    # hand-split shows, 14 of 29 speech blocks lose their opening. The pipeline already locates
    # them: the diarizer hears the voice, so its turn starts before the first transcribed word
    # inside it (mean gap 2.37 s on N175, 3.30 s on N176) and `backextend_speech_starts` has
    # been moving the display anchor by exactly that since NEW-7, without adding text.
    #
    # Below this, there is nothing to go back for; the measured losses are 0.3-7.3 s.
    # Off switches exist so a measured regression can be undone without a deploy; this one is
    # ON because the audit says 14 of 29 blocks need it, and a flag defaulting to off would
    # have shipped a repair nobody runs.
    asr_onset_recover_enabled: bool = True
    asr_onset_recover_min_gap_s: float = 0.4
    # And the cap, which is defect A11's fix as much as a cost bound: a diarization turn that
    # is itself 20 s long and begins inside a song would otherwise have the recovery pass
    # decode 20 s of that song and the back-extension anchor the block inside it. Both of the
    # audit's 20.00 s gaps are that shape.
    # Raised 8.0 -> 12.0 on 2026-09-21: after the first re-run, N175 still had three
    # unrecovered gaps of 9.6, 10.1 and 11.5 s holding real speech, against one of 30.65 s
    # that is the A11 shape (a turn beginning inside a song). 12 keeps the three and refuses
    # that one, and the recovery's own guards — the run must REACH the block, and it must
    # survive the hallucination and credit-line filters — are what stop a longer clip over
    # music from publishing anything.
    asr_onset_recover_max_s: float = 12.0
    # How much audio the recovery decodes around a gap. Whisper given two seconds INVENTS —
    # «Модерн последнего века» came back as «Вернемся к последнему» and reached the archive on
    # the 2026-09-21 re-run. The block-start audit reads 20 s at the same places and decodes
    # them correctly, so the repair reads 20 s too. The extra audio is context and control,
    # never content: only words inside the gap are published.
    asr_onset_recover_window_s: float = 20.0
    # How far BEFORE the diarization onset the recovery may keep words. The onset is where the
    # diarizer first heard the voice, and the utterance routinely starts a word earlier: on the
    # 2026-09-21 re-run the repair returned «Неизвестный солдат из страны Швейцарии» and
    # «Эйде из Франции» correctly and missed only «Группа» and «Тетра», one word each, every
    # time. Bounded by the previous published row's end and by a contiguity test, so reaching
    # back can never take text from the utterance before.
    asr_onset_recover_lead_s: float = 2.0
    # SPEC-0020: one timeline. "v1" is the pipeline as it stands; "v2" turns on its steps as
    # they land, each judged on the whole e2e scorecard (tooling/e2e_corpus.py) before the
    # default moves. Step 2a: every TALK SPAN — the gap between two of the segmenter's music
    # regions — is decoded whole, from the voice onset the diarizer hears, and its rows replace
    # the main decode's where they say the same thing (row by row, under a control). It
    # supersedes `recover_onsets` under v2 (which still runs if the span pass cannot), and
    # `asr_onset_recover_enabled` does not switch it off — `pipeline_timeline` does. The gate
    # (`e2e_corpus.py span-decode`, temperature 0, whole-span replacement): 262 of 291 missing
    # words back (90 %), 2.7 % unconfirmed. What ships was re-measured end to end instead, on
    # all seven shows (SPEC-0020 Phase 2 log, run v2e): lost words 315 -> 196 on the FMD four.
    pipeline_timeline: Literal["v1", "v2"] = "v1"
    # How far back from the segmenter's music edge a diarization turn may start and still be
    # the span's onset. The host starts over the fading track; Phase 1 measured the diarizer
    # within 0.1-0.5 s of the hand mark there, the segmenter 0.6-2.1 s late. 10 s is the value
    # the span-decode gate ran with, and a turn starting earlier than that is the A11 shape.
    timeline_onset_lead_s: float = 10.0
    # ...and how far AFTER the edge the first turn may start (the edge is sometimes early).
    timeline_onset_after_s: float = 5.0
    # A talky speaker's turn that straddles the music edge reaches the onset back this far (the
    # host over a long outro: fmd2005 13-21 s, five spans; no other corpus show has one), and
    # one this long wholly inside a region is a DJ break the segmenter missed (fmd2005 2715 s).
    timeline_onset_straddle_max_s: float = 30.0
    timeline_inner_turn_min_s: float = 15.0
    # B4: one token this many times in a row is a decoder loop, not speech («Экс-экс-экс…»
    # over N540's calm opening; «термин термин термин…» on rock120). A row holding one is
    # dropped, never repaired: loss beats invention. «нет, нет» (two) is speech and survives.
    timeline_loop_min: int = 6
    # The control: a span decode replaces the main decode only when it reproduces at least this
    # share of the main decode's content words in that span (SPEC-0012's 0.6 bar). Without it
    # the first e2e run of step 2a replaced N175's 35-s spoken opening with a subtitle credit.
    timeline_control_min: float = 0.6
    # When the control refuses a span, an independent two-grid oracle decides: the span decode
    # wins only if the oracle backs it by at least this much more than the main decode. On N236
    # 1517 s the main decode was a fluent invention the control could not see as garbage.
    timeline_arbiter_margin: float = 0.1
    # ...only over spans up to this long (two extra decodes each; the invention was 17 s in 31),
    # and a main row goes only where the oracle confirmed at least this many words near it.
    timeline_arbiter_max_s: float = 120.0
    # A span decode covering less than this share of the span's voiced time (garbage removed)
    # is tried again, up to this many times, and the attempt covering the most is kept. The
    # fallback samples: N175's opening decoded to «ХХХХ…» once in four (v2n). Normal spans
    # cover 0.89-1.0 on the corpus.
    timeline_span_min_cover: float = 0.8
    timeline_span_retries: int = 2
    # The job's budget for those retries plus the arbiter's oracle decodes, in decode seconds.
    timeline_extra_decode_budget_s: float = 120.0
    timeline_arbiter_min_heard: int = 3
    # Step 2b: how far inside a music region the "no host here" rule starts and stops. Phase 0
    # found every host row inside the owner's music spans within 15 s of a talk edge (an
    # announcement over a track's first bars); 10 s keeps those, the song proper is beyond it.
    timeline_deep_margin_s: float = 10.0
    # word_timestamps gives accurate per-word timing (enables the gap-split above) but
    # adds ~2-5x to ASR via DTW alignment — the single biggest ASR cost lever. Set
    # WHISPER_WORD_TIMESTAMPS=false to trade some timecode accuracy for speed.
    whisper_word_timestamps: bool = True
    # faster-whisper prompts each 30 s window with the text it decoded from the PREVIOUS one.
    # That propagates invention forward, and it is where REC-0f9d2aa6's fabricated sentence
    # came from: «История с дамором невозможно, антропология» was appended to real host
    # speech at 493 s. Measured on that recording's own chunk 1 (0-499 s): with conditioning
    # ON the sentence appears; with it OFF nothing is emitted there at all, and the chunk
    # decodes in 51 s instead of 93. This archive runs a separate XLM-R punctuation/truecase
    # pass, so the cross-window fluency conditioning buys is already provided elsewhere —
    # while the hallucinations it carries are published as the host's words.
    whisper_condition_on_previous_text: bool = False
    # RC-2 (pipeline-architecture-review): decode VAD-bounded SPEECH REGIONS one at a time
    # instead of one 8-minute chunk. Whisper prompts each 30 s window from the previous
    # one's context, and over a long chunk that loses whole sentences — «Жестокий роман с
    # Lee Hazlewood», the show's only mention of that artist, was never emitted, while the
    # same audio and settings return it verbatim from a short clip. Measured on N175, one
    # 499 s chunk vs per-region: speech #1 WER 31.5%->20.5%, #2 38.3%->21.3%, #3 60.0%->54.3%.
    # #1 is the counter-example (text that already worked) and it improved too.
    # DEFAULT OFF after the fixture measured it (2026-09-06). On clips it looked like a clear
    # win; in the pipeline it is a net loss — WER 26.1%->27.6%, host-speech recall 92.0%->80.4%,
    # DJ-break recall 13/14->11/14, and speech #1, the declared counter-example, went
    # 15.1%->19.2%. Two reasons, both mine:
    #   1. my baseline was wrong. The clip experiment compared per-region against MY 499 s
    #      reproduction, not against the production chunked path, which was already better.
    #   2. VAD regions are a SUBSET of the audio. The one-shot path let Whisper's own VAD find
    #      speech anywhere in the chunk; restricting it to my regions loses the speech outside
    #      them — 444 s recovered against 508 s.
    # And the blast-radius claim was wrong too: ASR output feeds `refine_music_regions` and
    # `detect_talk_islands`, so an 'ASR-only' change moved the SEGMENTATION (13/14 -> 11/14).
    # Nothing in this pipeline is isolated until RC-1's coupling is broken. Kept, with its
    # tests, because per-region decoding is still the right shape once the regions are the
    # segmenter's own rather than a second opinion.
    whisper_speech_region_split: bool = False
    whisper_region_merge_gap_s: float = 5.0   # a mid-sentence pause is one utterance
    whisper_region_pad_s: float = 2.0         # keep an onset that starts over the outro
    # GPU-degradation guards (ADR-0034). Healthy large-v3 int8_float16 on the 6 GB GPU
    # transcribes at RTF ~0.2; the 2026-06-28 3-hour runs measured RTF ~1.3 because the
    # model loaded while VRAM was already held (resident LLM / duplicate worker / desktop
    # apps) and WDDM silently paged the weights to system RAM. A chunk whose
    # transcribe-time/audio-time exceeds this ratio triggers a loud warning + an
    # `asr_degraded` stage metric (detection only — the job still completes).
    asr_degraded_rtf: float = 0.6
    # Free VRAM required before loading Whisper (weights + CTranslate2 workspace). Below
    # this the load still proceeds (WDDM allows oversubscription) but will spill and run
    # ~6x slower — warn loudly, naming the current VRAM holders, so the cause is visible.
    whisper_min_free_vram_mb: int = 2300
    # asr_error_correction: drop transcript segments whose Whisper no_speech_prob is at
    # or above this (music/silence the VAD let through and Whisper hallucinated over).
    whisper_max_no_speech: float = 0.6
    # Language is detected ONCE up front and forced on every chunk. Detect by VOTING over
    # this many speech windows (probability-weighted) instead of one: a single window can
    # land on a section dense with foreign band names / vocal bleed and mis-detect a whole
    # show (seen live: a Russian show detected as 'en', forcing garbled English everywhere).
    whisper_lang_detect_windows: int = 5
    # Minimum windows that must actually be FOUND before a language is forced show-wide.
    # The vote is only as good as its evidence, and it had no floor: REC-0f9d2aa6 (ФМ
    # Достоевский — a Russian show, tango-heavy) offered exactly ONE qualifying speech
    # region — 5.0 s sitting on the tail of an 8-minute unrecognized music region — and that
    # single sample said 'es' at p=0.956. The whole 44-minute show was then transcribed as
    # Spanish: 3 of 80 segments contained any Cyrillic, and everything downstream was built
    # on gibberish. Below this floor, return None and let Whisper auto-detect PER CHUNK: a
    # wrong guess then costs one chunk, not the recording.
    whisper_lang_detect_min_windows: int = 2

    # --- Diarization (P5): sherpa-onnx (ungated ONNX; NO torch) ---
    # Speaker diarization via sherpa-onnx: a pyannote-segmentation-3.0 model exported
    # to ONNX (MIT) + a CAM++ speaker-embedding ONNX (Apache-2.0), both ungated and
    # downloaded out-of-band into worker/models/ (gitignored). Runs on CPU — fast and
    # with zero VRAM contention against the resident Whisper model. `provider='cuda'`
    # uses the GPU only if a CUDA-enabled sherpa-onnx build is installed; the default
    # CPU wheel auto-falls back to CPU regardless.
    diarization_segmentation_model: str = str(
        _WORKER_DIR / "models" / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    )
    diarization_embedding_model: str = str(
        _WORKER_DIR / "models" / "3dspeaker_campplus_sv_zh_en_advanced.onnx"
    )
    diarization_provider: str = "cpu"
    diarization_threshold: float = 0.8  # sherpa clustering; re-clustering below is the real lever
    diarization_num_speakers: int = -1  # -1 = auto-estimate the count via threshold
    diarization_num_threads: int = 8  # CPU sherpa-onnx is the bottleneck
    # SPEC-0019 §1: `OfflineSpeakerDiarization.process` holds the GIL for its whole run (probe,
    # sherpa-onnx 1.13.2: a 50 ms ticker got ONE tick in 159 s). In a thread it froze the worker —
    # no heartbeat, so a 41-min show's lease expired mid-diarization and the job ran three times
    # at once (`a21f8968`). It runs in this many child processes instead; 1 = the parallelism the
    # GIL already allowed, so no new CPU contention. 0 = the old in-thread path (rollback only).
    diarization_processes: int = 1
    # SPEC-0019 §6: the worker's stdout/stderr are also written to `<dir>/worker-YYYYMMDD.log`
    # (timestamped lines, app/core/logtee.py). Empty = console only. `logs/` is gitignored.
    worker_log_dir: str = str(_WORKER_DIR.parent / "logs")
    # Re-cluster sherpa's over-split turns by speaker embedding (avg-linkage). Embeddings
    # separate speakers cleanly (ground truth: intra ~0.52 vs cross ~0.11), so this
    # collapses the raw clusters to the true count. `sim` = min inter-cluster mean cosine
    # to merge — higher keeps distinct speakers apart (tune on real labelled data).
    diarization_recluster: bool = True
    diarization_recluster_sim: float = 0.4  # legacy (pre-silhouette threshold; unused)
    # Speaker-count estimation (ADR-0014): instead of a fixed similarity threshold (which
    # can't both keep distinct voices apart AND merge one voice's varied turns), pick K by
    # silhouette over K=1..max. If no split beats `min_silhouette`, it's ONE speaker — this
    # is what stops a single-host monologue from shattering into dozens of 'speakers'.
    diarization_max_speakers: int = 8
    # SPEC-0008's escape hatch lived here. The filter it guarded was withdrawn on 2026-09-16
    # (three review rounds, then the premise failed on real rows — see the spec's *What
    # happened*), so the setting is gone rather than left at a value nothing reads: a knob that
    # does nothing is the next reader's hour. `chunked.music_turn_stats` now only COUNTS the
    # music-dominated turns, keyed on `reading_suppress_frac`, and nothing acts on the count.
    diarization_min_silhouette: float = 0.18
    # SPEC-0009. Minimum turn duration to take part in FITTING the speaker centroids. Every turn
    # is still ASSIGNED to the nearest centroid afterwards, including a one-second "да" — the
    # owner's rule is that hosts may speak for any length and a question-answer exchange has no
    # floor, so this may never decide what is published, only what the decision rests on.
    #
    # Short turns embed to noise: on 79f9308a, 84 of 254 speech turns are under 5 s and the
    # agglomerative tree collapsed to one blob plus outliers, publishing a two-host show as a
    # monologue (G1) with the second host at 0.5 % recall against hand-labelled ground truth.
    # Swept against that fixture the result is a step and then FLAT: 3-5 s give 0 % recall,
    # while 6, 8, 10, 12, 15 and 20 s all give an identical 96.7 % / 94.3 %. 10.0 sits at twice
    # the cliff and still fits on 132 of 255 turns there. 0.0 disables the floor, which is the
    # behaviour every caller had before this setting existed. Evidence is ONE show.
    diarization_fit_min_s: float = 10.0
    # SPEC-0010. A diarization cluster is a PERFORMER — a song, not a person on the show — when
    # its share of turns inside a music region is at least this AND it holds less than
    # `speaker_music_max_open_s` outside those regions. It then gets no stored voiceprint and is
    # not counted in the job result's `speaker_count`. It KEEPS its `speakers` row: a moderator
    # verifying the verbatim text should see that a different voice sang there, and the row is
    # what keeps that transcript row's `speaker_id` non-NULL — `None` already means "nothing
    # overlapped this segment" to five other readers, and a first version that overloaded it
    # recreated four separate published defects.
    #
    # Measured per cluster on every recording with ground truth: humans 0-23 % of turns inside a
    # region, songs 88-100 %. Nothing between. The unit is the CLUSTER — a host's back-announce
    # inside a song belongs to the host's cluster — which is what the withdrawn SPEC-0008 got
    # wrong three times by filtering TURNS.
    #
    # Outside 0 < x <= 1 the rule REFUSES to run rather than pretending: at 1.0 a song measuring
    # exactly 1.0 would still match `>=`, and at 0.0 every cluster would match.
    speaker_music_cluster_frac: float = 0.80
    # The absolute ceiling beside it, in seconds of air-time OUTSIDE the music regions. Measured:
    # humans 540 / 644 / 761 / 3586 s, songs 0 / 2.7 / 4.7 / 7.7 / 8.2 / 99 s. 120 sits in a gap
    # of four hundred seconds. It replaced a first version that protected exactly ONE cluster (the
    # largest), which suppressed a second real voice over the same beds and became a no-op when a
    # fuzzily-segmented song cluster was itself the largest. (/code-review, 2026-09-17.)
    speaker_music_max_open_s: float = 120.0

    # --- LLM synthesis (M1 / ADR-0015): local LLM via Ollama ---
    # Powers the product layer: text_refinement (raw ASR -> coherent prose), summary, and
    # (later) entity extraction. Runs AFTER transcription (batch, not real-time); Ollama
    # manages its own GPU loading and falls back to CPU. The client is behind a small
    # interface so an API backend can swap in (`llm_provider`).
    llm_enabled: bool = True
    llm_provider: str = "ollama"                       # 'ollama' | (future) 'api'
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"                       # Russian-capable instruct; tune per quality
    llm_timeout_s: float = 600.0
    llm_num_ctx: int = 8192                             # model context window (tokens)
    llm_temperature: float = 0.2                        # low — faithful cleanup, not creative
    # Keep the Ollama model resident across the job's MANY sequential synthesis calls
    # (refine chunks + summary). NEVER 0 — that would reload weights between every chunk
    # (ADR-0016 §1). The runner explicitly unloads the LLM when synthesis finishes.
    llm_keep_alive: str = "10m"
    # Retry transient Ollama failures (ADR-0033): a connection drop mid-generation on the 6 GB
    # GPU, or a 5xx while the runner (re)loads. Exponential backoff; non-streaming calls are safe
    # to repeat. Paired with refine_blocks' per-chunk tolerance so synthesis never fails wholesale.
    llm_retry_attempts: int = 3
    llm_retry_base_s: float = 1.0
    llm_retry_cap_s: float = 15.0
    # Synthesis (article + summary). Refine the transcript in chunks small enough to leave
    # the model room to rewrite within num_ctx. `synth_summary_max_chars` is the single-pass
    # threshold AND the reduce-batch cap of the map-reduce summary (ADR-0016 §2) — longer
    # articles are summarized per chunk then reduced; nothing is truncated away.
    synth_chunk_words: int = 1800
    synth_summary_max_chars: int = 12000
    # ADR-0046 / SPEC-0013: the summary is secondary — it restates the tracklist + tags and was
    # the largest remaining LLM consumer per show. Off by default; SUMMARY_ENABLED=1 restores it.
    # Either way it is never on the critical path: a failed summary does not skip entities.
    summary_enabled: bool = False
    # Tail-stitch (ADR-0016 §3): pass the previous chunk's last N refined words as
    # non-emitted context so sentences flow across chunk seams. 0 disables.
    synth_stitch_words: int = 120
    # Marker round-trip guard (NEW-3): the refine LLM (small model) can drop a `[[N]]`
    # marker and SHIFT the surviving markers' bodies, so a valid marker carries another
    # block's text. Apply a cleaned block only if it shares >= this fraction of content
    # tokens with the block's own raw text; otherwise keep the raw text (which is correct,
    # just unpolished). Wide margin: legit cleaning stays >0.6, a shifted body is ~0.
    synth_refine_min_overlap: float = 0.4
    # Reading view (timecoded cleaned transcript): a speech block ends on a speaker
    # change, a silence gap > reading_block_gap_s, a music-track start, or once it
    # reaches reading_block_max_words (a navigation split inside a long monologue).
    reading_block_gap_s: float = 12.0
    reading_block_max_words: int = 220
    # Drop a reading speech block whose overlap with a music track span is >= this fraction of
    # its duration (ADR-0024): sung lyrics / played records / sung idents are inside a track,
    # genuine DJ talk is between tracks (after talk-island trimming), so this keeps host talk.
    reading_suppress_frac: float = 0.6
    # ADR-0033 P2-C: a host_speech block with mean ASR confidence BELOW this and at least
    # `reading_lyric_suspect_min_words` words is a SUSPECTED sung-lyric the track-overlap
    # heuristic missed (a vocal song with no recognized track transcribes with low confidence).
    # The LLM lyrics-reclassifier judges these; only ones it confirms as lyrics flip (safe
    # default keeps host_speech). Set <=0 to disable the pass.
    reading_lyric_suspect_conf: float = 0.6
    reading_lyric_suspect_min_words: int = 8
    # A speech block's start = its first TRANSCRIBED word. When the DJ talks over a track's
    # outro, Whisper drops those over-music words, so the block starts a few seconds late,
    # pinned to the music-stop instant (the block start == the previous track's detected end).
    # Diarization VAD (`turns`) hears the voice through the fading music where Whisper doesn't,
    # so back-extend the block start to the onset of the diarization turn that contains its
    # first word — bounded by this cap so a merged turn can never drag the start far backward.
    # Measured on REC-0bfb5676: recovers the owner's 13 hand-corrected boundaries to ±0.2s.
    #
    # **Lowered 20.0 -> 8.0 on 2026-09-20 (SPEC-0012 part 2, defect A11).** At 20 s the cap was
    # the ONLY bound left when a diarization turn is itself 20 s long and begins inside a song:
    # the block-start audit found two blocks anchored exactly 20.00 s before their first word,
    # in places where the audio says something else entirely (N175 1427.34, N176 1302.22). Every
    # onset the audit measured as REAL is 0.3-7.3 s before the first word, so 8 s keeps all of
    # them and refuses the shape that has only ever been wrong. It is also the span the onset
    # recovery is willing to decode (`asr_onset_recover_max_s`), which keeps one question with
    # one answer: how far before its first word may a block claim to have started.
    reading_onset_backextend_max_s: float = 8.0
    # --- Entity layer (M2, ADR-0016 §4-5) ---
    # Extraction runs inside the synthesis LLM window (one JSON call per refined
    # chunk, merged in code); resolution is the separate ENTITY_RESOLUTION job.
    # Caps bound the LLM output AND the resolution payload size; sim thresholds are
    # pg_trgm similarity() floors for auto-link (topics) / auto-propose (people).
    entity_extraction_enabled: bool = True
    # ADR-0036 §3: the total cap leaves room for GLiNER's NER-only musician finds on
    # name-dense shows (the LLM prompt still asks for <=10, so its curated set leads);
    # NER-only additions get their own sub-cap inside the total.
    entity_max_people: int = 24
    entity_max_ner_people: int = 12
    entity_max_topics: int = 10
    entity_max_music: int = 20
    # ADR-0036 §2: bands NAMED IN SPEECH (GLiNER band-dominated clusters) become
    # artist-mention candidates, resolved against the EXISTING artists canon only.
    # Generous cap (a payload/DB BOUND, not a quality filter): on a name-dense show
    # most real bands are said ONCE (the 2026-07-09 field check: 45 gated clusters,
    # ~24 real acts, mostly n=1) — truncating by count cuts real bands, and the human
    # confirm gate already bounds what goes public.
    entity_max_artist_mentions: int = 60
    entity_topic_sim_threshold: float = 0.45
    entity_person_sim_threshold: float = 0.55
    # Artists canon (M3a): trigram floor for matching a Shazam artist string to an
    # existing artist entity (higher than topics — artist names are short/precise).
    entity_artist_sim_threshold: float = 0.6
    # Model-lifecycle (ADR-0016 §1): 7B-Q4 (~4.7 GB) + Whisper int8 (~1.6 GB) can't
    # co-reside on 6 GB. Under the GPU single-flight lock, synthesis frees the cached
    # CTranslate2 Whisper model, runs the LLM resident, then unloads it and re-warms
    # Whisper. Only engages when whisper_device='cuda'; disable on bigger GPUs.
    synth_gpu_lifecycle: bool = True

    # --- Tiered text-enrichment stack (ADR-0035 Phase A) ---
    # "tier": punctuation+truecase via the multilingual XLM-R token classifier (CPU,
    # seconds/show) with automatic LLM fallback for unsupported languages; "llm": the
    # legacy full-LLM refine (marker protocol; ~60-90 min/show on the 6 GB GPU).
    # Default flipped to "tier" after the 2026-07-03 eval PASS on 3 reference shows
    # (2xRU + 1xEN): 6-24 s/show, word ratio 1.000x, midcap defect -14..-34%.
    synth_text_engine: str = "tier"
    # Proper-noun canonicalization Concern A (2026-07-26): after refine, a dedicated LLM pass
    # (temp=0) rewrites foreign proper nouns from phonetic Cyrillic to their real Latin spelling
    # («Мэллоу»→Mellow) directly in the reading text — the in-script punctuator/refine never
    # romanizes and transliteration can't ("mellou"≠"Mellow"). Runs in the resident-LLM window.
    # DEFAULT OFF (2026-09-03): this is the one path where an ungrounded LLM guess is applied
    # AUTOMATICALLY to public reading text — no MusicBrainz gate, no proposal layer, no override,
    # and the pre-romanize text survives only in `transcripts`. Every other name mechanism is
    # corroborated (namefix needs the recording's own tracklist; #3B needs a phonetic twin in the
    # speech AND an MB confirmation). Its own shipping commit named end-to-end validation as an
    # immediate follow-up and that never ran — so it stays opt-in until it does.
    # Turn on with ROMANIZE_ENABLED=1. See docs/proper-noun-canonicalization-plan.md.
    romanize_enabled: bool = False
    punct_model: str = "1-800-BAD-CODE/xlm-roberta_punctuation_fullstop_truecase"
    punct_model_dir: str = str(_WORKER_DIR / "models" / "punctuators")
    # Per-block content guard (mirrors the NEW-3 philosophy): a punctuated block whose
    # word count drifts outside [min, max]×raw keeps its raw text.
    text_stack_min_word_ratio: float = 0.8
    text_stack_max_word_ratio: float = 1.3
    # --- Phase B: GLiNER multilingual NER for people (ADR-0035; ADR-0033 anchors) ---
    # "gliner": zero-shot person/musician/band tagging over the refined parts, fused
    # (union) with the LLM candidates — real surface forms + the Phase 4 musician
    # hint. "llm": people from the LLM alone (pre-Phase-B behavior).
    entity_ner_engine: str = "gliner"
    ner_model: str = "urchade/gliner_multi-v2.1"
    ner_model_dir: str = str(_WORKER_DIR / "models" / "gliner")
    ner_threshold: float = 0.4
    # Sentence-packed window size fed to the encoder (truncates at 384 tokens; ~90
    # words keeps every mention visible in all roster languages).
    ner_window_words: int = 90
    ner_max_surface_forms: int = 8

    # --- Chunk-parallel transcribe (ADR-0014): scale to 1-2 h archives ---
    # Long files are split at structure seams and processed with resource overlap (ASR on
    # GPU ‖ diarization on CPU ‖ music on network), then merged with global speaker
    # reconciliation. Also keeps per-chunk turn counts small so the O(n^3) re-clustering
    # never blows up on long files. Only engages when audio_s > chunk_max_s.
    transcribe_chunked: bool = True
    chunk_engage_s: float = 2700.0         # only chunk files longer than this (~45 min);
                                           # shorter files run the simpler linear path
                                           # (chunking's payoff is avoiding the O(n^3)
                                           # re-cluster cap on long files, not speed yet).
    chunk_target_s: float = 480.0          # aim ~8 min per chunk
    chunk_min_s: float = 120.0             # merge a shorter tail back
    chunk_max_s: float = 720.0             # hard cap on a single chunk
    chunk_cpu_concurrency: int = 2         # concurrent diarization chunks (CPU cores)

    # --- Dedup gate (P7): self-consistent acoustic fingerprint (numpy; no fpcalc) ---
    # The fingerprint/dedup_lookup stages detect a re-upload of existing content BEFORE
    # any heavy stage runs. Compares against our OWN recordings only (Postgres array
    # overlap), so AcoustID/Chromaprint compatibility is unnecessary. `chromaprint_fpcalc_path`
    # is a future hook to swap in a real fpcalc binary.
    dedup_overlap_threshold: float = 0.8  # window-hash overlap fraction => duplicate
    chromaprint_fpcalc_path: str = ""      # optional: path to fpcalc.exe (unused by default)

    # --- Source separation (P7): Demucs vocal isolation for speech-over-music ---
    # Heavy ML (torch + demucs, GPU) — ADR-0013. Best-effort + failure-isolated: any
    # load/OOM/decode error falls back to the raw mix and the job still completes.
    # Runs first; the runner routes the vocals stem to ASR/diarization/voice_embedding
    # while music_recognition keeps the raw mix.
    # OFF by default (ADR-0014): the Exotica A/B showed GLOBAL Demucs strips music to
    # near-silence and Whisper then hallucinates "subtitle credit" artifacts on the
    # residual (the no-Demucs run was cleaner). Re-enable per-segment (speech-over-music
    # only) once a precise structure detector exists. SOURCE_SEPARATION_ENABLED=true to force.
    source_separation_enabled: bool = False
    source_separation_model: str = "htdemucs"
    source_separation_device: str = "cuda"   # auto-falls back to CPU on CUDA OOM
    source_separation_overlap: float = 0.25  # demucs segment overlap
    source_separation_timeout_s: float = 1800.0  # hard cap on the isolated demucs subprocess

    # --- Voice embedding (P7): per-speaker 192-d voice vectors, INTERNAL-ONLY ---
    # GDPR Art. 9 (biometric special category). Reuses the diarization CAM++ extractor
    # (no extra model / no torch). One mean L2-normalized vector per diarized speaker,
    # sampling its longest turns up to `budget_s` seconds. Persisted to
    # speaker_embeddings (service_role only); never exposed publicly. ADR-0007.
    voice_embedding_enabled: bool = True
    voice_embedding_budget_s: float = 60.0  # max audio sampled per speaker (cost bound)

    # --- Music recognition (P6): shazamio / Shazam (free, NO key; unofficial API) ---
    # Best-effort + failure-isolated: any Shazam/network/rate-limit error -> 0 tracks
    # and the transcribe job still completes. The audio is chunked into windows, each
    # recognized via Shazam; the finalizer dedups consecutive identical matches into
    # timecoded tracks. Set MUSIC_ENABLED=false to skip music recognition entirely.
    music_enabled: bool = True
    # Cache-on-rerun (ADR-0031): when a recording is RE-transcribed and already has tracks from a
    # prior run, reuse them instead of re-calling Shazam (every re-run otherwise re-hammers the IP
    # rate-limit → connection aborts). Payload `force_music_recognition: true` overrides.
    music_reuse_existing_tracks: bool = True
    music_window_seconds: float = 20.0
    # SPEC-0020 step 2c-2 (v2): a block whose windows named different artists is re-probed every
    # `music_contested_step_s`; an artist holding `music_contested_majority` of the matched probes
    # (and at least `music_contested_min_votes`) becomes the block. Measured with real calls:
    # Pierre Bastien 12/12 and Girlfrendo 10/11 (both the owner's labels); rock120's montage
    # splits four ways (33 %) and is left alone.
    music_contested_step_s: float = 10.0
    music_contested_majority: float = 0.6
    music_contested_min_votes: int = 3
    # Only a block that can be one song is contested (continuous-music blocks run to 1463 s and
    # name many artists by right); another artist on this many consecutive probes is a segue,
    # not a dispute, and vetoes the verdict.
    music_contested_max_s: float = 300.0
    music_contested_veto_run: int = 2
    # SPEC-0032: the majority is now taken over the probes that heard a REPEATED answer (a
    # singleton is Shazam's noise on quiet music), so this floor keeps a few votes among many
    # singletons from deciding a block: the winning song must be heard by this share of ALL the
    # matched probes. Lowest real verdict measured: exotica's Metamorphosis, 9 of 21 (0.43 — its
    # other Glass answers are titled «Metamorphosis: …Five», a different key); the review's
    # counter-case, 3 votes among 12 singletons, is 0.20.
    music_contested_min_heard: float = 0.33
    # SPEC-0030 C. Two different songs in one block used to be cut at the midpoint of their
    # matched windows — with probes 60 s apart (and `music_max_windows` starving a 2-hour show)
    # that was 85 s wrong on REC-8558e656 (The Clash -> The Beatles at 21:13; it is 22:38).
    # Instead the gap is bisected: probe its middle, move whichever side Shazam names, stop when
    # the gap is under `music_boundary_min_gap_s`, on no match or on a third song (cut at the
    # middle of what is left — never worse than before). Measured on all 12 corpus shows:
    # 44 gaps, 1-4 calls each, 105 calls in all, 37 on music_only. 0 disables.
    music_boundary_max_probes: int = 6
    music_boundary_max_calls: int = 40
    music_boundary_min_gap_s: float = 2.0
    # Which SIGNATURE generator computes the fingerprint shazamio sends. "python" is the
    # library's legacy pure-Python implementation (`recognize_song`); "rust" is the modern
    # `shazamio-core` one (`recognize`). They are two independent implementations of the same
    # Shazam algorithm and they do NOT perform the same on broadcast audio — measured on
    # REC-0f9d2aa6 (2026-09-04), where the owner had matched 11/13 by hand with a phone:
    #     rust    0 of 39 windows matched
    #     python  Towa Tei, El Tangao, Moloko, Earthlings? matched on the first try
    # The python path even misses the SAME track the owner's phone missed (#11 Ladytron).
    # Everything about the audio was eliminated first — format, level, speed, channels, window
    # length, our decoder, the acoustic path — see `tooling/debug_shazam_windows.py`.
    music_signature_engine: str = "python"
    music_request_delay: float = 0.7  # retry backoff vs Shazam rate-limits (base for exp backoff)
    music_max_windows: int = 60       # cap calls / time on long files (>=1 probe/song-block)
    # SERIALIZE Shazam by default (ADR-0031): one in-flight request avoids both the IP-burst
    # throttle AND the Windows aiohttp loop-corruption (10038) that parallel aborts trigger.
    music_concurrency: int = 1
    # Connection-aware retry (ADR-0031): shazamio retries 429/5xx but NOT connection aborts
    # (WinError 10053), which is exactly how Shazam's throttle manifests. Retry those with
    # exponential backoff: delay = min(request_delay * 2^attempt, cap).
    music_recognize_max_attempts: int = 4
    music_retry_backoff_cap_s: float = 30.0
    # Hard per-call timeout on shazam.recognize: a hung socket otherwise never resolves
    # (not an error — an eternal await) and wedges the whole job. Timeout counts as a
    # failed attempt -> retry once -> window skipped (stage stays best-effort).
    music_recognize_timeout_s: float = 30.0
    # Global CROSS-JOB Shazam throttle (ADR-0018): one token bucket per worker process,
    # acquired before every recognize call. Bounds the sustained rate at backfill scale
    # (per-job music_concurrency alone multiplies by the number of parallel jobs).
    music_global_rate: float = 1.0   # tokens (calls) per second, all jobs combined
    music_global_burst: int = 3      # short bursts up to this many calls

    # --- MBID enrichment (ADR-0018): ISRC -> MusicBrainz recording, in entity_resolution ---
    # Canonical music node for the M3 wiki. Each ISRC is resolved ONCE per archive
    # lifetime (isrc_mbid_cache); MusicBrainz etiquette: >=1s between calls + a
    # descriptive User-Agent. Best-effort — failures never fail the job.
    mbid_enrichment_enabled: bool = True
    musicbrainz_base_url: str = "https://musicbrainz.org/ws/2"
    musicbrainz_rate_s: float = 1.1      # min seconds between MusicBrainz calls
    musicbrainz_timeout_s: float = 15.0
    musicbrainz_user_agent: str = (
        "RadioTranscribe/0.1 (non-commercial radio archive; contact@example.org)"
    )
    # Phase-2 (ADR-0029): best-effort artist images from open sources. Discogs image URLs are
    # auth-gated, so Discogs is used only when a personal token is configured (else MB/Shazam).
    artist_image_enabled: bool = True
    discogs_token: str | None = None
    # Structure-driven recognition (ADR-0014): when the runner supplies a structure map,
    # sample WITHIN music blocks (every stride_s, skipping the intro talk-over) instead of
    # blind whole-file sampling — concentrates the budget on music => far better coverage.
    music_block_stride_s: float = 60.0    # spacing of probes inside a music block
    music_block_intro_skip_s: float = 8.0  # skip the talk-over at a block's start
    # Which detector decides where the music is. `structure` is the four-pass chain
    # (spectral map refined by ASR coverage, DJ-cue talk islands subtracted); `vad` is
    # Silero alone — speech is what the speech detector finds, music is the rest.
    # `vad` exists to BREAK THE CYCLE (architecture review §6): the `structure` chain reads the
    # ASR transcript while `plan_chunks` decides what ASR sees, so neither side can state a
    # blast radius. ADR-0042 proposed it and was NOT ADOPTED, because the complement rule turned
    # every false talk span into a hole in a song - 63.8% end-to-end precision against the
    # chain's 98.9% on N176. What changed: `min_talk_s` removes the short false spans and
    # SPEC-0006's discriminator removes the long ones, by asking whether the voice is talking or
    # performing. ADOPTED 2026-09-14 under SPEC-0007, measured against the owner's hand splits
    # with the stored `structure` runs as the baseline:
    #
    #                        N175 stored -> vad        N176 stored -> vad
    #   music regions          14 -> 13 (truth 13)      16 -> 14 (truth 14)
    #   agreement            97.4 -> 98.5%            97.7 -> 98.3%
    #   host-speech recall   90.9 -> 95.7%            91.9 -> 96.0%
    #   host-speech precision 96.4 -> 96.9%           98.9 -> 97.0%   <- the one cost
    #   DJ-break recall      13/14 -> 14/14           15/15 -> 15/15
    #
    # 63 of 63 breaks across all four hand splits. Forward-only: this changes what the NEXT
    # recording gets and rewrites nothing already published. Set back to `structure` to revert -
    # the chain is still there, which is why SPEC-0007 does not delete it.
    segmentation_engine: str = "vad"
    segmentation_merge_gap_s: float = 5.0   # VAD spans closer than this are one talk region
    # A merged talk run shorter than this is the detector firing on sung vocals, not a
    # DJ break. Swept on both hand splits: 10-15 s is a strict win on N175 (speech
    # precision 81.5% -> 93.1%, agreement 94.6% -> 97.6%, breaks still 14/14) and a
    # small one on N176 (60.1% -> 68.6%); 20 s starts costing a real break. Applies to
    # the `vad` engine only, which is the default since SPEC-0007.
    segmentation_min_talk_s: float = 12.0
    # SPEC-0030 A. That sweep was two shows whose breaks run 16-72 s. A John Peel show
    # (REC-8558e656) links records in 8-12 s, and all four of its links were dropped here as
    # `short`, before the discriminator ever heard them; the host's own words then sat inside a
    # music region and were published as `sung_lyrics`. So a run of at least this length that is
    # under `segmentation_min_talk_s` is not dropped on length alone: it goes to the
    # discriminator and is kept only when the model is SURE it is talk, `d <= max_d` — stricter
    # than `segmentation_talk_music_margin`, because a short VAD hit inside a song is exactly what
    # the length rule was protecting against. Measured on all 12 corpus shows: the four Peel
    # links (`d` -0.44 .. -0.54) are the only runs it keeps; the one false candidate, fmd175
    # 610 s (8.4 s inside a song, `d` +0.08), stays dropped. Unscored (`d` None) stays dropped.
    # Needs the discriminator on (`segmentation_talk_music_margin > 0`); 0.0 disables.
    segmentation_short_talk_min_s: float = 8.0
    segmentation_short_talk_max_d: float = -0.20
    # ADR-0045. Drop a VAD talk run with a BEAT under it: `structure.talk_pulse` is the
    # autocorrelation peak of the onset envelope over musical tempo lags. Measured on every VAD
    # run of all three hand splits, labelled by the owner's split — AUC 0.965 overall and
    # 1.000 / 0.950 / 1.000 per show, against 0.912 for the `min_talk_s` length proxy it
    # supplements. N540's rap track scores 1.000: a beat is a beat under a spoken voice.
    #
    # 0.144 is the highest value that loses NO DJ break on any of the three (48/48 preserved).
    # At it: N175 13 regions of 13, precision 93.4% -> 97.2%; N540 18 of 18, 83.7% -> 90.2%;
    # N176 68.5% -> 79.3%, which does NOT meet ADR-0045's >= 85% bar. Nearly all of N176's
    # residual is ONE song — 111 of 128 false-speech seconds sit inside its Track#11, sustained
    # vocals with no beat for this feature to see.
    #
    # DEFAULT OFF, and staying off: SPEC-0006 REFUTED the question this asks. "Is there a beat
    # under the voice" is the wrong question, because a DJ talking over a bed is a break WITH
    # music under it — the owner's counter-example, N351 @19:53. `segmentation_talk_music_margin`
    # asks whose voice it is instead and does the job. This stays as the record of why.
    # 0.0 keeps every run, the behaviour before this existed.
    segmentation_max_talk_pulse: float = 0.0
    # The COMPLEMENT of pulse (ADR-0045). A run whose zero-crossing rate barely moves is
    # sustained singing: speech alternates voiced/unvoiced/pause and its ZCR swings. This is
    # what closes N176, whose residual was one beat-less song (Track#11).
    #
    # Together at (0.144, 0.004) the pair passes the FULL gate on all three hand splits —
    # 48/48 breaks, EXACT region counts 13/14/18, precision 93.4->97.2, 68.5->96.8, 83.7->90.2.
    # 0.003 and 0.005 pass identically, so the gate is not a knife edge.
    #
    # REFUTED 2026-09-14 — LEAVE AT 0.0. On N351 it dropped 9 of 14 runs including the
    # show's opening; the owner listened and every one is host speech, one of them over a
    # quiet bed on a noisy tuner capture. It measures RECORDING QUALITY, not singing.
    # Kept in the tree with the verdict recorded so the next person does not reinvent it.
    #
    # The thresholds were also fitted to three shows, and on N176 the two zcr populations OVERLAP
    # at span level (min HOST 0.00577 vs max MUSIC 0.00604) — the pair works there only because
    # `talk_pulse` removes the one overlapping run. That coupling was found by looking at the
    # answer. A fourth hand-split show, held out, is what would turn this from measured into
    # trusted; this repository has already seen a recalibration score F1 0.67 on its fit and
    # 0.44 on a holdout. DEFAULT OFF until then.
    segmentation_min_talk_zcr_var: float = 0.0
    # SPEC-0006 / ADR-0045 (Accepted 2026-09-14). The discriminator that works: PANNs CNN14 on
    # AudioSet, asking whether the voice is TALKING or PERFORMING — `Music` minus `Speech`.
    # Not "is there music", which the owner's counter-example refuted: a DJ over a quiet bed is
    # a break WITH music under it.
    #
    # Measured ON THIS PATH — 16 kHz pipeline samples resampled to the model's 32 kHz, which is
    # what production actually carries. (The first measurement decoded the mp3 at 32 kHz
    # directly and scored up to 0.15 higher; those numbers described a signal the pipeline does
    # not have. Re-measured here, the 16 kHz path is SAFER: HOST tops out at +0.042 instead of
    # +0.116, doubling the headroom under the margin.)
    #
    # 115 ear- and hand-labelled runs, TWO archives, two languages: ZERO deleted DJ breaks at
    # every margin from +0.10. On the four hand splits the gate passes with FP=0 AND FN=0 —
    # exact region counts 13/14/18/14, 63 of 63 breaks — across a plateau from +0.10 to +0.30.
    # So 0.20 is the middle of that plateau, not a value fitted to a number.
    #
    # The populations DO overlap (MUSIC reaches -0.126); what makes this usable is that the
    # error is one-sided. Per-recording normalisation was tried and REJECTED: it buys 3 fewer
    # missed songs for 2 deleted breaks.
    #
    # 0.0 disables. ON since SPEC-0007 (2026-09-14), together with `segmentation_engine=vad` -
    # the pair ships together or not at all, because the complement rule is only safe once the
    # false talk spans are gone. Previewed against every published transcript row before
    # flipping (`tooling/segmentation_flip_preview.py`, which runs the REAL
    # `assemble.classify_for_reading` — the function finalize itself goes through): of 430 rows
    # across the three recordings in the archive, **2** stop being host_speech - the single words
    # «Считают» and «Секс», both under a second, both in N176. The other two recordings do not
    # change at all. Nothing else moves because `classify_block_type` keeps a block by the HOST
    # as host_speech whatever music it sits in.
    #
    # That number was wrong three times before it held, every time because the tool owned a rule
    # instead of calling one: draft 1 measured music-region overlap with no host gate (9);
    # draft 2 called `classify_segment_types` alone, skipping the four passes around it (3);
    # draft 3 passed spans with no `title`, so `detect_insert_spans` saw an unrecognized show and
    # could rewrite host rows as inserts (2, but for a partly wrong reason). Draft 4 carries the
    # published titles and still says 2 - the first time the number survived a correction.
    segmentation_talk_music_margin: float = 0.20
    panns_model_dir: str = str(_WORKER_DIR / "models" / "panns")
    music_min_block_s: float = 15.0        # ignore music slivers shorter than this
    # A music region with no Shazam match >= this long -> an "unrecognized track"
    # placeholder (start/end only) the moderator can identify by hand (foundation for
    # better recognition next). Higher than music_min_block_s to skip jingles/stings.
    music_min_track_s: float = 30.0
    # --- Music-recognition rework (ADR-0022): ASR-coverage region refine + multi-chunk vote ---
    # A structure "speech" span whose ASR TIME-coverage is below this is reclassified as
    # music (vocal rock / live concert that the spectral discriminator + ASR both miss).
    music_asr_speech_cover: float = 0.15
    # Ignore likely-hallucination ASR segments (low confidence) when summing coverage, so a
    # confident Whisper hallucination over music can't "defend" the region from reclassifying.
    music_asr_conf_floor: float = 0.3
    # Multi-chunk voting: sample N chunks inside an uncertain track candidate and require
    # >= vote_min agreeing Shazam matches to confirm a title (else -> unrecognized). The
    # vote budget caps the EXTRA Shazam calls beyond the coarse pass (rate-limit safety).
    music_vote_chunks: int = 3
    music_vote_min: int = 2
    music_vote_budget: int = 24
    # Bridge a single missed/None window inside one track so it isn't split into two bogus
    # unrecognized fragments; also the max gap to merge adjacent unrecognized spans.
    music_gap_merge_s: float = 45.0
    # A music region this long with no confirmed title is a continuous performance (concert)
    # -> ONE unrecognized track spanning it, never chopped into spurious sub-tracks.
    music_concert_min_s: float = 480.0
    # --- Event-driven sampling (ADR-0023): probe by song, not by clock ---
    # Speech regions are hard boundaries (music before/after = different songs). Within a
    # non-stop music region, songs are split at near-silent gaps (vinyl track changes): a
    # run of frames below dip_frac*median-RMS lasting >= gap_s is a boundary. Recognition
    # then probes (the music_block_stride_s window plan) and tiles/dedups PER BLOCK, so a
    # match never smears across a real song/talk boundary; same-title splits are merged.
    music_energy_dip_frac: float = 0.12   # silence threshold vs the region's median RMS
    music_energy_gap_s: float = 1.0       # min near-silent run to count as a track boundary
    # --- Talk-island boundaries (ADR-0024): DJ talk is a hard boundary, trimmed off regions ---
    # On compressed FM rips the energy split + spectral discriminator miss the DJ talk between
    # songs, so one Shazam label smears over [tail of A][DJ recap][intro to B][song B]. The
    # tell is the ASR TEXT: intros/outros are full of DJ cues ("that was", "from the album",
    # "прозвучала") that never appear in lyrics. ASR segments chained by gaps <= talk_gap_s
    # form a run; a run >= talk_min_s long scoring >= talk_cue_min DJ-cue points is a host
    # island -> removed from the music region (splits a DJ break, trims an intro/outro edge).
    music_talk_gap_s: float = 6.0
    music_talk_min_s: float = 9.0
    music_talk_cue_min: int = 2
    # ADR-0024 amend: diarization is the PRIMARY signal. When the HOST (dominant speaker) is
    # talking over a run it's a boundary with NO cue words needed — and a host announcement
    # between songs is often short, so it gets a lower length bar than the cue-only path.
    music_talk_host_min_s: float = 4.0
    # host-identification-plan Phase 2: merge diarization clusters whose voice embeddings are
    # this close (cosine) — recovers an over-split host. High so only a near-identical voice
    # merges (the silhouette re-clustering already handles the general case).
    host_merge_sim: float = 0.85
    # host-identification-plan Phase 3: a recording's host is matched against known host
    # voiceprints (`hosts.centroid`). A match within this cosine DISTANCE (1 - cosine), clearly
    # closer than the runner-up by >= margin, is proposed (human-gated) as the recording's host.
    host_match_max_distance: float = 0.25
    host_match_margin: float = 0.05
    # Announcement recognizer (Phase A, announcement-recognizer-plan.md). Host speech is chunked
    # by time so each extracted name gets an approximate time; a resolved identity anchors to an
    # unrecognized track overlapping its chunk +/- margin.
    announce_enabled: bool = True       # auto-run the recognizer in the synthesis window
    announce_chunk_s: float = 240.0
    announce_anchor_margin_s: float = 120.0
    # CATALOG GATE (2026-07-22). When MusicBrainz cannot resolve an extracted (artist, title),
    # propose it anyway — raw, no mbid — purely because it was grounded in the host's words.
    # NEW-2 turned this ON for recall on niche catalogues; owner review of REC-0496f4db showed
    # the cost: a "proposal" was then not a catalog entity at all, just LLM text lifted out of a
    # garbled transcript, so the moderator got «Префьюз 73»-shaped noise to clean up by hand.
    # Measured on that show's 10 hand-verified identities: MusicBrainz resolves 8 of them EXACTLY
    # (artist score=100 with the right disambiguation, recording score=100), and the 2 it misses
    # are genuinely absent from MB (Simentera, Hellfire) — i.e. the gate rejects noise, not truth.
    # Default OFF: an empty slot a human can fill beats a fabricated identity they must first
    # detect. Turn back on only to trade precision for recall on a catalogue MB doesn't cover;
    # the durable fix for those 2 is a Discogs fallback, not un-gated LLM text.
    announce_unresolved_fallback: bool = False
    # Setlist fusion (ADR-0036 §1): the extractor's music candidates -> proposals for
    # unrecognized tracks. Forward margin covers multi-song intros ("here's three songs");
    # the pair window ties a title hit to its artist (kills wrong LLM pairings).
    setlist_enabled: bool = True
    setlist_fwd_margin_s: float = 600.0
    setlist_bwd_margin_s: float = 240.0
    setlist_pair_window_chars: int = 800
    setlist_dup_adjacent_s: float = 240.0
    setlist_pin_max_dist_s: float = 900.0


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values supplied via env/.env

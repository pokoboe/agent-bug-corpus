"""Diarization stage (P5) — local speaker diarization via sherpa-onnx.

Replaces the P3/P4 `DiarizationStub`. Splits the audio into distinct **anonymous**
speakers using ungated ONNX models (pyannote-segmentation-3.0 + a CAM++ speaker
embedding) — no torch, no HuggingFace token. Runs on CPU (fast; no VRAM contention
with the resident Whisper model). Returns speaker *turns* only; the finalizer joins
them onto the ASR segments (stages stay pure — no DB/Storage, no cross-stage calls).
"""

import asyncio
import time

import numpy as np
from faster_whisper.audio import decode_audio

from app.core.config import get_settings
from app.pipeline.base import Stage
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName

_SAMPLE_RATE = 16000

# Cached diarizer + standalone embedder (re-clustering); loading ONNX is expensive.
_diarizer = None
_embedder = None


def _build_diarizer(provider: str):
    import sherpa_onnx as so  # imported lazily (loads onnxruntime)

    s = get_settings()
    config = so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=s.diarization_segmentation_model
            ),
            provider=provider,
            num_threads=s.diarization_num_threads,
        ),
        embedding=so.SpeakerEmbeddingExtractorConfig(
            model=s.diarization_embedding_model,
            provider=provider,
            num_threads=s.diarization_num_threads,
        ),
        clustering=so.FastClusteringConfig(
            num_clusters=s.diarization_num_speakers,  # -1 => auto count
            threshold=s.diarization_threshold,
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise RuntimeError("diarization: invalid sherpa-onnx config (model paths?)")
    return so.OfflineSpeakerDiarization(config)


def _get_diarizer():
    global _diarizer
    if _diarizer is None:
        provider = get_settings().diarization_provider
        try:
            _diarizer = _build_diarizer(provider)
        except Exception:  # noqa: BLE001 — GPU build/paths may fail; fall back to CPU
            _diarizer = _build_diarizer("cpu")
    return _diarizer


def _get_embedder():
    global _embedder
    if _embedder is None:
        import sherpa_onnx as so

        s = get_settings()
        _embedder = so.SpeakerEmbeddingExtractor(
            so.SpeakerEmbeddingExtractorConfig(
                model=s.diarization_embedding_model,
                provider="cpu",
                num_threads=s.diarization_num_threads,
            )
        )
    return _embedder


def _agglomerative(emb: list, sim_thr: float) -> list[int]:
    """Average-linkage agglomerative clustering on L2-normalized embeddings: merge the
    two clusters with the highest inter-cluster mean cosine until that best < sim_thr.
    O(n^3) but n = #turns is small; the caller caps it."""
    n = len(emb)
    if n <= 1:
        return [0] * n
    e = np.asarray(emb, dtype="float64")
    sim = e @ e.T
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    while len(members) > 1:
        keys = list(members)
        best, best_sim = None, -1.0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                cs = float(sim[np.ix_(members[keys[i]], members[keys[j]])].mean())
                if cs > best_sim:
                    best_sim, best = cs, (keys[i], keys[j])
        if best_sim < sim_thr:
            break
        a, b = best
        members[a] += members[b]
        del members[b]
    labels = [0] * n
    for ci, ms in enumerate(members.values()):
        for m in ms:
            labels[m] = ci
    return labels


def _agglomerative_tree(sim: np.ndarray) -> list[tuple[int, int]]:
    """Run average-linkage agglomerative clustering all the way to one cluster ONCE,
    returning the merge order as (rep_a, rep_b) point-index pairs. Cutting the tree at
    any K is then a cheap union-find replay — so we evaluate every K from a single O(n^3)
    pass instead of re-clustering per K."""
    n = sim.shape[0]
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    merges: list[tuple[int, int]] = []
    while len(members) > 1:
        keys = list(members)
        best, best_sim = None, -2.0
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                cs = float(sim[np.ix_(members[keys[i]], members[keys[j]])].mean())
                if cs > best_sim:
                    best_sim, best = cs, (keys[i], keys[j])
        a, b = best
        members[a] += members[b]
        del members[b]
        merges.append((a, b))
    return merges


def _labels_at_k(merges: list[tuple[int, int]], n: int, k: int) -> list[int]:
    """Reconstruct cluster labels at K clusters by replaying the first n-k merges."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in merges[: max(0, n - k)]:
        parent[find(b)] = find(a)
    roots: dict[int, int] = {}
    labels = []
    for i in range(n):
        r = find(i)
        labels.append(roots.setdefault(r, len(roots)))
    return labels


def _silhouette(sim: np.ndarray, labels: list[int]) -> float:
    """Mean cosine silhouette (distance = 1 - cosine). Higher = better-separated."""
    lab = np.asarray(labels)
    dist = 1.0 - sim
    uniq = set(labels)
    if len(uniq) < 2:
        return -1.0
    scores = []
    for i in range(len(lab)):
        same = lab == lab[i]
        same[i] = False
        a = dist[i, same].mean() if same.any() else 0.0
        b = min(dist[i, lab == c].mean() for c in uniq if c != lab[i])
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def _estimate_labels(embs: list, max_k: int, min_sil: float) -> tuple[list[int], dict]:
    """Pick the speaker count K via silhouette instead of a fixed similarity threshold.
    Single-host shows (no well-separated split) collapse to K=1 — this is what stops a
    46-min monologue from shattering into dozens of 'speakers'."""
    n = len(embs)
    if n <= 2:
        return [0] * n, {"k": 1, "silhouette": 0.0}
    e = np.asarray(embs, dtype="float64")
    sim = e @ e.T
    merges = _agglomerative_tree(sim)  # one O(n^3) pass; cut cheaply at each K
    best_k, best_sil, best_labels = 1, -1.0, [0] * n
    for k in range(2, min(max_k, n) + 1):
        labels = _labels_at_k(merges, n, k)
        sil = _silhouette(sim, labels)
        if sil > best_sil:
            best_sil, best_k, best_labels = sil, k, labels
    # If even the best split is poorly separated, it's really one speaker.
    if best_sil < min_sil:
        return [0] * n, {"k": 1, "silhouette": round(best_sil, 3)}
    return best_labels, {"k": best_k, "silhouette": round(best_sil, 3)}


def embed_turns(turns: list[dict], samples) -> list:
    """L2-normalized speaker embedding per turn (cap 15 s/turn). Shared by single-file
    re-clustering and the chunk-parallel merge (which clusters ALL turns globally)."""
    ext = _get_embedder()
    embs = []
    for t in turns:
        a = int(t["start"] * _SAMPLE_RATE)
        b = min(int(t["end"] * _SAMPLE_RATE), a + 15 * _SAMPLE_RATE)
        stream = ext.create_stream()
        stream.accept_waveform(sample_rate=_SAMPLE_RATE, waveform=samples[a:b])
        stream.input_finished()
        v = np.asarray(ext.compute(stream), dtype="float64")
        nrm = np.linalg.norm(v)
        embs.append(v / nrm if nrm else v)
    return embs


# A resulting cluster supported by fewer fit turns than this is an outlier, not a speaker.
# Two, not one: the measured failure is a single turn peeled off a monologue, and a
# speaker who really exists says something more than once. Not a setting — a rule.
_MIN_FIT_TURNS_PER_CLUSTER = 2


def estimate_labels_by_turn(turns, embs, max_k: int, min_sil: float,
                            fit_min_s: float) -> tuple[list[int], dict]:
    """SPEC-0009. Fit the centroids on the turns long enough to embed; assign EVERY turn. Pure.

    Every turn used to be one point in the tree, whatever its length. On `79f9308a` 84 of the 254
    speech turns are shorter than 5 s, their embeddings are noise, and the tree collapsed into one
    blob plus outliers — 4371 s in one cluster against 5 s in another, publishing a two-host show
    as a monologue (defect G1). Scored against the owner's hand-labelled ground truth, the second
    host got **0.5 % of his air-time**.

    Raising the floor on which turns take part in the FIT, measured on the whole show:

        turns >=  0s : n=255  silhouette 0.4889  split 4371s / 5s
        turns >=  5s : n=171  silhouette 0.6752  split 4200s / 5s
        turns >=  8s : n=149  silhouette 0.7732  split 3399s / 661s
        turns >= 15s : n=107  silhouette 0.7992  split 3062s / 533s

    **The floor governs the fit and NEVER the output.** The owner's rule: "ведущие могут говорить
    как угодно — вопрос-ответ не имеет порога, может быть просто короткое ДА". A one-second "да"
    is host speech; it keeps its speaker and reaches the page. It only gets no vote on where the
    centroids are. Assignment therefore covers 100 % of turns — a turn left unlabelled is the
    SPEC-0008 failure again, where `_assign_speakers` returns None and `classify_block_type`
    publishes host speech as `sung_lyrics`.

    Swept against the ground truth the answer is a step and then flat: 3-5 s give 0 % recall for
    the second host, and 6, 8, 10, 12, 15 and 20 s give an identical 96.7 % / 94.3 %. The value is
    not tuned; `diarization_fit_min_s` exists so the next show can move it.
    """
    if len(turns) != len(embs):
        # `idx` enumerates `turns` and indexes `embs`, and both callers `zip` the result back
        # onto the turn list — so a mismatch either raises IndexError or silently leaves the
        # tail of the turns with no `speaker`, which is how `classify_block_type` ends up
        # publishing host speech as sung lyrics. Make it the function's own invariant.
        raise ValueError(f"estimate_labels_by_turn: {len(turns)} turns vs {len(embs)} embeddings")
    n = len(embs)
    idx = [i for i, t in enumerate(turns)
           if float(t["end"]) - float(t["start"]) >= fit_min_s] if fit_min_s > 0 else list(range(n))
    # A short show, or one of rapid exchanges, must not have its speakers decided by three turns.
    abandoned = len(idx) < 2 * max_k
    if abandoned:
        idx = list(range(n))
    fit = np.asarray([embs[i] for i in idx], dtype="float64")
    labels, info = _estimate_labels(fit, max_k, min_sil)
    info = dict(info, n_fit=len(idx), n_turns=n, fit_floor_s=fit_min_s,
                fit_floor_abandoned=abandoned)
    # A CLUSTER OF ONE FIT TURN IS NOT A SPEAKER — it is an outlier, and it gets no centroid.
    # Found by /code-review 2026-09-16 and reproduced before shipping: on the repo's own solo-DJ
    # geometry (one voice, 40 long turns at the measured spread, plus 84 short noise turns) the
    # floor SHATTERS the monologue in 4 of 12 seeds. Every one of those splits has the same
    # shape — exactly one 30 s turn peeled off, 1170 s against 30 s, a 2.5 % minority — because
    # removing the short noisy turns raises the best silhouette just past `min_silhouette`
    # (0.136-0.207 in these runs) and the tree then cuts off its furthest single point. The real
    # two-host show's minority clusters hold 20 % and 17 % of the air-time, so the two cases are
    # nowhere near each other. Dropping singleton centroids and letting those turns fall to the
    # nearest surviving one restores 12 of 12 — and it is the rule `finalize` already applies one
    # level down, where a cluster that wins no transcript line gets no `speakers` row.
    if len(idx) == n:
        # The floor is off or was abandoned: behave EXACTLY as before this change, singleton
        # clusters included. `diarization_fit_min_s = 0.0` has to remain a true disable switch,
        # or the comparison every measurement here rests on stops being a comparison.
        return [int(x) for x in labels], info
    keep_c = [c for c in sorted(set(labels))
              if sum(1 for x in labels if x == c) >= _MIN_FIT_TURNS_PER_CLUSTER]
    info["n_clusters_dropped"] = len(set(labels)) - len(keep_c)
    if not keep_c:  # every cluster is a singleton: there is nothing to fit, so do not pretend
        info["k"] = 1
        return [0] * n, info
    cent = []
    for c in keep_c:
        m = fit[[j for j, x in enumerate(labels) if x == c]].mean(axis=0)
        cent.append(m / (np.linalg.norm(m) or 1.0))
    info["k"] = len(keep_c)
    e = np.asarray(embs, dtype="float64")
    return [int(x) for x in (e @ np.asarray(cent).T).argmax(axis=1)], info


def _recluster(turns: list[dict], samples, max_k: int, min_sil: float,
               fit_min_s: float = 0.0) -> dict:
    """Re-label turns by speaker embedding. Estimates the speaker count by silhouette
    (sherpa over-splits; a fixed threshold can't both keep distinct voices apart AND
    merge one voice's varied turns). Returns clustering telemetry."""
    labels, info = estimate_labels_by_turn(
        turns, embed_turns(turns, samples), max_k, min_sil, fit_min_s)
    for t, lb in zip(turns, labels):
        t["speaker"] = int(lb)
    return info


def _diarize(audio) -> tuple[dict, dict]:
    """Blocking diarization (run off the event loop via asyncio.to_thread).

    `audio` is a path OR a pre-decoded 16 kHz mono numpy array (reused from the
    runner — `decode_s` is then 0). Returns `(data, metrics)`; `data` is
    `{"turns": [{start, end, speaker:int}], "speaker_count": int}` (speaker ints are
    raw cluster ids the finalizer normalizes to `SPEAKER_00..`).
    """
    if isinstance(audio, str):
        t0 = time.perf_counter()
        samples = decode_audio(audio, sampling_rate=_SAMPLE_RATE)
        decode_s = round(time.perf_counter() - t0, 3)
    else:
        samples = audio
        decode_s = 0.0

    sd = _get_diarizer()
    t1 = time.perf_counter()
    result = sd.process(samples).sort_by_start_time()
    process_s = round(time.perf_counter() - t1, 3)

    turns = [
        {
            "start": round(seg.start, 3),
            "end": round(seg.end, 3),
            "speaker": int(seg.speaker),
        }
        for seg in result
    ]
    s = get_settings()
    recluster_s = 0.0
    recluster_info: dict = {}
    if s.diarization_recluster and 1 < len(turns) <= 400:
        t2 = time.perf_counter()
        recluster_info = _recluster(
            turns, samples, s.diarization_max_speakers, s.diarization_min_silhouette,
            s.diarization_fit_min_s,
        )
        recluster_s = round(time.perf_counter() - t2, 3)
    speaker_count = len({t["speaker"] for t in turns})
    audio_s = round(len(samples) / _SAMPLE_RATE, 3)
    data = {"turns": turns, "speaker_count": speaker_count}
    metrics = {
        "audio_s": audio_s,
        "decode_s": decode_s,
        "process_s": process_s,
        "recluster_s": recluster_s,
        "rtf": round(process_s / audio_s, 3) if audio_s else None,
        "speaker_count": speaker_count,
        "turn_count": len(turns),
        "silhouette": recluster_info.get("silhouette"),
        # SPEC-0009's audit trail on the SINGLE-FILE path too — how many turns the speakers rested
        # on, whether the floor applied. The chunked path carries the same fields as `spk_fit_*`.
        **{f"fit_{k}": v for k, v in recluster_info.items() if k not in ("k", "silhouette")},
        "provider": s.diarization_provider,
    }
    return data, metrics


class Diarization(Stage):
    name = StageName.DIARIZATION
    requires_gpu = False  # sherpa-onnx runs on CPU; no contention with Whisper

    async def run(self, stage_input: StageInput) -> StageOutput:
        audio = stage_input.audio_samples
        if audio is None:
            audio = stage_input.audio_path
        if audio is None:
            raise ValueError("diarization: runner provided no audio")
        data, metrics = await asyncio.to_thread(_diarize, audio)
        return StageOutput(data=data, metrics=metrics)

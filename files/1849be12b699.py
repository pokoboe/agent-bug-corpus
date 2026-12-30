"""voice_embedding — per-speaker voice vectors (INTERNAL-ONLY, GDPR Art. 9).

Runs after diarization. For each diarized speaker (cluster) it computes ONE mean,
L2-normalized 192-d voice embedding (3D-Speaker CAM++ via sherpa-onnx — the same
ungated, no-torch extractor diarization already loads, ADR-0011). The runner threads
the diarization `turns` in via `StageInput.upstream`; the stage stays pure (no DB, no
Storage, no cross-stage calls). The finalizer maps each cluster to its persisted
`speaker_id` and writes the vectors to `speaker_embeddings` (service_role only).

GDPR Art. 9 (biometric special category): these vectors are INTERNAL-ONLY. They are
never serialized to any public DTO, there is no similarity/voice-search API, and the
only publicly visible identity link is a human-verified `speakers.host_id` (set later
by the moderator-gated speaker_resolution job). See ADR-0007.
"""

import asyncio
import time

import numpy as np

from app.core.config import get_settings
from app.pipeline.base import Stage
from app.pipeline.stages.diarization import _get_embedder  # cached CAM++ extractor
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName

_SAMPLE_RATE = 16000
_MAX_TURN_S = 15.0  # cap a single accepted waveform (matches diarization re-clustering)


def _embed_slice(ext, samples) -> np.ndarray:
    stream = ext.create_stream()
    stream.accept_waveform(sample_rate=_SAMPLE_RATE, waveform=samples)
    stream.input_finished()
    return np.asarray(ext.compute(stream), dtype="float64")


def _speaker_centroid(ext, samples, turns: list[dict],
                      budget_s: float) -> tuple[np.ndarray | None, float]:
    """Mean L2-normalized embedding for one speaker, sampling its longest turns up to
    `budget_s` total seconds (longest-first = cleanest speech, bounded cost)."""
    used_s = 0.0
    vecs: list[np.ndarray] = []
    for t in sorted(turns, key=lambda x: x["end"] - x["start"], reverse=True):
        if used_s >= budget_s:
            break
        a = int(t["start"] * _SAMPLE_RATE)
        b = min(int(t["end"] * _SAMPLE_RATE), a + int(_MAX_TURN_S * _SAMPLE_RATE))
        if b - a < int(0.3 * _SAMPLE_RATE):  # < 0.3 s — too short to embed reliably
            continue
        v = _embed_slice(ext, samples[a:b])
        n = np.linalg.norm(v)
        if n:
            vecs.append(v / n)
            used_s += (b - a) / _SAMPLE_RATE
    if not vecs:
        return None, 0.0
    mean = np.mean(vecs, axis=0)
    mn = np.linalg.norm(mean)
    return (mean / mn if mn else mean), round(used_s, 2)


def _compute(samples, turns: list[dict], budget_s: float) -> tuple[dict, dict]:
    ext = _get_embedder()
    by_speaker: dict[int, list[dict]] = {}
    for t in turns:
        by_speaker.setdefault(int(t["speaker"]), []).append(t)

    t0 = time.perf_counter()
    embeddings: list[dict] = []
    for spk, spk_turns in sorted(by_speaker.items()):
        vec, secs = _speaker_centroid(ext, samples, spk_turns, budget_s)
        if vec is None:
            continue
        embeddings.append(
            {
                "speaker": spk,  # raw diarization cluster id; finalizer maps -> speaker_id
                "vector": [round(float(x), 6) for x in vec],
                "dim": int(vec.shape[0]),
                "seconds": secs,
                "n_turns": len(spk_turns),
            }
        )
    embed_s = round(time.perf_counter() - t0, 3)
    data = {"embeddings": embeddings, "dim": embeddings[0]["dim"] if embeddings else 0}
    metrics = {
        "speaker_count": len(by_speaker),
        "embedded_count": len(embeddings),
        "embed_s": embed_s,
    }
    return data, metrics


class VoiceEmbedding(Stage):
    name = StageName.VOICE_EMBEDDING
    requires_gpu = False  # CAM++ runs on CPU; no contention with Whisper

    async def run(self, stage_input: StageInput) -> StageOutput:
        s = get_settings()
        if not s.voice_embedding_enabled:
            return StageOutput(data={"embeddings": [], "dim": 0}, metrics={"skipped": True})

        diar = stage_input.upstream.get(StageName.DIARIZATION) or {}
        turns = diar.get("turns") or []
        samples = stage_input.audio_samples
        if samples is None or not turns:
            # Nothing to embed (no diarization output / no audio) — additive, never fail.
            return StageOutput(
                data={"embeddings": [], "dim": 0},
                metrics={"speaker_count": 0, "embedded_count": 0, "embed_s": 0.0},
            )
        data, metrics = await asyncio.to_thread(
            _compute, samples, turns, s.voice_embedding_budget_s
        )
        return StageOutput(data=data, metrics=metrics)

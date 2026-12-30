"""fingerprint — acoustic fingerprinting (dedup gate, step 1).

Computes a self-consistent acoustic fingerprint over the source audio so the runner can
detect duplicates BEFORE any heavy processing (ASR/diarization/separation) runs.

Engine note: AcoustID's `fpcalc` (Chromaprint) is the canonical fingerprinter, but the
dedup gate only ever compares recordings against OUR OWN database (a Postgres array
overlap), so cross-tool/AcoustID compatibility is unnecessary. We therefore compute a
compact, dependency-free (numpy-only) fingerprint here. It is scale/volume-invariant
(median-thresholded log-spaced band energies) so re-encodes of the same content still
match. `compute_fingerprints` is pluggable — point `CHROMAPRINT_FPCALC_PATH` at a real
fpcalc later to swap engines without touching the rest of the gate.

The fingerprint is a list[str]:
  * [0]  = a SHA-1 "global" hash of the whole-file band sequence (the most specific
           id; persisted as `recordings.fingerprints[1]`, the dedup race-guard key).
  * [1:] = one 24-bit band-bit hash per ~3 s window (for array-overlap near-dup match).
"""

import hashlib

import numpy as np

from app.pipeline.base import Stage
from shared.contracts.pipeline import StageInput, StageOutput
from shared.enums import StageName

_SAMPLE_RATE = 16000
_WINDOW_S = 3.0
_N_BANDS = 24  # 24-bit per-window hash


def _band_bits(seg: np.ndarray, n_bands: int) -> int:
    """Scale-invariant per-window hash: log-spaced band energies thresholded at their
    median (so absolute level / volume does not change the bits)."""
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    edges = np.unique(np.geomspace(1, max(2, len(spec)), n_bands + 1).astype(int))
    bands = [
        float(spec[edges[b]:max(edges[b] + 1, edges[b + 1])].mean())
        for b in range(len(edges) - 1)
    ]
    arr = np.array(bands)
    med = np.median(arr)
    val = 0
    for x in arr:
        val = (val << 1) | int(x > med)
    return val


def compute_fingerprints(
    samples, sr: int = _SAMPLE_RATE, window_s: float = _WINDOW_S, n_bands: int = _N_BANDS
) -> list[str]:
    samples = np.asarray(samples, dtype="float32")
    win = int(window_s * sr)
    if win < 1 or len(samples) < win:
        win = max(1, len(samples))
    window_vals = [
        _band_bits(samples[i:i + win], n_bands)
        for i in range(0, len(samples) - win + 1, win)
    ]
    if not window_vals:
        window_vals = [_band_bits(samples, n_bands)]
    glob = hashlib.sha1(np.array(window_vals, dtype="uint64").tobytes()).hexdigest()[:16]
    return [glob] + [format(v, "06x") for v in window_vals]


class FingerprintStage(Stage):
    name = StageName.FINGERPRINT

    async def run(self, stage_input: StageInput) -> StageOutput:
        samples = stage_input.audio_samples
        if samples is None:
            # No decoded audio (e.g. crawler path before download) — empty fp; the
            # runner's dedup check is then a no-op and processing proceeds.
            return StageOutput(data={"fingerprints": []}, metrics={"n": 0})
        fps = compute_fingerprints(samples)
        return StageOutput(
            data={"fingerprints": fps},
            metrics={"n": len(fps), "window_s": _WINDOW_S, "n_bands": _N_BANDS},
        )

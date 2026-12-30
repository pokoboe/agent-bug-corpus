"""Chunk planning for the chunk-parallel transcribe path (ADR-0014, scale to 1-2 h).

Splits a long recording into ~`target_s` chunks, cutting at audio-structure SEAMS (the
boundary between a speech and a music segment, ideally at silence) so a chunk never ends
mid-word and downstream merge has clean joins. Falls back to fixed-size cuts when there is
no structure map. Pure function — the runner uses it to drive per-chunk processing.
"""


def plan_chunks(
    structure: list[dict] | None,
    total_s: float,
    target_s: float = 480.0,
    min_s: float = 120.0,
    max_s: float = 720.0,
) -> list[tuple[float, float]]:
    """Return [(start_s, end_s)] chunk spans covering [0, total_s].

    Greedily accumulate structure segments until the chunk reaches `target_s`, then cut at
    that segment boundary (a seam). Force a cut at `max_s`. Trailing chunks shorter than
    `min_s` are merged back into the previous chunk."""
    total_s = float(total_s)
    if total_s <= max_s or not structure:
        return _fixed(total_s, target_s, min_s) if total_s > max_s else [(0.0, round(total_s, 3))]

    seams = [float(seg["end"]) for seg in structure if seg["end"] < total_s]
    seams.append(total_s)

    chunks: list[tuple[float, float]] = []
    start = 0.0
    for seam in seams:
        length = seam - start
        if length >= target_s:
            chunks.append((round(start, 3), round(seam, 3)))
            start = seam
    if start < total_s:  # tail
        chunks.append((round(start, 3), round(total_s, 3)))

    # Split any chunk that overshot max_s (a single huge music block) into fixed pieces.
    bounded: list[tuple[float, float]] = []
    for a, b in chunks:
        if b - a > max_s:
            bounded.extend((round(a + i, 3), round(min(a + i + max_s, b), 3))
                           for i in _range_f(0.0, b - a, max_s))
        else:
            bounded.append((a, b))

    # Merge a too-short tail into its predecessor.
    if len(bounded) >= 2 and (bounded[-1][1] - bounded[-1][0]) < min_s:
        a, _ = bounded[-2]
        _, b = bounded[-1]
        bounded[-2:] = [(a, b)]
    return bounded


def _fixed(total_s: float, target_s: float, min_s: float) -> list[tuple[float, float]]:
    chunks = [(round(t, 3), round(min(t + target_s, total_s), 3))
              for t in _range_f(0.0, total_s, target_s)]
    if len(chunks) >= 2 and (chunks[-1][1] - chunks[-1][0]) < min_s:
        a, _ = chunks[-2]
        _, b = chunks[-1]
        chunks[-2:] = [(a, b)]
    return chunks


def _range_f(start: float, stop: float, step: float):
    t = start
    while t < stop:
        yield t
        t += step

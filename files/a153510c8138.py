"""Host (DJ) identification — structural scoring + over-split cluster merge.

The host is the dominant RECURRING speaker: they talk *between* every song — wide temporal
span, many separated turns, in the gaps between music — often with DJ cues, whereas a singer
is confined to one song. Picking the host by raw air-time alone is fragile (a long song's vocal
can outweigh a terse host), so this scores the structure instead.

Pure; no I/O. Used by `finalize` (reading classification host) and the music stage's
`_host_turns` (song boundaries). See `docs/host-identification-plan.md` (Phase 1 + 2).
"""

import math

# --- Phase 1: structural host score ------------------------------------------
# Weights for the host score (each component is normalized to [0, 1]).
_W_SPAN = 1.0      # the host spans (nearly) the whole show
_W_BETWEEN = 1.0   # the host talks BETWEEN songs, not inside them
_W_RECUR = 0.8     # the host recurs many separate times
_W_CUE = 0.6       # the host uses stereotyped DJ cues
_W_TALK = 0.2      # raw air-time, a weak tiebreaker only
_RECUR_SAT = 8     # turn count at which the recurrence signal saturates
_CUE_SAT = 4.0     # cue points at which the cue signal saturates


class HostPick:
    """The chosen host plus a [0,1] confidence (score margin over the runner-up)."""

    __slots__ = ("speaker", "confidence", "scores")

    def __init__(self, speaker, confidence: float, scores: dict):
        self.speaker = speaker
        self.confidence = confidence
        self.scores = scores


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def pick_host(turns, *, total_dur=None, track_spans=None, cue_scores=None) -> HostPick:
    """Pick the host speaker by structural score.

    `turns` = `[{start, end, speaker}]` (speaker any hashable; None skipped). Optional
    `track_spans` = `[(start, end)]` recognized music (enables the between-songs signal),
    `cue_scores` = a list parallel to `turns` of per-turn DJ-cue points. Returns a `HostPick`.
    """
    turns = list(turns or [])
    cues = list(cue_scores) if cue_scores is not None else [0.0] * len(turns)
    agg: dict = {}
    g_start, g_end = math.inf, -math.inf
    for t, cue in zip(turns, cues):
        spk = t.get("speaker")
        if spk is None:
            continue
        s, e = float(t["start"]), float(t.get("end") or t["start"])
        a = agg.setdefault(
            spk, {"talk": 0.0, "n": 0, "first": math.inf, "last": -math.inf,
                  "between": 0.0, "cue": 0.0}
        )
        a["talk"] += max(0.0, e - s)
        a["n"] += 1
        a["first"] = min(a["first"], s)
        a["last"] = max(a["last"], e)
        a["cue"] += float(cue or 0.0)
        if track_spans:
            inside = sum(_overlap(s, e, ts, te) for ts, te in track_spans)
            a["between"] += max(0.0, (e - s) - inside)
        g_start, g_end = min(g_start, s), max(g_end, e)
    if not agg:
        return HostPick(None, 0.0, {})

    span_total = float(total_dur) if total_dur else max(1e-6, g_end - g_start)
    total_talk = sum(a["talk"] for a in agg.values()) or 1e-6
    scores: dict = {}
    for spk, a in agg.items():
        span_cov = min(1.0, (a["last"] - a["first"]) / span_total)
        recur = min(1.0, a["n"] / _RECUR_SAT)
        between = (a["between"] / a["talk"]) if (track_spans and a["talk"] > 0) else 0.0
        cue = min(1.0, a["cue"] / _CUE_SAT)
        talk = a["talk"] / total_talk
        scores[spk] = round(
            _W_SPAN * span_cov + _W_BETWEEN * between + _W_RECUR * recur
            + _W_CUE * cue + _W_TALK * talk,
            4,
        )
    # Highest score wins; ties broken deterministically by str(speaker).
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))
    host, top = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else 0.0
    confidence = 1.0 if len(ranked) == 1 else round(
        max(0.0, (top - second) / top) if top > 0 else 0.0, 3)
    return HostPick(host, confidence, scores)


# --- Phase 2: merge over-split host clusters (voice embeddings) ---------------
def merge_similar_speakers(emb_by_speaker: dict, threshold: float) -> dict:
    """Union speakers whose voice embeddings are near-identical (cosine >= `threshold`) — the
    diarizer sometimes splits one person (the host, fragmented by music bleed) into several
    clusters. Returns a remap `{speaker: canonical_speaker}` (canonical = the lowest str-id of
    the group). Embeddings are L2-normalized defensively; a missing/empty vector is left alone.
    """
    spks = [s for s, v in emb_by_speaker.items() if v]
    norm: dict = {}
    for s in spks:
        v = [float(x) for x in emb_by_speaker[s]]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        norm[s] = [x / n for x in v]
    parent = {s: s for s in spks}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(spks)):
        for j in range(i + 1, len(spks)):
            a, b = spks[i], spks[j]
            if sum(x * y for x, y in zip(norm[a], norm[b])) >= threshold:
                ra, rb = find(a), find(b)
                if ra != rb:
                    lo, hi = sorted([ra, rb], key=str)
                    parent[hi] = lo
    return {s: find(s) for s in spks}


# --- Phase 3: cross-recording voiceprint match -------------------------------
def mean_embedding(vectors):
    """L2-normalized mean of embedding vectors — the voiceprint of a set of turns/speakers
    (cosine kNN ignores magnitude). Returns None when there is nothing to average."""
    vecs = [[float(x) for x in v] for v in (vectors or []) if v]
    if not vecs:
        return None
    dim = len(vecs[0])
    mean = [sum(v[i] for v in vecs) / len(vecs) for i in range(dim)]
    n = math.sqrt(sum(x * x for x in mean)) or 1.0
    return [x / n for x in mean]


class HostMatch:
    """A confident voiceprint match to a canonical host (internal; the public link stays
    moderator-gated)."""

    __slots__ = ("host_id", "name", "distance")

    def __init__(self, host_id, name, distance: float):
        self.host_id = host_id
        self.name = name
        self.distance = distance


def resolve_host_match(candidates, *, max_distance: float, margin: float = 0.0):
    """Decide whether a kNN result (`candidates` = `[{id, name, distance}]`, cosine distance over
    host voiceprints) is a confident match for the recording's host. The nearest host is a match
    iff its distance <= `max_distance` AND it is clearly closer than the runner-up (gap >=
    `margin`, so a tie between two similar hosts is left for a human). Returns `HostMatch` or None.
    """
    cands = sorted(
        (c for c in (candidates or []) if c.get("distance") is not None),
        key=lambda c: float(c["distance"]),
    )
    if not cands:
        return None
    best = cands[0]
    if float(best["distance"]) > max_distance:
        return None
    if len(cands) > 1 and (float(cands[1]["distance"]) - float(best["distance"])) < margin:
        return None  # ambiguous — two hosts are about equally close
    return HostMatch(best.get("id"), best.get("name"), float(best["distance"]))


# --- Phase 4: a moderator-confirmed host is ground truth ----------------------
def confirmed_host_ordinal(speakers) -> int | None:
    """The 1-based reading ordinal of the speaker a moderator CONFIRMED as a host (Phase 4),
    or None. `speakers` = `[{label: 'SPEAKER_NN', host_id}]`. Reading ordinals are the label
    index + 1 (`SPEAKER_00` -> 1). This overrides the structural guess (`pick_host`) on
    re-classification, so once the host is confirmed its speech is never mis-tagged again
    (hardens Principle 1 + 2 — host text is never lost/hidden)."""
    for s in speakers or []:
        if s.get("host_id") and s.get("label"):
            try:
                return int(str(s["label"]).split("_")[-1]) + 1
            except (ValueError, IndexError):
                continue
    return None

"""Named shapes for the segmentation passes.

Why this module exists. `docs/pipeline-architecture-review.md` §4: the pipeline moves five
different things between passes and spells all five `list[dict]` with `start`/`end` keys, so
nothing stops a music REGION being handed to a pass that wants a song BLOCK, or a span whose
time key is `t` reaching one that reads `start_sec`. That is not hypothetical — it is the
shape of several defects in the register, and it is why a change to one pass keeps surprising
another 20 minutes into a re-run.

There is no type checker in this project (ruff only), so annotations alone would be
decoration. Enforcement here is at RUNTIME and comes from three things:

1. **Attribute access.** `r.start` raises immediately where `r["start"]` on the wrong dict
   silently reads a different field, or `r.get("start")` silently returns None.
2. **Frozen.** A pass cannot edit its input in place. The bug that made `assemble.py`
   necessary was a pass mutating shared block dicts.
3. **`require()`**, called at the boundaries that matter, so passing a `MusicRegion` where a
   `SongBlock` belongs fails on the spot with both names in the message.

Persistence keeps `list[dict]`: these are worker-internal pass shapes, not DTOs. `as_dict()`
is the one conversion, at the edge.

Converted: region production -> block segmentation (`refine_music_regions`,
`vad_music_regions`, `subtract_talk_islands`, `segment_music_blocks`, `build_tracks`,
`_window_starts`), and the probe -> run boundary (`WindowMatch`).

Three of the review's six shapes are deliberately NOT converted, with reasons, because
mechanically converting them would cost more than the confusion they can cause:

* **`StructureSegment`** crosses `StageInput.structure`, a Pydantic field in `shared/`, so
  typing it means either changing a cross-layer contract or converting at two edges for a
  shape whose only confusable sibling — `MusicRegion` — is already guarded by `require()`.
* **`TrackRun`** is one `{**run, ...}` away from `Track`: `dedup_tracks` already emits the
  persistence shape, and `n_windows` (the field that had no home) now rides on it as data.
* **`Track`** is the persisted row. The review's own rule is that `list[dict]` stays at the
  persistence edge.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class MusicRegion:
    """Music bounded by DJ speech: one or more songs, with no talk inside it.

    Produced by whichever segmenter is selected (`refine_music_regions` + `subtract_talk_islands`,
    or `vad_music_regions`) and consumed only by `segment_music_blocks`. A region is NOT a
    song — that is the distinction this type exists to hold.
    """

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        """For the persistence and scoring edges, which still speak `list[dict]`."""
        return {"start": self.start, "end": self.end, "kind": "music"}


@dataclass(frozen=True)
class SongBlock:
    """One song CANDIDATE: a region cut at its energy gaps (ADR-0023).

    Blocks are hard boundaries — probing, tiling and dedup happen per block, so a recognized
    match never smears across a real song boundary. One block is one track candidate, which
    is exactly what a `MusicRegion` is not.
    """

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def as_dict(self) -> dict:
        return {"start": self.start, "end": self.end, "kind": "music"}


@dataclass(frozen=True)
class WindowMatch:
    """What Shazam said about ONE probe window.

    This is the shape the `start_sec` vs `start` confusion lives in: a window match and a
    track row both carry a span, spell it differently, and were both `dict`. `dedup_tracks`
    turns a run of these into one track — reading `m["start"]` from a match and writing
    `start_sec` on the result, three lines apart.

    `raw` is Shazam's own response, kept because the finalizer promotes cover art out of it.
    """

    start: float
    end: float
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    isrc: str | None = None
    # Excluded from __eq__/__hash__: `frozen=True` generates a hash over every field, and
    # a dict field makes that hash raise. `MusicRegion` and `SongBlock` in this module ARE
    # hashable, so a `set(matches)` or a match used as a dict key would work in tests
    # (raw=None) and blow up in production on exactly the windows that recognised
    # something. Two matches of the same span and identity are the same match; Shazam's
    # payload is baggage, not identity.
    raw: dict | None = field(default=None, compare=False)

    def as_dict(self) -> dict:
        """The stage persists matches on its row (`StageOutput.data`), which is the DTO edge
        the architecture review says stays `list[dict]`."""
        return {"start": self.start, "end": self.end, "title": self.title,
                "artist": self.artist, "album": self.album, "isrc": self.isrc,
                "raw": self.raw}

    @classmethod
    def from_dict(cls, d: dict) -> "WindowMatch":
        """Coming back across that edge — the finalizer re-derives tracks from stored
        matches when a stage produced none."""
        return cls(
            start=float(d.get("start") or 0.0), end=float(d.get("end") or 0.0),
            title=d.get("title"), artist=d.get("artist"), album=d.get("album"),
            isrc=d.get("isrc"), raw=d.get("raw"),
        )


def require(kind: type, items, where: str):
    """Fail loudly when a pass is handed the wrong shape.

    Both shapes are `(start, end)` floats, so a mix-up runs happily and produces a plausible
    wrong answer — the failure mode this project keeps paying for. Cheap: one `type()` per
    element, on lists of tens.
    """
    for x in items or ():
        if type(x) is not kind:
            got = type(x).__name__
            raise TypeError(
                f"{where}: expected {kind.__name__}, got {got}"
                + (f" — {x}" if got in ("dict", "tuple", "list") else "")
            )
    return items


def chunked_music_row(music_data, merged_metrics) -> tuple[dict, dict]:
    """`(data, metrics)` for the MUSIC_RECOGNITION row on the CHUNKED path.

    Pure, and separated on purpose — the row it builds is what a reader consults to learn how a
    recording was segmented, and for a year it carried neither.

    The chunked path ran the music stage ONCE over the whole file, exactly like the single-pass
    path, and then the runner threw its output away: `data={}` and `metrics={"track_count": n}`.
    So `pipeline_stages.data.segmentation` — the payload architecture review #2 item 3 exists to
    persist — was empty, and every metric describing the segmentation (`engine`, `n_regions`,
    `n_islands`, `segmentation_discriminator`, `n_talk_scored`, `recognition_skipped`) was gone.

    **On the path every real recording takes.** `chunk_engage_s` is 2700 s; the three hand-split
    fixtures this project measures everything on are 2673, 2692 and 2696 s — under it by 4, 8 and
    27 seconds — while the five shows processed on 2026-09-15 run 2837 to 6694 s. Every
    measurement had been made on the only path a real show does not take, and the observability
    built for a best-effort ML pass was invisible precisely where that pass runs.

    `track_count` is kept last so it wins: it is the merged count and is what the progress UI
    and `_finish_transcribe` have always read.
    """
    m = merged_metrics or {}
    return dict(music_data or {}), {**(m.get("music_metrics") or {}),
                                    "track_count": m.get("track_count", 0)}


def segmentation_payload(regions, blocks, islands, *, engine: str) -> dict:
    """The boundaries the music stage FOUND, in the shape the stage row persists.

    Why this exists. Until now the music stage computed regions, blocks and talk islands, put
    their CARDINALITY in `metrics` (`n_regions`, `n_blocks`, `n_islands`) and threw the
    boundaries themselves away. Nothing downstream could read where the songs were, so
    everything that needed a boundary re-derived one — nine passes across three modules, from
    three different evidence sources, at two points in the job (architecture review #2 §1).
    A pass cannot be given ownership of something no one can read.

    `StageOutput.data` is the right home and the contract says so in as many words: "small
    structured output persisted directly on the `pipeline_stages.data` JSONB column (e.g. VAD
    segments…)". `stage_artifacts` is for the BINARY output (`vocals.wav`) and is empty because
    no stage has ever written a file — Demucs keeps its stem in memory.

    This records what the segmenter produced, NOT what later passes do to it: `snap_region_edges`
    and `snap_head_track_start` run in `assemble.py` minutes later and move track spans again.
    Those are the passes a future step can make read this instead of recomputing, and the
    difference between the two is the measurement that step needs.
    """
    return {
        "engine": engine,
        "regions": [r.as_dict() for r in require(MusicRegion, regions, "segmentation_payload")],
        "blocks": [b.as_dict() for b in require(SongBlock, blocks, "segmentation_payload")],
        "islands": [
            {"start": float(i["start"]), "end": float(i["end"])} for i in (islands or ())
        ],
    }

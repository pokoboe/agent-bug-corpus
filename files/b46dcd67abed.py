"""Track construction from per-window music matches — dedup + boundary refinement.

Pure helpers shared by the music stage (which holds the audio samples, so it can
refine boundaries) and the finalizer (fallback dedup). Keeps the logic in one place.
"""
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

from app.pipeline.types import MusicRegion, SongBlock, WindowMatch, require

_ARTICLES = {"the", "a", "an", "le", "la", "les", "el", "los", "il", "lo"}


def _norm(s: str | None) -> str:
    """Lowercase, strip punctuation, collapse whitespace (script-agnostic)."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]+", " ", (s or "").lower())).strip()


def _title_key(title: str | None) -> str:
    """First significant token of a normalized title — the track-identity key."""
    toks = [t for t in _norm(title).split() if t not in _ARTICLES]
    return toks[0] if toks else ""


def _track_from_group(group: list[WindowMatch]) -> dict:
    """One track from a run of windows; label = majority-voted (title, artist).

    `n_windows` is how many probes agreed — the review's `TrackRun.n_windows`, which had no
    home and was thrown away here. It is the only evidence that separates *Impostor
    Orchestra* (one window, REAL) from *Jah levi* (one window, false and now a permanent
    node in the artists canon): not the count alone, but the count next to a neighbour's.
    Nothing reads it yet; persisting it is what lets the artists pass stop minting canon
    from a contested match (defect F4).
    """
    key = Counter((m.title, m.artist) for m in group).most_common(1)[0][0]
    canon = next(m for m in group if (m.title, m.artist) == key)
    return {
        "start_sec": group[0].start,
        "end_sec": group[-1].end,
        "title": canon.title,
        "artist": canon.artist,
        "album": canon.album,
        "isrc": canon.isrc,
        "raw": canon.raw,
        "n_windows": len(group),
    }


def contested_blocks(matches: list[WindowMatch], blocks: list[SongBlock],
                     max_s: float) -> list[SongBlock]:
    """SPEC-0020 step 2c-2: the blocks whose production windows named DIFFERENT artists. Pure.

    With one probe per ~60 s a 136-s song gets three windows, and a block whose three windows
    say three records has no majority to take: N175's Pierre Bastien block (Sterac, Douglas
    Lohn, Pierre Bastien), N176's Girlfrendo block (Jah levi, Girlfrendo) — defect F4.
    Only a block that can be ONE song (`max_s`): a block of continuous music holds a whole
    set of them and names many artists because it should — the music-only show's six such
    blocks (up to 1463 s) cost 430 dense calls in v2h for nothing (/code-review, 2026-10-07).
    """
    require(SongBlock, blocks, "contested_blocks(blocks=)")
    out = []
    for b in blocks:
        if b.end - b.start > max_s:
            continue
        names = {_norm(m.artist) for m in matches if b.start - 1.0 <= m.start < b.end and m.artist}
        if len(names) >= 2:
            out.append(b)
    return out


def settle_block(dense: list[WindowMatch | None], min_share: float, min_votes: int,
                 veto_run: int) -> list[WindowMatch] | None:
    """The dense probes' verdict on a contested block, or None when there is none. Pure.

    One artist holding at least `min_share` of the matched probes (and at least `min_votes` of
    them) IS the block: the probes of its most frequent title are returned, so the block becomes
    one track. Anything less — a montage of snippets (rock120 3347 s: MC5, Stooges, New York
    Dolls, The Clash, no majority) — returns None and the production windows stand. Measured
    before code with real calls (`tooling/probe_contested_blocks.py`): Pierre Bastien 12 of 12,
    Girlfrendo 10 of 11, both the owner's labels.

    A SEGUE is not a dispute: two real songs with no energy gap between them are one block, and
    a 65/35 majority would erase the second. So any other artist named by `veto_run`
    CONSECUTIVE probes (`dense` in time order, None = no match, which breaks a run) vetoes the
    verdict. A lone dissenting probe — Jah levi, the phantom — does not (/code-review,
    2026-10-07).
    """
    named = [m for m in dense if m is not None and m.artist]
    if len(named) < min_votes:
        return None
    by_artist = Counter(_norm(m.artist) for m in named)
    artist, n = by_artist.most_common(1)[0]
    if n < min_votes or n / len(named) < min_share:
        return None
    run, longest = ("", 0), {}
    for m in dense:
        key = _norm(m.artist) if m is not None and m.artist else ""
        run = (key, run[1] + 1 if key and key == run[0] else 1)
        if key:
            longest[key] = max(longest.get(key, 0), run[1])
    if any(n_run >= veto_run for key, n_run in longest.items() if key != artist):
        return None
    mine = [m for m in named if _norm(m.artist) == artist]
    title = Counter(_title_key(m.title) for m in mine).most_common(1)[0][0]
    return [m for m in mine if _title_key(m.title) == title]


def dedup_tracks(matches: list[WindowMatch]) -> list[dict]:
    """Collapse per-window Shazam matches into timecoded tracks, robust to noise.

    Windows are keyed by `_title_key`. A lone outlier window whose neighbours share a
    title-key is re-keyed to them (absorbs one mis-recognised window inside a track);
    consecutive same-key windows merge into one track labelled by majority vote — so
    'Opening' (9× Glass + 2× Brubaker) becomes one track, not three.
    """
    require(WindowMatch, matches, "dedup_tracks(matches=)")
    if not matches:
        return []
    keys = [_title_key(m.title) for m in matches]
    for i in range(1, len(keys) - 1):  # smooth lone outliers
        if (
            keys[i] != keys[i - 1]
            and keys[i] != keys[i + 1]
            and keys[i - 1] == keys[i + 1]
            and keys[i - 1]
        ):
            keys[i] = keys[i - 1]

    tracks: list[dict] = []
    group: list[dict] = []
    group_key: str | None = None
    for k, m in zip(keys, matches):
        if group and k and k == group_key:
            group.append(m)
        else:
            if group:
                tracks.append(_track_from_group(group))
            group, group_key = [m], k
    if group:
        tracks.append(_track_from_group(group))
    return tracks


def _unrecognized(start: float, end: float) -> dict:
    """A music region we couldn't name — placeholder track (start/end only) the moderator
    can identify by hand later; also the seed for better recognition (multi-chunk Shazam)."""
    return {
        "start_sec": round(start, 2), "end_sec": round(end, 2),
        "title": None, "artist": None, "album": None, "isrc": None, "raw": None,
        "n_windows": 0,  # nothing agreed, because nothing matched
    }


def assign_region_tracks(
    runs: list[dict], regions: list[SongBlock], min_unrec_s: float
) -> list[dict]:
    """Tile recognized runs across their music regions so each track's span is the REAL
    music span (not just the matched windows), and emit an `_unrecognized` track for any
    music region (>= min_unrec_s) with no recognized run.

    `runs` = `dedup_tracks` output (matched-window spans); `regions` are the per-song
    `SongBlock`s, NOT `MusicRegion`s — the tiling is what turns one song candidate into one
    track row, so handing it talk-bounded regions would merge songs. Within a block the runs
    tile it: the first starts at the block start, the last ends at the block end, and adjacent
    runs split at the midpoint of their matched windows."""
    require(SongBlock, regions, "assign_region_tracks(regions=)")
    out: list[dict] = []
    used = [False] * len(runs)
    for reg in regions:
        rs, re = reg.start, reg.end
        in_runs = sorted(
            ((i, r) for i, r in enumerate(runs) if rs <= float(r["start_sec"]) < re),
            key=lambda x: float(x[1]["start_sec"]),
        )
        if in_runs:
            for k, (i, r) in enumerate(in_runs):
                used[i] = True
                start = rs if k == 0 else round(
                    (float(in_runs[k - 1][1]["end_sec"]) + float(r["start_sec"])) / 2, 2)
                end = re if k == len(in_runs) - 1 else round(
                    (float(r["end_sec"]) + float(in_runs[k + 1][1]["start_sec"])) / 2, 2)
                out.append({**r, "start_sec": start, "end_sec": max(end, start + 1.0)})
        elif (re - rs) >= min_unrec_s:
            out.append(_unrecognized(rs, re))
    # Runs that fell outside every music region (defensive) keep their original span.
    for i, r in enumerate(runs):
        if not used[i]:
            out.append(r)
    out.sort(key=lambda t: float(t["start_sec"]))
    return out


def split_by_energy(
    samples, start: float, end: float, sr: int, settings
) -> list[tuple[float, float]]:
    """Split a non-stop music region into per-song spans at near-silent gaps (vinyl track
    changes): a run of 0.5 s frames below `dip_frac * median-RMS` lasting >= `gap_s` is a
    boundary; songs are cut at the MIDDLE of each gap. Brief mid-song dips (blocks shorter
    than `music_min_track_s`) are absorbed back. Returns one span when there's no clean gap
    (a continuous performance / concert)."""
    if samples is None:
        return [(start, end)]
    fr = max(1, sr // 2)  # 0.5 s frames
    a, b = int(start * sr), int(end * sr)
    seg = samples[a:b]
    n = len(seg) // fr
    if n < 4:
        return [(start, end)]
    env = np.sqrt((seg[: n * fr].astype("float64").reshape(n, fr) ** 2).mean(axis=1))
    pos = env[env > 0]
    if pos.size == 0:
        return [(start, end)]
    thr = settings.music_energy_dip_frac * float(np.median(pos))
    min_gap = max(1, int(settings.music_energy_gap_s / 0.5))

    cuts: list[float] = []
    i = 0
    while i < n:
        if env[i] < thr:
            j = i
            while j < n and env[j] < thr:
                j += 1
            if (j - i) >= min_gap:
                cuts.append(start + (i + (j - i) / 2) * 0.5)  # middle of the gap
            i = j
        else:
            i += 1

    pts = [start, *cuts, end]
    blocks = [(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
    merged: list[tuple[float, float]] = []
    for s_, e_ in blocks:
        if merged and (e_ - s_) < settings.music_min_track_s:
            merged[-1] = (merged[-1][0], e_)  # absorb a brief mid-song dip
        else:
            merged.append((s_, e_))
    return merged


def segment_music_blocks(
    regions: list[MusicRegion], samples, sr: int, settings
) -> list[SongBlock]:
    """Event-driven track candidates (ADR-0023): each music region (already bounded by DJ
    speech) is split at energy gaps into per-song blocks `[{start,end,kind:'music'}]`. The
    blocks are HARD boundaries — probing + tiling happen per-block, so a recognized match
    never smears across a real song/talk boundary."""
    require(MusicRegion, regions, "segment_music_blocks(regions=)")
    blocks: list[SongBlock] = []
    for r in regions:
        for s_, e_ in split_by_energy(samples, r.start, r.end, sr, settings):
            if (e_ - s_) >= settings.music_min_block_s:
                blocks.append(SongBlock(round(s_, 2), round(e_, 2)))
    blocks.sort(key=lambda b: b.start)
    return blocks


# NOT CALLED BY THE PIPELINE either — same as the voting helpers below. ADR-0025 persists
# rows RAW, "without the destructive cross-region merge_adjacent_tracks", so the live path is
# build_tracks -> dedup_tracks + assign_region_tracks and this never runs. The code review of
# 2026-09-08 caught a commit message of mine claiming its n_windows sum mattered "to anything
# downstream": there is no downstream. Kept as the read-layer merge ADR-0025 describes.
def merge_adjacent_tracks(tracks: list[dict]) -> list[dict]:
    """Merge consecutive RECOGNIZED tracks that share a title — one song the energy-split cut
    across blocks (a quiet mid-song passage looked like a gap). Distinct unmatched songs are
    NEVER merged (each stays its own unrecognized placeholder — no DJ-set over-collapse)."""
    tracks = sorted(tracks, key=lambda t: float(t["start_sec"]))
    out: list[dict] = []
    for t in tracks:
        if (
            out and t.get("title") and out[-1].get("title")
            and _title_key(t["title"]) == _title_key(out[-1]["title"])
        ):
            out[-1]["end_sec"] = max(float(out[-1]["end_sec"]), float(t["end_sec"]))
            # The merged row is one song heard over BOTH runs of windows, so its evidence is
            # the sum. Dropping it here would make a well-corroborated track look like a
            # single-probe guess to anything downstream that reads the count.
            out[-1]["n_windows"] = (out[-1].get("n_windows") or 0) + (t.get("n_windows") or 0)
        else:
            out.append({**t})
    return out


def assign_boundary_confidence(tracks, islands, settings) -> list[dict]:
    """ADR-0025 L3: per-track confidence that its START is a REAL new-song boundary (vs a
    continuation of the previous track that the energy split cut across a quiet passage).

    Fuses objective signals (no LLM): a Shazam title change, a host talk-island sitting on
    the boundary, and an energy/structure gap before it. The first track is 1.0. The
    read-layer merge (`merge_tracks_for_view`) joins two same-title tracks only across a
    LOW-confidence boundary; a high one (host announced mid-track) keeps them split. Pure;
    mutates + returns tracks sorted by start.
    """
    tracks = sorted(tracks, key=lambda t: float(t["start_sec"]))
    iv = [(float(i["start"]), float(i["end"])) for i in (islands or [])]
    for idx, t in enumerate(tracks):
        if idx == 0:
            t["boundary_confidence"] = 1.0
            continue
        prev = tracks[idx - 1]
        s, pe = float(t["start_sec"]), float(prev["end_sec"])
        conf = 0.0
        diff_title = (
            t.get("title") and prev.get("title")
            and _title_key(t["title"]) != _title_key(prev["title"])
        )
        if diff_title:
            conf += 0.6  # Shazam says a different song
        if any(pe - 5 <= b <= s + 5 for _, b in iv):
            conf += 0.6  # a host talk-island ends right before this song (announcement)
        if (s - pe) >= settings.music_energy_gap_s:
            conf += 0.3  # a real time gap / energy dip at the boundary
        t["boundary_confidence"] = round(min(conf, 1.0), 2)
    return tracks


def snap_region_edges(
    tracks: list[dict],
    segments: list[dict],
    *,
    max_shift_s: float = 75.0,
    min_run_past_s: float = 8.0,
    run_gap_s: float = 2.5,
    min_keep_s: float = 20.0,
) -> tuple[list[dict], int]:
    """NEW-5 (recognition-defects-plan): trim a music region's edge when a CONTINUOUS
    ASR speech run straddles it — the DJ outro/next-track announcement that the coarse
    fingerprint window swallowed into the song ("speech timing leads onto the track").

    A run = consecutive non-empty segments with inter-gaps < run_gap_s. An END edge is
    pulled back to the run's start when the run continues >= min_run_past_s BEYOND the
    edge (talk clearly outlives the song) and the pullback is <= max_shift_s. A START
    edge is pushed forward symmetrically. Lyrics are safe: sung vocals run into the
    outro talk with no gap, which makes the straddling run start deep inside the span
    and fail the max_shift_s cap. Only shrinks, never widens. Pure; returns
    (new tracks, edges changed).
    """
    runs: list[tuple[float, float]] = []
    for seg in segments:
        if not (seg.get("text") or "").strip():
            continue
        s = float(seg.get("start") or 0.0)
        e = max(float(seg.get("end") or s), s)
        if runs and s - runs[-1][1] < run_gap_s:
            runs[-1] = (runs[-1][0], max(runs[-1][1], e))
        else:
            runs.append((s, e))

    out: list[dict] = []
    changed = 0
    for t in sorted(tracks, key=lambda x: float(x["start_sec"])):
        ts, te = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
        new_s, new_e = ts, te
        for rs, re_ in runs:
            # end edge: run enters before the edge and outlives it
            if rs < te < re_ - min_run_past_s and te - rs <= max_shift_s and rs > ts + min_keep_s:
                new_e = min(new_e, rs)
            # start edge: run begins well before the edge and dies inside the span
            if (rs < ts - min_run_past_s < ts < re_ and re_ - ts <= max_shift_s
                    and re_ < te - min_keep_s):
                new_s = max(new_s, re_)
        if new_e - new_s >= min_keep_s and (new_s != ts or new_e != te):
            changed += int(new_s != ts) + int(new_e != te)
            out.append({**t, "start_sec": round(new_s, 2), "end_sec": round(new_e, 2)})
        else:
            out.append({**t})
    return out, changed


# An onset closer than this to a region's start does not end its last track: a region that
# short is a jingle or an ident, and the onset belongs to the talk that surrounds it.
_MIN_TRACK_S = 20.0
# How far after a region's end the next voice onset may fall and still be its end (decode
# jitter between two detectors). An onset later than that means the music ended FIRST — the
# region's own end is then the right one, and a later onset defines nothing here.
_ONSET_SLOP_S = 0.5


def timeline_track_edges(
    track_spans: list[dict],
    regions: Sequence[MusicRegion],
    talk_onsets: Sequence[float],
) -> list[dict]:
    """SPEC-0020 step 2c-1: a music region's outer track edges come from the timeline. Pure.

    The FIRST track in a segmenter music region starts where the region starts; the LAST ends
    at the voice onset of the talk span that follows (the host starts over the fade), or at the
    region's end when no onset falls inside it. Edges between two tracks INSIDE a region are
    identity boundaries and are not touched. A track belongs to the region it overlaps MOST, so
    one that begins a beat before the region and runs into it is that region's track (the first
    cut keyed on the start and left such a track with no repair at all — /code-review). A track
    overlapping no region keeps its span.

    It may WIDEN as well as shrink, unlike the passes it replaces ("only shrinks, never
    widens"): the edge it sets is the segmenter's edge, which is the measured truth for a
    start, not a bound on it. Replaces `snap_region_edges` and `snap_head_track_start` under
    the v2 timeline: on the four hand-split shows (v2f rows) those two moved first-track starts
    +10 to +14 s off the owner's marks (Towa Tei — F5; El Vez; N236 #12; N540 Skeewiff) where
    the region edge was within 0.1-0.7 s — start error p90 11.5 -> 6.0 s, median 1.23 -> 0.87 s,
    end error unchanged (0.50 s), named tracks unchanged (40).
    """
    require(MusicRegion, regions, "timeline_track_edges(regions=)")
    tracks = [dict(t) for t in sorted(track_spans, key=lambda t: float(t["start_sec"]))]

    def owner(t: dict) -> int | None:
        t0, t1 = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
        best, best_ov = None, 0.0
        for i, r in enumerate(regions):
            ov = min(t1, r.end) - max(t0, r.start)
            if ov > best_ov:
                best, best_ov = i, ov
        return best

    owners = [owner(t) for t in tracks]
    for i, r in enumerate(regions):
        inr = [t for t, o in zip(tracks, owners) if o == i]
        if not inr:
            continue
        inr[0]["start_sec"] = round(r.start, 2)
        ends = [o for o in talk_onsets if r.start + _MIN_TRACK_S < o <= r.end + _ONSET_SLOP_S]
        inr[-1]["end_sec"] = round(min(ends) if ends else r.end, 2)
    return tracks


def snap_head_track_start(
    track_spans: list[dict],
    turns: list[dict],
    host_speaker: object | None,
    *,
    open_tol_s: float = 10.0,
    min_keep_s: float = 20.0,
    max_shift_s: float = 75.0,
) -> tuple[list[dict], int]:
    """NEW-7: the show-opening announcement is not part of the first track.

    At the top of a show a station jingle + the host announcing the first record get bundled
    into the FIRST detected music span (REC-0bfb5676: the Swayzak track was dated from 3.25s,
    swallowing Troitsky's ~6-20s announcement). Whisper drops the words spoken over the jingle,
    so `snap_region_edges` sees no ASR run to trim by. Diarization VAD hears the announcement as
    a HOST speaker turn — use it: push the first track's start to the end of the host turn that
    opens its span (after any jingle).

    Host-gated AND requires >= 2 diarization clusters: a song opening with sung vocals is a
    performing voice in a DIFFERENT cluster than the host, so it is never trimmed — but that
    distinction only exists when diarization actually split the voices. On a single-cluster show
    (auto-count collapsed to one voice) the gate would be meaningless, so the snap is skipped
    rather than risk trimming a track whose own vocals landed in that lone cluster. Scoped to the
    first track — the show-open is a distinct structural slot (cf. NEW-4's head-of-show ident), so
    a mid-show talk-over-intro is untouched. Bounded by `min_keep_s` (the track stays a real track)
    and `max_shift_s`. Pure; returns (tracks, changed).
    """
    if not track_spans or not turns or host_speaker is None:
        return track_spans, 0
    if len({t.get("speaker") for t in turns if t.get("speaker") is not None}) < 2:
        return track_spans, 0  # single cluster -> host vs performer is not distinguishable
    tracks = sorted(track_spans, key=lambda t: float(t["start_sec"]))
    ts = float(tracks[0]["start_sec"])
    te = float(tracks[0].get("end_sec") or ts)
    # host turn(s) that OPEN the span: start within open_tol of the track start (right after any
    # jingle) and leave the track at least min_keep_s long. Take the latest such end (a split
    # announcement has more than one) as the true music onset.
    opener_ends = [
        float(t["end"]) for t in turns
        if t.get("speaker") == host_speaker
        and ts - 1.0 <= float(t["start"]) <= ts + open_tol_s
        and float(t["end"]) < te - min_keep_s
    ]
    if not opener_ends:
        return tracks, 0
    end = max(opener_ends)
    if end - ts > max_shift_s or end <= ts + 0.5:
        return tracks, 0
    tracks[0] = {**tracks[0], "start_sec": round(end, 2)}
    return tracks, 1


# --- ADR-0022 region voting: NOT CALLED BY THE PIPELINE ---------------------------
# `candidate_support`, `vote_offsets` and `combine_votes` are reached only from
# `verify_music_rework_unit`. The region vote they implement was measured on N175 and cost
# FOUR real tracks; it was reverted and only the probe-density half of the F1 fix was kept.
# They are the reference implementation ADR-0022 describes, which is why they are still here
# rather than deleted — but nothing runs them, so they are also NOT typed against
# `WindowMatch`: typing dead code would only make it look live. If the next measurement does
# not revive the vote, delete them and amend the ADR.


def candidate_support(candidate: dict, matches: list[dict]) -> int:
    """How many coarse matches in the candidate's span share its title — its recognition
    confidence. 0 for an unrecognized (title-less) candidate, so it's always re-voted."""
    title = candidate.get("title")
    if not title:
        return 0
    key = _title_key(title)
    return sum(
        1 for m in matches
        if candidate["start_sec"] <= float(m["start"]) < candidate["end_sec"]
        and _title_key(m.get("title")) == key
    )


def vote_offsets(start: float, end: float, n: int, win_s: float) -> list[float]:
    """Up to n evenly-spread window-start offsets inside [start, end-win_s] — the chunks to
    Shazam-vote within a track candidate (knowing it's one track)."""
    span = max(0.0, (end - win_s) - start)
    if n <= 1 or span <= 0:
        return [round(start + span / 2, 2)]
    return [round(start + span * i / (n - 1), 2) for i in range(n)]


def combine_votes(candidates: list[dict], matches: list[dict], settings) -> list[dict]:
    """Re-label every candidate from ALL matches (coarse + votes) in its span: a title with
    >= music_vote_min agreeing matches wins (recognized — rescues a missed song, corrects a
    single mis-ID, demotes a one-off spurious match); otherwise unrecognized. Then merge
    adjacent unrecognized spans (a concert is ONE continuous track) and drop tiny slivers."""
    out: list[dict] = []
    for c in candidates:
        votes = [
            m for m in matches
            if c["start_sec"] <= float(m["start"]) < c["end_sec"] and m.get("title")
        ]
        keys = Counter(_title_key(m["title"]) for m in votes)
        best_key, best_n = keys.most_common(1)[0] if keys else (None, 0)
        if best_n >= settings.music_vote_min:
            canon = next(m for m in votes if _title_key(m["title"]) == best_key)
            out.append({
                **c, "title": canon.get("title"), "artist": canon.get("artist"),
                "album": canon.get("album"), "isrc": canon.get("isrc"), "raw": canon.get("raw"),
            })
        else:
            out.append({**c, "title": None, "artist": None, "album": None, "isrc": None,
                        "raw": None})
    return _collapse_unrecognized(out, settings)


def _collapse_unrecognized(tracks: list[dict], settings) -> list[dict]:
    """Merge consecutive unrecognized spans within music_gap_merge_s (a continuous concert
    is ONE track, not many) and drop unrecognized slivers < music_min_track_s."""
    tracks = sorted(tracks, key=lambda t: float(t["start_sec"]))
    merged: list[dict] = []
    for t in tracks:
        if (
            not t.get("title") and merged and not merged[-1].get("title")
            and float(t["start_sec"]) - float(merged[-1]["end_sec"]) <= settings.music_gap_merge_s
        ):
            merged[-1]["end_sec"] = max(float(merged[-1]["end_sec"]), float(t["end_sec"]))
        else:
            merged.append({**t})
    return [
        t for t in merged
        if t.get("title")
        or (float(t["end_sec"]) - float(t["start_sec"])) >= settings.music_min_track_s
    ]


def build_tracks(
    matches: list[WindowMatch], blocks: list[SongBlock] | None, samples, sr: int, settings
) -> list[dict]:
    """The recording's tracklist: recognized runs tiled across the per-song blocks (accurate
    spans) + unrecognized-block placeholders. Falls back to the old window-span + energy-snap
    boundaries when there are no blocks.

    The second parameter was called `structure` and has never held a structure map — the stage
    passes `segment_music_blocks` output. Naming it is the point of this conversion."""
    require(SongBlock, blocks, "build_tracks(blocks=)")
    runs = dedup_tracks(matches)
    kept = [b for b in (blocks or []) if b.duration >= settings.music_min_block_s]
    if not kept:
        return refine_boundaries(runs, samples, sr)
    return assign_region_tracks(runs, kept, settings.music_min_track_s)


def refine_boundaries(tracks: list[dict], samples, sr: int) -> list[dict]:
    """Snap each track's [start, end] to the sustained-music region (energy onset /
    offset) inside its coarse window-granular span, so timecodes aren't ±stride off.

    Heuristic on a 0.5 s RMS envelope: within the detected span, keep the frames whose
    energy is above 35% of the span's median (music level); trim the silent / low
    lead-in and tail. Best-effort — never widens a span, only tightens it.
    """
    if not tracks or samples is None or len(samples) == 0:
        return tracks
    fr = max(1, sr // 2)
    n = len(samples) // fr
    if n < 2:
        return tracks
    env = np.sqrt((samples[: n * fr].astype("float64").reshape(n, fr) ** 2).mean(axis=1))
    for t in tracks:
        i0 = max(0, int(t["start_sec"] / 0.5))
        i1 = min(n, int(round(t["end_sec"] / 0.5)))
        if i1 - i0 < 2:
            continue
        seg = env[i0:i1]
        pos = seg[seg > 0]
        if pos.size == 0:
            continue
        thr = 0.35 * float(np.median(pos))
        above = np.where(seg >= thr)[0]
        if above.size == 0:
            continue
        ns = (i0 + int(above[0])) * 0.5
        ne = (i0 + int(above[-1]) + 1) * 0.5
        if ne > ns:
            t["start_sec"] = round(ns, 2)
            t["end_sec"] = round(ne, 2)
    return tracks

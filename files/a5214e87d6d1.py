"""Inline proper-noun anchors for the moderation reading view (ADR-0033 Phase 3).

A PURE read-time annotation pass: given a recording's reading blocks + its entity link
rows (people / topics / track artists), find surface-form occurrences in each block's
text and attach `anchors` spans. Never persisted — anchors are recomputed against the
FINAL text at every assembly, so they survive re-synthesis and any text-engine change
(ADR-0035). Editor-only: the caller gates on the editor flag.

Engine-agnostic by design (the ADR-0035 Phase B contract): extraction quality lives
entirely in `surface_forms` — today the LLM stores the canonical spelling; when GLiNER
lands it will store every exact inflected occurrence, and THIS matcher gets sharper
with zero code change here.

Matching strategy (not LLM offsets — those rot the moment text changes):
  * case-insensitive, word-bounded;
  * tokens of >= `_TAIL_MIN_LEN` chars tolerate a short inflection tail ("Купферберг"
    also matches "Купферберга/Купфербергом") — the Slavic-case answer without a
    morphology dependency; short tokens must match exactly (no "Ted" ~ "Teddy");
  * longest-match-first, non-overlapping (one span wins per text range);
  * `rejected` entities are never anchored (they're hidden from the product).
"""

import re

_TAIL_MIN_LEN = 4  # tokens shorter than this must match exactly (no inflection tail)
_TAIL = r"[\w]{0,3}"  # tolerated Slavic case/number ending
_MAX_ANCHORS_PER_BLOCK = 60  # sanity cap — a pathological form can't flood a block


def _form_pattern(form: str) -> re.Pattern | None:
    tokens = [t for t in re.split(r"\s+", form.strip()) if t]
    if not tokens or all(len(t) < 2 for t in tokens):
        return None  # too degenerate to anchor ("и", "a")
    parts = [
        re.escape(t) + (_TAIL if len(t) >= _TAIL_MIN_LEN else "")
        for t in tokens
    ]
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)", re.IGNORECASE)


def _entity_index(
    people: list[dict], topics: list[dict], tracks: list[dict],
    mentions: list[dict] | None = None,
) -> list[dict]:
    """Flatten link rows into matchable entries: {kind, entity_id, status, slug,
    confidence, mbid, forms}. Rejected rows and artists without a canonical are skipped
    (an anchor with no actionable target is noise)."""
    out: list[dict] = []
    for p in people or []:
        if p.get("status") == "rejected":
            continue
        forms = list(dict.fromkeys((p.get("surface_forms") or []) + [p.get("name") or ""]))
        # Phase 4: a mention linked to the artists canon carries the artist's MBID +
        # wiki slug (merged/rejected canon rows contribute nothing — dead links).
        artist = p.get("artists") or {}
        active = artist.get("status") == "active"
        # E5: the HOST canon row needs the same guard the artist one has. `hosts.status` allows
        # merged/rejected, and `/hosts/:slug` resolves through an active-only view, so a slug
        # taken unconditionally is a public link to a 404. Fails CLOSED — a row whose `status`
        # was not selected is not active, or the defect returns silently the next time someone
        # edits the embed (which is exactly how it got here: `hosts(name,slug)` did not fetch it).
        host = p.get("hosts") or {}
        host_active = host.get("status") == "active"
        out.append({
            "kind": "person", "entity_id": p["id"], "status": p.get("status") or "proposed",
            # ADR-0044: what the archive calls this person, which a rename or an MB link
            # changes and the matched surface does not.
            "name": (p.get("name") or "").strip(),
            "slug": host.get("slug") if host_active else None,
            "canonical_id": p.get("host_id") if host_active else None,
            "confidence": p.get("confidence"),
            "mbid": artist.get("mbid") if active else None,
            "musician": bool(p.get("is_musician")),
            "artist_id": p.get("artist_id") if active else None,
            "artist_slug": artist.get("slug") if active else None,
            "forms": [f for f in forms if f.strip()],
        })
    for t in topics or []:
        if t.get("status") == "rejected":
            continue
        name = (t.get("topics") or {}).get("name") or ""
        forms = list(dict.fromkeys((t.get("surface_forms") or []) + [name]))
        out.append({
            "kind": "topic", "entity_id": t["id"], "status": t.get("status") or "proposed",
            "name": name.strip(),
            "slug": (t.get("topics") or {}).get("slug"), "canonical_id": t.get("topic_id"),
            "confidence": t.get("confidence"), "mbid": None,
            "forms": [f for f in forms if f.strip()],
        })
    # ADR-0036 §2: bands NAMED IN SPEECH — unlike track artists these anchor even
    # WITHOUT a canonical (the popover's whole job is to confirm/reject/MB-link a
    # proposed mention); merged/rejected canon rows still contribute nothing.
    for am in mentions or []:
        if am.get("status") == "rejected":
            continue
        artist = am.get("artists") or {}
        active = artist.get("status") == "active"
        forms = list(dict.fromkeys((am.get("surface_forms") or []) + [am.get("name") or ""]))
        out.append({
            "kind": "artist_mention", "entity_id": am["id"],
            "status": am.get("status") or "proposed",
            "name": (am.get("name") or "").strip(),
            "slug": artist.get("slug") if active else None,
            "canonical_id": am.get("artist_id") if active else None,
            "confidence": am.get("confidence"),
            "mbid": artist.get("mbid") if active else None,
            "artist_id": am.get("artist_id") if active else None,
            "artist_slug": artist.get("slug") if active else None,
            "forms": [f for f in forms if f.strip()],
        })
    seen_artists: set[str] = set()
    for tr in tracks or []:
        artist, aid = tr.get("artist"), tr.get("artist_id")
        if not artist or not aid or str(aid) in seen_artists:
            continue
        seen_artists.add(str(aid))
        # E5, same rule: a rejected canon row keeps its slug, and `/artists/:slug` resolves
        # through `public_artists` (`where status='active'`). The three rejected rows on this
        # archive are F1/F4's false tracks — the mechanism is live even though no track points
        # at one today.
        tr_artist = tr.get("artists") or {}
        tr_active = tr_artist.get("status") == "active"
        out.append({
            # E4: machine output, and labelled as such. This read `"confirmed"` as a literal
            # until 2026-09-11, which shipped every Shazam guess to anonymous readers as
            # `verified: true`. Nothing human ever sets `tracks.artist_id` — the worker's canon
            # loop does, and `fusion.apply_track_overrides` NULLS it the moment a moderator
            # corrects the artist, so the one case where a human HAS spoken is the case that
            # yields no anchor at all. `F1` is what the false claim costs: `kohei-tanaka`
            # entered the canon permanently from one bad probe inside El Tangao.
            "kind": "artist", "entity_id": aid, "status": "proposed",
            "name": (artist or "").strip(),
            "slug": (tr.get("artist_slug") or tr_artist.get("slug")) if tr_active else None,
            "canonical_id": aid if tr_active else None,
            "confidence": None, "mbid": None,  # artist MBID lights up in Phase 4
            "forms": [artist],
        })
    return out


def find_spans(text: str, entities: list[dict]) -> list[dict]:
    """All non-overlapping anchor spans in `text`, longest-match-first. Pure."""
    candidates: list[tuple[int, int, dict]] = []
    for e in entities:
        for form in e["forms"]:
            pat = _form_pattern(form)
            if pat is None:
                continue
            for m in pat.finditer(text):
                candidates.append((m.start(), m.end(), e))
    # Longest first so "Михаил Кузьмичев" beats a lone "Михаил"; ties -> earliest.
    candidates.sort(key=lambda c: (-(c[1] - c[0]), c[0]))
    taken: list[tuple[int, int]] = []
    spans: list[dict] = []
    for start, end, e in candidates:
        if any(not (end <= s or start >= t) for s, t in taken):
            continue
        taken.append((start, end))
        spans.append({
            "start": start, "end": end, "text": text[start:end],
            # ADR-0044: `text` is what was SAID, `display` is what it is CALLED. They differ
            # exactly when a human or MusicBrainz knows better; the fallback keeps a row with
            # no usable name rendering the words the host used rather than an empty string.
            "display": e.get("name") or text[start:end],
            "verified": e["status"] == "confirmed",
            "kind": e["kind"], "entity_id": e["entity_id"], "status": e["status"],
            "slug": e["slug"], "canonical_id": e.get("canonical_id"),
            "confidence": e["confidence"], "mbid": e["mbid"],
            # Phase 4 (person entries; absent elsewhere -> contract defaults).
            "musician": e.get("musician", False),
            "artist_id": e.get("artist_id"),
            "artist_slug": e.get("artist_slug"),
        })
        if len(spans) >= _MAX_ANCHORS_PER_BLOCK:
            break
    spans.sort(key=lambda s: s["start"])
    return spans


def annotate_anchors(
    blocks: list[dict], people: list[dict], topics: list[dict], tracks: list[dict],
    mentions: list[dict] | None = None,
) -> None:
    """Attach `anchors` to every speech block, in place (editor-only payload)."""
    entities = _entity_index(people, topics, tracks, mentions)
    if not entities:
        return
    for b in blocks:
        if b.get("kind") != "speech" or not (b.get("text") or "").strip():
            continue
        spans = find_spans(b["text"], entities)
        if spans:
            b["anchors"] = spans

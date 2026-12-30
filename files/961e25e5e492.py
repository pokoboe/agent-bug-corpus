"""Public wiki repository (M3a, ADR-0019) — anonymous read queries, PostgREST only.

Runs on the ANON client: the v3 public-SELECT RLS policies are the authorization
(published recordings, active entities, non-rejected links). Also owns the shared
`assemble_recording_detail` used by both the authenticated and the public record
endpoints, so the embed shape can't drift between them.
"""

from collections import defaultdict
from itertools import zip_longest
from uuid import UUID

from app.services.entity_anchors import annotate_anchors
from app.services.fusion import (
    _overlap,
    apply_reading_overrides,
    apply_track_overrides,
    compose_reading,
    merge_tracks_for_view,
)
from shared.contracts.entities import (
    ArtistMentionLink,
    PersonMention,
    ReadingBlock,
    Recording,
    RecordingDetail,
    Speaker,
    TopicLink,
    Track,
    TranscriptSegment,
)
from shared.contracts.wiki import (
    ArchiveItem,
    ArchivePage,
    ArchiveStats,
    ArtistPage,
    EntityIndex,
    EntityIndexItem,
    EntityRecordingRef,
    EntityRef,
    FeaturedChip,
    FeaturedShow,
    HostPage,
    SearchEntityHit,
    SearchRecordingHit,
    SearchResults,
    TopicPage,
    TrackContext,
)
from supabase import Client

# Generic topic surfaces too vague to be useful homepage chips (extraction noise).
_GENERIC_TOPICS = {
    "radio show", "radio", "show", "music", "songs", "song", "rock and roll", "rock",
}

SUNG_LYRICS = "sung_lyrics"  # a segment_type the product never shows

_DETAIL_SELECT = (
    "*,transcripts(*),speakers(*),tracks(*,artists(slug,status)),"
    "track_overrides(start_sec,end_sec,artist,title,album,label,mbid,"
    "start_override,end_override,status,source),"
    "reading_overrides(start_sec,end_sec,text,start_override,end_override,status),"
    "recording_topics(id,topic_id,status,confidence,surface_forms,topics(name,slug)),"
    "recording_people(id,name,role,host_id,status,source,confidence,surface_forms,"
    "artist_id,is_musician,hosts(name,slug,status),artists(slug,mbid,status)),"
    "recording_artist_mentions(id,name,surface_forms,status,artist_id,confidence,"
    "artists(name,slug,status,mbid))"
)


def _annotate_block_confidence(blocks: list[dict], transcripts: list[dict], tracks) -> None:
    """Editor-only observability (ADR-0033): tag each reading block with recognition confidence,
    mutating in place. Speech blocks get the mean ASR `confidence` + max `no_speech_prob` of the
    overlapping verbatim segments — empty for the public (RLS hides segments), so they stay None.
    Music markers get the track's `boundary_confidence`. The public view never renders these."""
    segs = [s for s in transcripts if s.get("start_sec") is not None]
    bconf = {str(t.id): t.boundary_confidence for t in tracks}
    for b in blocks:
        if b.get("kind") == "music":
            tid = b.get("track_id")
            if tid is not None:
                b["boundary_confidence"] = bconf.get(str(tid))
            continue
        t0, t1 = float(b.get("t") or 0), float(b.get("end") or 0)
        confs = [float(s["confidence"]) for s in segs
                 if s.get("confidence") is not None
                 and _overlap(t0, t1, float(s["start_sec"]),
                              float(s.get("end_sec") or s["start_sec"])) > 0]
        nsps = [float(s["no_speech_prob"]) for s in segs
                if s.get("no_speech_prob") is not None
                and _overlap(t0, t1, float(s["start_sec"]),
                             float(s.get("end_sec") or s["start_sec"])) > 0]
        if confs:
            b["confidence"] = round(sum(confs) / len(confs), 4)
        if nsps:
            b["no_speech_prob"] = round(max(nsps), 4)


def _embed_active(row: dict, key: str) -> bool:
    """True when the embedded canon row (`artists` / `hosts`) is active — i.e. linkable.

    `/artists/:slug` resolves through `public_artists` (`where status='active'`) and
    `/hosts/:slug` through the same rule, so a merged or rejected row still HAS a slug and that
    slug is a 404. Fails CLOSED: a row whose `status` was not selected is not active, because a
    missing embed column is exactly how E5 arrived — `hosts(name,slug)` never fetched it.

    E5 was first fixed only in the ANCHOR path (`entity_anchors._entity_index`), which left the
    tracklist and the people array beside it still handing out dead slugs from the same rows.
    One helper now, used by every call site, so the next one cannot drift.
    """
    return (row.get(key) or {}).get("status") == "active"


def _am_active(am: dict) -> bool:
    """True when the mention's linked artists-canon row is active (usable link)."""
    return _embed_active(am, "artists")


def _track_artist_confirmed(track: dict) -> bool:
    """Has a HUMAN verified this track's artist? Today: never — and that is the honest answer.

    `tracks.artist_id` is written by the worker's canon loop and by nothing else; the only
    moderator action that touches a track's artist is a `track_overrides` row, and
    `fusion.apply_track_overrides` sets `artist_id = None` when it applies one, so a corrected
    artist produces no anchor at all. Measured 2026-09-11: all 41 track rows are `provider`
    `shazam` or `unrecognized`, and every one of the 37 carrying an `artist_id` is `shazam`.

    A NULL `artist` on a confirmed override means "leave the machine value", NOT "I checked
    this" — reading a missing value as a human assertion is how E4 would come back in a subtler
    form. So this returns False until a real per-artist verdict exists to read.
    """
    return False


def assemble_recording_detail(
    client: Client, recording_id: str, editor: bool = False
) -> RecordingDetail | None:
    """One embed query -> the RecordingDetail aggregate (None when RLS hides it).

    `editor=True` (the authenticated workspace endpoint) additionally surfaces the
    ADR-0033 confidence instrument (block ASR/boundary confidence, entity match sim).
    RLS alone CANNOT enforce this — it is row-level, and entity/track rows are public —
    so the column-level "editor-only" contract is applied here, the single assembly
    point shared by both endpoints."""
    resp = (
        client.table("recordings")
        .select(_DETAIL_SELECT)
        .eq("id", recording_id)
        .limit(1)
        .execute()
    )
    if not resp.data:
        return None
    row = resp.data[0]
    # ADR-0025 L3: merge the RAW track windows for display (same-title across a low-confidence
    # boundary), then apply the moderator override layer (ADR-0026 L5), then reconcile the
    # reading markers with the resulting tracklist (L4).
    merged, absorbed = merge_tracks_for_view(row.get("tracks", []))
    merged, dropped = apply_track_overrides(merged, row.get("track_overrides") or [])
    tracks = []
    for t in merged:
        # E5: a rejected canon row keeps its slug and `/artists/:slug` 404s. The three
        # rejected rows on this archive are F1/F4's false tracks, so the mechanism is live.
        t["artist_slug"] = ((t.get("artists") or {}).get("slug")
                            if _embed_active(t, "artists") else None)
        if not editor:
            # The SAME editor-only signals the reading pass strips below. They were gated
            # there ("boundary_confidence derives from PUBLIC track rows") and then shipped
            # unconditionally on every element of this array — so an anonymous reader got
            # back the recognition confidences the code had just gone out of its way to
            # hide. `proposed` likewise relied purely on the RLS `status <> 'proposed'`
            # predicate: one regression there and unconfirmed machine guesses publish as
            # fact. Belt AND braces, at the single assembly point.
            t.pop("proposed", None)
            t["boundary_confidence"] = None
            t["confidence"] = None
        tracks.append(Track.model_validate(t))
    reading_blocks = compose_reading(row.get("reading") or [], merged, absorbed, dropped)
    # Studio L5: overlay the moderator's speech-block corrections (text + boundary timing +
    # reject) on top, matched by temporal overlap so they survive a re-transcribe.
    reading_blocks = apply_reading_overrides(reading_blocks, row.get("reading_overrides") or [])
    # No song lyrics anywhere (owner, 2026-09-30): the ASR's transcription of singing inside a
    # song is not the show's content and not ours to publish. Dropped at the single assembly
    # point, so the page, the Markdown and the JSON export all lose it together.
    reading_blocks = [b for b in reading_blocks if b.get("segment_type") != SUNG_LYRICS]
    if not editor:
        # ADR-0040 belt-and-braces: RLS already hides `proposed` rows from anon, but the
        # column-level editor contract is enforced HERE (the single assembly point).
        for b in reading_blocks:
            b.pop("proposed_text", None)
    # Observability (ADR-0033): tag blocks with recognition confidence for the moderation view
    # only. Speech confidence would be empty for anon anyway (RLS empties `transcripts`), but
    # `boundary_confidence` derives from PUBLIC track rows — gate the whole pass on `editor`.
    if editor:
        _annotate_block_confidence(reading_blocks, row.get("transcripts", []), tracks)

    # Inline proper-noun anchors (ADR-0033 Phase 3), matched against the FINAL displayed text
    # (post-overrides) so they survive re-synthesis.
    #
    # Same GDPR Art. 9 filter the `people` array applies below: an UNCONFIRMED
    # voiceprint-derived host association is not a public fact. It was passed through raw
    # here once, so the identity the `people` list deliberately withholds came back as an
    # inline anchor carrying the host slug and host_id (`_entity_index` only skips
    # 'rejected'). Filter before the pass, not after.
    anchor_people = [
        p for p in row.get("recording_people", [])
        if not (p.get("source") == "voiceprint" and p.get("status") != "confirmed")
    ]
    anchor_mentions = row.get("recording_artist_mentions", [])
    anchor_topics = row.get("recording_topics", [])
    anchor_tracks = merged
    if not editor:
        # ADR-0044: an anonymous reader sees a mention rendered in its RESOLVED spelling, and
        # only when a human has confirmed it — the gate `recording_artist_mentions` already
        # used ("public sees confirmed only"), now applied to people as well. A machine's
        # unconfirmed guess is not something to publish as a name.
        #
        # Topics stay OUT of the anonymous anchor set in this change. They are public by a
        # different rule (RLS parent visibility, not `status`), and ADR-0044 did not decide
        # them — widening here would be scope this change cannot justify.
        anchor_people = [p for p in anchor_people if p.get("status") == "confirmed"]
        anchor_mentions = [m for m in anchor_mentions if m.get("status") == "confirmed"]
        anchor_topics = []
        # E4 / SPEC-0003. The tracklist was the one list handed to the pass UNFILTERED, and
        # `_entity_index` labelled every track artist `confirmed` as a literal — so Shazam's
        # answers reached anonymous readers as `verified: true`. Nothing human ever sets
        # `tracks.artist_id`: the worker's canon loop does, and `apply_track_overrides` NULLS
        # it the moment a moderator corrects the artist, so a human verdict yields NO anchor.
        # Every track-artist entry is therefore machine output and none of them is publishable
        # under ADR-0044's "confirmed only". Filtering here rather than dropping the argument
        # keeps the shape of the other three gates — and keeps this line meaningful if track
        # artists ever become confirmable.
        anchor_tracks = [t for t in merged if _track_artist_confirmed(t)]
    annotate_anchors(reading_blocks, anchor_people, anchor_topics, anchor_tracks, anchor_mentions)
    if not editor:
        # The editor-only signals that rode along with the anchor before it was public: the
        # canonical-link trigram sim, and GLiNER's zero-shot musician guess.
        for _b in reading_blocks:
            for _a in _b.get("anchors") or []:
                _a.pop("confidence", None)
                _a.pop("musician", None)
                # ADR-0044 requires the public anchor be NARROW — "position, display name,
                # kind, and the canonical link". `artist_slug` IS that link and stays; the
                # internal identifiers are not and serve no public purpose.
                # `DATA-MODEL-v3.md` said of `recording_people.artist_id` "Editor payload only
                # (anchors); never projected publicly" while the payload shipped it, so the
                # doc and the code disagreed — this is the side that was right.
                _a.pop("mbid", None)
                _a.pop("artist_id", None)
                # `canonical_id` is the SAME uuid under another key — `_entity_index` sets both
                # from `am["artist_id"]` for a mention — so popping only `artist_id` removed the
                # identifier from one field and shipped it in the next. `entity_id` is the
                # link-row id and is equally internal. The reader needs position, display, kind
                # and `artist_slug`; nothing here is any of those.
                _a.pop("canonical_id", None)
                # `entity_id` is NOT popped: it is a required field on `EntityAnchor`, and
                # removing it fails validation. It is the link-row id, which is internal in the
                # same sense — narrowing it is a CONTRACT change (optional field + every
                # consumer), not a strip, and does not belong in a review fix.
    editor_names: dict[str, str] = {}
    if editor:
        editor_names = {
            str(n["speaker_id"]): n["name"]
            for n in (
                client.table("speaker_names").select("speaker_id,name")
                .eq("recording_id", recording_id).execute().data or []
            )
        }
    return RecordingDetail(
        recording=Recording.model_validate(row),
        reading=[ReadingBlock.model_validate(b) for b in reading_blocks],
        segments=sorted(
            (TranscriptSegment.model_validate(t) for t in row.get("transcripts", [])
             if t.get("segment_type") != SUNG_LYRICS),
            key=lambda s: s.start_sec,
        ),
        # SPEC-0017: the public payload names a voice only through a moderator-verified host
        # link; the editor payload shows the name an editor gave it (`speaker_names`,
        # editor-only RLS), else the host-link name.
        speakers=[
            Speaker.model_validate(
                {**s, "display_name": editor_names.get(str(s["id"])) or s.get("display_name")}
                if editor
                else (s if s.get("host_id") else {**s, "display_name": None})
            )
            for s in row.get("speakers", [])
        ],
        tracks=tracks,
        topics=[
            TopicLink(
                id=t["id"], topic_id=t["topic_id"], status=t["status"],
                name=(t.get("topics") or {}).get("name", ""),
                slug=(t.get("topics") or {}).get("slug", ""),
                confidence=t.get("confidence") if editor else None,
            )
            for t in row.get("recording_topics", [])
            if t.get("topics")
        ],
        people=[
            PersonMention(
                id=p["id"], name=p["name"], role=p.get("role"),
                # E5, the same rule the artist_mentions block below already applied:
                # `hosts.status` allows merged/rejected and those slugs are dead links.
                host_id=p.get("host_id") if _embed_active(p, "hosts") else None,
                status=p["status"],
                host_name=(p.get("hosts") or {}).get("name")
                if _embed_active(p, "hosts") else None,
                host_slug=(p.get("hosts") or {}).get("slug")
                if _embed_active(p, "hosts") else None,
                confidence=p.get("confidence") if editor else None,
            )
            for p in row.get("recording_people", [])
            # GDPR Art. 9: a voiceprint-derived host association is NOT public until a human
            # confirms it (only human-verified host links are public). Text mentions are unaffected.
            if not (p.get("source") == "voiceprint" and p.get("status") != "confirmed")
        ],
        # ADR-0036 §2: bands named in speech. RLS already scopes rows (anon: confirmed
        # only; editor: all) — assembly strips the editor-only confidence signal and
        # drops canon details of non-active artists (merged/rejected = dead links).
        artist_mentions=[
            ArtistMentionLink(
                id=am["id"], name=am["name"], status=am["status"],
                artist_id=am.get("artist_id") if _am_active(am) else None,
                artist_name=(am.get("artists") or {}).get("name") if _am_active(am) else None,
                artist_slug=(am.get("artists") or {}).get("slug") if _am_active(am) else None,
                mbid=(am.get("artists") or {}).get("mbid") if _am_active(am) else None,
                confidence=am.get("confidence") if editor else None,
            )
            for am in row.get("recording_artist_mentions", [])
        ],
    )


def _as_uuid(value: str | None) -> str | None:
    """`value` as a canonical UUID string, or None when absent or malformed. Postgres rejects a
    non-UUID in a `uuid` equality with an error, so an unchecked env value would raise."""
    if not value:
        return None
    try:
        return str(UUID(str(value)))
    except ValueError:
        return None


class PublicRepository:
    def __init__(self, client: Client) -> None:
        self._client = client

    # ----------------------------------------------------------------- homepage
    def stats(self) -> ArchiveStats:
        """Live archive numerals (S1). All RLS-filtered head-counts + one
        duration sweep — published volumes are small; revisit if they aren't."""
        c = self._client

        def count(table: str) -> int:
            return (
                c.table(table).select("id", count="exact", head=True).execute().count
                or 0
            )

        durs = (
            c.table("recordings").select("duration_sec").limit(1000).execute().data
            or []
        )
        hours = sum(float(r["duration_sec"] or 0) for r in durs) / 3600.0
        return ArchiveStats(
            shows=count("recordings"),
            hours=round(hours, 1),
            tracks=count("tracks"),
            # ADR-0039: homepage numerals count the DERIVED library (published-backed
            # entities only), never raw canon rows.
            artists=count("public_artists"),
            topics=count("public_topics"),
        )

    def featured(self, showcase_id: str | None = None) -> FeaturedShow | None:
        """The homepage showcase (SPEC-0014): the owner-pinned show when the anon client can see
        it, else the newest published show with an article. The pin is looked up through THIS
        client, so RLS alone decides visibility — a pin naming an unpublished show falls back."""
        cols = (
            "id,title,created_at,duration_sec,language,summary,article,"
            "tracks(artist,artists(name,slug)),"
            "recording_topics(status,topics(name,slug))"
        )
        rows = []
        pin = _as_uuid(showcase_id)  # a typo'd env value must fall back, not 500 the landing
        if pin:
            rows = (
                self._client.table("recordings").select(cols)
                .eq("id", pin).limit(1).execute().data
            )
        if not rows:
            rows = (
                self._client.table("recordings")
                .select(cols)
                .neq("article", "null")
                .order("created_at", desc=True)
                .limit(1)
                .execute()
                .data
            )
        if not rows:
            return None
        r = rows[0]
        article = (r.get("article") or "").strip()
        # First two paragraphs, hard-capped — the spread teases, the page delivers.
        excerpt = "\n\n".join(article.split("\n\n")[:2])[:600] or None

        # Chips favour the artist graph (the Discogs value) and drop generic topic noise;
        # artists and topics interleave so the spread isn't all-topics.
        seen: set[str] = set()
        artist_chips: list[FeaturedChip] = []
        for tr in r.get("tracks") or []:
            a = tr.get("artists") or {}
            if a.get("slug") and a["slug"] not in seen:
                seen.add(a["slug"])
                artist_chips.append(FeaturedChip(kind="artist", name=a["name"], slug=a["slug"]))
        topic_chips: list[FeaturedChip] = []
        for t in r.get("recording_topics") or []:
            tp = t.get("topics") or {}
            slug = tp.get("slug")
            name = (tp.get("name") or "").strip()
            if (
                t.get("status") != "rejected" and slug and slug not in seen
                and name.casefold() not in _GENERIC_TOPICS
            ):
                seen.add(slug)
                topic_chips.append(FeaturedChip(kind="topic", name=tp["name"], slug=slug))
        chips: list[FeaturedChip] = [
            c for pair in zip_longest(artist_chips, topic_chips) for c in pair if c is not None
        ]
        return FeaturedShow(
            id=r["id"], title=r.get("title"), created_at=r["created_at"],
            duration_sec=r.get("duration_sec"), language=r.get("language"),
            track_count=len(r.get("tracks") or []),
            summary=(r.get("summary") or "").strip() or None,
            excerpt=excerpt,
            chips=chips[:6],
        )

    # ------------------------------------------------------------------ archive
    def archive_page(self, page: int, page_size: int) -> ArchivePage:
        start = (page - 1) * page_size
        resp = (
            self._client.table("recordings")
            .select(
                "id,title,duration_sec,language,created_at,"
                "tracks(count),recording_topics(count)",
                count="exact",
            )
            .order("created_at", desc=True)
            .range(start, start + page_size - 1)
            .execute()
        )

        def _cnt(row: dict, key: str) -> int:
            lst = row.get(key) or []
            return int(lst[0].get("count") or 0) if lst else 0

        items = [
            ArchiveItem(
                id=r["id"], title=r.get("title"), duration_sec=r.get("duration_sec"),
                language=r.get("language"), created_at=r["created_at"],
                track_count=_cnt(r, "tracks"), topic_count=_cnt(r, "recording_topics"),
            )
            for r in (resp.data or [])
        ]
        return ArchivePage(items=items, page=page, page_size=page_size, total=resp.count or 0)

    # ------------------------------------------------------------- entity indexes
    def entity_index(self, kind: str) -> EntityIndex:
        """Index with per-entity distinct published-recording counts.

        Artists/topics come from the ADR-0039 **derived views** (`public_artists` /
        `public_topics`): membership AND count are computed through RLS at read time,
        so an entity referenced only by unpublished recordings does not exist here —
        by construction, not by a sync job. Hosts keep the Python aggregation (voice
        links + confirmed mentions; tiny volumes)."""
        if kind in ("artists", "topics"):
            view = "public_artists" if kind == "artists" else "public_topics"
            cols = "id,name,slug,show_count" + (",image_url" if kind == "artists" else "")
            rows = self._client.table(view).select(cols).limit(500).execute().data or []
            items = [
                EntityIndexItem(
                    id=r["id"], name=r["name"], slug=r["slug"],
                    recording_count=int(r.get("show_count") or 0),
                    image_url=r.get("image_url"),
                )
                for r in rows
            ]
        else:  # hosts: voice links + confirmed mentions, distinct recordings
            ents = self._active("hosts")
            ids = [e["id"] for e in ents]
            counts: dict = defaultdict(set)
            # PostgREST rejects `host_id=in.()` with a 400, so an archive with no active
            # host answered 500 on the anonymous /public/hosts index — the empty state the
            # homepage is most likely to hit first.
            for table in ("speakers", "recording_people") if ids else ():
                q = (
                    self._client.table(table)
                    .select("host_id, recording_id")
                    .in_("host_id", ids)
                )
                if table == "recording_people":
                    q = q.eq("status", "confirmed")
                for r in q.execute().data or []:
                    if r.get("host_id"):
                        counts[r["host_id"]].add(r["recording_id"])
            items = [
                EntityIndexItem(
                    id=e["id"], name=e["name"], slug=e["slug"],
                    recording_count=len(counts.get(e["id"], set())),
                    image_url=e.get("image_url"),
                )
                for e in ents
            ]
        items.sort(key=lambda i: (-i.recording_count, i.name))
        return EntityIndex(kind=kind, items=items)

    def _active(self, table: str) -> list[dict]:
        cols = "id,name,slug" + (",image_url" if table == "artists" else "")
        return (
            self._client.table(table)
            .select(cols)
            .eq("status", "active")
            .limit(500)
            .execute()
            .data
            or []
        )

    def _entity_by_slug(self, table: str, slug: str) -> dict | None:
        # ADR-0039: artists/topics resolve through the derived views — an entity with
        # no RLS-visible published reference 404s instead of rendering a dead page.
        source = {"artists": "public_artists", "topics": "public_topics"}.get(table, table)
        cols = "id,name,slug" + (",mbid,image_url" if table == "artists" else "")
        q = self._client.table(source).select(cols).eq("slug", slug)
        if source == table:  # base tables (hosts) still carry a status column
            q = q.eq("status", "active")
        rows = q.limit(1).execute().data
        return rows[0] if rows else None

    def artist_page(self, slug: str) -> ArtistPage | None:
        ent = self._entity_by_slug("artists", slug)
        if ent is None:
            return None
        rows = (
            self._client.table("tracks")
            .select("title,start_sec,recording_id,"
                    "recordings(id,title,created_at,duration_sec)")
            .eq("artist_id", ent["id"])
            .order("start_sec")
            .execute()
            .data
            or []
        )
        by_rec: dict[str, EntityRecordingRef] = {}
        for r in rows:
            rec = r.get("recordings")
            if not rec:  # RLS hid an unpublished recording
                continue
            ref = by_rec.setdefault(
                rec["id"],
                EntityRecordingRef(
                    id=rec["id"], title=rec.get("title"),
                    created_at=rec["created_at"], duration_sec=rec.get("duration_sec"),
                ),
            )
            ref.tracks.append(TrackContext(title=r.get("title"), start_sec=r["start_sec"]))
        recs = sorted(by_rec.values(), key=lambda x: x.created_at, reverse=True)
        return ArtistPage(artist=EntityRef(**ent), recordings=recs)

    def topic_page(self, slug: str) -> TopicPage | None:
        ent = self._entity_by_slug("topics", slug)
        if ent is None:
            return None
        rows = (
            self._client.table("recording_topics")
            .select("surface_forms,status,"
                    "recordings(id,title,created_at,duration_sec)")
            .eq("topic_id", ent["id"])
            .neq("status", "rejected")
            .execute()
            .data
            or []
        )
        recs = [
            EntityRecordingRef(
                id=r["recordings"]["id"], title=r["recordings"].get("title"),
                created_at=r["recordings"]["created_at"],
                duration_sec=r["recordings"].get("duration_sec"),
                surface_forms=r.get("surface_forms") or [],
            )
            for r in rows
            if r.get("recordings")
        ]
        recs.sort(key=lambda x: x.created_at, reverse=True)
        return TopicPage(topic=EntityRef(**ent), recordings=recs)

    def host_page(self, slug: str) -> HostPage | None:
        ent = self._entity_by_slug("hosts", slug)
        if ent is None:
            return None

        def _refs(table: str, extra_eq: tuple | None, role_col: bool) -> list:
            q = (
                self._client.table(table)
                .select(("role," if role_col else "")
                        + "recordings(id,title,created_at,duration_sec)")
                .eq("host_id", ent["id"])
            )
            if extra_eq:
                q = q.eq(*extra_eq)
            seen: dict[str, EntityRecordingRef] = {}
            for r in q.execute().data or []:
                rec = r.get("recordings")
                if not rec:
                    continue
                seen.setdefault(
                    rec["id"],
                    EntityRecordingRef(
                        id=rec["id"], title=rec.get("title"),
                        created_at=rec["created_at"],
                        duration_sec=rec.get("duration_sec"),
                        role=r.get("role") if role_col else None,
                    ),
                )
            return sorted(seen.values(), key=lambda x: x.created_at, reverse=True)

        return HostPage(
            host=EntityRef(**ent),
            voice_recordings=_refs("speakers", None, role_col=False),
            mentioned_in=_refs("recording_people", ("status", "confirmed"), role_col=True),
        )

    # --------------------------------------------------------------------- search
    def search(self, q: str, limit: int = 12) -> SearchResults:
        """M3b: one query, grouped across artists / topics / hosts / recordings.

        Substring (`ilike`) match on the anon client — the pg_trgm RPCs are service-role
        only, and RLS already restricts to active entities / published recordings. Beta
        ranking is recency for shows + DB order for entities; trigram ranking is a follow-up.
        """
        q = (q or "").strip()
        if len(q) < 2:
            return SearchResults(query=q)
        like = f"%{q}%"
        c = self._client

        def ents(table: str, with_image: bool) -> list[SearchEntityHit]:
            # ADR-0039: artists/topics search the derived views (published-backed only).
            source = {"artists": "public_artists", "topics": "public_topics"}.get(table, table)
            cols = "id,name,slug" + (",image_url" if with_image else "")
            eq = c.table(source).select(cols).ilike("name", like).limit(limit)
            if source == table:
                eq = eq.eq("status", "active")
            rows = eq.execute().data or []
            return [
                SearchEntityHit(
                    id=r["id"], name=r["name"], slug=r["slug"], image_url=r.get("image_url")
                )
                for r in rows
            ]

        artists = ents("artists", True)
        topics = ents("topics", False)
        hosts = ents("hosts", False)
        rec_rows = (
            c.table("recordings")
            .select("id,title,created_at,duration_sec,tracks(count)")
            .ilike("title", like)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
            .data
            or []
        )
        recordings = [
            SearchRecordingHit(
                id=r["id"], title=r.get("title"), created_at=r["created_at"],
                duration_sec=r.get("duration_sec"),
                track_count=int((r.get("tracks") or [{}])[0].get("count") or 0)
                if r.get("tracks") else 0,
            )
            for r in rec_rows
        ]
        total = len(artists) + len(topics) + len(hosts) + len(recordings)
        return SearchResults(
            query=q, artists=artists, topics=topics, hosts=hosts,
            recordings=recordings, total=total,
        )

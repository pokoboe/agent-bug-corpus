"""Entity-resolution repository (worker side, M2 / ADR-0016 §5) — PostgREST + the two
trigram RPCs only. Used by the ENTITY_RESOLUTION job runner branch (service role:
`topics` / `recording_topics` / `recording_people` have no client write policies).
"""

from supabase import Client


class EntitiesRepository:
    def __init__(self, client: Client) -> None:
        self._client = client

    # --- idempotency -----------------------------------------------------------

    def clear_llm_links(self, recording_id: str) -> None:
        """Remove this recording's machine-made, unconfirmed links so a re-run never
        duplicates — human-confirmed rows survive (clear_results discipline)."""
        for table in ("recording_topics", "recording_people"):
            (
                self._client.table(table)
                .delete()
                .eq("recording_id", recording_id)
                .eq("source", "llm")
                .neq("status", "confirmed")
                .execute()
            )
        # Artist mentions (ADR-0036 §2): clear only PROPOSED ner rows. A rejected row
        # stays put — its unique(recording_id, name) then blocks the ignore_duplicates
        # re-insert, so moderator-killed junk never re-proposes on a re-run.
        (
            self._client.table("recording_artist_mentions")
            .delete()
            .eq("recording_id", recording_id)
            .eq("source", "ner")
            .eq("status", "proposed")
            .execute()
        )

    # --- topics ------------------------------------------------------------------

    def find_topic_by_slug(self, slug: str) -> dict | None:
        rows = (
            self._client.table("topics")
            .select("id, name, slug, status, merged_into_id")
            .eq("slug", slug)
            .limit(1)
            .execute()
            .data
        )
        row = rows[0] if rows else None
        # Follow a merge exactly one hop (v1: merges are rare and single-level).
        if row and row.get("status") == "merged" and row.get("merged_into_id"):
            return self.get_topic(row["merged_into_id"]) or row
        return row

    def get_topic(self, topic_id: str) -> dict | None:
        rows = (
            self._client.table("topics")
            .select("id, name, slug, status, merged_into_id")
            .eq("id", topic_id)
            .limit(1)
            .execute()
            .data
        )
        return rows[0] if rows else None

    def match_topics(self, name: str, limit: int = 5) -> list[dict]:
        """Trigram candidates: [{id, name, slug, sim}] best-first (service-role RPC)."""
        resp = self._client.rpc("match_topics", {"p_name": name, "p_limit": limit}).execute()
        return resp.data or []

    def create_topic(self, name: str, slug: str) -> dict:
        try:
            return (
                self._client.table("topics")
                .insert({"name": name, "slug": slug})
                .execute()
                .data[0]
            )
        except Exception:
            # Lost a create race (or the slug pre-exists) -> use the winner.
            existing = self.find_topic_by_slug(slug)
            if existing is None:
                raise
            return existing

    def link_topic(
        self, recording_id: str, topic_id: str, surface_forms: list[str],
        confidence: float | None = None,
    ) -> None:
        """Link an LLM-proposed topic. `status='proposed'` so the resolver's clear-pass
        (`source='llm' AND status<>'confirmed'`) can REPLACE it on a re-run — otherwise a stale
        extraction (e.g. an artist name mis-tagged as a topic) would be permanent. Proposed
        topics are still public (RLS hides only `rejected`); a moderator confirm survives the
        clear-pass. Idempotent: `ignore_duplicates` keeps any surviving confirmed row. `confidence`
        is the canonical-match trigram sim (1.0 exact-slug, NULL freshly created) — editor-only."""
        (
            self._client.table("recording_topics")
            .upsert(
                {
                    "recording_id": recording_id,
                    "topic_id": topic_id,
                    "source": "llm",
                    "status": "proposed",
                    "surface_forms": surface_forms,
                    "confidence": confidence,
                },
                on_conflict="recording_id,topic_id",
                ignore_duplicates=True,
            )
            .execute()
        )

    # --- people --------------------------------------------------------------------

    def match_hosts_by_name(self, name: str, limit: int = 5) -> list[dict]:
        """Trigram host candidates: [{id, name, sim}] best-first (service-role RPC)."""
        resp = self._client.rpc(
            "match_hosts_by_name", {"p_name": name, "p_limit": limit}
        ).execute()
        return resp.data or []

    def insert_person(
        self, recording_id: str, name: str, role: str | None, host_id: str | None,
        confidence: float | None = None, surface_forms: list[str] | None = None,
        is_musician: bool = False,
    ) -> None:
        """Proposal row — `status='proposed'` always; only a moderator confirms. `confidence` is
        the host-match trigram sim (NULL when no canonical host proposed); `surface_forms` are the
        name(s) as written in the transcript (anchors the inline link); `is_musician` is the
        GLiNER zero-shot hint (Phase 4 MB-match filter). All editor-only."""
        (
            self._client.table("recording_people")
            .upsert(
                {
                    "recording_id": recording_id,
                    "name": name,
                    "role": role,
                    "host_id": host_id,
                    "source": "llm",
                    "status": "proposed",
                    "confidence": confidence,
                    "surface_forms": surface_forms or [],
                    "is_musician": is_musician,
                },
                on_conflict="recording_id,name",
                ignore_duplicates=True,
            )
            .execute()
        )

    # --- artist mentions (ADR-0036 §2) ----------------------------------------------

    def insert_artist_mention(
        self, recording_id: str, name: str, surface_forms: list[str],
        artist_id: str | None, confidence: float | None = None,
    ) -> None:
        """Proposal row for a band NAMED IN SPEECH — `status='proposed'` always; only a
        moderator confirms (public sees confirmed only, stricter than topics/people).
        `artist_id` links an EXISTING canon row (trigram match) or stays NULL — speech
        never creates canon. Idempotent: `ignore_duplicates` keeps any surviving
        confirmed/rejected row (the clear-pass removed only proposed ones)."""
        (
            self._client.table("recording_artist_mentions")
            .upsert(
                {
                    "recording_id": recording_id,
                    "name": name,
                    "surface_forms": surface_forms,
                    "artist_id": artist_id,
                    "source": "ner",
                    "status": "proposed",
                    "confidence": confidence,
                },
                on_conflict="recording_id,name",
                ignore_duplicates=True,
            )
            .execute()
        )

    # --- music ---------------------------------------------------------------------

    def get_tracks(self, recording_id: str) -> list[dict]:
        """Every column here is one a caller reads, and the select has silently lost two of
        them before: `album` while the artist-as-topic filter read `t["album"]` to catch
        "album names of unrecognized tracks", and `artist_id` while D4 required it — the
        unit fakes carried both, so both passed green and did nothing on live rows. Spans
        come along for the RC-4 person gate, which has to know where the songs are; the
        `tooling/_repo_contract.py` binding in `verify_entities_unit.py` is what keeps this
        list and the doubles from drifting apart: it PROJECTS every faked row through this
        select, so a column dropped here disappears from the fixtures too and the checks that
        need it go red. `artists(status)` is embedded
        rather than looked up because D4 REFUSES a non-active canon row, and a guard
        whose evidence is optional is a guard that silently passes."""
        return (
            self._client.table("tracks")
            .select(
                "id, artist, artist_id, title, album, isrc, "
                "start_sec, end_sec, match_windows, artists(status)"
            )
            .eq("recording_id", recording_id)
            .execute()
            .data
            or []
        )

    def people_for_linking(self, recording_id: str) -> list[dict]:
        """Proposed, machine-authored people and whether they already carry an artist link."""
        return (
            self._client.table("recording_people")
            .select("id, name, artist_id, status, source")
            .eq("recording_id", recording_id)
            .eq("status", "proposed")
            .eq("source", "llm")
            .execute()
            .data
            or []
        )

    def set_person_artist(self, person_id: str, artist_id: str) -> None:
        """Link a PROPOSED person row to an existing canon artist (D4).

        Publishes nothing: `PersonMention` does not carry `artist_id`, and the inline anchors
        that do are editor-only and require an `active` artist. This is a better proposal on a
        row that is already a proposal — not the class of write that renamed a shared canon
        row and had to be reverted.
        """
        (
            self._client.table("recording_people")
            .update({"artist_id": artist_id})
            .eq("id", person_id)
            .is_("artist_id", "null")
            .execute()
        )

    def get_recording_title(self, recording_id: str) -> str:
        rows = (
            self._client.table("recordings")
            .select("title")
            .eq("id", recording_id)
            .limit(1)
            .execute()
            .data
        )
        return (rows[0].get("title") if rows else "") or ""

    def get_transcript_spans(self, recording_id: str) -> list[dict]:
        """Narrow read (never `select *` on transcripts — the hook blocks it and the JSON
        columns are context bombs): just where each line sits and what it says."""
        # PAGED. PostgREST silently truncates at `db-max-rows` (1000 on Supabase), and a
        # long show has thousands of segments - the person gate would then see only the first
        # ~35 minutes and drop real people on partial evidence (`sung` and `lowercase` both
        # quantify over ALL hits). `images.py` and `resynthesize.py` already page for exactly
        # this reason; this reader did not.
        rows: list[dict] = []
        page = 0
        while True:
            batch = (
                self._client.table("transcripts")
                .select("start_sec, end_sec, content")
                .eq("recording_id", recording_id)
                .order("start_sec")
                .range(page * 1000, page * 1000 + 999)
                .execute()
                .data
                or []
            )
            rows.extend(batch)
            if len(batch) < 1000:
                break
            page += 1
        return [
            {"start": float(r["start_sec"]),
             "end": float(r.get("end_sec") or r["start_sec"]),
             "text": r.get("content") or ""}
            for r in rows
        ]

    # --- artists (M3a, ADR-0019) ----------------------------------------------------

    def tracks_missing_artist(self, recording_id: str) -> list[dict]:
        return (
            self._client.table("tracks")
            .select("id, artist, start_sec, end_sec, match_windows")
            .eq("recording_id", recording_id)
            .is_("artist_id", "null")
            .neq("artist", "null")
            .execute()
            .data
            or []
        )

    def find_artist_by_slug(self, slug: str) -> dict | None:
        rows = (
            self._client.table("artists")
            .select("id, name, slug, status, merged_into_id")
            .eq("slug", slug)
            .limit(1)
            .execute()
            .data
        )
        row = rows[0] if rows else None
        # A moderator's rejection has to survive the next run. Returning a `rejected` row here
        # let the artists pass re-link the phantom the F4 cleanup had just unlinked - the
        # "dismissed suggestion comes back on every enrichment run" failure this repo already
        # paid for once, in a different table.
        if row and row.get("status") == "rejected":
            return None
        if row and row.get("status") == "merged" and row.get("merged_into_id"):
            target = (
                self._client.table("artists")
                .select("id, name, slug, status, merged_into_id")
                .eq("id", row["merged_into_id"])
                .limit(1)
                .execute()
                .data
            )
            return target[0] if target else row
        return row

    def find_artist_by_mbid(self, mbid: str) -> dict | None:
        """The canon row for a MusicBrainz artist id (ADR-0043: identity lives on the row).

        Keyed by mbid rather than slug because that is the whole point of an MB link — two acts
        can share a slug-able name, and only the identity tells them apart. A `rejected` row is
        not returned, for the same reason `find_artist_by_slug` refuses one: a moderator's
        rejection has to survive the next run.
        """
        rows = (
            self._client.table("artists")
            .select("id, name, slug, status, mbid")
            .eq("mbid", mbid)
            .limit(1)
            .execute()
            .data
            or []
        )
        row = rows[0] if rows else None
        return None if (row and row.get("status") == "rejected") else row

    def set_person_identity(self, person_id: str, artist_id: str, name: str,
                            surface_forms: list[str]) -> None:
        """SPEC-0002: give a PROPOSED person MusicBrainz's spelling and the canon link.

        `status` is untouched — the machine proposes, a human confirms (ADR-0044 keeps an
        unconfirmed mention off the public page, so a wrong link costs a click, not an error).
        The `artist_id IS NULL` filter is D4's rule: a moderator's own choice outranks a plan
        built seconds ago, and putting it in the UPDATE rather than only in the plan closes the
        window between reading and writing.
        """
        (
            self._client.table("recording_people")
            .update({"artist_id": artist_id, "name": name, "surface_forms": surface_forms})
            .eq("id", person_id)
            .is_("artist_id", "null")
            .execute()
        )

    def people_names(self, recording_id: str) -> list[str]:
        """Every person name on this recording — `unique (recording_id, name)` is a real key,
        and a rename onto an existing one raises 23505 and fails the job."""
        return [
            r["name"] for r in (
                self._client.table("recording_people").select("name")
                .eq("recording_id", recording_id).execute().data or []
            ) if r.get("name")
        ]

    def match_artists(self, name: str, limit: int = 5) -> list[dict]:
        resp = self._client.rpc(
            "match_artists", {"p_name": name, "p_limit": limit}
        ).execute()
        return resp.data or []

    def create_artist(self, name: str, slug: str, mbid: str | None = None) -> dict:
        try:
            row = {"name": name, "slug": slug}
            if mbid:
                # ADR-0043: the identity belongs on the row from birth. Creating the artist
                # first and enriching it later is how a canon row and its mbid diverge.
                row["mbid"] = mbid
            return (
                self._client.table("artists")
                .insert(row)
                .execute()
                .data[0]
            )
        except Exception:
            existing = self.find_artist_by_slug(slug)  # lost a create race
            if existing is None:
                raise
            return existing

    def set_track_artist(self, track_id: str, artist_id: str) -> None:
        (
            self._client.table("tracks")
            .update({"artist_id": artist_id})
            .eq("id", track_id)
            .execute()
        )

"""ISRC -> MusicBrainz recording MBID enrichment (ADR-0018).

Runs as a best-effort step of the ENTITY_RESOLUTION job (blocking; the runner calls it
via asyncio.to_thread). Every ISRC is resolved ONCE per archive lifetime through the
`isrc_mbid_cache` table — `not_found` is cached too, so MusicBrainz (a ~1 req/s shared
community service) is hit at most once per distinct ISRC ever.

1:many policy (ADR-0018): one returned recording -> use it; several -> take the first
and keep ALL candidates in the cache row for later human/M3 refinement. Heuristics
never mint canonical ids beyond that recorded, auditable choice.
"""


import re

import httpx

from app.core.config import get_settings
from app.core.ratelimit import musicbrainz_wait


def _musicbrainz_lookup(isrc: str, s) -> list[str]:
    """All recording MBIDs MusicBrainz knows for the ISRC ([] = not found).
    Raises on network/HTTP errors other than 404 (caller decides)."""
    musicbrainz_wait(s.musicbrainz_rate_s)  # process-wide etiquette gate (core.ratelimit)
    resp = httpx.get(
        f"{s.musicbrainz_base_url}/isrc/{isrc}",
        params={"fmt": "json"},
        headers={"User-Agent": s.musicbrainz_user_agent},
        timeout=s.musicbrainz_timeout_s,
    )
    if resp.status_code == 404:  # ISRC unknown to MusicBrainz
        return []
    resp.raise_for_status()
    recs = resp.json().get("recordings") or []
    return [r["id"] for r in recs if r.get("id")]


def enrich_recording_mbids(client, recording_id: str, s=None) -> dict:
    """Resolve MBIDs for all of the recording's ISRC tracks lacking one.

    `client` = service-role supabase client. Returns PII-free counts. Each track:
    cache hit -> reuse; miss -> one MusicBrainz call, cached forever (incl. not_found).
    """
    s = s or get_settings()
    counts = {"mbid_resolved": 0, "mbid_cached_hits": 0, "mbid_not_found": 0, "mbid_errors": 0}
    if not s.mbid_enrichment_enabled:
        return counts

    rows = (
        client.table("tracks")
        .select("id, isrc")
        .eq("recording_id", recording_id)
        .is_("mbid", "null")
        .neq("isrc", "null")
        .execute()
        .data
        or []
    )
    by_isrc: dict[str, list[str]] = {}
    for r in rows:
        if r.get("isrc"):
            by_isrc.setdefault(r["isrc"].strip().upper(), []).append(r["id"])

    for isrc, track_ids in by_isrc.items():
        cached = (
            client.table("isrc_mbid_cache")
            .select("mbid, status")
            .eq("isrc", isrc)
            .limit(1)
            .execute()
            .data
        )
        if cached:
            counts["mbid_cached_hits"] += 1
            mbid = cached[0].get("mbid")
        else:
            try:
                candidates = _musicbrainz_lookup(isrc, s)
            except Exception:  # noqa: BLE001 — enrichment is additive; don't cache errors
                counts["mbid_errors"] += 1
                continue
            mbid = candidates[0] if candidates else None
            client.table("isrc_mbid_cache").upsert(
                {
                    "isrc": isrc,
                    "mbid": mbid,
                    "candidates": candidates,
                    "status": "resolved" if mbid else "not_found",
                },
                on_conflict="isrc",
            ).execute()
        if mbid:
            for tid in track_ids:
                client.table("tracks").update({"mbid": mbid}).eq("id", tid).execute()
                counts["mbid_resolved"] += 1
        else:
            counts["mbid_not_found"] += 1
    return counts


# --- RC-3: link the entities we already capture, by NAME -------------------------
# Measured before this was written (`tooling/eval_entity_ceiling.py --mb`, step 3a): of the 13
# entities the owner hand-verified on N175, 12 are in the transcript and MusicBrainz resolves
# 11 of them from the form the ASR actually produced — with no local dump, no NER and no
# fine-tuned resolver. The archive was linking 0. RC-3 is a missing write-back, not a
# recognition problem.
#
# What made the difference was ALWAYS the artist named alongside: a title on its own is
# hopeless ("Cheat", "On Line" and "El tangao" each match thousands of recordings) and every
# one of them resolves once the artist is attached. The host always says both, and the
# tracklist always has both, so the context is free.
#
# The ISRC path (ADR-0018) stays and is not this: it answers a different question (this exact
# master recording) and on 2000-era radio it resolves 3 of 10 tracks, because Shazam's ISRCs
# for that catalogue are largely absent from MusicBrainz.


def _fold_act(name: str) -> str:
    """Case, accents, punctuation and `&`/`and` folded away. Nothing else.

    The first version also dropped a leading article from BOTH sides, which does not narrow a
    spelling difference — it changes who the act is: "Les Paul" folds to "paul", "El Guincho"
    to "guincho", "Lo Fidelity Allstars" to "fidelity allstars", and each of those will
    fold-match a genuinely different MusicBrainz artist. The docstring even cited
    «The Ladytron» -> Ladytron as something "not ours to decide silently" while the code
    accepted it and the unit check asserted it. Removed: an article difference changes the
    identity, so it is a moderator's call like any other.
    """
    import re
    import unicodedata

    t = unicodedata.normalize("NFKD", name or "").casefold().replace("ё", "е")
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("&", " and ")
    return " ".join(re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE).split())


def _same_act(want: str, got: str) -> bool:
    """Is MusicBrainz's act the SAME act, not merely a similar-sounding one?

    Deliberately far stricter than `announce._artist_ok`, which exists to VALIDATE a proposal
    a human will review — a different job from minting a canonical identity. On the first dry
    run the permissive guard turned «Towa Tei & UA» into "TOWA TEI" and attached the solo
    artist's mbid: a collaboration collapsed into one act, which is exactly what ADR-0016 §5
    forbids ("never heuristic &/feat. splits"). It also matched «The Ladytron» to Ladytron,
    which may well be right and is still not ours to decide silently.

    So: equal after folding case, accents, punctuation and `&`/`and` — nothing else. That
    keeps the differences this pass exists to see through (Martires Del Compas / Mártires del
    Compás, Lena Franca / Lena França) and refuses everything that changes WHO the act is. A
    cross-script pair (Zoopark / Зоопарк) and an article difference (The Ladytron / Ladytron)
    are both refused: probably right, still a moderator's call.
    """
    a, b = _fold_act(want), _fold_act(got)
    # An EMPTY fold is not a match. `_fold_act` strips every non-word character, so the
    # real acts "!!!" and "+/-" both fold to "" and matched each other — and any MB row
    # whose name is punctuation-only. `_title_ok` guards this on its own path; this did
    # not.
    return bool(a) and a == b


def resolve_artist_mbid(name: str, s) -> tuple[str, str] | None:
    """(mbid, canonical name) for an artist NAME, or None.

    Refuses AMBIGUITY: if more than one of MusicBrainz's hits folds to the same act, that is a
    homonym set — "Warm", "Air" and "Mellow" each have several distinct MB artists — and
    taking the search's first would mint one at random, which `images.py` then turns into that
    artist's permanent public portrait.

    The query goes through `_lucene`, quoted. Without it any name carrying a Lucene
    metacharacter (AC/DC, Sunn O))), !!!, a trailing backslash) makes MB answer 400, `_mb_get`
    swallows it, and a resolvable artist is scored unresolvable forever with no error counted
    anywhere — the failure `_lucene` exists to prevent, which the recording resolver already
    avoided.
    """
    from app.pipeline.announce import _lucene, _mb_get

    q = _lucene(name or "")
    if not q:
        return None
    hits = [
        (row["id"], row.get("name") or "")
        for row in (_mb_get("artist", {"query": f'artist:"{q}"', "limit": 5}, s)
                    .get("artists") or [])
        if row.get("id") and _same_act(name, row.get("name") or "")
    ]
    return hits[0] if len(hits) == 1 else None


# The announcement recognizer's grounding floor (#3B), imported rather than re-typed. It was a
# third literal 0.82 carrying a third copy of the same comment, and the docstring below argues
# that this exact number cannot move without losing Cheikha Rimitti — an argument that is worth
# nothing if tuning the recognizer silently desynchronizes this module.
from app.pipeline.announce import _GROUND_SKEL_SIM as PERSON_GROUND_FLOOR  # noqa: E402

_LUCENE_BARE = re.compile(r'[+\-&|!(){}\[\]^"~*?:\/]+')


def _bare_query(q: str) -> str:
    """Neutralise Lucene metacharacters for an UNQUOTED query.

    `announce._lucene` is not the right tool here and reusing it would be the bug: it strips the
    two characters that break a QUOTED phrase (a backslash and a double quote), because inside
    quotes everything else is literal. Unquoted, the whole metacharacter set is live — `AC/DC`
    transliterates to `ak/dk` and the `/` opens a Lucene regex, while «Дэвид Линч: ретроспектива»
    carries a `:` that Lucene reads as a field separator. Either makes MusicBrainz answer 400,
    which `_mb_get` swallows into `{}`, which reads as "no such person" forever with no error
    counted anywhere.
    """
    return _LUCENE_BARE.sub(" ", q or "").strip()


def resolve_person_mbid(said: str, s) -> tuple[str, str] | None:
    """(mbid, canonical name) for a person the HOST named in Cyrillic, or None.

    **MEASURED 2026-09-11 AND NOT FIT TO WIRE. Do not put this in the job.** It is kept because
    the measurement that refuted it is worth more than the twenty lines, and because the idea is
    obvious enough that the next person will have it again. SPEC-0002 carries the numbers.

    The idea, which is right as far as it goes. `resolve_artist_mbid` sends the stored name as a
    QUOTED Lucene phrase, so a Cyrillic surface matches nothing in a Latin-indexed MusicBrainz —
    0 links across 26 mentions. Transliterating first and dropping the quotes fixes exactly that:
    «Пьер Бастиен» becomes the lossy `per bastien`, which finds nothing as a phrase and returns
    the right artist unquoted at 0.95. So MusicBrainz becomes answerable. That much is real.

    Why it still must not run. On the archive's own 25 names it produces 4 links, and at least
    three are WRONG — and the phonetic floor cannot be moved to fix them, because the margin is
    inverted on the cases that matter:

    | the host said | the true artist | its score | what this would write | its score |
    |---|---|---|---|---|
    | «Нилс Клайн» | Nels Cline | 0.94 | Nils Nelleßen (a German ACTOR) | 0.82 |
    | «Шейка Ремити» | Cheikha Rimitti | **0.80 — under it** | Eremiti | **0.82 — over it** |
    | «Товт» | — | — | Tovte | 0.89 |

    Read the middle row twice: the grounding prefers the wrong answer to the right one. Raising
    the floor to 0.83 drops Eremiti AND Cheikha Rimitti; lowering it to 0.80 admits both, which
    at least refuses as ambiguous, but then links nothing. There is no threshold on this signal
    that separates them, so this is not a number waiting to be tuned.

    Both true artists ARE in MusicBrainz, as `type=Person`. The failure is RETRIEVAL: `nils klain`
    and `sheika remiti` do not reach them. And MusicBrainz's own signals do not rescue it —
    Nils Nelleßen comes back `type=Person` with score 93, so filtering on either would keep the
    wrong answer and change nothing. «Товт» shows the third shape: a short name carries so little
    phonetic information that an unrelated act scores 0.89 by accident.

    What would actually unblock it is evidence beyond the name — the era, the genre, or a
    MusicBrainz relationship to something else on this recording — which is a different piece of
    work, not a flag flip.

    Behaviour, for the checks in `verify_entities_unit`: transliterate, ask MusicBrainz UNQUOTED,
    ground every hit against what the host said, and return the single survivor. More than one
    survivor is a homonym set — MusicBrainz holds five distinct David Lynches — and picking one
    at random would mint a permanent public identity from a coin toss, so it refuses, exactly as
    `resolve_artist_mbid` does.
    """
    from app.pipeline.announce import _mb_get  # imported at call time: keeps the gate one copy
    from app.pipeline.namefix import similarity, transliterate

    said = (said or "").strip()
    # Escape BEFORE the emptiness guard, not at the call site: «!!!» transliterates to `!!!`,
    # which is non-empty and collapses to "" once the metacharacters go — and an empty query
    # asks MusicBrainz for everything.
    q = _bare_query(transliterate(said))
    if not said or not q:
        return None
    rows = _mb_get("artist", {"query": q, "limit": 8}, s).get("artists") or []
    grounded = {
        row["id"]: row.get("name") or ""
        for row in rows
        if row.get("id") and similarity(said, row.get("name") or "") >= PERSON_GROUND_FLOOR
    }
    if len(grounded) != 1:
        return None
    mbid, name = next(iter(grounded.items()))
    return mbid, name


def _title_same(want: str, got: str) -> bool:
    """Unicode-aware title equality, folded the same way an act name is.

    `announce._title_ok` cannot be reused here: it scrubs with `[^a-z0-9 ]`, which is right
    for the Latin-only Shazam path it was written for and fatal on this one — ANY Cyrillic
    title reduces to an empty token set, so «Зоопарк» would fail to match «Зоопарк». This
    pass runs over the whole tracklist of a Russian-first archive.
    """
    return _same_act(want, got)


def resolve_recording_mbid(artist: str, title: str, s) -> tuple[str, str] | None:
    """(mbid, canonical title) for a recording, using the artist as context.

    BOTH sides are verified. The first version checked only the title, dropping the
    `_artist_ok` half that `announce.mb_resolve` requires on this very query shape — and MB's
    phrase clause matches any credit CONTAINING the token, so `artist:"Warm"` happily returns
    Warm Sounds or Warmduscher. `mb_resolve` proposes; this WRITES, so it verifies more, not
    less.
    """
    from app.pipeline.announce import _lucene, _mb_get

    qt = _lucene(title or "")
    if not qt:
        return None
    qa = _lucene(artist or "")
    query = f'recording:"{qt}" AND artist:"{qa}"' if qa else f'recording:"{qt}"'
    for row in (_mb_get("recording", {"query": query, "limit": 5}, s).get("recordings") or []):
        got = row.get("title") or ""
        credit = ((row.get("artist-credit") or [{}])[0].get("name")) or ""
        if row.get("id") and _title_same(title, got) and _same_act(artist, credit):
            return row["id"], got
    return None


def enrich_entity_mbids(client, recording_id: str, s=None, on_link=None) -> dict:
    """Link this recording's tracks and canonical artists to MusicBrainz BY NAME.

    ADDITIVE ONLY. Two writes, both invisible to a reader:

    * `tracks.mbid` — only when NULL, and only when the ISRC path can no longer claim the row
      (no ISRC, or one MusicBrainz has already said it does not know).
      `enrich_recording_mbids` selects on `mbid IS NULL`, so writing here first would lock the
      stricter answer out for good — and nothing on the row records which path minted the id.
    * `artists.mbid` — only when NULL, only on an `active` row, and only when no OTHER artist
      already holds that mbid. `artists` has no unique index on mbid, and the moderation path
      resolves by `.eq("mbid", ...).limit(1)`, so two rows sharing one identity would make
      that lookup arbitrary.

    **It does NOT rename anything.** The first version corrected `artists.name` to
    MusicBrainz's spelling and that was wrong twice over: it left `artists.slug` — the
    documented canonical KEY that both the resolver and the moderation mirror look rows up by
    — pointing at the old name, so «The Frank & Walters» became "The Frank and Walters" with
    slug `the-frank-walters` and the next moderator to link that act would have created a
    duplicate canon row. And a public, archive-wide name change with no proposal, no journal
    row and no revert path contradicts the policy every other name-changing path in this repo
    follows (ADR-0040: proposals only, a human confirms). Four rows were renamed on the live
    archive before the code review caught it; they were reverted. Canonical-name repair
    belongs in the ADR-0040 proposal path, and the mbid this pass attaches is what makes that
    repair possible.

    `on_link(kind, row, hit)` is called before each write, so a dry-run tool can preview
    exactly what the pass would do without forking it.
    """
    s = s or get_settings()
    counts = {"entity_mbid_tracks": 0, "entity_mbid_artists": 0, "entity_mbid_skipped": 0}
    if not s.mbid_enrichment_enabled:
        return counts

    tracks = (
        client.table("tracks").select("id, artist, title, mbid, isrc, artist_id")
        .eq("recording_id", recording_id).execute().data or []
    )
    # One memo per run. There is no persistent cache for the NAME path (the ISRC path has
    # `isrc_mbid_cache`), so a track that does not resolve is re-queried on every future run —
    # a real cost against a 1.1 s-gated community service, and the reason duplicate
    # (artist, title) pairs are at least not queried twice within one run.
    memo: dict[tuple, object] = {}

    def _recording(artist, title):
        key = ("rec", artist, title)
        if key not in memo:
            memo[key] = resolve_recording_mbid(artist, title, s)
        return memo[key]

    for t in tracks:
        if t.get("mbid") or not (t.get("title") and t.get("artist")):
            continue
        if t.get("isrc") and not _isrc_exhausted(client, t["isrc"]):
            # The ISRC path still owns this row and answers a stricter question.
            counts["entity_mbid_skipped"] += 1
            continue
        hit = _recording(t["artist"], t["title"])
        if not hit:
            continue
        if on_link:
            on_link("track", t, hit)
        client.table("tracks").update({"mbid": hit[0]}).eq("id", t["id"]).execute()
        counts["entity_mbid_tracks"] += 1

    seen: set[str] = set()
    for t in tracks:
        aid = t.get("artist_id")
        if not aid or aid in seen:
            continue
        seen.add(aid)
        row = (client.table("artists").select("id, name, mbid, status")
               .eq("id", aid).limit(1).execute().data or [None])[0]
        if not row or row.get("mbid") or row.get("status") != "active":
            continue
        key = ("art", row["name"])
        if key not in memo:
            memo[key] = resolve_artist_mbid(row["name"], s)
        hit = memo[key]
        if not hit:
            continue
        taken = (client.table("artists").select("id").eq("mbid", hit[0])
                 .limit(1).execute().data or [])
        if taken:
            # Another canon row already IS this act. Linking both would make the moderation
            # lookup arbitrary; merging them is a moderator's decision, not this pass's.
            counts["entity_mbid_skipped"] += 1
            continue
        if on_link:
            on_link("artist", row, hit)
        client.table("artists").update({"mbid": hit[0]}).eq("id", aid).execute()
        counts["entity_mbid_artists"] += 1
    return counts


def _isrc_exhausted(client, isrc: str) -> bool:
    """Has MusicBrainz already said it does not know this ISRC?"""
    rows = (client.table("isrc_mbid_cache").select("status")
            .eq("isrc", (isrc or "").strip().upper()).limit(1).execute().data or [])
    return bool(rows) and rows[0].get("status") == "not_found"

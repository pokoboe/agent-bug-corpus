"""Entity extraction (M2, ADR-0016 §4-5) — LLM proposes candidates per refined chunk.

Map-reduce like synthesis: one JSON-mode call per already-refined article part (map),
then a CODE-side merge/dedup (reduce) — the LLM never merges spellings or mints
canonical ids (ADR-0016 §5). Output is `EntityCandidates`, handed to the separate
ENTITY_RESOLUTION job for canonical linking.

Pure of DB/Storage; best-effort at the call site (extraction is additive).
"""

import asyncio
import json
import re
import unicodedata
from collections import Counter

from app.llm import get_llm
from shared.contracts.extraction import (
    ArtistMentionCandidate,
    EntityCandidates,
    MusicCandidate,
    PersonCandidate,
)

_EXTRACT_SYSTEM = (
    "Ты — редактор. Тебе дают ЧАСТЬ текста одной радиопередачи/подкаста (реплики могут "
    "начинаться с меток вроде [SPEAKER_00]). Выдели сущности, явно присутствующие в "
    "тексте. Выводи ТОЛЬКО валидный JSON ровно такой структуры:\n"
    '{"people": [{"name": "Имя Фамилия", "role": "host|guest|mentioned"}], '
    '"topics": ["короткая тема"], "music": [{"artist": "исполнитель", "title": '
    '"название"}]}\n'
    "Правила:\n"
    "1. people — только реальные люди, названные по имени; role: host = ведущий, "
    "guest = гость в студии, mentioned = просто упомянут.\n"
    "2. topics — О ЧЁМ говорят: жанр, страна, событие, явление (короткие именные группы "
    "2–4 слова, без глаголов, с маленькой буквы). НЕ имена исполнителей, групп, альбомов "
    "или песен — они идут в music/people, НЕ в topics.\n"
    "3. music — музыкальные произведения, у которых в тексте есть И исполнитель, И "
    "название.\n"
    "4. НИЧЕГО не выдумывай: нет сущностей — пустые списки. Не больше 10 людей, "
    "10 тем, 20 треков."
)


def normalize_key(s: str) -> str:
    """Dedup key: casefold + ё->е + strip accents/punctuation + collapse whitespace.
    Used ONLY for in-code matching — surface forms are preserved separately."""
    s = unicodedata.normalize("NFKD", s).casefold().replace("ё", "е")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return " ".join(s.split())


def slugify(s: str) -> str:
    """Stable slug for topics: normalized key with hyphens (Cyrillic kept as-is —
    the catalog is Russian-first; transliteration is a presentation concern)."""
    return normalize_key(s).replace(" ", "-")


# Tokens too generic to anchor an entity-name match (kept out of the subset test).
_NAME_STOP = {"the", "and", "feat", "his", "band"}
# A topic LED by one of these names a specific musical work, not a theme ("альбом X", "песня Y").
_WORK_DESCRIPTOR = {
    "альбом", "песня", "трек", "сингл", "композиция", "пластинка", "пьеса", "вещь", "вещица",
    "album", "song", "single", "track", "ep", "lp",
}
# A topic CONTAINING a performer-role word is DESCRIBING a specific act, not a theme
# ("французская группа Мэллоу", "певица Рокет Равере") — the LLM's favourite way to smuggle an
# artist name into topics. A genre/origin theme ("французская музыка") never uses these.
_PERFORMER = {
    "группа", "группы", "коллектив", "ансамбль", "оркестр", "дуэт", "трио", "квартет",
    "певица", "певец", "вокалист", "вокалистка", "музыкант", "композитор", "исполнитель",
    "band", "group", "singer", "vocalist", "musician", "composer", "duo", "trio",
}


def _sig_tokens(s: str) -> set[str]:
    return {t for t in normalize_key(s).split() if len(t) > 2 and t not in _NAME_STOP}


def topic_is_name(topic: str, names) -> bool:
    """True if `topic` is really a musical work / artist / person name mis-tagged as a topic, by
    any signal: (1) LED by a work descriptor ('альбом X', 'песня Y') — definitionally a named
    work; (2) CONTAINS a performer-role word ('группа', 'певица', 'band') — it's describing an
    act; or (3) CONTAINS a whole entity name from `names` (artist/title/album/person), possibly
    wrapped ('американская группа The Good Life'). Token-subset, accent/case-insensitive. A real
    theme ('французская музыка') has none of these and survives. Pure."""
    toks = normalize_key(topic).split()
    if toks and toks[0] in _WORK_DESCRIPTOR:
        return True
    if any(t in _PERFORMER for t in toks):
        return True
    ttoks = _sig_tokens(topic)
    if not ttoks:
        return False
    return any((nt := _sig_tokens(n)) and nt <= ttoks for n in names)


def _parse_chunk(raw: str) -> EntityCandidates:
    """One LLM JSON answer -> validated candidates; junk items are dropped."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return EntityCandidates()
    if not isinstance(data, dict):
        return EntityCandidates()
    people = []
    for item in data.get("people") or []:
        try:
            people.append(PersonCandidate.model_validate(item))
        except Exception:  # noqa: BLE001 — drop invalid items, keep the rest
            continue
    topics = [
        " ".join(str(t).split())
        for t in (data.get("topics") or [])
        if isinstance(t, str) and str(t).strip()
    ]
    music = []
    for item in data.get("music") or []:
        try:
            music.append(MusicCandidate.model_validate(item))
        except Exception:  # noqa: BLE001
            continue
    return EntityCandidates(people=people, topics=topics, music=music)


def merge_candidates(parts: list[EntityCandidates], settings) -> EntityCandidates:
    """Code-side reduce: dedup by normalized key, never via the LLM (ADR-0016 §5).

    People keep their MODAL role across chunks (host mentioned 5 times beats one
    stray 'guest') and the first-seen surface form. Topics keep the shortest
    surface form. Music dedups on the normalized (artist, title) pair."""
    roles: dict[str, Counter] = {}
    person_name: dict[str, str] = {}
    for p in (c for part in parts for c in part.people):
        key = normalize_key(p.name)
        if not key:
            continue
        person_name.setdefault(key, p.name)
        roles.setdefault(key, Counter())[p.role] += 1
    people = [
        PersonCandidate(name=person_name[k], role=roles[k].most_common(1)[0][0])
        for k in person_name
    ][: settings.entity_max_people]

    topic_name: dict[str, str] = {}
    for t in (t for part in parts for t in part.topics):
        key = normalize_key(t)
        if not key:
            continue
        if key not in topic_name or len(t) < len(topic_name[key]):
            topic_name[key] = t

    music_seen: dict[tuple[str, str], MusicCandidate] = {}
    for m in (m for part in parts for m in part.music):
        key = (normalize_key(m.artist), normalize_key(m.title))
        if all(key) and key not in music_seen:
            music_seen[key] = m
    music = list(music_seen.values())[: settings.entity_max_music]

    # Drop topics that are really an artist / song / person name — they belong in music/people,
    # not the topic graph (the "artist-as-topic" pollution). Album names of UNrecognized tracks
    # aren't visible here; the resolver re-applies the same filter against the real tracklist
    # (artist/title/album) to catch those. Pure reduce.
    names = [p.name for p in people]
    for m in music:
        names += [m.artist, m.title]
    topics = [name for name in topic_name.values() if not topic_is_name(name, names)][
        : settings.entity_max_topics
    ]

    return EntityCandidates(people=people, topics=topics, music=music)


# --- D2b host self-ID gate ----------------------------------------------------
# The LLM derives the host NAME by role-labeling free ASR text, ungrounded in which speaker is
# structurally the host. When the host never self-introduces it mislabels a mentioned artist as
# host (Peel: "Ian North" / "A. Moore" tagged host though John Peel never self-IDs). This gate
# trusts a `host` label only when a self-ID cue sits next to the name in the text; otherwise the
# person is demoted to `mentioned` (an unnamed host the moderator fills beats a fabricated one).
# A garbled-but-self-introduced name (ASR error, e.g. "Ака Дроицкий" for Троицкий) still passes
# the cue — that's the deeper D2a gazetteer follow-up, deliberately out of scope here. Pure.
_HOST_SELF_ID_CUE_PHRASES = (
    # RU — "у микрофона X", "ведущий/ведущая X", "меня зовут X", "с вами был X"
    "микрофон", "ведущ", "меня зовут", "с вами был", "с вами была", "программу вёл", "зовут",
    # EN — host self-ID idioms. Deliberately NOT "this is X" / "with you": those are track-intro
    # phrases ("this is Don't Dance.", "…with you") and false-kept a mentioned name as host on the
    # Peel field test (the LLM read the song "Don't Dance" as a person "Don"). Only specific cues.
    "my name is", "with me is", "hosted by", "presented by", "you're listening to",
)
_HOST_SELF_ID_CUES = tuple(
    sorted({c for c in (normalize_key(p) for p in _HOST_SELF_ID_CUE_PHRASES) if c})
)
_HOST_CUE_WINDOW = 40  # max chars from a self-ID cue to the host name it introduces (cue precedes)


def _find_all(haystack: str, needle: str):
    """Yield every start index of `needle` in `haystack` (non-overlapping search by +1)."""
    if not needle:
        return
    i = haystack.find(needle)
    while i != -1:
        yield i
        i = haystack.find(needle, i + 1)


def gate_host_self_id(people, text):
    """Demote `role='host'` people who never self-introduce to `role='mentioned'` (D2b).

    A host label is trusted only when one of `_HOST_SELF_ID_CUES` occurs within
    `_HOST_CUE_WINDOW` chars of the person's name in `text` (accent/case-insensitive, the same
    normalization the dedup keys use). Pure; returns a new list, order preserved."""
    if not any(p.role == "host" for p in people):
        return list(people)
    norm = normalize_key(text or "")
    cue_pos = [c for cue in _HOST_SELF_ID_CUES for c in _find_all(norm, cue)]
    out = []
    for p in people:
        if p.role != "host":
            out.append(p)
            continue
        key = normalize_key(p.name)
        # A self-ID reads "<cue> … <name>" — the cue must PRECEDE the name and sit close to it
        # ("у микрофона X", "this is X"). A cue after the name, or far before (a track intro 67
        # chars away), is not an introduction — so require 0 <= name_pos - cue_pos <= window.
        introduced = bool(key) and any(
            0 <= n - c <= _HOST_CUE_WINDOW for n in _find_all(norm, key) for c in cue_pos
        )
        out.append(p if introduced else p.model_copy(update={"role": "mentioned"}))
    return out


# --- RC-4: a gate on what may become a PERSON -----------------------------------
# The register's D1/D2/D3 are one missing gate, not three bugs. Measured on the two
# hand-split shows before this existed: the SHOW's own name became a person twice
# («Достоевский», «Ф.М. Достоевский»); track titles became people («Нганга киси»,
# «Эмили», «Христос» from *Jésus Christ Mon Amour*); and words sung inside a song
# became eight more («Ларек Ларек», «Женщина», «Потрошитель», «Raisin»).
#
# The same gate already exists one axis over — `topic_is_name(surface, track_names)`
# keeps tracklist strings out of TOPICS — and was simply never applied to people.
#
# Design rule, learned from the B2 filter that deleted real host speech: a filter may
# only remove what it can NAME A REASON for. Every drop returns its rule, nothing is
# removed by a general-purpose "looks odd" test, and the caller records the counts.

_GATE_TITLE_SIM = 0.90   # phonetic-skeleton floor for "this candidate IS that title"
_GATE_INSIDE_MARGIN_S = 15.0  # how deep inside a song a mention must sit to be "sung"
_GATE_PAREN = re.compile(r"\(([^)]*)\)")
_GATE_FEAT = re.compile(r"^\s*(?:feat\.?|featuring|with|ft\.?)\s+", re.IGNORECASE)


def _title_variants(title: str) -> list[str]:
    """A stored title carries baggage a spoken one does not.

    «Нганга киси» and «Макина Лока» both survived the first version of this gate because the
    tracklist stores `Nganga kisi (feat. Makina Loca)` — one string, so neither half matched
    it as a whole. Compare against the bare title AND each parenthetical (minus its
    feat./with lead-in) as well.
    """
    title = (title or "").strip()
    if not title:
        return []
    out = [title]
    bare = _GATE_PAREN.sub(" ", title).strip()
    if bare and bare != title:
        out.append(bare)
    for inner in _GATE_PAREN.findall(title):
        part = _GATE_FEAT.sub("", inner).strip()
        if part:
            out.append(part)
    return out


def person_occurrences(people, segments: list[dict]) -> dict[str, list[dict]]:
    """Where each candidate is actually SAID, and how it was written there.

    Returns name key -> [{"t": segment midpoint, "cap": was it capitalised}]. Pure. A
    candidate the transcript never contains gets an empty list, which the gate treats as
    "no evidence" and never drops on.

    `cap` defaults to True when the raw form cannot be located (Slavic inflection means the
    stored name and the spoken form often differ), so an unknown never becomes a drop.
    """
    # Word-BOUNDED on both sides. A bare substring test lets «Ан» collect hits from «Анна»
    # and «Ким» from «Кимберли», and those phantom hits then drive the two evidence rules —
    # every one of them lower-case mid-word, so `lowercase` fires and a real person is
    # dropped on mentions that never mentioned them.
    prepared = []
    for p in people:
        forms = [p.name] + list(p.surface_forms or [])
        keys = {k for k in (normalize_key(f) for f in forms) if k}
        prepared.append((
            normalize_key(p.name),
            [re.compile(rf"(?<!\w){re.escape(k)}(?!\w)") for k in keys],
            [re.compile(rf"(?<!\w){re.escape(f)}(?!\w)", re.IGNORECASE)
             for f in forms if f],
        ))
    out: dict[str, list[dict]] = {key: [] for key, _, _ in prepared}
    for seg in segments or ():
        raw = seg.get("text") or ""
        text = normalize_key(raw)
        if not text:
            continue
        mid = (float(seg.get("start") or 0.0) + float(seg.get("end") or 0.0)) / 2
        for key, key_pats, patterns in prepared:
            if not any(pat.search(text) for pat in key_pats):
                continue
            hits = [m.group(0) for pat in patterns for m in pat.finditer(raw)]
            cap = True if not hits else any(h[:1].isupper() for h in hits)
            out[key].append({"t": mid, "cap": cap})
    return out


def _covered_by(candidate_key: str, pool_tokens: set[str]) -> bool:
    """Every DISTINCTIVE token of the candidate appears in the pool.

    Single characters are dropped before the test because they are initials — «Ф.М.
    Достоевский» normalises to `f m dostoevskij` and must still be recognised as the show's
    name. At least one token of 3+ characters has to survive, so a bare initial can never
    match everything."""
    toks = [t for t in candidate_key.split() if len(t) > 1]
    if not any(len(t) >= 3 for t in toks):
        return False
    return bool(toks) and all(t in pool_tokens for t in toks)


def gate_people(
    people, *, show_name: str = "", titles=(), artists=(), host_names=(), music_spans=(),
    occurrences=None, inside_margin_s: float = _GATE_INSIDE_MARGIN_S,
):
    """Split candidates into (kept, [(person, rule)]). Pure; order preserved.

    Rules, each of which must be able to point at the evidence that justifies it:

    * `show_name` — the programme's own title is not a guest on the programme. It CAN be its
      host, though: "The John Peel Show" would otherwise gate John Peel out of his own
      archive. A candidate the extractor called the host, or one that matches a canonical
      host, is exempt. That leaves a real hole — a host not yet in the canon on a show named
      after them, whom the extractor did not label — and it is a hole, not a solution: there
      is no textual difference between "the show's name" and "the person it is named after".
    * `track_title` — a title or album on THIS recording's tracklist, compared by key and
      by phonetic skeleton so a Cyrillic ASR rendering of a Latin title («Эмили» / *Emily*)
      is recognised. Artists are deliberately NOT in this pool: an artist named in speech is
      a real person and belongs in D4's artist-mention path, not in the bin. `artists` is
      therefore SUBTRACTED from the pool — a self-titled album puts the act's own name in
      `tracks.album`, and the first version of this rule would have binned Pierre Bastien
      the moment a record of his was called *Pierre Bastien*.
    * `sung` — every occurrence sits deep inside a song. The margin exists because the host
      talks over intros and outros (defect C1), and those words are his, not the singer's.
    * `lowercase` — the candidate is written in lower case EVERYWHERE it is said. A proper
      noun is not; a common noun the truecaser handed to the extractor is («Можно сказать,
      ларек», «Эта песня называется Woman, женщина»). Deliberately the weakest possible
      version of this test: one capitalised occurrence anywhere, or a form the raw text does
      not contain at all, is enough to keep the candidate.
    * `echo` — one token repeated («Ларек Ларек»), which is an extraction artifact.

    What this gate does NOT catch, and should not pretend to: a track title the host
    TRANSLATES into Russian («Потрошитель» for *Reaper (Don't Fear This Child)*) reaches it
    as an ordinary capitalised word with no textual link to the title. That needs the
    tracklist translated, which nothing here has. Recorded against D2 rather than papered
    over.
    """
    from app.pipeline.namefix import similarity

    show_tokens = {t for t in normalize_key(show_name).split() if len(t) > 1}
    artist_keys = {k for k in (normalize_key(a) for a in artists) if k}
    host_keys = {k for k in (normalize_key(h) for h in host_names) if k}
    title_pool = [v for t in titles for v in _title_variants(t)
                  if normalize_key(v) not in artist_keys]
    title_keys = {k for k in (normalize_key(t) for t in title_pool) if k} - artist_keys
    spans = [(float(a), float(b)) for a, b in music_spans]
    occ = occurrences or {}

    kept, dropped = [], []
    for p in people:
        key = normalize_key(p.name)
        rule = None
        is_host = getattr(p, "role", None) == "host" or key in host_keys
        if not key:
            rule = "empty"
        elif show_tokens and not is_host and _covered_by(key, show_tokens):
            rule = "show_name"
        elif key in title_keys or any(
            similarity(p.name, t) >= _GATE_TITLE_SIM for t in title_pool
        ):
            rule = "track_title"
        else:
            toks = key.split()
            if len(toks) > 1 and len(set(toks)) == 1:
                rule = "echo"
            else:
                hits = occ.get(key) or []
                if hits and all(
                    any(a + inside_margin_s <= h["t"] <= b - inside_margin_s for a, b in spans)
                    for h in hits
                ):
                    rule = "sung"
                elif hits and not any(h["cap"] for h in hits):
                    rule = "lowercase"
        (dropped.append((p, rule)) if rule else kept.append(p))
    return kept, dropped


# --- D4: a person the host names IS one of this recording's acts ------------------
# `recording_people.artist_id` was introduced (migration 20260704130000) as the moderation
# write-path: "the moderator picks a MusicBrainz artist in the anchor popover". That gate was
# right when we could not tell whether the act was even real. It no longer is:
#
#   * the track identity is corroborated — a contested one no longer mints canon (F4);
#   * the canon row carries an MB-verified mbid (RC-3 step 3b);
#   * and the link PUBLISHES NOTHING. `PersonMention` does not carry `artist_id` at all, and
#     the inline anchors that do are editor-only and require an `active` artist. So a machine
#     link is a better PROPOSAL on a row that is already `status='proposed'` — not an
#     unreviewed public claim. That is what separates it from the `artists.name` rewrite,
#     which changed a shared canon row the whole archive reads.
#
# It is the posture `recording_artist_mentions.artist_id` already has: set by the resolver,
# match-only, against active canon, never creating.

_PERSON_ARTIST_SIM = 0.82  # the announcement recognizer's own grounding floor (#3B)

# «и» belongs here: this is a RUSSIAN-language archive and the host says «Това Тэй и Юа»,
# naming both acts. Counting that as one made the credit look bigger than the mention and
# refused a link that is right — the flaw I named when removing this rule from `namefix`
# and then walked into here. A unit check pins it.
# `` on the word-shaped alternatives, or the "and" inside «B-and- of Horses» matches and
# `_acts("Band of Horses")` returns 2. Found by /code-review 2026-09-12; it inflates the
# count this guard compares in THREE passes (D4, SPEC-0002, SPEC-0005), always toward
# refusing a legitimate act. `&` and `+` need no boundary — they are not word characters.
_ACT_SPLIT = re.compile(r"\s*(?:&|\+|\b(?:feat\.?|ft\.?|with|and|и))\s+", re.IGNORECASE)


def _acts(name: str) -> int:
    """How many acts a credit names — «Towa Tei & UA» is two, «Towa Tei» is one.

    Module-level because TWO passes need the same answer: D4's track link and SPEC-0002's
    MusicBrainz link. A person is not the duo he recorded with (ADR-0016 §5), and two copies
    of that rule is how the two drift apart.
    """
    return len([x for x in _ACT_SPLIT.split(name or "") if x.strip()])


def accept_person_mb(said: str, canonical: str, taken: set[str]) -> str | None:
    """The spelling to store for a person MusicBrainz resolved, or None to leave the row alone.

    Pure — the network call and the writes live in the runner. SPEC-0002.

    `taken` is every other person name already on this recording: `recording_people` carries
    `unique (recording_id, name)`, so renaming onto an existing one raises 23505 and 500s the
    job. Two rows resolving to the same artist is a DUPLICATE-person question (E3's), and
    answering it by renaming one of them onto the other is not this pass's call.
    """
    canonical = (canonical or "").strip()
    if not canonical or canonical == (said or "").strip():
        return None
    if _acts(canonical) > _acts(said or ""):
        return None  # the person is one member of a credit, not the credit
    if canonical.casefold() in {t.casefold() for t in taken}:
        return None
    return canonical


def link_people_to_tracks(people, tracks, contested=()):
    """[(person, artist_id, track_artist)] for people who ARE one of this recording's acts.

    Deliberately narrower than the mentions path, because a person row is a stronger claim:

    * only this RECORDING's track artists — the act was played here, so the host talking
      about it is expected; the whole canon is not a candidate pool;
    * only a track whose identity is NOT contested, or a phantom would acquire a biographer;
    * only a track already linked to an ACTIVE canon row — this never creates canon, and a
      row F4 or a moderator rejected must not collect people either. The status is read from
      the embedded `artists(status)`, and a track that does not carry it is refused: the
      alternative is a guard that passes whenever its evidence goes missing, which is exactly
      how `artist_id` came to be absent from the select for a whole commit;
    * exactly ONE canon artist may match, or it is a homonym and nobody is linked;
    * never where the person already has an `artist_id`: a moderator's choice outranks this;
    * never onto a COLLABORATION credit. The first run linked «Тобо Тэй» to the canon row
      «Towa Tei & UA» — the person to the duo, which asserts he is the whole credit and is the
      same collapse ADR-0016 §5 forbids. If the track artist names more acts than the person
      does, the person is one member of it and the link is a moderator's call.
    """
    from app.pipeline.namefix import similarity

    contested = set(contested)
    pool = [
        t for t in tracks
        if t.get("artist") and t.get("artist_id") and str(t.get("id")) not in contested
        and ((t.get("artists") or {}).get("status") == "active")
    ]
    out = []
    for p in people:
        if p.get("artist_id"):
            continue
        hits = {
            t["artist_id"]: t["artist"] for t in pool
            if similarity(p.get("name") or "", t["artist"]) >= _PERSON_ARTIST_SIM
            and _acts(t["artist"]) <= _acts(p.get("name") or "")
        }
        if len(hits) == 1:
            aid, who = next(iter(hits.items()))
            out.append((p, aid, who))
    return out


# --- E3 + A1: one person, one row -----------------------------------------------
# Measured on the two hand-split shows: N175 stored «Ирен Ловач», «Ирэн Ловач» and «Ирен
# Ловач-венгерка» as three people, plus «А.К. Троицкий» beside «Ага Троицкой»; N176 stored
# «Рикардо», «Рикардо Лембо» and «Лэмбо». The machinery for this exists one axis over and
# does not reach: `_keys_match` needs an EQUAL token count and pure inflection, so it sees
# none of these — «ирэн» is not «ирен» after `normalize_key` (it folds ё, not э) and a
# run-on adds a token.
#
# ADR-0016 §5 says people are NEVER auto-merged, and that stands: two DIFFERENT people must
# not be collapsed. What happens here is narrower — one person written several ways is
# recognised as one, and every spelling is kept in `surface_forms`, which is what anchors
# the name in the text. Nothing is deleted and no two distinct names are joined.

_PEOPLE_SKEL_SIM = 0.90   # phonetic floor for "the same name, spelled differently"


def _variant_of(a: str, b: str) -> str | None:
    """Are these two names the SAME name written differently? Returns the rule, or None."""
    from app.pipeline.namefix import similarity

    ka, kb = normalize_key(a), normalize_key(b)
    if not (ka and kb) or ka == kb:
        return "identical" if ka and ka == kb else None
    if _keys_match(ka, kb):
        return "inflection"
    ta, tb = ka.split(), kb.split()
    short, long_ = (ta, tb) if len(ta) < len(tb) else (tb, ta)
    # A run-on ADDS words to the end of a real name («Ирен Ловач» -> «Ирен Ловач венгерка»);
    # a truncation drops them («Рикардо Лембо» -> «Рикардо»). Both leave the shorter name as
    # a token PREFIX of the longer, every token stem-equal. Requiring a prefix rather than a
    # subset is what keeps two people who merely share a surname apart.
    if len(short) >= 1 and len(long_) > len(short) and all(
        _stem_eq(x, y) for x, y in zip(short, long_[: len(short)])
    ):
        return "prefix"
    if similarity(a, b) >= _PEOPLE_SKEL_SIM:
        return "spelling"
    return None


def _authority_fit(name: str, authority) -> float:
    """How well an observed spelling matches something the tracklist or canon vouches for."""
    from app.pipeline.namefix import similarity

    return max((similarity(name, a) for a in (authority or ()) if a), default=0.0)


def canonicalize_people(people, *, host_of=None, occurrences=None, authority=()):
    """Collapse spelling variants of ONE person, and store a host under his canonical name.

    Two rules, both needing an authority or a count — never a guess:

    * **host** — `host_of` maps a candidate's name to the canonical host name the HOSTS
      CANON recognised it as (the caller's trigram match, the same one that decides
      `recording_people.host_id`). The row is then stored under that canonical name with the
      spoken form kept as a surface form. That is defect A1's remainder: the archive held
      «А.К. Троицкий» and «Ага Троицкой» as two people, and «Ага Троицкой» is not a string
      variant of anything — only the canon knows it is him. This is `E1`'s `mention_display`
      applied one axis over.
    * **variant** — the rest cluster by inflection, token-prefix or phonetic spelling. Where
      one name CONTAINS another, `authority` (this recording's track artists and titles)
      chooses between them, because the same relation covers a truncation and a run-on and
      neither length nor counts separates those. Otherwise the variant SAID MOST OFTEN names
      the cluster. Occurrence counts come from the transcript
      (`person_occurrences`), so the winner is the form the host actually used, not the
      longest string or whichever row happened to be first.

    Returns `(people, folded)` where `folded` is `[(loser_name, winner_name, rule)]`. Pure;
    order of the survivors is preserved.
    """
    occ = occurrences or {}

    def _said(p) -> int:
        return len(occ.get(normalize_key(p.name)) or [])

    hosts = host_of or {}
    folded: list[tuple[str, str, str]] = []

    staged = []
    for p in people:
        hit = hosts.get(p.name)
        if hit and normalize_key(hit) != normalize_key(p.name):
            display, forms = mention_display(p.name, list(p.surface_forms or []), hit)
            folded.append((p.name, display, "host"))
            staged.append(p.model_copy(update={"name": display, "surface_forms": forms}))
        else:
            staged.append(p)

    out: list = []
    for p in staged:
        rel = None
        twin = None
        for q in out:
            rel = _variant_of(p.name, q.name)
            if rel:
                twin = q
                break
        if twin is None:
            out.append(p)
            continue
        if rel == "prefix":
            # One relation, two OPPOSITE cases, and neither length nor counts tells them apart:
            #   truncation — «Рикардо» ⊂ «Рикардо Лембо», the LONGER carries the identity;
            #   run-on     — «Ирен Ловач» ⊂ «Ирен Ловач-венгерка», the SHORTER does.
            # Counts pick the wrong one for truncations (the host drops the surname once the
            # act is introduced, so the short form is said more — measured live on N176), and
            # length picks the wrong one for run-ons. So neither decides: the TRACKLIST does.
            # It holds «Ricardo Lemvo» and «Irén Lovász & Teagrass», and each names the right
            # variant. No new string is introduced — an authority only chooses between forms
            # the host actually said.
            best = max((_authority_fit(x.name, authority), i, x) for i, x in ((0, p), (1, twin)))
            if best[0] <= 0.0:
                out.append(p)  # nothing vouches for either; a moderator decides
                continue
            keep = best[2]
            drop = twin if keep is p else p
        else:
            keep, drop = (p, twin) if _said(p) > _said(twin) else (twin, p)
        forms = list(dict.fromkeys(
            [*(keep.surface_forms or [keep.name]), *(drop.surface_forms or [drop.name])]))
        merged = keep.model_copy(update={"surface_forms": forms})
        out[out.index(twin)] = merged
        folded.append((drop.name, keep.name, "variant"))
    return out, folded


# --- F4: a gate on what may become a canonical ARTIST ----------------------------
# A recognized track mints a permanent `artists` row. One bad probe therefore outlives the
# recording that produced it: `kohei-tanaka` on a 2000 Russian radio show (F1, fixed), then
# `jah-levi-the-higher-reasoning` and `fabrizio-pendesini` on N176 — both `active` canon and
# publicly visible through their track.
#
# The counter-example that constrains this, and that killed two earlier attempts: *Impostor
# Orchestra* is a REAL track named by a SINGLE window. "Drop single-window runs" is the rule
# that cost four real tracks on N175 and was reverted. So the count alone decides nothing.
#
# What separates the false rows is ADJACENCY: each abuts its neighbour exactly (one region
# split by an energy dip, with no speech between), and the neighbour is better corroborated.
# Impostor Orchestra is bounded by a DJ break and abuts nothing. That is the discriminator the
# register named, and this applies it at the NARROWEST possible point — canon creation only.
# The track row keeps its name either way, so a wrong call here cannot change what a reader
# sees on the tracklist; it can only decide whether a permanent entity is minted.

_CANON_ABUT_S = 0.5  # spans this close share a boundary; they were one region, split
# On equal evidence, 'longer' has to mean longer — not longer by a rounding error. The
# first draft of this rule called 48.000000000000006 s longer than 48.0 s and contested a
# genuine tie.
_CANON_LEN_MARGIN_S = 1.0


def contested_identities(tracks: list[dict]) -> set[str]:
    """Track ids whose identity is contested by a better-corroborated abutting neighbour.

    `match_windows` is NULL on rows written before it existed. NULL means UNKNOWN, never
    weak: an unknown never loses a comparison, so this gate is inert on old data instead of
    silently rejecting all of it.
    """
    rows = [
        t for t in tracks
        if t.get("artist") and t.get("start_sec") is not None and t.get("end_sec") is not None
    ]
    rows.sort(key=lambda t: float(t["start_sec"]))
    out: set[str] = set()
    for i, t in enumerate(rows):
        # EVERY other row, not just the two index neighbours: `refine_boundaries` rewrites
        # spans after tiling and nothing enforces disjointness, so an overlapping row can sit
        # between two that genuinely share a boundary and hide the contest.
        for j, n in enumerate(rows):
            if j == i:
                continue
            ts, te = float(t["start_sec"]), float(t["end_sec"])
            ns, ne = float(n["start_sec"]), float(n["end_sec"])
            # A signed gap, not min(|a|, |b|): the old form called a span NESTED inside
            # another "abutting" whenever the inner one started near the outer one's edge.
            gap = max(ts, ns) - min(te, ne)
            nested = (ts <= ns and ne <= te) or (ns <= ts and te <= ne)
            touches = not nested and abs(gap) <= _CANON_ABUT_S
            if not touches or normalize_key(t["artist"]) == normalize_key(n["artist"]):
                continue
            mine, theirs = t.get("match_windows"), n.get("match_windows")
            if mine is None or theirs is None:
                continue
            my_len, their_len = te - ts, ne - ns
            # More probes wins. On EQUAL probes the shorter span loses, because that is what
            # the defect looks like: a song's opening seconds fingerprint as another record
            # (confirmed on the owner's own hand-cut block — *Jah levi* at offset 5 s of
            # Girlfrendo's *Homework*, Girlfrendo at 45 s and 85 s), so the phantom holds a
            # fragment and the real song holds the rest.
            #
            # Measured before adopting: across BOTH hand-split shows there are exactly three
            # abutting pairs among 30 tracks, and all three are known false identities
            # (*Sterac* inside Pierre Bastien, *Jah levi* inside Girlfrendo, *Fabrizio
            # Pendesini* inside Appliance). No real song abuts another here, because a DJ
            # break separates songs — and two songs that genuinely run gapless are collapsed
            # into ONE block upstream, so they never arrive as two abutting rows.
            if int(theirs) > int(mine) or (
                int(theirs) == int(mine) and their_len - my_len > _CANON_LEN_MARGIN_S
            ):
                out.add(str(t.get("id")))
    return out


# --- ADR-0035 Phase B: GLiNER people fused over the LLM candidates --------------
# The LLM keeps topics/music (judgment); GLiNER owns person RECALL + the exact
# in-text surface forms (feeding the ADR-0033 inline anchors) + the zero-shot
# "musician" hint (the ADR-0033 Phase 4 MB-match filter). Roles still come from the
# LLM (host/guest need context GLiNER doesn't model), gated by D2b as before.

_NER_PERSON_LABELS = {"person", "musician"}
_NER_MIN_KEY_LEN = 3
# A "name" can't start with a pronoun — kills 'I believe' / 'You know' NER noise
# (EN + RU; the refined text is true-cased so these arrive capitalized mid-cluster).
_NAME_PRONOUNS = {
    "i", "you", "we", "they", "he", "she", "it",
    "я", "ты", "вы", "мы", "они", "он", "она", "оно",
}


def _stem_eq(a: str, b: str) -> bool:
    """Inflection-tolerant token equality: 'купферберга' == 'купферберг' (Slavic case
    tails <=3 chars over a >=3-char stem — mirrors the anchor matcher's tail rule)."""
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= 3 and long_.startswith(short) and len(long_) - len(short) <= 3


def _keys_match(ka: str, kb: str) -> bool:
    """Same person under inflection: equal token count, every token stem-equal."""
    ta, tb = ka.split(), kb.split()
    return len(ta) == len(tb) and all(_stem_eq(x, y) for x, y in zip(ta, tb))


def _cluster_mentions(mentions: list[dict]) -> list[dict]:
    """Group raw NER mentions into same-name-under-inflection clusters. Pure.
    Each cluster: {keys: set[str], forms: Counter, labels: Counter}."""
    clusters: list[dict] = []
    for m in mentions:
        key = normalize_key(m.get("text") or "")
        if len(key) < _NER_MIN_KEY_LEN:
            continue
        hit = next((c for c in clusters if any(_keys_match(k, key) for k in c["keys"])), None)
        if hit is None:
            hit = {"keys": set(), "forms": Counter(), "labels": Counter()}
            clusters.append(hit)
        hit["keys"].add(key)
        hit["forms"][" ".join((m.get("text") or "").split())] += 1
        hit["labels"][m.get("label") or ""] += 1
    return clusters


def fuse_people(mentions: list[dict], llm_people: list[PersonCandidate],
                settings) -> list[PersonCandidate]:
    """Cluster raw NER mentions into people and fuse with the LLM candidates. Pure.

    UNION semantics (production posture: additive, never lossy): every LLM person
    survives; a matching NER cluster enriches it with real surface forms + the
    musician hint; NER-only clusters append as new `mentioned` people. The band label
    plays two roles (smoke 2026-07-04): on an LLM-MATCHED person it means "stage
    name" (Lux Interior, Captain Beefheart read as bands) and still enriches + flags
    musician; a band-dominated NER-ONLY cluster is dropped — a group name is an
    artists-canon concern, not a person (it becomes an ARTIST-MENTION candidate,
    ADR-0036 §2). Ordering: LLM order first (roles already ranked there), then
    NER-only MUSICIAN-FIRST then by mention count (ADR-0036 §3: the cap used to
    silence GLiNER's genuine musician finds), sub-capped by `entity_max_ner_people`
    inside the `entity_max_people` total."""
    clusters = _cluster_mentions(mentions)

    def is_person(c: dict) -> bool:
        person_n = sum(c["labels"][x] for x in _NER_PERSON_LABELS)
        return person_n > 0 and person_n >= c["labels"]["band"]

    max_forms = int(getattr(settings, "ner_max_surface_forms", 8))

    def forms_of(c: dict) -> list[str]:
        return [f for f, _ in c["forms"].most_common(max_forms)]

    out: list[PersonCandidate] = []
    used: set[int] = set()
    # An LLM person matches against EVERY cluster (band label included): the LLM
    # already vouched it's a person, so a band-looking cluster is a stage name — it
    # enriches the forms and flags musician (band = music-act signal).
    for p in llm_people:
        pkey = normalize_key(p.name)
        match = next(
            (i for i, c in enumerate(clusters)
             if i not in used and any(_keys_match(k, pkey) for k in c["keys"])),
            None,
        )
        if match is None:
            out.append(p)
            continue
        used.add(match)
        c = clusters[match]
        out.append(PersonCandidate(
            name=p.name, role=p.role, surface_forms=forms_of(c),
            musician=(c["labels"]["musician"] + c["labels"]["band"]) > 0,
        ))
    def looks_like_name(c: dict) -> bool:
        """NER-only junk gate: the dominant form must be capitalized (the refined text
        is true-cased, so a real name always is — 'you' isn't; eval 2026-07-04), a
        single-token name must be >=4 chars ('Ió'/'Bo' class), and the first token must
        not be a pronoun ('I believe' passed the shape gate on the 2026-07-08 eval)."""
        form = c["forms"].most_common(1)[0][0]
        toks = form.split()
        if toks[0].casefold() in _NAME_PRONOUNS:
            return False
        return form[:1].isupper() and (len(toks) > 1 or len(toks[0]) >= 4)

    # NER-only additions DO apply the band + name-shape filters — without an LLM
    # person behind it, a band-dominated cluster is a group name, not a person.
    max_ner = int(getattr(settings, "entity_max_ner_people", 12))
    ner_only = sorted(
        (c for i, c in enumerate(clusters)
         if i not in used and is_person(c) and looks_like_name(c)),
        key=lambda c: (0 if c["labels"]["musician"] > 0 else 1, -sum(c["forms"].values())),
    )
    for c in ner_only[:max_ner]:
        # Shortest surface form ~ the base (nominative) form in inflecting languages.
        name = min(c["forms"], key=len)
        out.append(PersonCandidate(
            name=name, role="mentioned", surface_forms=forms_of(c),
            musician=c["labels"]["musician"] > 0,
        ))
    return out[: settings.entity_max_people]


def fuse_artist_mentions(
    mentions: list[dict], people: list[PersonCandidate], topics: list[str],
    music: list[MusicCandidate], settings,
) -> list[ArtistMentionCandidate]:
    """Band-dominated NER clusters -> artist-mention candidates (ADR-0036 §2). Pure.

    The complement of `fuse_people`: there a band-dominated NER-only cluster is
    DROPPED (a group name is not a person); here it becomes its own candidate class
    for the artists-canon resolver. Raw GLiNER band labels run ~50% noise on field
    shows, so gating is strict (public visibility is confirmed-only on top):
      * band label must OUTNUMBER person+musician in the cluster;
      * a cluster already claimed by a fused person (name or surface form), a topic,
        or a music-candidate TITLE is skipped — one entity, one class. Music-candidate
        ARTISTS are deliberately NOT excluded: until a moderator accepts the setlist
        proposal the band exists nowhere else (the resolver separately drops mentions
        matching the REAL tracklist);
      * the dominant form must look like a NAME: capitalized, no pronoun lead, no
        digit tokens ('103 1'), a single token >=4 chars and not short all-caps
        call-letters/labels ('SST', 'KDLE', 'IC').
    Name = dominant (modal) form — band names don't inflect like person names, and
    the most frequent spelling is what the host actually says. Ordered by mention
    count (frequent = load-bearing), capped by `entity_max_artist_mentions`."""
    taken = [normalize_key(t) for t in topics] + [normalize_key(m.title) for m in music]
    for p in people:
        taken.append(normalize_key(p.name))
        taken.extend(normalize_key(f) for f in p.surface_forms)
    taken = [k for k in taken if k]

    def is_band(c: dict) -> bool:
        return c["labels"]["band"] > sum(c["labels"][x] for x in _NER_PERSON_LABELS)

    def name_ok(form: str) -> bool:
        toks = form.split()
        if toks[0].casefold() in _NAME_PRONOUNS:
            return False
        if any(any(ch.isdigit() for ch in t) for t in toks):
            return False
        # US radio call letters ("KDLE", "KDLD Santa Monica") — station idents, not bands
        # (the 2026-07-09 field check's recurring junk class on an LA show).
        if re.fullmatch(r"[KW][A-Z]{2,3}", toks[0]):
            return False
        if len(toks) == 1 and len(toks[0]) < 4:
            return False
        # The NAME token must be capitalized (true-cased text): "the Stooges" passes on
        # 'Stooges'; "punk psychos" / "you" fail. A lone article is never a name.
        head = toks[1] if toks[0].casefold() == "the" and len(toks) > 1 else toks[0]
        return head[:1].isupper()

    max_forms = int(getattr(settings, "ner_max_surface_forms", 8))
    # EN possessive spans ("Black Flag's set") would key as a 3-token name and split
    # the cluster — strip the suffix up front (people keep raw forms; bands don't
    # need the possessive as an anchor form: the matcher hits the base prefix).
    cleaned = [
        {**mm, "text": re.sub(r"[’']s$", "", (mm.get("text") or "").strip())}
        for mm in mentions
    ]

    def band_key(form: str) -> str:
        """Fold the optional leading article so "The Clash" and "Clash" are ONE band
        (equal-token-count clustering keeps them apart; a table row per variant is
        noise a moderator has to reject twice)."""
        k = normalize_key(form)
        return k[4:] if k.startswith("the ") and len(k) > 4 else k

    out: dict[str, ArtistMentionCandidate] = {}
    for c in sorted(_cluster_mentions(cleaned), key=lambda c: -sum(c["forms"].values())):
        if not is_band(c):
            continue
        if any(_keys_match(k, t) for k in c["keys"] for t in taken):
            continue
        form = c["forms"].most_common(1)[0][0]
        if not name_ok(form):
            continue
        forms = [f for f, _ in c["forms"].most_common(max_forms)]
        bk = band_key(form)
        prev = out.get(bk)
        if prev is not None:  # article variant of an already-kept band: merge forms
            prev.surface_forms = list(dict.fromkeys(prev.surface_forms + forms))[:max_forms]
            continue
        out[bk] = ArtistMentionCandidate(name=form, surface_forms=forms)
    return list(out.values())[: int(getattr(settings, "entity_max_artist_mentions", 40))]


async def extract_entities(parts: list[str], settings) -> EntityCandidates:
    """Refined article parts -> merged entity candidates (map-reduce).
    Raises on LLM error (caller decides — extraction is additive)."""
    if not parts:
        return EntityCandidates()
    llm = get_llm()
    per_chunk = [
        _parse_chunk(await llm.generate(part, system=_EXTRACT_SYSTEM, format="json",
                                        temperature=0))
        for part in parts
    ]
    merged = merge_candidates(per_chunk, settings)
    people = merged.people
    artist_mentions: list[ArtistMentionCandidate] = []
    # Phase B: GLiNER enriches/extends people; its band-dominated clusters become
    # artist-mention candidates (ADR-0036 §2). Strictly best-effort — a missing model
    # or a broken backend keeps the LLM people (fallback chain, ADR-0035).
    try:
        from app.text.stack import get_entity_tagger

        tagger = get_entity_tagger(settings)
        if tagger is not None:
            mentions = await asyncio.to_thread(tagger.tag_mentions, parts)
            people = fuse_people(mentions, people, settings)
            artist_mentions = fuse_artist_mentions(
                mentions, people, merged.topics, merged.music, settings)
            print(f"ner people: {tagger.name} fused {len(mentions)} mentions "
                  f"-> {len(people)} people + {len(artist_mentions)} artist mentions")
    except Exception as exc:  # noqa: BLE001 — degrade to LLM people, never fail
        # Type name only — the raw message can carry absolute paths (the _safe_error
        # rationale; importing runner's helper here would be circular).
        print(f"ner people skipped ({type(exc).__name__}) — keeping LLM people")
    # D2b: drop fabricated hosts (no self-ID cue near the name) — demote them to `mentioned`.
    return EntityCandidates(
        people=gate_host_self_id(people, "\n".join(parts)),
        topics=merged.topics,
        music=merged.music,
        artist_mentions=artist_mentions,
    )


def mention_display(
    spoken: str, surface_forms: list[str] | None, canon_name: str | None
) -> tuple[str, list[str]]:
    """The name an artist mention is STORED under, and the forms that anchor it in the text.

    Defect E1. `recording_artist_mentions` kept the name exactly as the ASR heard it while the
    row already carried a canonical `artist_id` — so REC-0f9d2aa6 published «The Frank and
    Walter» linked to *The Frank & Walters* (trigram 0.696), and «D-Line» linked to *Deee‐Lite*
    with the real MusicBrainz id `83d401e8-…`. The linker was right and the label was wrong, in
    public, with an mbid behind it making it look authoritative.

    The rule: if a link is good enough to attach the artist and its mbid to the public graph,
    it is good enough to carry the artist's name — letting the two disagree IS the defect. The
    spoken form is never lost: it stays in `surface_forms`, which is what anchors the mention
    to the words on the page, so a reader still sees what the host actually said.

    Pure. `canon_name` is None when nothing was linked, and then nothing changes.
    """
    forms = list(surface_forms or [])
    if spoken and spoken not in forms:
        forms.append(spoken)
    if not canon_name or not canon_name.strip():
        return spoken, forms or [spoken]
    return canon_name.strip(), forms or [spoken]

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

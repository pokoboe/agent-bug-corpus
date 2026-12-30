"""ADR-0040: recover canonical names that ASR garbled in the transcript.

A Russian host announcing an English act produces phonetic Cyrillic — "Пичес",
"Фадерфакер", "Томстаун Бэйби" — while the very same recording carries the canonical
truth in its `tracks` row (Shazam + MusicBrainz: *Peaches — Tombstone, Baby*, album
*Fatherfucker*). Before this module nothing bridged the two: the resolver matched
strings, and Cyrillic never equals Latin.

Matching is dependency-free (a transliteration table + `difflib`), which keeps the
worker lean, and runs on a **phonetic skeleton** — both sides are reduced to the
spellings that survive an ASR round-trip (th→t, ph→f, ck→k, doubles collapsed, vowels
folded). Measured on the real garbled forms: true pairs score 0.90–1.00, unrelated
names ≤ 0.67, so `MIN_SCORE = 0.80` sits in a wide gap.

Two candidate sources, in order of strength:
  A. the recording's OWN tracklist near the mention (±`WINDOW_S`) — artist / title /
     album of a recognized track. Tiny candidate set, strongest evidence.
  B. the artists canon (Latin, MusicBrainz-backed) for names with no track nearby.

Output is a list of PROPOSALS. Nothing is auto-applied: the caller persists them as
`reading_overrides(status='proposed')` for one-click human confirmation.
"""

import difflib
import re
from dataclasses import dataclass, field

MIN_SCORE = 0.80          # empirical gap: true >= 0.90, false <= 0.67
WINDOW_S = 180.0          # a name this close to a track is probably about that track
# Source B searches the WHOLE canon, so a short fragment finds a lookalike by chance
# (measured on REC-0496f4db: "Лори"->Lou Reed 0.89, "Верде"->Weirdos 0.91 — both wrong,
# both single words). Every correct canon match there was two words and scored >= 0.94,
# so B demands both. Source A keeps the loose bar: its candidate pool is one track.
CANON_MIN_SCORE = 0.92
CANON_MIN_WORDS = 2
_MIN_SKEL = 4             # ignore tokens too short to be distinctive
# Russian one-letter prepositions/conjunctions glued to a name candidate ("Уму Сангаре с")
# — replacing them away would eat a word of the sentence.
_STOP_EDGE = {"с", "в", "к", "о", "у", "и", "а", "я", "б", "ж"}

_RU_LATIN = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh",
    "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o",
    "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ф": "f", "х": "h", "ц": "ts",
    "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "u",
    "я": "a",
}

# Applied in order — collapses the spelling variants an ASR round-trip cannot preserve.
_SKELETON_RULES = [
    (r"[^a-z0-9]", ""), (r"ph", "f"), (r"th", "t"), (r"ck", "k"), (r"ch", "c"),
    (r"sh", "s"), (r"kh", "h"), (r"qu", "kv"), (r"[ck]", "k"), (r"w", "v"),
    (r"[yj]", "i"), (r"z", "s"), (r"(.)\1+", r"\1"),
    (r"ea|ee|ie|ei", "i"), (r"ou|oo", "u"), (r"[aeiou]+", "a"),
]

_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")
# A name candidate: 1-3 words, at least one capitalised, or anything inside « » / " ".
_QUOTED = re.compile(r"[«\"]([^»\"]{2,60})[»\"]")
_WORD = re.compile(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9'’\-]*")


def transliterate(text: str) -> str:
    """Cyrillic -> Latin, lowercase. Latin passes through unchanged."""
    return "".join(_RU_LATIN.get(ch, ch) for ch in (text or "").lower())


def skeleton(text: str) -> str:
    """The phonetic skeleton both an ASR transcription and a canonical name reduce to."""
    out = transliterate(text)
    for pattern, repl in _SKELETON_RULES:
        out = re.sub(pattern, repl, out)
    return out


def similarity(a: str, b: str) -> float:
    """[0,1] similarity of two names, compared as phonetic skeletons."""
    sa, sb = skeleton(a), skeleton(b)
    if len(sa) < _MIN_SKEL or len(sb) < _MIN_SKEL:
        return 0.0
    return difflib.SequenceMatcher(None, sa, sb).ratio()


@dataclass
class NameFix:
    """One proposed replacement inside a block's text."""

    original: str
    canonical: str
    score: float
    source: str  # "track" (A) | "canon" (B)


@dataclass
class BlockProposal:
    """A block whose text the pipeline proposes to correct (never auto-applied)."""

    start_sec: float
    end_sec: float
    text: str
    fixes: list[NameFix] = field(default_factory=list)


def _inflection_only(a: str, b: str) -> bool:
    """Do these two differ ONLY in a short tail — the same word in another case?

    «Иллюзия»/«Иллюзии» share six of seven characters and differ in the ending: a grammar
    edit. «Абарона»/«оборона» differ from the first character: a misspelling this pass exists
    to repair. No lexicon and no dependency — the shape of the difference is the signal.
    """
    a, b = (a or "").strip().casefold(), (b or "").strip().casefold()
    if not a or not b or a == b:
        return False
    common = 0
    for x, y in zip(a, b):
        if x != y:
            break
        common += 1
    return common >= 3 and common >= max(len(a), len(b)) - 2


# Russian ADJECTIVE endings. A one-word candidate carrying one is a description, not a name:
# «Скандальный» matched "Scarnella" at 0.82 and would have put a band's name where the host
# used an ordinary adjective. Measured against all 40 live proposals, no correct one ends this
# way — «Ворм», «Молоко», «Вафир», «Кусто», «Карла», «Лувиас» and the rest are all safe.
_ADJ_TAILS = ("ый", "ий", "ой", "ая", "яя", "ое", "ее", "ые", "ие", "ым", "им", "ого", "его")

# A candidate and its canonical with DIFFERENT word counts is a weaker claim than a
# like-for-like one, so it needs more than the base floor. Measured: «Нилса» -> "Nilo Azul"
# (1 word -> 2) scored 0.83 and is wrong; «Элвиса» -> "El Vez" (also 1 -> 2) scored 0.91 and is
# right; every 2->2 pair below the base floor («Шейка Ремити» 0.80, «Мюзик Параллойдер» 0.81)
# is right. Raising MIN_SCORE itself would have cost 3 correct proposals to remove 2 wrong.
CROSS_WIDTH_MIN_SCORE = 0.85
# Two further gates were written for the live failures and then REMOVED: this floor already
# refuses both, and an unreachable guard is worse than none (this repo shipped two such in the
# same week).
#   * the collaboration collapse («Тобо Тэй» -> "Towa Tei & UA", the ADR-0016 §5 rule D4
#     applies) scores 0.83 across 2 words vs 4 — the floor takes it. Worse, the act count it
#     used is English-only, so «Това Тэй и Юа» -> "Towa Tei & UA" (1.00, 4 words vs 4) would
#     have been REFUSED although it is right: the Russian «и» is not a separator there.
#   * a leading ordinary word («Альбом Savage Night» -> "Savage Night") cannot reach the floor
#     either — a lead word dilutes the score: «Альбом Scarnella» vs "Scarnella" is 0.76,
#     «Песня Moloko» vs "Moloko" is 0.71. The width mismatch is the same signal, measured.


def _adjectival(phrase: str) -> bool:
    w = (phrase or "").strip().casefold()
    return " " not in w and any(w.endswith(t) for t in _ADJ_TAILS)


def _same_name(a: str, b: str) -> bool:
    """Are these two surfaces the SAME name said twice, in different cases?

    «Пьер Бастиен» / «Пьера Бастиена» is one man mentioned twice and both mentions must be
    corrected. «Элвиса» / «Эльвез» is the artist AND the man he imitates, and only one of them
    is the artist. Score cannot tell them apart — the first pair differs by 0.005, which is
    noise, while the second differs by 0.09, which is not a threshold anyone should have to
    pick. Word shape can.
    """
    aw, bw = (a or "").split(), (b or "").split()
    if not aw or len(aw) != len(bw):
        return False
    return all(x.casefold() == y.casefold() or _inflection_only(x, y)
               for x, y in zip(aw, bw))


def _inflection_match(phrase: str, canonical: str) -> bool:
    """Is `canonical` just `phrase`'s own tail words in another case?

    Word-level, because the candidate generator hands whole capitalised RUNS: the property
    test caught «Песня Иллюзия» -> «Иллюзии» straight through a character-level check — the
    difference is not a tail, so the check allowed a replacement that DELETES the word
    «Песня». That is the «Пичес и её» family this pass already carries scars from.
    """
    pw, cw = (phrase or "").split(), (canonical or "").split()
    if not cw or len(cw) > len(pw):
        return False
    inflected = False
    for said, canon in zip(pw[-len(cw):], cw):
        if said.casefold() == canon.casefold():
            continue
        if _inflection_only(said, canon):
            inflected = True
            continue
        return False
    return inflected


def _candidates(text: str) -> list[str]:
    """Name-shaped Cyrillic spans of a block: quoted strings and capitalised 1-3 word
    runs. Lowercase prose is skipped — a common word must never be 'corrected'."""
    out: list[str] = []
    for m in _QUOTED.finditer(text or ""):
        phrase = m.group(1).strip()
        if _CYRILLIC.search(phrase):
            out.append(phrase)
    words = [(m.group(0), m.start(), m.end()) for m in _WORD.finditer(text or "")]
    for i, (w, _s, _e) in enumerate(words):
        if not (w[:1].isupper() and _CYRILLIC.search(w)):
            continue
        for n in (1, 2, 3):
            if i + n > len(words):
                break
            parts = [x[0] for x in words[i:i + n]]
            # EVERY token of a multi-word run must be capitalised — the run is a NAME, not a
            # window of prose. Without this, "Пичес и её" scored 0.909 against "Peaches" and,
            # being longer, beat the bare "Пичес"; the replacement then deleted the real words
            # ("Пичес и её новый альбом" -> "Peaches новый альбом") and an editor, shown a
            # plausible-looking `Пичес и её → Peaches` diff, published the mangled sentence.
            if any(not w[:1].isupper() for w in parts[1:]):
                break
            # never let a glued one-letter preposition into the replaced span
            while parts and parts[-1].lower() in _STOP_EDGE:
                parts.pop()
            phrase = " ".join(parts)
            if len(parts) == n and _CYRILLIC.search(phrase):
                out.append(phrase)
    # longest first: prefer "Томстаун Бэйби" over "Томстаун"
    return sorted(dict.fromkeys(out), key=len, reverse=True)


def _skel_pool(pool: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
    """Pre-reduce a (canonical, source) pool to (skeleton, canonical, source).

    `similarity()` rebuilds BOTH skeletons (13 regex passes each) on every comparison, so
    canon matching was O(candidates x canon) skeleton builds: 50 blocks against a 1000-name
    canon did not finish in 120 s, inside a synchronous `to_thread` in ENTITY_RESOLUTION.
    The canon side is constant per call — reduce it once."""
    out = []
    for canonical, source in pool:
        if not canonical or not canonical.strip():
            continue
        sk = skeleton(canonical)
        if len(sk) >= _MIN_SKEL:
            out.append((sk, canonical, source))
    return out


def _best(phrase: str, pool: list[tuple[str, str, str]], floor: float,
          phrase_sk: str | None = None) -> tuple[str, float, str] | None:
    """Best (canonical, score, source) for `phrase` among pre-skeletonized pool entries."""
    sk = skeleton(phrase) if phrase_sk is None else phrase_sk
    if len(sk) < _MIN_SKEL:
        return None
    best: tuple[str, float, str] | None = None
    n = len(sk)
    for canonical_sk, canonical, source in pool:
        # Exact length prefilter: SequenceMatcher.ratio() cannot exceed 2*min/(la+lb), so a pair
        # whose lengths are too far apart can be skipped WITHOUT changing any result. This is
        # what keeps a name-dense block off the O(candidates x canon) cliff.
        m = len(canonical_sk)
        if 2 * min(n, m) < floor * (n + m):
            continue
        score = difflib.SequenceMatcher(None, sk, canonical_sk).ratio()
        if score >= floor and (best is None or score > best[1]):
            best = (canonical, score, source)
    return best


def propose_name_fixes(
    blocks: list[dict],
    tracks: list[dict],
    canon_names: list[str] | None = None,
    *,
    window_s: float = WINDOW_S,
    min_score: float = MIN_SCORE,
    canon_min_score: float = CANON_MIN_SCORE,
) -> list[BlockProposal]:
    """Proposals for speech blocks whose text garbled a name we can prove.

    `blocks`  — reading blocks [{t, end, kind, text, segment_type}].
    `tracks`  — [{start_sec, end_sec, artist, title, album}] (recognized rows only are
                useful; unrecognized ones contribute nothing).
    `canon_names` — Latin artist names from the canon (source B).
    Pure: no I/O, no LLM. Host speech only — lyrics are not announcements.
    """
    canon_pool = _skel_pool([(n, "canon") for n in (canon_names or []) if n])
    proposals: list[BlockProposal] = []

    for b in blocks or []:
        if b.get("kind") != "speech" or b.get("segment_type") not in (None, "host_speech"):
            continue
        text = b.get("text") or ""
        if not _CYRILLIC.search(text):
            continue
        bs, be = float(b.get("t") or 0.0), float(b.get("end") or 0.0)

        # A: strings of tracks near this block — the strongest evidence.
        near: list[tuple[str, str]] = []
        for t in tracks or []:
            ts = float(t.get("start_sec") or 0.0)
            te = float(t.get("end_sec") or ts)
            if not (ts - window_s <= be and bs <= te + window_s):
                continue
            # A2 gate 1 — a LOCAL act. When a track's own title or album is in the speech's
            # script, the Latin `artist` on that row is Shazam's romanization, not a canonical
            # name: «Зоопарк» is both what the host said and what the band is called, and
            # offering "Zoopark" would rewrite a Russian name into a foreign one.
            # Only the ARTIST field is dropped. Skipping the whole ROW (the first version of
            # this gate) cost a foreign act every recovery whenever Shazam happened to return a
            # Cyrillic album for it — «Пьер Бастиен» AND «Элож Дю Пикёп» both silently lost.
            keys = ("artist", "title", "album")
            if _CYRILLIC.search(t.get("title") or "") or _CYRILLIC.search(t.get("album") or ""):
                keys = ("title", "album")
            near += [(t.get(k) or "", "track") for k in keys]
        near = _skel_pool([(v, kind) for v, kind in near if v])

        # Pass 1 DECIDES, pass 2 writes — because a later decision can invalidate an earlier
        # one, and the text must not already carry it.
        seen = text
        hits: list[tuple[str, str, float, str]] = []
        for phrase in _candidates(text):
            if phrase not in seen:  # already consumed as part of a longer span
                continue
            phrase_sk = skeleton(phrase)
            hit = _best(phrase, near, min_score, phrase_sk)
            if hit is None and len(phrase.split()) >= CANON_MIN_WORDS:
                hit = _best(phrase, canon_pool, canon_min_score, phrase_sk)
            if hit is None:
                continue
            canonical, score, source = hit
            if phrase == canonical:
                continue  # already canonical
            # A2 gate 2 — «Иллюзия» -> «Иллюзии» is not a name recovery. The ASR text is
            # correct Russian and the target is the same word in another case, matched off an
            # album's nominative; applying it breaks the sentence the name sits in. Banning
            # every same-script target (the first version) was far too broad: it also
            # foreclosed «Гражданская Абарона» -> «Гражданская оборона», which is the larger
            # half of the name-garbling population on a RUSSIAN archive and is A1's own family.
            # So the test is the shape of the difference, not the script.
            if _inflection_match(phrase, canonical):
                continue
            if _adjectival(phrase):
                continue
            if (len(phrase.split()) != len(canonical.split())
                    and score < CROSS_WIDTH_MIN_SCORE and source == "track"):
                continue
            seen = seen.replace(phrase, " ")
            hits.append((phrase, canonical, score, source))

        # Two DIFFERENT surfaces in one block resolving to the SAME canonical is the shape of
        # «который изображает Элвиса» + «которого зовут Эльвез» -> "…изображает El Vez… зовут
        # El Vez El Vez": the host named the artist AND the man he imitates, and only the
        # better match is the artist. Keep the maximum-scoring surfaces; an equal-scoring pair
        # («Пьер Бастиен» / «Пьера Бастиена», both 0.95) is a real repetition and both stay.
        best: dict[str, float] = {}
        for _p, canon, sc, _s in hits:
            best[canon] = max(best.get(canon, 0.0), sc)
        top = {c: [p for p, cc, sc, _s in hits if cc == c and sc >= best[c] - 1e-9]
               for c in best}

        new_text, fixes = text, []
        for phrase, canonical, score, source in hits:
            if (score < best[canonical] - 1e-9
                    and not any(_same_name(phrase, w) for w in top[canonical])):
                continue
            # Word-bounded: a bare `str.replace` also rewrote the name INSIDE a longer word
            # ("Пичесленд" -> "Peachesленд").
            new_text = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)",
                              lambda _m, v=canonical: v, new_text)
            fixes.append(NameFix(phrase, canonical, round(score, 3), source))

        if fixes:
            proposals.append(BlockProposal(bs, be, new_text, fixes))
    return proposals

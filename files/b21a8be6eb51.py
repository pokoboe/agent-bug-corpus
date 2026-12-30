"""Drop Whisper's subtitle-credit hallucinations from ASR output (pure, no I/O).

Whisper was trained on subtitle corpora, so over MUSIC or near-silence it reliably emits
the credit lines those corpora end with — "Субтитры сделал DimaTorzok", "Продолжение
следует...", "Subtitles by the Amara.org community". They are not transcription errors of
something the host said; nothing was said at all.

Numeric gates cannot catch them. Measured on the archive (REC-0bfb5676 + REC-f9cae424,
9 occurrences): confidence runs 0.74-0.94 and `no_speech_prob` as low as 0.02 — i.e. the
model is *confident*, because it is reciting boilerplate it knows well. The phrase itself
is the only reliable signal.

Two harms, both observed on REC-0bfb5676's opening:
  * the garbage is rendered to readers ("0:15 Субтитры сделал.");
  * worse, a fragment landing a few seconds before real speech is MERGED into the same
    reading block (same speaker, gap under `reading_block_gap_s`), so the show's first
    visible paragraph opened mid-sentence with "Dimatorzok новейшие трэшовые королевы".
Dropping the segments before block building fixes both at once.

Conservative by construction: a pattern must match the segment in FULL (after stripping
punctuation), so a host who really says "продолжение следует" inside a sentence is never
touched — only a segment that is nothing but the boilerplate.
"""

import re

# Each pattern is matched against the WHOLE normalized segment (implicit ^...$ via
# fullmatch), never as a substring.
_PATTERNS = [
    # --- Russian: the dominant family in this archive -----------------------------
    # The attribution VERB is required for the multi-token form, and the trailing name is
    # bounded. A bare `.*` tail turned `fullmatch` into a PREFIX match, so any real sentence
    # merely STARTING with these words was deleted from the record — measured false positives:
    # "Субтитры к фильму мы обсуждали вчера вечером", "Субтитры сделал не режиссёр, а его
    # помощник, и это важно", "Transcription by the studio was excellent tonight folks".
    r"субтитры",
    r"субтитры\s+(?:сделал|делал|создавал|подготовил|правил|и\s+перевод)(?:\s+\S+){0,3}",
    r"(?:редактор|корректор|автор)\s+субтитров(?:\s+\S+){0,3}",
    r"dima\s*torzok",
    r"продолжение\s+следует",
    r"спасибо\s+за\s+(?:просмотр|внимание)",
    # No trailing wildcard on these: a real sentence can legitimately BEGIN with them
    # ("Thanks for watching the show tonight, we have three more records to play" — caught
    # as a false positive by this suite before the wildcard came off). Bare phrase only.
    r"подписывайтесь\s+на\s+канал",
    # --- English -------------------------------------------------------------------
    r"subtitles?\s+(?:by|created\s+by|provided\s+by)(?:\s+\S+){0,4}",
    # `_STRIP` removes the dot BEFORE matching, so a pattern spelling `amara\.org` could never
    # fire (verified). Match what normalization actually produces: "amara org".
    r"(?:sub(?:title)?s?|captions?)\s+by\s+the\s+amara\s+org\s+community",
    r"thanks?\s+(?:you\s+)?for\s+watching",
    r"transcription\s+by(?:\s+\S+){0,3}",
    # --- Spanish (the third cue language the insert lexicons already cover) --------
    r"subt[ií]tulos\s+(?:por|realizados\s+por|creados\s+por)(?:\s+\S+){0,4}",
    r"subt[ií]tulos\s+realizados\s+por\s+la\s+comunidad\s+de\s+amara\s+org",
]

# Prefix stripping (the `tooling/drop_hallucinations.py` retro cleaner) needs a STRICTER set.
# The whole-segment set above deliberately contains bare forms ("субтитры" alone) and an open
# name tail — safe when the WHOLE segment must match, ruinous as a prefix rule: it ate the real
# words after the credit ("Субтитры сделал DimaTorzok новейшие трэшовые королевы" -> "королевы")
# and the first word of any sentence merely starting with "Субтитры". Here the attribution name
# must be the one this archive actually produces, so a prefix strip removes the credit and
# nothing else.
_HEAD_PATTERNS = [
    r"субтитры\s+(?:сделал|делал|создавал|подготовил|правил|и\s+перевод)(?:\s+dima\s*torzok)?",
    r"(?:редактор|корректор|автор)\s+субтитров(?:\s+dima\s*torzok)?",
    r"dima\s*torzok",
    r"продолжение\s+следует",
    r"спасибо\s+за\s+(?:просмотр|внимание)",
    r"подписывайтесь\s+на\s+канал",
    r"subtitles?\s+(?:by|created\s+by|provided\s+by)(?:\s+the)?(?:\s+amara\s+org)?(?:\s+community)?",
    r"(?:sub(?:title)?s?|captions?)\s+by\s+the\s+amara\s+org\s+community",
    r"thanks?\s+(?:you\s+)?for\s+watching",
    r"subt[ií]tulos\s+realizados\s+por\s+la\s+comunidad\s+de\s+amara\s+org",
]

_RE = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)
_HEAD_RE = re.compile("|".join(f"(?:{p})" for p in _HEAD_PATTERNS), re.IGNORECASE)
# Strip punctuation/ellipses so "Продолжение следует..." matches "продолжение следует".
_STRIP = re.compile(r"[^\w\s]|_", re.UNICODE)


def _is_degenerate_loop(norm: str) -> bool:
    """The SAME single character repeated, and nothing else — a confident decoder loop.

    REC-0f9d2aa6 (a Spanish tango show): over music Whisper emitted "¡X! ¡X! ¡X! ¡X! ¡X! ¡X!"
    at confidence 0.72, the same family as the subtitle credits — a loop on nothing. Kept as
    code rather than a pattern for two reasons: it needs a BACKREFERENCE (the token must be
    the same one), and inside `_RE`'s joined alternation a `` would address the combined
    regex's group numbering, which any later pattern could silently shift.

    Deliberately narrow — single characters only. A repeated 2+ character token stays, because
    "no, no, no" and «нет, нет» are real speech."""
    toks = norm.split()
    return len(toks) >= 2 and len(toks[0]) == 1 and all(t == toks[0] for t in toks)


# A LETTER held for four or more characters. Digits are excluded on purpose: 1000000 is a
# number a host reads out, not a decoder stuck on a vowel, and counting it deleted the
# whole of «Звоните 1000000 или 2000000». No Russian or English word holds a letter that
# long; a decoder stuck over music does it constantly.
_STRETCHED = re.compile(r"([^\W\d_])\1{3,}")


def _is_stretched_run(norm: str) -> bool:
    """A segment made of held-out letters rather than words — defect B2.

    REC-0f9d2aa6 published «Де тууууу кааааааааааааааааааааааа.» as host speech over a song.
    `_is_degenerate_loop` could not catch it: that rule wants the same one-character TOKEN
    repeated, and here the repetition is inside the tokens.

    Deliberately conservative, because this deletes a segment outright. A single stretched
    token only counts when it is essentially the whole segment, so an interjection inside real
    speech survives — «Ураааа, мы победили» keeps all three of its words.
    """
    toks = norm.split()
    if not toks:
        return False
    stretched = sum(1 for t in toks if _STRETCHED.search(t))
    if stretched == 1:
        return len(toks) <= 2
    # Two held-out letters are not enough on their own. «Ааааа, мммм, понятно, мы победили»
    # has five tokens and two stretched ones, and the first version of this rule deleted the
    # whole line — «мы победили» with it. Dropping a segment is destructive, so the bar is
    # what the segment mostly IS, not what it merely contains.
    return stretched >= 2 and stretched * 2 >= len(toks)


def is_hallucination(text: str) -> bool:
    """True when the segment is NOTHING BUT known Whisper boilerplate, or a decoder loop."""
    norm = _STRIP.sub(" ", (text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    if not norm:
        return False
    return bool(_RE.fullmatch(norm)) or _is_degenerate_loop(norm) or _is_stretched_run(norm)


def _normalize(text: str) -> str:
    norm = _STRIP.sub(" ", (text or "").lower())
    return re.sub(r"\s+", " ", norm).strip()


def strip_leading_boilerplate(text: str) -> str:
    """Remove a credit line GLUED to the front of real speech, keeping the speech.

    Used by the retro cleaner on blocks the refine pass already dissolved punctuation in
    ("Продолжение следует вообще критиковать существующую ситуацию"). Matches only
    `_HEAD_PATTERNS` (see why above), takes the longest matching word-prefix, and never
    empties the text — if nothing real would survive, the caller keeps the original and the
    whole-segment filter decides."""
    words = (text or "").split()
    while words:
        cut = 0
        for k in range(min(6, len(words)), 0, -1):
            probe = _normalize(" ".join(words[:k]))
            if probe and _HEAD_RE.fullmatch(probe):
                cut = k
                break
        if not cut or cut == len(words):
            break
        del words[:cut]
    out = " ".join(words).strip()
    return out if out else (text or "").strip()


def drop_hallucinations(segments: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split `segments` (ASR dicts carrying `text`) into (kept, dropped). Pure."""
    kept, dropped = [], []
    for seg in segments:
        (dropped if is_hallucination(seg.get("text") or "") else kept).append(seg)
    return kept, dropped

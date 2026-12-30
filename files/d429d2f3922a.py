"""Property-based checks for the PURE text functions of the pipeline (hypothesis).

Why this suite exists — the 2026-09-03 review found seven defects that all had the same
shape: the code was verified on the ONE example that motivated it and never tried on a
neighbouring input. Example-based unit tests cannot catch that class, because the author
writes the test from the same assumption that produced the bug: every suite in this repo was
GREEN while a regex that deleted real speech ran in production.

So these tests assert INVARIANTS over generated input instead of remembered examples:

  * a filter may only remove what it recognises — never the words around it;
  * a substitution may only change the span it matched — never the text around it;
  * moving text between blocks may not lose words.

A property that cannot fail is decoration, so each one here was RUN against the pre-fix
module loaded out of git history (`git show <commit>:worker/app/pipeline/<mod>.py`) and had
to fail there. That exercise immediately paid for itself: two of the three first drafts
passed against the buggy code — the namefix generator produced only content words, and the
fold generator was checked against an already-half-fixed revision — and both had to be
strengthened. When you add a property here, do the same: prove it red before trusting it
green.

Generated cases are cheap, so this runs in preflight next to the example suites — it does
not replace them: examples pin the intent, properties pin the edges.

  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_text_properties.py
"""

import os
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _repo_contract import parse_select  # noqa: E402
from app.pipeline.entities import (
    canonicalize_people,
    gate_people,
    normalize_key,
    person_occurrences,
)
from app.pipeline.hallucinations import is_hallucination, strip_leading_boilerplate
from app.pipeline.mbid import _fold_act, _same_act
from app.pipeline.namefix import _inflection_only, propose_name_fixes
from app.pipeline.reading import _fold_dangling_articles
from app.pipeline.romanize import apply_map
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

FAILURES: list[str] = []
CHECKS = 0

# Deterministic, no example database, no deadline (import-time model loads elsewhere can
# make the first call slow on a cold venv).
#
# `derandomize` is the half that was MISSING while this comment claimed determinism: without
# it hypothesis reseeds every run, so a property with a hole passes locally and goes red in
# preflight on a different seed — which is exactly what happened on 2026-09-04 and what let
# me commit on a red gate. A gate that fails at random is not a gate; a property that only
# sometimes runs its failing case teaches nothing. Fixed seed, so a red here is reproducible
# and a green here means something.
PROFILE = settings(
    max_examples=200, deadline=None, database=None, derandomize=True,
    suppress_health_check=[HealthCheck.too_slow],
)


def prop(name: str):
    """Run one @given-decorated property, recording pass/fail instead of raising."""
    def wrap(fn):
        global CHECKS
        CHECKS += 1
        try:
            fn()
            print(f"  ok: {name}")
        except Exception as exc:  # noqa: BLE001 — the report IS the output
            first = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            FAILURES.append(f"{name}: {first}")
            print(f"  FAIL: {name}\n        {first}")
        return fn
    return wrap


# Ordinary words: Latin/Cyrillic letters only, so a generated word can never accidentally
# spell punctuation or a pattern token.
_ru = st.text(alphabet="абвгдежзиклмнопрстуфхцчшыэюя", min_size=3, max_size=9)
_en = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=3, max_size=9)
_words = st.lists(st.one_of(_ru, _en), min_size=6, max_size=20)

# The BACKREFERENCE is the whole point, and this line has been wrong since it was written:
# a heredoc turned the `\1` into a literal 0x01 byte, so the pattern demanded a
# control character and matched NOTHING. The filter below therefore filtered nothing and the
# property stayed as flaky as before — a0073dd claimed it was fixed and it was not. Digits
# are excluded for the same reason as in `hallucinations._STRETCHED`.
_STRETCH_ANY = re.compile(r"([^\W\d_])\1{3,}")

# The pattern above has been mangled by a heredoc twice in this repo's history (the `1` became
# a literal 0x01 byte and the pattern matched nothing, so the filter that uses it filtered
# nothing). Assert its BEHAVIOUR at import, not its spelling.
assert _STRETCH_ANY.search("кааааа") and not _STRETCH_ANY.search("мама"), (
    "_STRETCH_ANY lost its backreference: " + repr(_STRETCH_ANY.pattern))
assert not _STRETCH_ANY.search("1000000"), "digits must not count as a held-out letter"

# Real prose also contains SHORT function words, and that is what made the namefix window
# defect reachable: «Пичес и её» kept a skeleton close enough to "Peaches" to outscore the
# bare name. A generator of content words only would never produce the failing shape — and
# a property that cannot fail is worth nothing (checked: with content words alone this
# property passes against the buggy code).
_func = st.sampled_from(["и", "её", "в", "на", "с", "у", "он", "от", "не", "их"])
_prose = st.lists(st.one_of(_ru, _en, _func, _func), min_size=6, max_size=20)

# The credit lines the filter is meant to remove (the whole point is that these, and ONLY
# these, disappear).
_BOILERPLATE = [
    "Субтитры сделал DimaTorzok",
    "Продолжение следует",
    "Subtitles by the Amara.org community",
    "Thanks for watching",
]


# --------------------------------------------------------------------------------------
# hallucinations.py — a filter may only remove what it recognises
# --------------------------------------------------------------------------------------
@prop("is_hallucination: boilerplate + >=6 real words is NOT a hallucination")
@PROFILE
@given(head=st.sampled_from(_BOILERPLATE), tail=_words)
def _p_filter_keeps_real_speech(head, tail):
    # THE production defect: patterns ended in `.*`, so `fullmatch` matched any PREFIX and a
    # host sentence merely opening with these words was deleted from the record for good.
    text = f"{head} {' '.join(tail)}"
    assert not is_hallucination(text), f"deleted real speech: {text!r}"


@prop("is_hallucination: a sentence of ordinary words is never a hallucination")
@PROFILE
@given(words=_words)
def _p_filter_ignores_prose(words):
    assert not is_hallucination(" ".join(words))


@prop("is_hallucination: two or more held-out letter runs are always dropped (B2)")
@PROFILE
@given(letters=st.lists(st.sampled_from("аеиоуыкмнтсл"), min_size=2, max_size=5),
       reps=st.lists(st.integers(min_value=4, max_value=20), min_size=2, max_size=5))
def _p_stretched_runs_are_dropped(letters, reps):
    # B2: «Де тууууу кааааааааааааааааааааааа.» was published as HOST SPEECH over a song.
    # `_is_degenerate_loop` wants the same one-character TOKEN repeated; this repetition
    # lives INSIDE the tokens, so it walked through. No Russian word holds a letter for
    # four characters, so any two such tokens together are decoder output, not speech.
    n = min(len(letters), len(reps))
    toks = [letters[i] * reps[i] for i in range(n)]
    if len(toks) < 2:
        return
    assert is_hallucination(" ".join(toks)), f"kept a stretched run: {toks!r}"


@prop("is_hallucination: one interjection inside real speech is never dropped (B2 safety)")
@PROFILE
@given(words=_words, letter=st.sampled_from("аоуеи"),
       rep=st.integers(min_value=4, max_value=12),
       pos=st.integers(min_value=0, max_value=20))
def _p_one_interjection_survives(words, letter, rep, pos):
    # The other half of the rule, and the one that keeps it honest: dropping a segment is
    # destructive, so a held-out vowel among real words must NOT take the sentence with it.
    #
    # The generator can itself emit a word holding a letter four times, and then the
    # sentence legitimately has TWO stretched tokens and the rule SHOULD fire. Not filtering
    # those made this property flaky — it passed three runs standing alone and went red in
    # preflight on a different random seed. A property that fails at random teaches nothing.
    real = [w for w in words if not _STRETCH_ANY.search(w)]
    if len(real) < 3:
        return
    out = list(real)
    out.insert(pos % (len(out) + 1), letter * rep)
    assert not is_hallucination(" ".join(out)), f"deleted real speech: {out!r}"


@prop("strip_leading_boilerplate: output is a word-suffix of the input, never empty")
@PROFILE
@given(head=st.sampled_from(_BOILERPLATE), tail=_words)
def _p_strip_is_suffix(head, tail):
    text = f"{head} {' '.join(tail)}"
    out = strip_leading_boilerplate(text).split()
    src = text.split()
    assert out, "emptied the block"
    assert len(out) <= len(src)
    # what survives must be a TAIL of the original, i.e. only a prefix was removed
    assert src[len(src) - len(out):] == out, f"{out} is not a suffix of {src}"


@prop("strip_leading_boilerplate: the real words after the credit all survive")
@PROFILE
@given(head=st.sampled_from(_BOILERPLATE), tail=_words)
def _p_strip_keeps_tail(head, tail):
    # It used to take the LONGEST matching prefix over greedy patterns, so
    # "Субтитры сделал DimaTorzok новейшие трэшовые королевы" came back as "королевы".
    out = strip_leading_boilerplate(f"{head} {' '.join(tail)}").split()
    assert out[-len(tail):] == tail, f"ate real words: kept {out}, expected to keep {tail}"


# --------------------------------------------------------------------------------------
# romanize.py — a substitution may only change the span it matched
# --------------------------------------------------------------------------------------
@prop("apply_map: word count is preserved for 1:1 name substitutions")
@PROFILE
@given(words=_words, i=st.integers(min_value=0, max_value=19))
def _p_apply_map_word_count(words, i):
    idx = i % len(words)
    src = words[idx].capitalize()
    text = " ".join(words[:idx] + [src] + words[idx + 1:])
    out = apply_map(text, {src: "Latin"})
    assert len(out.split()) == len(text.split()), f"{text!r} -> {out!r}"


@prop("apply_map: a key that occurs only INSIDE longer words changes nothing")
@PROFILE
@given(words=_words, glue=st.one_of(_ru, _en))
def _p_apply_map_word_bounded(words, glue):
    key = "Мэллоу"
    text = " ".join(words + [f"{key}{glue}", f"{glue}{key}"])
    assert apply_map(text, {key: "Mellow"}) == text, "substituted inside a longer word"


@prop("apply_map: applying twice equals applying once")
@PROFILE
@given(words=_words)
def _p_apply_map_idempotent(words):
    text = " ".join(words + ["Мэллоу"])
    once = apply_map(text, {"Мэллоу": "Mellow"})
    assert apply_map(once, {"Мэллоу": "Mellow"}) == once


# --------------------------------------------------------------------------------------
# namefix.py — a proposal may only rewrite the name span it matched
# --------------------------------------------------------------------------------------
@prop("propose_name_fixes: untouched words survive verbatim")
@PROFILE
@given(words=_prose)
def _p_namefix_keeps_words(words):
    # The defect: a prose WINDOW ("Пичес и её") outscored the bare name, and replacing the
    # whole window deleted the ordinary words inside it.
    text = "Пичес " + " ".join(words)
    props = propose_name_fixes(
        [{"t": 100.0, "end": 160.0, "kind": "speech", "text": text}],
        [{"start_sec": 120.0, "end_sec": 200.0, "artist": "Peaches", "title": "X"}],
        [],
    )
    if not props:
        return
    out = props[0].text.split()
    for w in words:  # every generated word must still be there, in order
        assert w in out, f"lost {w!r}: {text!r} -> {props[0].text!r}"
    assert len(out) == len(text.split()), f"word count changed: {props[0].text!r}"


@prop("propose_name_fixes: every fix's original is a whole word of the input")
@PROFILE
@given(words=_prose)
def _p_namefix_spans_are_words(words):
    text = "Пичес " + " ".join(w.capitalize() for w in words)
    props = propose_name_fixes(
        [{"t": 100.0, "end": 160.0, "kind": "speech", "text": text}],
        [{"start_sec": 120.0, "end_sec": 200.0, "artist": "Peaches", "title": "X"}],
        [],
    )
    src = text.split()
    for p in props:
        for f in p.fixes:
            for tok in f.original.split():
                assert tok in src, f"proposed a span that is not in the text: {f.original!r}"


# --------------------------------------------------------------------------------------
# reading.py — moving text between blocks may not lose it
# --------------------------------------------------------------------------------------
@prop("_fold_dangling_articles: no word is lost or duplicated")
@PROFILE
@given(a=_words, b=_words, art=st.sampled_from(["the", "la", "der", "el"]))
def _p_fold_conserves_words(a, b, art):
    # The article moves ACROSS a track; it must move, not evaporate — and the donor block
    # must not lose its own trailing punctuation with it.
    blocks = [
        {"kind": "speech", "t": 0.0, "end": 10.0, "text": " ".join(a) + f" {art}", "speaker": 1},
        {"kind": "music", "t": 11.0, "end": 200.0},
        {"kind": "speech", "t": 201.0, "end": 260.0, "text": " ".join(b), "speaker": 1},
    ]
    before = sorted(" ".join(x["text"] for x in blocks if x["kind"] == "speech").split())
    _fold_dangling_articles(blocks)
    after = sorted(" ".join(x["text"] for x in blocks if x["kind"] == "speech").split())
    assert before == after, "words lost or duplicated by the fold"


@prop("_fold_dangling_articles: never empties a block")
@PROFILE
@given(art=st.sampled_from(["the", "la", "der", "el"]), b=_words)
def _p_fold_never_empties(art, b):
    blocks = [
        {"kind": "speech", "t": 0.0, "end": 10.0, "text": art, "speaker": 1},
        {"kind": "music", "t": 11.0, "end": 200.0},
        {"kind": "speech", "t": 201.0, "end": 260.0, "text": " ".join(b), "speaker": 1},
    ]
    _fold_dangling_articles(blocks)
    assert all(x["text"].strip() for x in blocks if x["kind"] == "speech")



# --- RC-4 person gate: it may only remove what it can NAME A REASON for ----------
# The B2 filter deleted real host speech because it removed on a general 'looks wrong'
# test. This gate has four named rules and nothing else, so the invariant is: a candidate
# that matches NO rule survives, whatever it looks like.

_name_word = st.text(alphabet=st.sampled_from("абвгдежзиклмнопрстуabcdefghijklmnoprstu"),
                     min_size=3, max_size=9)


@prop("gate_people: a capitalised name outside every rule is never dropped")
@PROFILE
@given(w1=_name_word, w2=_name_word, t=st.floats(min_value=0.0, max_value=400.0))
def _p_gate_keeps_unmatched(w1, w2, t):
    # Two DIFFERENT tokens (so the echo rule cannot fire), capitalised, said once outside
    # any song, with no show title and no tracklist to match against.
    assume(w1.lower() != w2.lower())
    name = f"{w1.capitalize()} {w2.capitalize()}"
    segs = [{"start": t, "end": t + 3.0, "text": f"сегодня {name} в студии"}]
    person = SimpleNamespace(name=name, surface_forms=[name])
    kept, dropped = gate_people(
        [person], show_name="", titles=(), music_spans=[(1000.0, 2000.0)],
        occurrences=person_occurrences([person], segs))
    assert [p.name for p in kept] == [name], f"dropped as {dropped and dropped[0][1]!r}"


@prop("gate_people: sharing ONE token with the show title is not being the show")
@PROFILE
@given(w=_name_word)
def _p_gate_show_needs_every_token(w):
    # «Фёдор Достоевский» on a show called «ФМ Достоевский» is a person, not the show.
    # The rule is ALL distinctive tokens covered; mutation testing found the first draft
    # green against ANY.
    show = "ФМ Достоевский"
    assume(w.lower() not in ("фм", "достоевский"))
    name = f"{w.capitalize()} Достоевский"
    person = SimpleNamespace(name=name, surface_forms=[name])
    kept, dropped = gate_people([person], show_name=show, titles=())
    assert [p.name for p in kept] == [name], f"dropped as {dropped and dropped[0][1]!r}"


@prop("gate_people: a title on THIS tracklist never becomes a person (D2)")
@PROFILE
@given(w1=_name_word, w2=_name_word, other=_name_word)
def _p_gate_drops_track_title(w1, w2, other):
    # D2: «Христос» from *Jésus Christ Mon Amour*. The gate's positive side: a candidate that
    # IS a title (not an artist) on this recording's tracklist is dropped, with its rule.
    assume(w1.lower() != w2.lower() and other.lower() not in (w1.lower(), w2.lower()))
    title = f"{w1.capitalize()} {w2.capitalize()}"
    person = SimpleNamespace(name=title, surface_forms=[title])
    kept, dropped = gate_people([person], show_name="", titles=[title, other],
                                artists=[other.capitalize() + " Band"])
    assert not kept and dropped and dropped[0][1] == "track_title", f"kept {kept}"


@prop("gate_people: kept + dropped is exactly the input, in order")
@PROFILE
@given(names=st.lists(_name_word, min_size=0, max_size=6))
def _p_gate_partitions(names):
    people = [SimpleNamespace(name=n.capitalize(), surface_forms=[n], idx=i)
              for i, n in enumerate(names)]
    kept, dropped = gate_people(people, show_name="ФМ Достоевский",
                                titles=["Woman", "Emily"])
    assert len(kept) + len(dropped) == len(people), "a candidate was lost or duplicated"
    # Tagged indices, not a rebuilt list. The first draft compared `kept` against a
    # comprehension over `people` in source order, which agrees by construction whatever the
    # gate does, and let `zip` truncate any length mismatch away; it stayed green against a
    # `return sorted(kept, ...)` mutant. Caught by the 2026-09-08 code review.
    idx = [p.idx for p in kept]
    assert idx == sorted(idx), f"order moved: {idx}"
    assert len({id(p) for p in kept}) == len(kept), "a candidate was duplicated into kept"
    assert all(r for _, r in dropped), "a drop with no rule is a drop with no reason"


# --- RC-3: _same_act decides whether a canonical identity is minted ---------------
# CLAUDE.md requires a property for a pure text function, and the example checks shipped
# first were 'every one a row this pass actually met' — the exact pattern that produces a
# green suite over a real defect. The article rule and the empty fold were both found by the
# code review, not by those examples.

_act_word = st.text(alphabet=st.sampled_from("abcdefghijklmnoprstuабвгдежзиклмнопрст"),
                    min_size=2, max_size=8)


@prop("_same_act: two acts sharing no words are never the same act")
@PROFILE
@given(a=st.lists(_act_word, min_size=1, max_size=3),
       b=st.lists(_act_word, min_size=1, max_size=3))
def _p_act_disjoint_never_matches(a, b):
    # The failure mode is a fold that erases so much that unrelated names collide — an
    # article stripped off both sides, or punctuation-only names folding to nothing.
    assume(not (set(a) & set(b)))
    assert not _same_act(" ".join(a), " ".join(b)), "disjoint words matched"


@prop("_same_act: a name always matches itself, however it is punctuated")
@PROFILE
@given(words=st.lists(_act_word, min_size=1, max_size=3),
       punct=st.sampled_from(["", ".", "!", " - ", "'", "?"]))
def _p_act_reflexive(words, punct):
    name = punct.join(words)
    assume(_fold_act(name))  # a punctuation-only name folds to nothing and is not an act
    assert _same_act(name, name.upper()), f"{name!r} did not match itself"


@prop("_same_act: folding may only remove characters, never words")
@PROFILE
@given(words=st.lists(_act_word, min_size=1, max_size=4))
def _p_act_keeps_every_word(words):
    # The article rule broke exactly this: 'Les Paul' lost a word and became 'Paul'.
    folded = _fold_act(" ".join(words)).split()
    assert len(folded) == len(words), f"{words} -> {folded}"


# --- E3: folding spelling variants may not lose a name, or invent a merge --------


@prop("canonicalize_people: no spoken form is ever lost")
@PROFILE
@given(names=st.lists(_name_word, min_size=1, max_size=6))
def _p_people_lose_nothing(names):
    from shared.contracts.extraction import PersonCandidate

    people = [PersonCandidate(name=n.capitalize()) for n in names]
    kept, folded = canonicalize_people(people)
    # A folded row is not deleted: its spelling survives as a surface form on the winner,
    # because that is what anchors the name in the transcript.
    surviving = {normalize_key(p.name) for p in kept}
    for p in kept:
        surviving |= {normalize_key(f) for f in (p.surface_forms or [])}
    for n in names:
        assert normalize_key(n.capitalize()) in surviving, f"{n!r} vanished"


@prop("canonicalize_people: names sharing no stem are never folded together")
@PROFILE
@given(a=_name_word, b=_name_word)
def _p_people_disjoint_never_fold(a, b):
    from shared.contracts.extraction import PersonCandidate

    # Different first letters and lengths far enough apart that neither is a prefix or a
    # near-homophone of the other.
    assume(a[:1] != b[:1] and abs(len(a) - len(b)) <= 2)
    kept, folded = canonicalize_people(
        [PersonCandidate(name=a.capitalize()), PersonCandidate(name=b.capitalize())])
    assert len(kept) == 2 and not folded, f"{a!r} and {b!r} folded: {folded}"

# --- parse_select: PostgREST select syntax ---------------------------------------------
# `parse_select` decides which keys the repository double is allowed to hand back, so a wrong
# answer here silently changes what every projected fixture contains. It is a pure string->set
# parser, and the naive first version was right on the one select that motivated it and wrong
# on three forms already present in this repo (multi-column embeds, aliases, `!inner`) — the
# exact failure this suite exists for. Both properties were proven RED against that version.
_col = st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=2, max_size=8)
_top = _col.map(lambda c: "t" + c)     # disjoint namespaces, so a leak is unambiguous
_inner = _col.map(lambda c: "i" + c)


@prop("parse_select: every key it returns is a bare identifier")
@PROFILE
@given(tops=st.lists(_top, min_size=1, max_size=4),
       rel=_top, inners=st.lists(_inner, min_size=1, max_size=3),
       bang=st.sampled_from(["", "!inner", "!left"]),
       alias=st.sampled_from(["", "al:"]))
def _p_select_bare_identifiers(tops, rel, inners, bang, alias):
    spec = ", ".join([*tops, f"{alias}{rel}{bang}({', '.join(inners)})"])
    for key in parse_select(spec):
        assert key and key.strip() == key, f"{key!r} is padded, from {spec!r}"
        assert not (set(key) & set("(),!:*")), f"{key!r} is not an identifier, from {spec!r}"
        assert "->" not in key, f"{key!r} keeps a JSON path, from {spec!r}"


@prop("parse_select: a column nested in an embed is never a TOP-LEVEL key")
@PROFILE
@given(tops=st.lists(_top, min_size=1, max_size=4),
       rel=_top, inners=st.lists(_inner, min_size=1, max_size=3),
       bang=st.sampled_from(["", "!inner"]))
def _p_select_no_nested_leak(tops, rel, inners, bang):
    spec = ", ".join([*tops, f"{rel}{bang}({', '.join(inners)})"])
    got = parse_select(spec)
    leaked = sorted(set(inners) & got)
    assert not leaked, f"{leaked} leaked to top level from {spec!r}"
    assert set(tops) <= got, f"lost {sorted(set(tops) - got)} from {spec!r}"
    assert rel in got, f"the embed key {rel!r} is missing from {spec!r}"


# --- namefix A2 gate 2: an inflection is not a name recovery ----------------------------
# The first version of this gate banned every same-script target, which also foreclosed
# «Гражданская Абарона» -> «Гражданская оборона» — the larger half of the garbling population
# on a Russian archive. The rule is the SHAPE of the difference, so it is property-shaped: a
# tail-only difference is a grammar edit, a difference that starts at the first character is a
# misspelling this pass exists to repair.
_stem = st.text(alphabet="абвгдежзиклмнопрстуфхцчшы", min_size=4, max_size=10)
_tail = st.text(alphabet="аеиойыуя", min_size=1, max_size=2)


@prop("namefix: a tail-only difference is an inflection, never a recovery")
@PROFILE
@given(stem=_stem, t1=_tail, t2=_tail)
def _p_inflection_tail(stem, t1, t2):
    assume(t1 != t2)
    assert _inflection_only(stem + t1, stem + t2), f"{stem + t1!r} vs {stem + t2!r}"


@prop("namefix: words differing from the FIRST character are never called an inflection")
@PROFILE
@given(a=_stem, b=_stem)
def _p_inflection_not_prefix(a, b):
    assume(a[:1] != b[:1])
    assert not _inflection_only(a, b), f"{a!r} vs {b!r} treated as an inflection"


# Full 200 cases despite driving the whole pass per example: throttling it to 40 saved 13 s
# of a 107 s suite, and this is the property that caught «Песня Иллюзия» -> «Иллюзии»
# deleting a word. 13 seconds is not worth 160 fewer cases of the one that found a bug.
@prop("namefix: an inflection of a track's own title is never proposed")
@PROFILE
@given(stem=_stem, t1=_tail, t2=_tail)
def _p_no_inflection_proposal(stem, t1, t2):
    assume(t1 != t2)
    said, canon = (stem + t1).capitalize(), (stem + t2).capitalize()
    blocks = [{"t": 0.0, "end": 30.0, "kind": "speech", "segment_type": "host_speech",
               "text": f"Песня {said}, отличная вещь"}]
    tracks = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Latin Act",
               "title": "Some Title", "album": canon}]
    got = propose_name_fixes(blocks, tracks)
    assert not got, f"proposed {said!r} -> {canon!r}: {got}"


# --------------------------------------------------------------------------------------
# finalize.restrand_gap_splits — re-anchoring may not invent, delete or reorder a word
# --------------------------------------------------------------------------------------
# SPEC-0011 moves the first words of an utterance out of the previous song and onto the
# sentence they belong to. The example suite pins the one real case and its refusals; these
# pin the thing no example can: that over ARBITRARY rows and regions the rule is a
# re-anchoring and nothing else. The failure mode it exists to exclude is the one this
# repository has shipped twice — a pass that rewrites text and quietly loses a word.
_row_t = st.lists(st.one_of(_ru, _en), min_size=1, max_size=6)
_head_t = st.lists(st.one_of(_ru, _en), min_size=1, max_size=3)      # a stranded head
_long_t = st.lists(st.one_of(_ru, _en), min_size=4, max_size=7)      # a sentence, not a head


@st.composite
def _strand_rows(draw):
    """A show as song / talk / song / talk, with the mergeable shape and its near-misses.

    The first draft of this generator walked a timeline with random gaps and random pairings,
    and it was worthless: measured over 400 examples it reached the merging branch **0 times**,
    so all three properties below passed on a function that was never asked to do anything.
    Six independent conditions have to hold at once, and chance does not deliver that. So the
    shapes are CONSTRUCTED — one per song — and the properties still have to hold over whatever
    mix of them, and of ordinary rows, is drawn.
    """
    kinds = draw(st.lists(st.sampled_from(
        ["plain", "pair", "pair", "long-head", "part-gap", "other-utt", "both-inside",
         "deep-inside", "lyric"]),
        min_size=1, max_size=5))
    rows: list[dict] = []
    regions: list[tuple[float, float]] = []
    t, utt = 0.0, 0
    for kind in kinds:
        t += draw(st.floats(0.1, 5.0))
        if kind == "plain":                         # a row of talk, no song anywhere near it
            dur = draw(st.floats(0.2, 6.0))
            rows.append({"start": round(t, 3), "end": round(t + dur, 3),
                         "text": " ".join(draw(_row_t))})
            t += dur
            continue
        song = draw(st.floats(20.0, 60.0))
        r0, r1 = t, t + song
        regions.append((round(r0, 3), round(r1, 3)))
        # The head STRADDLES the moment the music starts — that is the mis-mapping's signature
        # and, since /code-review 2026-09-18, a condition of the rule. `deep-inside` is the
        # near-miss it discriminates against: a row that is genuinely singing.
        h_dur = draw(st.floats(0.4, 2.0))
        h0 = (r0 + draw(st.floats(5.0, 15.0)) if kind == "deep-inside"
              else r0 - h_dur * draw(st.floats(0.05, 0.35)))
        head = {"start": round(h0, 3), "end": round(h0 + h_dur, 3),
                "text": " ".join(draw(_long_t if kind == "long-head" else _head_t))}
        if kind == "both-inside":                   # the successor is a lyric in the same song
            s0 = max(head["end"] + 0.5, r0 + 1.0)   # clamped: an unordered pair would be
            s1 = min(s0 + 1.5, r1 - 0.1)            # refused by the ORDER clause, not by the
            if s1 <= s0:                            # one this arm is named for
                s0, s1 = r0 + 1.0, r0 + 2.5
            tail = {"start": round(s0, 3), "end": round(s1, 3),
                    "text": " ".join(draw(_row_t))}
            t = r1
        else:                                       # the successor is talk, after the song
            s0 = r1 + draw(st.floats(0.1, 5.0))
            dur = draw(st.floats(0.5, 8.0))
            tail = {"start": round(s0, 3), "end": round(s0 + dur, 3),
                    "text": " ".join(draw(_row_t))}
            t = s0 + dur
        if kind != "lyric":                         # "lyric": no pairing at all, like real ASR
            head["utt"], head["utt_part"] = str(utt), 0
            tail["utt_part"] = 2 if kind == "part-gap" else 1
            tail["utt"] = f"{utt}x" if kind == "other-utt" else str(utt)
        utt += 1
        rows.append(head)
        rows.append(tail)
    return rows, regions


def _restrand(rows, regions):
    from app.pipeline.finalize import restrand_gap_splits
    music = {"segmentation": {"engine": "vad", "blocks": [], "islands": [],
                              "regions": [{"start": a, "end": b, "kind": "music"}
                                          for a, b in regions]}}
    return restrand_gap_splits(
        rows, music, SimpleNamespace(asr_strand_in_music_frac=0.25,
                                     asr_strand_max_words=3))


@prop("restrand: the recording's words are re-anchored, never invented, lost or reordered")
@PROFILE
@given(case=_strand_rows())
def _p_restrand_preserves_words(case):
    rows, regions = case
    out, info = _restrand(rows, regions)
    # Whitespace-INSENSITIVE, which is both stronger and correcter than counting words: the
    # rule joins «Секс» to «-шоу» without a space, because that is one word Whisper split, and
    # a word-count assertion would have called the repair a loss. Every CHARACTER survives, in
    # order; only where the rows break may change.
    before = "".join((r["text"] or "") for r in rows).replace(" ", "")
    after = "".join((r["text"] or "") for r in out).replace(" ", "")
    assert after == before, f"characters changed: {before[:90]!r} -> {after[:90]!r}"
    assert len(out) == len(rows) - info["n_restranded"], "row count disagrees with the count"


@prop("restrand: a surviving row keeps its own timecode and every other field")
@PROFILE
@given(case=_strand_rows())
def _p_restrand_keeps_fields(case):
    rows, regions = case
    before_texts = [r["text"] for r in rows]
    out, _info = _restrand(rows, regions)
    by_start = {(r["start"], r["end"]): r for r in rows}
    for r in out:
        src = by_start.get((r["start"], r["end"]))
        assert src is not None, f"invented a timecode: {r['start']}-{r['end']}"
        assert all(r[k] == src[k] for k in src if k != "text"), "a non-text field was rewritten"
    # The input is the stage payload a re-finalize reads again: it must come back untouched.
    # Compared against a SNAPSHOT taken before the call: the first version asserted only that
    # the `text` key still existed, which an in-place rewrite would have satisfied — a guard
    # that could never be the one that fires. (/code-review, 2026-09-18.)
    assert [r["text"] for r in rows] == before_texts, "the rule mutated its input"


@prop("restrand: running it twice changes nothing more than running it once")
@PROFILE
@given(case=_strand_rows())
def _p_restrand_idempotent(case):
    rows, regions = case
    once, _i1 = _restrand(rows, regions)
    twice, i2 = _restrand(once, regions)
    assert i2["n_restranded"] == 0 and twice == once, "a second pass moved more text"


# --------------------------------------------------------------------------------------
# stages/asr.py strip_decoder_loop — SPEC-0020 B4: a filter may only remove what it recognises
# --------------------------------------------------------------------------------------
from app.pipeline.stages.asr import strip_decoder_loop as _strip_loop  # noqa: E402

_LOOP_MIN = 6


def _no_long_run(ws: list[str]) -> bool:
    run = best = 1
    for x, y in zip(ws, ws[1:]):
        run = run + 1 if x.lower() == y.lower() else 1
        best = max(best, run)
    return best < _LOOP_MIN


@prop("strip_decoder_loop: text with no run of 6 is returned untouched")
@PROFILE
@given(words=_words)
def _p_loop_untouched(words):
    assume(_no_long_run(words))
    text = " ".join(words)
    assert _strip_loop(text, _LOOP_MIN) == text, "changed a sentence with no loop in it"


@prop("strip_decoder_loop: the result is the input minus the looped run, in order")
@PROFILE
@given(head=_words, tail=_words, word=_ru, n=st.integers(min_value=6, max_value=40))
def _p_loop_removes_only_the_run(head, tail, word, n):
    assume(_no_long_run(head) and _no_long_run(tail))
    # The run must not continue into its neighbours, or the "run" is longer than injected.
    assume(head[-1].lower() != word and tail[0].lower() != word)
    text = " ".join([*head, *([word] * n), *tail])
    out = _strip_loop(text, _LOOP_MIN)
    # Exactly the speech around it — the first version dropped the whole row, and rock120's
    # «…Лев Термен, термин термин…» lost «Лев Термен» with the loop (/code-review 2026-10-04).
    assert out == " ".join([*head, *tail]), f"{text!r} -> {out!r}"


@prop("strip_decoder_loop: a hyphen-glued loop token goes whole, the words beside it stay")
@PROFILE
@given(head=_words, word=_ru, n=st.integers(min_value=6, max_value=40))
def _p_loop_glued_token(head, word, n):
    assume(_no_long_run(head) and head[-1].lower() != word)
    glued = "-".join([word.capitalize()] + [word] * (n - 1)) + "-"
    out = _strip_loop(" ".join([*head, glued]), _LOOP_MIN)
    assert out == " ".join(head), f"-> {out!r}"


# --------------------------------------------------------------------------------------
# tracks.py timeline_track_edges — SPEC-0020 2c-1: only a region's OUTER edges move
# --------------------------------------------------------------------------------------
from app.pipeline.tracks import timeline_track_edges as _edges  # noqa: E402
from app.pipeline.types import MusicRegion as _Region  # noqa: E402


@st.composite
def _timeline(draw):
    """Regions with gaps between them; each holds 1-3 tracks tiling it, the outer two jittered
    (a head pushed late, or a track starting a beat BEFORE its region); some tracks sit in the
    gaps, outside every region. Onsets fall near region ends."""
    regions, tracks, onsets = [], [], []
    t = draw(st.floats(min_value=0.0, max_value=30.0))
    for _ in range(draw(st.integers(min_value=1, max_value=4))):
        a = round(t + draw(st.floats(min_value=25.0, max_value=60.0)), 2)
        b = round(a + draw(st.floats(min_value=60.0, max_value=400.0)), 2)
        regions.append(_Region(a, b))
        n = draw(st.integers(min_value=1, max_value=3))
        cuts = sorted(draw(st.lists(st.floats(min_value=a + 25, max_value=b - 25),
                                    min_size=n - 1, max_size=n - 1, unique=True)))
        pts = [a, *[round(x, 2) for x in cuts], b]
        for k in range(n):
            tracks.append({"start_sec": pts[k], "end_sec": pts[k + 1], "title": f"t{len(tracks)}"})
        tracks[-n]["start_sec"] = round(a + draw(st.floats(min_value=-3.0, max_value=12.0)), 2)
        tracks[-1]["end_sec"] = round(b + draw(st.floats(min_value=-12.0, max_value=3.0)), 2)
        onsets.append(round(b + draw(st.floats(min_value=-8.0, max_value=6.0)), 2))
        if draw(st.booleans()):
            tracks.append({"start_sec": round(b + 4.0, 2), "end_sec": round(b + 14.0, 2),
                           "title": "gap"})
        t = b + 20.0
    return regions, tracks, onsets


def _owner(t, regions):
    best, ov_best = None, 0.0
    for i, r in enumerate(regions):
        ov = min(float(t["end_sec"]), r.end) - max(float(t["start_sec"]), r.start)
        if ov > ov_best:
            best, ov_best = i, ov
    return best


@prop("timeline_track_edges: same tracks, same order; a track in no region is untouched")
@PROFILE
@given(case=_timeline())
def _p_edges_conserve(case):
    regions, tracks, onsets = case
    out = _edges(tracks, regions, onsets)
    before = sorted(tracks, key=lambda t: t["start_sec"])
    assert [t["title"] for t in out] == [t["title"] for t in before], "tracks lost or reordered"
    for a, b in zip(before, out):
        if _owner(a, regions) is None:
            assert a == b, f"moved a track outside every region: {a} -> {b}"


@prop("timeline_track_edges: an edge between two songs inside a region never moves")
@PROFILE
@given(case=_timeline())
def _p_edges_inner_fixed(case):
    regions, tracks, onsets = case
    before = sorted(tracks, key=lambda t: t["start_sec"])
    out = _edges(tracks, regions, onsets)
    for i in range(len(before) - 1):
        o1, o2 = _owner(before[i], regions), _owner(before[i + 1], regions)
        if o1 is not None and o1 == o2:
            assert out[i]["end_sec"] == before[i]["end_sec"], "moved an inner end"
            assert out[i + 1]["start_sec"] == before[i + 1]["start_sec"], "moved an inner start"


@prop("timeline_track_edges: a region's first track starts at the region, whatever its raw start")
@PROFILE
@given(case=_timeline())
def _p_edges_first_at_region(case):
    regions, tracks, onsets = case
    out = _edges(tracks, regions, onsets)
    for i, r in enumerate(regions):
        mine = [t for t in out if _owner(t, regions) == i]
        if mine:
            # Including a track that starts BEFORE its region and runs into it — the case the
            # first cut (keyed on the start) left in no region at all (/code-review 2026-10-06).
            assert mine[0]["start_sec"] == round(r.start, 2), f"{mine[0]} vs region {r}"


@prop("timeline_track_edges: applying it twice equals applying it once")
@PROFILE
@given(case=_timeline())
def _p_edges_idempotent(case):
    regions, tracks, onsets = case
    once = _edges(tracks, regions, onsets)
    assert _edges(once, regions, onsets) == once, "a second pass moved more"



# --------------------------------------------------------------------------------------
# tracks.py settle_block / contested_blocks — SPEC-0020 2c-2: identity by dense majority
# --------------------------------------------------------------------------------------
from app.pipeline.tracks import contested_blocks as _contested  # noqa: E402
from app.pipeline.tracks import settle_block as _settle  # noqa: E402
from app.pipeline.types import SongBlock as _Block  # noqa: E402
from app.pipeline.types import WindowMatch as _WM  # noqa: E402


def _wm(t: float, artist: str, title: str) -> _WM:
    return _WM(start=t, end=t + 20.0, title=title, artist=artist, album=None, isrc=None,
               raw=None)


from collections import Counter  # noqa: E402

from app.pipeline.tracks import _norm as _tnorm  # noqa: E402
from app.pipeline.tracks import song_key as _song_key  # noqa: E402

# The collisions the SPEC-0032 reviews found: a GENERIC title two artists share ("Intro"), one
# artist's two songs, numbered parts by two artists ("Part 1"), and Delta playing Alpha's songs
# (as Bruce Brubaker plays Glass's *Opening*).
_DENSE_SONGS = {"Alpha": ["Red Door", "Blue Sky", "Intro"],
                "Beta": ["Green Field", "Intro", "Part 1"],
                "Gamma": ["Black Sea", "Part 1", "Part 2"], "Delta": ["Red Door", "Blue Sky"]}
_DENSE_ALL = ("Alpha", "Beta", "Gamma", "Delta")
_MIN_HEARD = 0.33


def _song(m) -> tuple:
    """The test's own song identity: artist + whole title (no number dropped)."""
    return _tnorm(m.artist), _song_key(m.title)


def _variant(m, song) -> bool:
    """Another label of `song`: its artist under another title, or its title by another."""
    k = _song(m)
    return k != song and (k[0] == song[0] or k[1] == song[1])


@st.composite
def _probes(draw, artists=_DENSE_ALL):
    """Dense probes of one block in time order: a few artists, their songs, gaps (None)."""
    out = []
    for i in range(draw(st.integers(min_value=0, max_value=30))):
        if draw(st.integers(min_value=0, max_value=5)) == 0:
            out.append(None)
            continue
        a = draw(st.sampled_from(list(artists)))
        out.append(_wm(10.0 * i, a, draw(st.sampled_from(_DENSE_SONGS[a]))))
    return out


@st.composite
def _led_probes(draw):
    """A block Alpha's *Red Door* leads: every other probe is Alpha's, the rest drawn freely."""
    out = []
    for i in range(draw(st.integers(min_value=6, max_value=30))):
        if i % 2 == 0 or draw(st.booleans()):
            out.append(_wm(10.0 * i, "Alpha", "Red Door"))
        elif draw(st.integers(min_value=0, max_value=3)) == 0:
            out.append(None)
        else:
            a = draw(st.sampled_from(list(_DENSE_ALL)))
            out.append(_wm(10.0 * i, a, draw(st.sampled_from(_DENSE_SONGS[a]))))
    return out


@st.composite
def _segue_probes(draw):
    """Song one, then song two for 3+ probes — often a VARIANT of it (same artist, or same
    title by another) — and maybe a stray probe of song one at either end (review round 2)."""
    pairs = [(a, t) for a, ts in _DENSE_SONGS.items() for t in ts]
    one = draw(st.sampled_from(pairs))
    two = draw(st.sampled_from([p for p in pairs if p != one]))
    # Song two may be heard under a second label too, and its runs broken by no-matches every
    # third probe (review round 3: run-length rules are blind to both).
    three = (two[0], two[1] + " (Live)")
    middle = [two if k % 2 == 0 or not draw(st.booleans()) else three
              for k in range(draw(st.integers(3, 12)))]
    if draw(st.booleans()):
        middle = [p for k, p in enumerate(middle) for p in ([p, None] if k % 2 else [p])]
    seq = [one] * draw(st.integers(1, 12)) + middle
    if draw(st.booleans()):
        seq.append(one)
    if draw(st.booleans()):
        seq.insert(0, one)
    return [None if p is None or draw(st.integers(0, 7)) == 0 else _wm(10.0 * i, *p)
            for i, p in enumerate(seq)]


_ANY_PROBES = st.one_of(_probes(), _led_probes(), _segue_probes())


def _absorbed_ok(probes, song, m) -> bool:
    """`m` is a variant of `song` lying between two NEIGHBOURING probes of it, in a stretch
    holding no variant song more than twice and no more than 3 variant probes in all."""
    at = [i for i, p in enumerate(probes) if p is not None and _song(p) == song]
    i = next(k for k, p in enumerate(probes) if p is m)
    left = [a for a in at if a < i]
    right = [b for b in at if b > i]
    if not _variant(m, song) or not left or not right:
        return False
    alt = Counter(_song(p) for p in probes[left[-1] + 1:right[0]]
                  if p is not None and _variant(p, song))
    return max(alt.values()) <= 2 and sum(alt.values()) <= 3


@prop("settle_block: the verdict is ALL of one song's probes + its mislabels between them")
@PROFILE
@given(probes=_ANY_PROBES)
def _p_settle_subset(probes):
    v = _settle(probes, 0.6, 3, 2, _MIN_HEARD)
    if v is not None:
        # The verdict's windows are the input probes (by start), relabelled to ONE label.
        at = {m.start: m for m in probes if m is not None}
        assert all(w.start in at for w in v), "a probe it was not given"
        assert len({(w.title, w.artist) for w in v}) == 1, "a verdict with two labels"
        own = _song(v[0])  # a mislabel sits between two of the song's probes: never first
        assert any(_song(at[w.start]) == own for w in v), "labelled by a song it never heard"
        theirs = {m.start for m in probes if m is not None and _song(m) == own}
        assert theirs <= {w.start for w in v}, "left out probes of its own song"
        for w in v:
            c = at[w.start]
            if _song(c) != own:
                assert _absorbed_ok(probes, own, c), f"took in {c.artist} — {c.title} @{c.start}"


@prop("settle_block: a song on 3+ consecutive probes is never erased, whatever surrounds it")
@PROFILE
@given(probes=_ANY_PROBES)
def _p_settle_long_run(probes):
    v = _settle(probes, 0.6, 3, 2, _MIN_HEARD)
    if v is None:
        return
    own = _song(v[0])
    prev, n = None, 0
    for m in probes:
        cur = _song(m) if m is not None else None
        n = n + 1 if cur is not None and cur == prev else 1
        prev = cur
        assert cur is None or cur == own or n < 3, f"erased a {n}-probe run of {cur}"


@prop("settle_block: the verdict's song is heard at least as often as any other song")
@PROFILE
@given(probes=_ANY_PROBES)
def _p_settle_largest(probes):
    v = _settle(probes, 0.6, 3, 2, _MIN_HEARD)
    if v is not None:
        counts = Counter(_song(m) for m in probes if m is not None)
        assert all(n <= len(v) for n in counts.values()), f"{len(v)} vs {counts.most_common(2)}"


@prop("settle_block: another song on 2+ consecutive probes is erased only as a mislabel")
@PROFILE
@given(probes=_ANY_PROBES)
def _p_settle_segue(probes):
    v = _settle(probes, 0.6, 3, 2, _MIN_HEARD)
    if v is None:
        return
    taken = {m.start for m in v}
    prev = None
    for m in probes:
        cur = _song(m) if m is not None and m.start not in taken else None
        assert cur is None or cur != prev, f"erased a run of {cur} at {m.start}"
        prev = cur


@prop("settle_block: no verdict below the vote floor, the heard floor, or the repeated share")
@PROFILE
@given(probes=_ANY_PROBES)
def _p_settle_threshold(probes):
    v = _settle(probes, 0.6, 3, 2, _MIN_HEARD)
    if v is not None:
        named = [m for m in probes if m is not None]
        taken = {m.start for m in v}
        rest = [m for m in named if m.start not in taken]
        reps = [m for m in rest if sum(1 for x in rest if _song(x) == _song(m)) >= 2]
        assert len(v) >= 3 and len(v) >= _MIN_HEARD * len(named), f"{len(v)} of {len(named)}"
        assert len(v) / (len(v) + len(reps)) >= 0.6, f"{len(v)} heard, {len(reps)} dissent"


@prop("settle_block: an answer heard ONCE never changes the verdict (it is noise, SPEC-0032)")
@PROFILE
@given(probes=_ANY_PROBES, extra=st.integers(min_value=0, max_value=15))
def _p_settle_noise(probes, extra):
    # Every no-match becomes a different, never-repeated artist (Shazam's noise on quiet piano),
    # and `extra` more of them follow the block. Without the heard floor: the floor is the one
    # rule that is MEANT to count them.
    noisy = [m if m is not None else _wm(10.0 * i, f"Noise {i}", f"Static {i}")
             for i, m in enumerate(probes)]
    noisy += [_wm(10.0 * (len(probes) + k), f"Tail {k}", f"Hiss {k}") for k in range(extra)]
    before, after = _settle(probes, 0.6, 3, 2), _settle(noisy, 0.6, 3, 2)
    assert (before is None) == (after is None), f"noise flipped the verdict: {before} -> {after}"
    if before is not None:
        assert before == after, "noise changed the song"


@st.composite
def _stage_rows(draw):
    """music stage `metrics`, newest first: recognizing rows (with n_calls) and the others."""
    rows = []
    for _ in range(draw(st.integers(min_value=0, max_value=6))):
        kind = draw(st.sampled_from(["run", "reused", "none", "disabled"]))
        if kind == "run":
            rows.append({"n_calls": draw(st.integers(0, 60)),
                         **{k: draw(st.integers(0, 3)) for k in
                            draw(st.sets(st.sampled_from(["n_errors", "contested_errors",
                                                          "segue_errors"])))}})
        else:
            rows.append({"reused": {"reused_tracks": 9}, "none": None,
                         "disabled": {"enabled": False}}[kind])
    return rows


@prop("last_recognition_degraded: rows that made no Shazam calls never change the answer")
@PROFILE
@given(rows=_stage_rows(), junk=_stage_rows())
def _p_degraded_skips_reuse_rows(rows, junk):
    from app.pipeline.stages.music import last_recognition_degraded, recognition_degraded

    quiet = [r for r in junk if not (r and "n_calls" in r)]
    first = next((r for r in rows if r and "n_calls" in r), None)
    want = bool(first) and recognition_degraded(first)
    assert last_recognition_degraded(rows) == want
    assert last_recognition_degraded(quiet + rows) == want, "a non-recognizing row decided it"


@prop("settle_block: a song heard by under a third of the matched probes never wins (the floor)")
@PROFILE
@given(n_votes=st.integers(min_value=3, max_value=8),
       n_noise=st.integers(min_value=0, max_value=24), seed=st.randoms(use_true_random=False))
def _p_settle_floor(n_votes, n_noise, seed):
    # A few probes of one song among many answers heard once: the singletons do not dilute the
    # share, so only the floor stops three votes deciding a 300-s block (loss beats invention).
    kinds = ["X"] * n_votes + [f"Noise {k}" for k in range(n_noise)]
    seed.shuffle(kinds)
    probes = [_wm(10.0 * i, k, "Song" if k == "X" else f"Static {i}") for i, k in enumerate(kinds)]
    v = _settle(probes, 0.6, 3, 2, _MIN_HEARD)
    assert (v is not None) == (n_votes >= _MIN_HEARD * len(probes)), \
        f"{n_votes} of {len(probes)}: {'settled' if v else 'not settled'}"


@prop("settle_block: the winner's recording credited to another performer, inside it, still wins")
@PROFILE
@given(probes=_led_probes(), mask=st.lists(st.booleans(), min_size=30, max_size=30))
def _p_settle_cover(probes, mask):
    v = _settle(probes, 0.6, 3, 2, _MIN_HEARD)
    assume(v is not None and _song(v[0]) == ("alpha", "red door"))
    at = [i for i, m in enumerate(probes) if m is not None and _song(m) == ("alpha", "red door")]
    # Re-credit some INNER probes of the song to Delta, never two neighbours of the song in a
    # row — the first and last stay Alpha's, and every Delta probe keeps Alpha on both sides.
    pick: set[int] = set()
    for j in range(1, len(at) - 1):
        if mask[at[j]] and at[j - 1] not in pick:
            pick.add(at[j])
    assume(pick)
    covered = [_wm(m.start, "Delta", m.title) if i in pick else m for i, m in enumerate(probes)]
    assert _settle(covered, 0.6, 3, 2, _MIN_HEARD) is not None, "a misattributed probe vetoed it"


@prop("contested_blocks: a subset of the blocks, each one-song long, holding 2+ artists or songs")
@PROFILE
@given(spans=st.lists(st.tuples(st.floats(min_value=0, max_value=5000),
                                 st.floats(min_value=10, max_value=1500)),
                       min_size=1, max_size=6),
       heard=st.lists(st.sampled_from([("A", "t"), ("B", "t"), ("A", "Piece 1"),
                                       ("A", "Piece 5")]), min_size=1, max_size=40))
def _p_contested(spans, heard):
    blocks = [_Block(round(a, 2), round(a + d, 2)) for a, d in spans]
    lo, hi = min(b.start for b in blocks), max(b.end for b in blocks)
    step = (hi - lo) / len(heard)
    matches = [_wm(lo + i * step, a, t) for i, (a, t) in enumerate(heard)]
    out = _contested(matches, blocks, 300.0)
    for b in blocks:
        here = [m for m in matches if b.start - 1.0 <= m.start < b.end]
        disputed = (len({m.artist for m in here}) >= 2
                    or len({_song_key(m.title) for m in here}) >= 2)
        if b in out:
            assert b.end - b.start <= 300.0, f"a {b.end - b.start:.0f}-s block cannot be one song"
            assert disputed, "contested with one artist and one song"
        elif b.end - b.start <= 300.0:
            assert not disputed, f"a disputed one-song block left alone: {here}"


# --------------------------------------------------------------------------------------
# asr.py arbiter_drops — SPEC-0020 2a: the arbiter deletes only on evidence
# --------------------------------------------------------------------------------------
from app.pipeline.stages.asr import arbiter_drops as _drops  # noqa: E402


@prop("arbiter_drops: a row the oracle heard fewer than 3 words near is never dropped")
@PROFILE
@given(row=_words, heard=st.lists(st.tuples(_ru, st.floats(min_value=0, max_value=30)),
                                  max_size=2))
def _p_drops_needs_evidence(row, heard):
    assert not _drops(row, heard, 3), "dropped on the oracle's silence"


@prop("arbiter_drops: a row whose words the oracle confirmed is never dropped")
@PROFILE
@given(row=_words, extra=st.lists(_ru, max_size=10))
def _p_drops_keeps_confirmed(row, extra):
    heard = [(w, float(i)) for i, w in enumerate([*row, *extra])]
    assert not _drops(row, heard, 3), "dropped a row the oracle heard"


from app.pipeline.stages.asr import trim_repeated as _trim  # noqa: E402


@st.composite
def _head_repeat(draw):
    """A main row X + Y and a span row overlapping it in time that says exactly X (its head)."""
    x = draw(st.lists(_ru, min_size=2, max_size=8))
    y = draw(st.lists(_ru, min_size=1, max_size=8))
    assume(not any(a[:5] == b[:5] or a.startswith(b) or b.startswith(a) for a in x for b in y))
    return x, y


@prop("trim_repeated: a span row saying exactly a row's head leaves exactly its tail")
@PROFILE
@given(case=_head_repeat())
def _p_trim_head(case):
    x, y = case
    row = {"start": 0.0, "end": 10.0, "text": " ".join(x + y)}
    out = _trim(row, [{"start": 0.5, "end": 4.0, "text": " ".join(x)}])
    assert out is not None and out["text"].split() == y, f"{out}"


@prop("trim_repeated: the result is always a contiguous stretch of the row's own words")
@PROFILE
@given(row=_words, other=_words, cut=st.integers(min_value=0, max_value=20),
       at=st.floats(min_value=0.0, max_value=12.0))
def _p_trim_contiguous(row, other, cut, at):
    span_text = " ".join(row[:cut] + other[: max(0, 4 - cut)])
    out = _trim({"start": 0.0, "end": 10.0, "text": " ".join(row)},
                [{"start": at, "end": at + 3.0, "text": span_text}])
    if out is not None:
        got, n = out["text"].split(), len(out["text"].split())
        assert any(row[i:i + n] == got for i in range(len(row) - n + 1)), "invented or reordered"


@prop("trim_repeated: a row no span row overlaps in time is returned untouched")
@PROFILE
@given(row=_words, gap=st.floats(min_value=0.31, max_value=50.0))
def _p_trim_no_overlap(row, gap):
    r = {"start": 0.0, "end": 10.0, "text": " ".join(row)}
    assert _trim(r, [{"start": 10.0 + gap, "end": 20.0 + gap, "text": " ".join(row)}]) is r



from app.pipeline.stages.asr import oracle_grids as _grids  # noqa: E402


def _old_audit_clips(a: float, b: float, win: float = 20.0):
    """The e2e audit's hand-written grid loop as it stood before 302caab, verbatim in shape."""
    ca, cb = [], []
    t = a
    while t < b:
        ca.append((t, min(b, t + win)))
        t += win
    t = a + win / 2
    cb.append((a, t))
    while t < b:
        cb.append((t, min(b, t + win)))
        t += win
    return ca, cb


@prop("oracle_grids: the shared oracle clips the audit exactly as its old hand copy did")
@PROFILE
@given(a=st.floats(min_value=0.0, max_value=5000.0), d=st.floats(min_value=0.5, max_value=900.0))
def _p_grids_unchanged(a, d):
    assert _grids(a, a + d) == _old_audit_clips(a, a + d), "the audit's clips moved"



from app.pipeline.stages.asr import talk_spans as _talk_spans  # noqa: E402


class _TS:
    timeline_onset_lead_s = 10.0
    timeline_onset_after_s = 5.0
    timeline_onset_straddle_max_s = 30.0
    timeline_inner_turn_min_s = 15.0


@st.composite
def _show_clock(draw):
    """Regions with talk gaps; the host (speaker 0) fills every gap, so he is talky, and some of
    his gap turns begin 0-28 s before the music ends (talk over the outro)."""
    regions, host, t = [], [], 0.0
    for _ in range(draw(st.integers(min_value=1, max_value=4))):
        a = round(t + draw(st.floats(min_value=20.0, max_value=80.0)), 2)
        b = round(a + draw(st.floats(min_value=60.0, max_value=300.0)), 2)
        regions.append({"start": a, "end": b})
        early = round(draw(st.floats(min_value=0.0, max_value=28.0)), 2)
        host.append({"start": round(b - early, 2), "end": round(b + 30.0, 2), "speaker": 0})
        t = b + 40.0
    return {"segmentation": {"engine": "vad", "regions": regions}}, host, t + 60.0


@prop("talk_spans: the host talking over an outro is decoded from where he began")
@PROFILE
@given(case=_show_clock())
def _p_spans_straddle(case):
    music, host, dur = case
    sp = _talk_spans(music, host, dur, _TS())
    for t in host:
        span = next((x for x in sp if x["edge"] <= t["end"] and x["end"] > t["start"]
                     and not x.get("inner")), None)
        assert span is not None and span["start"] <= t["start"] + 1e-6, f"{t} -> {span}"


@prop("talk_spans: spans never overlap, are time-ordered, and never start before 0")
@PROFILE
@given(case=_show_clock(), extra=st.lists(st.tuples(st.floats(min_value=0, max_value=1500),
                                                     st.floats(min_value=1, max_value=60)),
                                           max_size=5))
def _p_spans_disjoint(case, extra):
    music, host, dur = case
    turns = host + [{"start": a, "end": a + d, "speaker": 0} for a, d in extra]
    sp = _talk_spans(music, turns, dur, _TS())
    assert all(x["start"] >= 0 for x in sp)
    assert all(p["end"] <= q["start"] + 1e-6 for p, q in zip(sp, sp[1:])), f"overlap: {sp}"



@prop("talk_spans: the show's head is decoded from just before its first talky voice")
@PROFILE
@given(r0=st.floats(min_value=20.0, max_value=120.0), at=st.floats(min_value=0.0, max_value=19.0),
       jingle=st.booleans())
def _p_spans_head(r0, at, jingle):
    # The head gap [0, r0) has no music before it; a jingle at 0 s derailed the decode
    # (fmd2005, lost since July). The head span starts _HEAD_PAD_S (1.5 s) before the first
    # TALKY voice in it — never after that voice, never before 0, and at 0 when the voice is
    # already within the pad.
    music = {"segmentation": {"engine": "vad", "regions": [{"start": r0, "end": r0 + 200.0}]}}
    turns = [{"start": at, "end": r0 - 1.0, "speaker": 0},
             {"start": r0 + 210.0, "end": r0 + 260.0, "speaker": 0}]
    if jingle:  # a singer inside the music: not talky, must not move the head
        turns.append({"start": r0 + 5.0, "end": r0 + 150.0, "speaker": 3})
    head = _talk_spans(music, turns, r0 + 300.0, _TS())[0]
    want = at - 1.5 if at > 1.5 else 0.0
    # talk_spans rounds to the millisecond
    assert abs(head["start"] - want) < 1e-3, f"voice at {at}: head starts {head['start']}"
    assert head["start"] <= at + 1e-3 and head["start"] >= 0.0


@st.composite
def _inner_clock(draw):
    """A show with a talky host (he fills every gap) plus turns dropped anywhere — inside
    regions, across edges, short and long, his and a singer's."""
    music, host, dur = draw(_show_clock())
    regs = music["segmentation"]["regions"]
    extra = []
    for _ in range(draw(st.integers(min_value=0, max_value=6))):
        # The host may talk anywhere; the singer only sings inside the music — an earlier draw
        # let random "singer" turns fill the gaps until he WAS talky, which is not a singer.
        who = draw(st.sampled_from([0, 7]))
        if who == 0:
            a = draw(st.floats(min_value=0.0, max_value=dur))
            b = a + draw(st.floats(min_value=1.0, max_value=60.0))
        else:
            r = draw(st.sampled_from(regs))
            a = draw(st.floats(min_value=r["start"], max_value=r["end"] - 1.0))
            b = min(r["end"], a + draw(st.floats(min_value=1.0, max_value=60.0)))
        extra.append({"start": round(a, 2), "end": round(b, 2), "speaker": who})
    singer = [{"start": r["start"] + 1, "end": r["end"] - 1, "speaker": 7} for r in regs]
    return music, host + extra + singer, dur


@prop("talk_spans: an inner span lies wholly in one region, is >= 15 s, and is the host's turn")
@PROFILE
@given(case=_inner_clock())
def _p_inner_spans(case):
    music, turns, dur = case
    regs = [(r["start"], r["end"]) for r in music["segmentation"]["regions"]]
    host = {(t["start"], t["end"]) for t in turns if t["speaker"] == 0}
    for x in _talk_spans(music, turns, dur, _TS()):
        if not x.get("inner"):
            continue
        assert x["end"] - x["start"] >= 15.0 - 1e-6, f"short: {x}"
        assert any(r0 < x["start"] and x["end"] < r1 for r0, r1 in regs), f"not inside: {x}"
        mine = any(abs(a - x["start"]) < 1e-3 and abs(b - x["end"]) < 1e-3 for a, b in host)
        assert mine, f"not a host turn (a singer's?): {x}"


# --------------------------------------------------------------------------------------
# tracks.py — SPEC-0030 B: a song owns every block it was heard in, and only its own
# --------------------------------------------------------------------------------------
# The catalogue carries the collisions that broke REC-8558e656: two songs sharing a FIRST
# title word under different artists (Golinski *Bloody* / Supertramp *Bloody Well Right* —
# one run, labelled Golinski, Supertramp published "Unidentified"), and one artist's numbered
# pieces that Shazam alternates between (Philip Glass), which must stay ONE song.
# /code-review added the neighbours the first draft let through: one artist's titles sharing an
# apostrophe word (*I'm Down* / *I Feel Fine* — `_norm` once split «I'm» into «i»), a title
# chain that is not transitive (Help!/Beatles ~ Help!/Deep Purple ~ Help Me/Deep Purple), and a
# title that is nothing but brackets.
_SONGS = [("Bloody", "The Golinski Brothers"), ("Bloody Well Right", "Supertramp"),
          ("Love Me Do", "The Beatles"), ("Love Story", "Taylor Swift"),
          ("Poptones (BBC Radio 1 John Peel Session)", "Public Image Ltd."),
          ("Four Horseman", "The Clash"), ("I'm Down", "The Beatles"),
          ("I Feel Fine", "The Beatles"), ("Help!", "The Beatles"), ("Help!", "Deep Purple"),
          ("Help Me", "Deep Purple"), ("(Untitled)", "Aphex Twin")]


@st.composite
def _tiling_case(draw):
    """Blocks (contiguous runs = one region cut at energy dips, or separated by talk gaps),
    each holding 0-3 windows of ONE song or none. Windows are 20 s, sorted, inside the block."""
    from app.pipeline.types import SongBlock, WindowMatch
    n = draw(st.integers(min_value=2, max_value=6))
    t, blocks, matches, owner = 0.0, [], [], []
    for _ in range(n):
        t += draw(st.sampled_from([0.0, 0.0, 12.0, 25.0]))      # 0 = an energy cut, else talk
        dur = draw(st.floats(min_value=45.0, max_value=200.0))
        b = SongBlock(round(t, 2), round(t + dur, 2))
        blocks.append(b)
        song = draw(st.one_of(st.none(), st.sampled_from(_SONGS)))
        owner.append(song)
        if song:
            k = draw(st.integers(min_value=1, max_value=3))
            starts = sorted(draw(st.lists(st.floats(min_value=b.start, max_value=b.end - 20.0),
                                          min_size=k, max_size=k)))
            matches += [WindowMatch(round(s0, 2), round(s0 + 20.0, 2), song[0], song[1])
                        for s0 in starts]
        t = b.end
    return blocks, sorted(matches, key=lambda m: m.start), owner


def _tracks_over(tracks, b):
    mid = (b.start + b.end) / 2
    return [t for t in tracks if float(t["start_sec"]) <= mid < float(t["end_sec"])]


_TCFG = SimpleNamespace(music_min_block_s=15.0, music_min_track_s=30.0)


@prop("build_tracks: a block holding only song X's windows is published as X, never "
      "'Unidentified' and never another song")
@PROFILE
@given(case=_tiling_case())
def _p_block_named_by_its_windows(case):
    from app.pipeline.tracks import build_tracks
    blocks, matches, owner = case
    tracks = build_tracks(matches, blocks, None, 16000, _TCFG)
    for b, song in zip(blocks, owner):
        if not song:
            continue
        from app.pipeline.tracks import same_song
        mine = [i for i, m in enumerate(matches) if b.start <= m.start < b.end]
        lone = False
        if len(mine) == 1 and 0 < mine[0] < len(matches) - 1:
            # ONE window whose two neighbours heard one other song is treated as a Shazam
            # mis-ID (`_song_groups` smoothing, F1/F4). Its block may then be left UNNAMED —
            # never given the neighbours' title (loss beats invention).
            p, n = matches[mine[0] - 1], matches[mine[0] + 1]
            lone = (same_song(p.title, p.artist, n.title, n.artist)
                    and not same_song(p.title, p.artist, song[0], song[1]))
        over = _tracks_over(tracks, b)
        assert over or lone, f"no track over {b} ({song[0]})"
        for t in over:
            ok = (t.get("title") == song[0]) or (lone and not t.get("title"))
            assert ok, (
                f"{b} holds only {song[0]!r} windows but is published as {t.get('title')!r}")


@prop("build_tracks: a block with no window is never given a title (loss beats invention)")
@PROFILE
@given(case=_tiling_case())
def _p_windowless_block_stays_unnamed(case):
    from app.pipeline.tracks import build_tracks
    blocks, matches, owner = case
    tracks = build_tracks(matches, blocks, None, 16000, _TCFG)
    for b, song in zip(blocks, owner):
        if song:
            continue
        for t in _tracks_over(tracks, b):
            assert not t.get("title"), f"{b} has no window but is published as {t['title']!r}"


_tword = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=8).filter(
    lambda w: w not in {"the", "a", "an", "le", "la", "les", "el", "los", "il", "lo"})


@prop("same_song: a different artist with a different whole title is never the same song, "
      "even when the first title word is shared")
@PROFILE
@given(first=_tword, rest_a=st.lists(_tword, max_size=3), rest_b=st.lists(_tword, max_size=3),
       art_a=_tword, art_b=_tword, tag=st.sampled_from(["", " (Live)", " - Remastered 2009"]))
def _p_same_song_needs_title_or_artist(first, rest_a, rest_b, art_a, art_b, tag):
    from app.pipeline.tracks import dedup_tracks, same_song, song_key
    from app.pipeline.types import WindowMatch
    ta, tb = " ".join([first, *rest_a]), " ".join([first, *rest_b]) + tag
    assume(song_key(ta) != song_key(tb) and art_a != art_b)
    assert not same_song(ta, art_a, tb, art_b), (ta, art_a, tb, art_b)
    assert same_song(ta, art_a, tb, art_b) == same_song(tb, art_b, ta, art_a), "not symmetric"
    # …and through the production entry point: two windows, two runs.
    ms = [WindowMatch(0.0, 20.0, ta, art_a), WindowMatch(60.0, 80.0, tb, art_b)]
    assert len(dedup_tracks(ms)) == 2, (ta, art_a, tb, art_b)


@prop("same_song: every non-blank title is the same song as itself (reflexive) — even «A», "
      "«The», «(Untitled)»")
@PROFILE
@given(title=st.one_of(
    st.sampled_from(["A", "The", "a", "The The", "(Untitled)", "[Live]", " - ", "I'm", "An"]),
    st.text(alphabet="abcdefghijklmnopqrstuvwxyz '()[]-", min_size=1, max_size=20)),
       artist=st.one_of(st.none(), _tword))
def _p_same_song_reflexive(title, artist):
    from app.pipeline.tracks import same_song
    assume(any(ch.isalnum() for ch in title))
    assert same_song(title, artist, title, artist), repr(title)


@prop("song_key: a session / remaster tag never makes one recording two songs")
@PROFILE
@given(words=st.lists(_tword, min_size=1, max_size=4),
       tag=st.sampled_from([" (BBC Radio 1 John Peel Session)", " [Live]", " - Remastered 2009",
                            " (Remastered 2009)"]))
def _p_song_key_ignores_tags(words, tag):
    from app.pipeline.tracks import song_key
    t = " ".join(words)
    assume(song_key(t))
    assert song_key(t + tag) == song_key(t), (t, tag)


@prop("_song_groups: no run holds two windows of different artists AND different titles "
      "(except a smoothed lone outlier) — a chain may not walk from one song to another")
@PROFILE
@given(seq=st.lists(st.sampled_from(_SONGS), min_size=2, max_size=8))
def _p_runs_never_chain(seq):
    from app.pipeline.tracks import _song_groups, same_song
    from app.pipeline.types import WindowMatch
    ms = [WindowMatch(60.0 * i, 60.0 * i + 20.0, t, a) for i, (t, a) in enumerate(seq)]
    idx = {id(m): i for i, m in enumerate(ms)}

    def smoothed(i):
        return (0 < i < len(ms) - 1
                and same_song(ms[i - 1].title, ms[i - 1].artist, ms[i + 1].title, ms[i + 1].artist)
                and not same_song(ms[i].title, ms[i].artist, ms[i - 1].title, ms[i - 1].artist))

    for g in _song_groups(ms):
        real = [m for m in g if not smoothed(idx[id(m)])]
        for x in real:
            for y in real:
                ok = same_song(x.title, x.artist, y.title, y.artist) or x.artist == y.artist
                assert ok, f"one run: {x.title}/{x.artist} + {y.title}/{y.artist}"


@prop("_song_groups: X ~ Y ~ Z with X !~ Z never makes one run of all three (no chaining)")
@PROFILE
@given(title=st.lists(_tword, min_size=1, max_size=3), a1=_tword, a2=_tword,
       n=st.integers(min_value=2, max_value=9), reps=st.integers(min_value=1, max_value=3))
def _p_no_chain_through_a_shared_neighbour(title, a1, a2, n, reps):
    # X = (T, A1), Y = (T, A2) — same title; Z = (T n, A2) — same artist, numbered variant of Y.
    # X~Y and Y~Z hold, X~Z does not (different artist, different title): the shape of
    # Help!/Beatles ~ Help!/Deep Purple ~ Help Me/Deep Purple.
    from app.pipeline.tracks import _song_groups, same_song
    from app.pipeline.types import WindowMatch
    t = " ".join(title)
    assume(a1 != a2)
    x, y, z = (t, a1), (t, a2), (f"{t} {n}", a2)
    assert same_song(*x, *y) and same_song(*y, *z) and not same_song(*x, *z)
    seq = [x] * reps + [y] * reps + [z] * reps
    ms = [WindowMatch(60.0 * i, 60.0 * i + 20.0, ti, ar) for i, (ti, ar) in enumerate(seq)]
    for g in _song_groups(ms):
        kinds = {(m.title, m.artist) for m in g}
        assert not ({x, z} <= kinds), f"one run holds {x} and {z}: {kinds}"


@prop("build_tracks: a block where Shazam heard only a smoothed-away outlier never takes the "
      "neighbours' title")
@PROFILE
@given(pair=st.permutations(list(range(len(_SONGS)))).map(lambda p: p[:2]),
       ny=st.integers(min_value=1, max_value=3), gap=st.sampled_from([0.0, 15.0]))
def _p_outlier_block_not_renamed(pair, ny, gap):
    from app.pipeline.tracks import build_tracks, same_song
    from app.pipeline.types import SongBlock, WindowMatch
    y, x = _SONGS[pair[0]], _SONGS[pair[1]]
    assume(not same_song(*x, *y))
    b1 = SongBlock(0.0, 60.0 * ny + 10.0)
    b2 = SongBlock(b1.end + gap, b1.end + gap + 60.0)
    b3 = SongBlock(b2.end + gap, b2.end + gap + 60.0 * ny + 10.0)
    ms = ([WindowMatch(b1.start + 5 + 60 * i, b1.start + 25 + 60 * i, *y) for i in range(ny)]
          + [WindowMatch(b2.start + 20, b2.start + 40, *x)]
          + [WindowMatch(b3.start + 5 + 60 * i, b3.start + 25 + 60 * i, *y) for i in range(ny)])
    tracks = build_tracks(ms, [b1, b2, b3], None, 16000, _TCFG)
    for t in _tracks_over(tracks, b2):
        assert t.get("title") != y[0], f"{x[0]!r}'s block published as {t['title']!r}"


@prop("dedup_tracks: one artist's alternating numbered pieces stay one run (Philip Glass)")
@PROFILE
@given(seq=st.lists(st.sampled_from(["Metamorphosis 1", "Metamorphosis 5"]),
                    min_size=2, max_size=6))
def _p_same_artist_numbered_pieces_one_run(seq):
    from app.pipeline.tracks import dedup_tracks
    from app.pipeline.types import WindowMatch
    ms = [WindowMatch(60.0 * i, 60.0 * i + 20.0, title, "Philip Glass")
          for i, title in enumerate(seq)]
    assert len(dedup_tracks(ms)) == 1, [m.title for m in ms]


print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} propert(ies) of {CHECKS}")
    for f in FAILURES:
        print(f"  - {f}")
    sys.exit(1)
print(f"verify_text_properties: OK ({CHECKS} properties x {PROFILE.max_examples} cases)")

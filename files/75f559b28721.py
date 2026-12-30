"""Unit checks for the Whisper subtitle-credit filter (worker/app/pipeline/hallucinations.py).

Pure — no DB, no network, no model. Run in the worker venv:
  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_hallucinations_unit.py
"""

import sys

from app.pipeline.hallucinations import (
    drop_hallucinations,
    is_hallucination,
    strip_leading_boilerplate,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

checks = 0


def ok(cond: bool, label: str) -> None:
    global checks
    assert cond, f"FAIL: {label}"
    checks += 1
    print(f"  ok: {label}")


# --- 1. every form ACTUALLY observed in the archive must be caught -------------------
# (verbatim from `transcripts`: REC-0bfb5676 and REC-f9cae424, 9 rows)
OBSERVED = [
    "Субтитры сделал",
    "Субтитры сделал DimaTorzok",
    "DimaTorzok",
    "Продолжение следует...",
]
for text in OBSERVED:
    ok(is_hallucination(text), f"observed artifact caught: {text!r}")

# --- 2. other well-known Whisper boilerplate ----------------------------------------
for text in [
    "Редактор субтитров А.Синецкая",
    "Субтитры и перевод сделал Дмитрий Торжок",
    "Subtitles by the Amara.org community",
    "Thanks for watching!",
    "Подписывайтесь на канал!",
    "Subtítulos realizados por la comunidad de Amara.org",
]:
    ok(is_hallucination(text), f"known boilerplate caught: {text!r}")

# --- 3. REAL host speech must never be dropped (the false-positive guard) -----------
# Includes the genuine sentences that sit next to the artifacts in the same shows, plus
# adversarial cases where the boilerplate words appear INSIDE real speech.
REAL = [
    "Новейшие трэшовые королевы",
    "Новый альбом X-Girl называется Endangered Species",
    "Добрый вечер, друзья, микрофон Ака Дроицкий, в эфире программа «ФМ Достоевский»",
    "Слушаем песню Esaya",
    # the artifact's words used legitimately mid-sentence -> must survive
    "А продолжение следует сразу после новостей, никуда не уходите",
    "Мы говорили о том, что субтитры сделал не режиссёр, а его помощник",
    "Thanks for watching the show tonight, we have three more records to play",
    "This is Henry Rollins here for the next hour with Harmony In My Head",
]
for text in REAL:
    ok(not is_hallucination(text), f"real speech kept: {text[:46]!r}")

# --- 4. edge cases -------------------------------------------------------------------
ok(not is_hallucination(""), "empty text is not an artifact")
ok(not is_hallucination("   "), "blank text is not an artifact")
ok(not is_hallucination(None), "None is handled")

# --- 5. drop_hallucinations splits and preserves order + payload ---------------------
segs = [
    {"start": 14.7, "end": 16.7, "text": "Субтитры сделал"},
    {"start": 199.7, "end": 212.8, "text": "DimaTorzok"},
    {"start": 215.9, "end": 217.8, "text": "Новейшие трэшовые королевы"},
    {"start": 217.8, "end": 221.7, "text": "Новый альбом X-Girl"},
]
kept, dropped = drop_hallucinations(segs)
ok([s["text"] for s in dropped] == ["Субтитры сделал", "DimaTorzok"],
   "both REC-0bfb5676 opening artifacts are dropped")
ok([s["start"] for s in kept] == [215.9, 217.8], "real speech kept, in order")
ok(kept[0] is segs[2], "kept segments are the SAME objects (payload untouched)")
ok(drop_hallucinations([]) == ([], []), "empty input is safe")

# The point of dropping BEFORE block building: the artifact at 199.7 is only 3.1s from
# real speech at 215.9 -- under reading_block_gap_s (12s) -- so it would otherwise be
# merged into the same block and the show's first paragraph would open mid-sentence.
ok(segs[2]["start"] - segs[1]["end"] < 12.0,
   "the artifact sat inside the block-merge gap -> it WOULD have glued onto real speech")


# --- the patterns must not behave as PREFIX matchers -------------------------------------
# A trailing wildcard turned `fullmatch` into "starts with", so a real sentence merely
# opening with the boilerplate words was deleted from transcripts, reading, article and
# summary — permanently, with only a counter as evidence. Measured false positives:
for _fp in [
    "Субтитры к фильму мы обсуждали вчера вечером",
    "Субтитры сделал не режиссёр, а его помощник, и это важно",
    "Transcription by the studio was excellent tonight folks",
    "Subtitles by the band were projected behind the stage all night",
    "Thanks for watching the show tonight, we have three more records",
]:
    ok(not is_hallucination(_fp), f"real speech survives: {_fp[:38]}")

# ...while the boilerplate itself still goes. The last two could NEVER fire before: `_STRIP`
# removes the dot from "amara.org" before matching, so a pattern spelling it kept the dot.
for _tp in [
    "Субтитры сделал DimaTorzok",
    "Продолжение следует...",
    "Subtitles by the Amara.org community",
    "Captions by the Amara.org community",
    "Subtítulos realizados por la comunidad de Amara.org",
]:
    ok(is_hallucination(_tp), f"boilerplate still caught: {_tp[:38]}")

# --- the retro cleaner strips the credit and NOTHING else --------------------------------
ok(strip_leading_boilerplate("Субтитры сделал DimaTorzok новейшие трэшовые королевы")
   == "новейшие трэшовые королевы",
   "glued credit removed, the real words after it survive")
ok(strip_leading_boilerplate("Продолжение следует вообще критиковать существующую ситуацию")
   == "вообще критиковать существующую ситуацию", "fixed-phrase credit removed cleanly")
ok(strip_leading_boilerplate("Субтитры к фильму мы обсуждали вчера вечером")
   == "Субтитры к фильму мы обсуждали вчера вечером",
   "a real sentence opening with the word is left ALONE (no bare-word prefix rule)")
ok(strip_leading_boilerplate("Субтитры сделал DimaTorzok")
   == "Субтитры сделал DimaTorzok",
   "never empties a block — a whole-segment artifact is the filter's job, not the stripper's")


# --- decoder loops (REC-0f9d2aa6: a Spanish tango show) ------------------------------------
# Over music Whisper emitted "¡X! ¡X! ¡X! ¡X! ¡X! ¡X!" at confidence 0.72 — the subtitle-credit
# family in another shape: confident output about nothing. The rule is deliberately narrow.
for _loop in ["¡X! ¡X! ¡X! ¡X! ¡X! ¡X!", "¡X! ¡X!", "x x x", "А а а"]:
    ok(is_hallucination(_loop), f"decoder loop dropped: {_loop[:30]}")
for _real in ["¡X!", "No, no, no", "Нет, нет", "Я я согласен с этим", "a b c",
              "Pasa el bombón mordiendo el duende"]:
    ok(not is_hallucination(_real), f"NOT a loop, kept: {_real[:30]}")


# --- B2: a letter held for four characters is not a word ------------------------------
# REC-0f9d2aa6 published «Де тууууу кааааааааааааааааааааааа.» as HOST SPEECH over a song.
# `_is_degenerate_loop` wants the same one-character TOKEN repeated; here the repetition is
# inside the tokens, so it walked straight through.
for _t in (
    "Де тууууу кааааааааааааааааааааааа.",
    "кааааааааааааааааааааааа",
    "ааааа ооооо",
):
    ok(is_hallucination(_t), f"stretched run dropped: {_t[:28]!r}")

# The filter may only remove what it RECOGNISES — real speech carrying one interjection,
# or ordinary doubled letters, must survive. This is the half that makes the rule safe.
for _t in (
    "Ураааа, мы победили в этом матче",
    "нет, нет, нет",
    "no, no, no",
    "Программа длинная, ссора была неизбежна",
    "Теперь испанская группа Martires Del Compas",
):
    ok(not is_hallucination(_t), f"real speech kept: {_t[:32]!r}")

# The stretched-run rule DELETES a segment, so its false positives are the expensive half.
# Both of these were shipped as dropped by the first version of the rule (found in review):
#   - two held-out letters among five tokens took «мы победили» with them;
#   - a phone number is not a decoder loop — digits are excluded from the pattern now.
for _t in (
    "Ааааа, мммм, понятно, мы победили",
    "Звоните 1000000 или 2000000",
    "Аааа, ммм, это очень хорошая пластинка, слушаем",
):
    ok(not is_hallucination(_t), f"real speech survives the stretched rule: {_t[:34]!r}")

print(f"\nverify_hallucinations_unit: OK ({checks} checks)")

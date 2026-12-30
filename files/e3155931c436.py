"""Offline unit checks for ADR-0040 name recovery (worker/app/pipeline/namefix.py).

Pure — no DB, no network. Run in the worker venv:
  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_namefix_unit.py
"""

import sys

from app.pipeline.namefix import (
    MIN_SCORE,
    propose_name_fixes,
    similarity,
    skeleton,
    transliterate,
)
from app.pipeline.namefix_apply import _with_confirmed_overrides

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


# --- 1. the real garbled forms from REC-0496f4db must beat the threshold ------------
TRUE_PAIRS = [
    ("Пичес", "Peaches"), ("Фадерфакер", "Fatherfucker"),
    ("Томстаун Бэйби", "Tombstone, Baby"), ("Префьюз 73", "Prefuse 73"),
    ("Бьёрк", "Björk"), ("Оуму Сангаре", "Oumou Sangaré"),
    ("Кула Шейкер", "Kula Shaker"),
]
worst = min(similarity(ru, latin) for ru, latin in TRUE_PAIRS)
ok(worst >= MIN_SCORE, f"every real ASR-garbled pair scores >= {MIN_SCORE} (worst {worst:.3f})")

# --- 2. unrelated names must stay well below ---------------------------------------
FALSE_PAIRS = [
    ("Пичес", "Oumou Sangaré"), ("Пичес", "Sparky D"), ("Пичес", "Prefab Sprout"),
    ("Фадерфакер", "Tombstone, Baby"), ("Бьёрк", "Peaches"),
    ("Хеллфайр", "Peaches"), ("Морна", "Oumou Sangaré"),
]
best_false = max(similarity(ru, latin) for ru, latin in FALSE_PAIRS)
ok(best_false < MIN_SCORE, f"no unrelated pair reaches the threshold (best {best_false:.3f})")
ok(best_false < worst - 0.15, "true/false bands stay separated by a wide margin")

# --- 3. helpers ---------------------------------------------------------------------
ok(transliterate("Бьёрк") == "berk" and skeleton("Пичес") == skeleton("Peaches"),
   "transliteration + skeleton fold the alphabets together")
ok(similarity("Ди", "D") == 0.0, "too-short tokens never match (min skeleton length)")

# --- 4. end-to-end on the real sentence ---------------------------------------------
TEXT = ("И начнёт наша старая подруга, имеющая кличку Пичес, канадская девушка, "
        "выпустила второй альбом, называется альбом «Фадерфакер». "
        "С ним мы послушаем песню «Томстаун Бэйби».")
blocks = [{"t": 20.0, "end": 46.0, "kind": "speech", "segment_type": "host_speech",
           "text": TEXT}]
tracks = [{"start_sec": 46.0, "end_sec": 262.0, "artist": "Peaches",
           "title": "Tombstone, Baby", "album": "Fatherfucker"}]
props = propose_name_fixes(blocks, tracks)
ok(len(props) == 1, "the announcement block yields one proposal")
fixed = props[0].text
ok("Peaches" in fixed and "Fatherfucker" in fixed and "Tombstone, Baby" in fixed,
   "artist, album and title are all recovered from the recording's own tracklist")
ok("Пичес" not in fixed and "Фадерфакер" not in fixed and "Томстаун" not in fixed,
   "the garbled forms are gone from the proposed text")
ok(all(f.source == "track" for f in props[0].fixes),
   "matches are credited to the tracklist (source A)")
ok("канадская девушка" in fixed and "старая подруга" in fixed,
   "ordinary prose is untouched — only name-shaped spans are replaced")

# --- 5. hard negatives ---------------------------------------------------------------
far = propose_name_fixes(
    [{"t": 4000.0, "end": 4030.0, "kind": "speech", "segment_type": "host_speech",
      "text": "И тут на сцену вышел Пичес."}],
    tracks,  # the Peaches track plays at 46s — an hour away
)
ok(far == [], "a name far from the track is NOT corrected (proximity is required)")

lyrics = propose_name_fixes(
    [{"t": 20.0, "end": 46.0, "kind": "speech", "segment_type": "sung_lyrics",
      "text": "Пичес, Пичес, Фадерфакер"}], tracks)
ok(lyrics == [], "lyrics blocks are never rewritten (announcements only)")

lower = propose_name_fixes(
    [{"t": 20.0, "end": 46.0, "kind": "speech", "segment_type": "host_speech",
      "text": "это просто песочные часы и печенье"}], tracks)
ok(lower == [], "lowercase prose is never matched")

# --- 6. source B: the canon rescues a name with no track nearby ----------------------
canon = propose_name_fixes(
    [{"t": 4000.0, "end": 4030.0, "kind": "speech", "segment_type": "host_speech",
      "text": "Дальше у нас Кула Шейкер."}],
    tracks, canon_names=["Kula Shaker", "Peaches", "Oumou Sangaré"],
)
ok(len(canon) == 1 and "Kula Shaker" in canon[0].text
   and canon[0].fixes[0].source == "canon",
   "the artists canon recovers a name with no track nearby (source B)")

# --- 7. the two REAL false positives from REC-0496f4db must stay rejected ------------
# "Лори" (Laurie Anderson) matched Lou Reed at 0.89 and "Верде" (Cape Verde, a place)
# matched Weirdos at 0.91 — single-word fragments finding a lookalike in the big canon.
fp_canon = propose_name_fixes(
    [{"t": 700.0, "end": 760.0, "kind": "speech", "segment_type": "host_speech",
      "text": "Тут была Лори, а потом Кабо Верде и острова."}],
    [], canon_names=["Lou Reed", "Weirdos", "Cape Verde", "Peaches"],
)
ok(fp_canon == [], "single-word fragments never match the canon (the two real FPs)")

still_works = propose_name_fixes(
    [{"t": 700.0, "end": 760.0, "kind": "speech", "segment_type": "host_speech",
      "text": "Дальше играет Лори Андерсон."}],
    [], canon_names=["Laurie Anderson", "Lou Reed"],
)
ok(len(still_works) == 1 and "Laurie Anderson" in still_works[0].text,
   "…while a full two-word name still resolves against the canon")

# --- 8. a glued one-letter preposition is not swallowed ------------------------------
glued = propose_name_fixes(
    [{"t": 1200.0, "end": 1230.0, "kind": "speech", "segment_type": "host_speech",
      "text": "Уму Сангаре с новым альбомом."}],
    [{"start_sec": 1240.0, "end_sec": 1400.0, "artist": "Oumou Sangaré",
      "title": "Yala", "album": "Oumou"}],
)
ok(len(glued) == 1 and "Oumou Sangaré с новым альбомом" in glued[0].text,
   "the trailing preposition survives the replacement")

# --- 9. a CONFIRMED track_override folds onto the stale raw track (REC-0496f4db) ----
# The raw `tracks` row keeps Shazam's identity forever (overrides live in a separate
# table, applied only at read time) — namefix must see the CORRECTED identity, or a
# human fix stays invisible to every other mention of that same artist nearby.
raw = [{"start_sec": 1269.0, "end_sec": 1346.0, "artist": "Sparky D",
        "title": "Never Ran, Never Will (Acapella Vocal)", "album": "This Is Sparky D's World"}]
overrides = [{"start_sec": 1269.0, "end_sec": 1346.0, "artist": "Prefuse 73",
              "title": "The End of Biters - International", "album": "One Word Extinguisher",
              "status": "confirmed"}]
merged = _with_confirmed_overrides(raw, overrides)
ok(merged[0]["artist"] == "Prefuse 73", "a confirmed override replaces the stale Shazam artist")
ok(raw[0]["artist"] == "Sparky D", "the raw track list passed in is never mutated")

# a PROPOSED (not yet confirmed) override must NOT be used as evidence — a human hasn't
# vouched for it yet, so trusting it here would let one unverified guess launder another.
proposed_only = _with_confirmed_overrides(raw, [{**overrides[0], "status": "proposed"}])
ok(proposed_only[0]["artist"] == "Sparky D", "an unconfirmed proposal is not folded in")

# no overrides at all -> passthrough, no needless copying.
ok(_with_confirmed_overrides(raw, []) is raw, "no overrides -> the same list, untouched")

nearby_fix = propose_name_fixes(
    [{"t": 1217.0, "end": 1268.0, "kind": "speech", "segment_type": "host_speech",
      "text": "Новый альбом «Префьюз 73» называется «One Word Extinguisher»."}],
    merged,
)
ok(len(nearby_fix) == 1 and "Prefuse 73" in nearby_fix[0].text,
   "…and once folded in, a nearby garbled mention resolves against it")


# --- the replacement must not eat real words -----------------------------------------------
# A window of prose ("Пичес и её") used to score 0.909 against "Peaches" and, being LONGER,
# beat the bare "Пичес" — the replacement then deleted "и её" and the studio showed the editor
# a plausible `Пичес и её → Peaches` diff to publish. A name run is capitalised THROUGHOUT.
_swallow = propose_name_fixes(
    [{"t": 100.0, "end": 160.0, "kind": "speech",
      "text": "Пичес и её новый альбом. Слушаем Пичес прямо сейчас."}],
    [{"start_sec": 120.0, "end_sec": 200.0, "artist": "Peaches", "title": "Tombstone, Baby"}],
    [],
)
ok(len(_swallow) == 1 and _swallow[0].text
   == "Peaches и её новый альбом. Слушаем Peaches прямо сейчас.",
   "the name is corrected and the ordinary words around it survive")
ok(all(f.original == "Пичес" for f in _swallow[0].fixes),
   "only the name-shaped span is proposed, not a prose window")

# ...and it must not fire INSIDE a longer word: `str.replace` is unanchored.
_inside = propose_name_fixes(
    [{"t": 100.0, "end": 160.0, "kind": "speech", "text": "Пичесленд и Пичес рядом."}],
    [{"start_sec": 120.0, "end_sec": 200.0, "artist": "Peaches", "title": "Tombstone, Baby"}],
    [],
)
ok(_inside[0].text == "Пичесленд и Peaches рядом.",
   "word-bounded replacement leaves a longer word containing the name alone")


# --- A2 gates: what the proposal pass must NOT offer -----------------------------------
# Both are live cases from the three processed shows, found by dry-running the pass 2026-09-10.
BLK = [{"t": 0.0, "end": 30.0, "kind": "speech", "segment_type": "host_speech",
        "text": "Группа Зоопарк, песня Иллюзия, отличная вещь"}]

# 1. A LOCAL act: the track's own title and album are Cyrillic, so its Latin `artist` is
#    Shazam's romanization. «Зоопарк» IS the band's name — rewriting it to "Zoopark" turns a
#    Russian name into a foreign one in Russian speech.
local = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Zoopark",
          "title": "Мария", "album": "Иллюзии"}]
props = propose_name_fixes(BLK, local)
ok(not props, f"A2: a local act's romanized artist is not proposed — {props}")

# 2. An INFLECTION is not a recovery: «Иллюзия» -> «Иллюзии» matches an album's nominative
#    and breaks the sentence. The track here is Latin-titled so gate 1 stays out of the way —
#    the first draft of this check used a Cyrillic title, which gate 1 already emptied, so it
#    passed against its own mutant and proved nothing.
infl = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Latin Act",
         "title": "Illusion", "album": "Иллюзии"}]
got_infl = propose_name_fixes(BLK, infl)
ok(not got_infl, f"A2: an inflection of the same word is not a recovery — {got_infl}")

# 2a. but a MISSPELLING in the same script still is one — this is A1's family and the larger
#     half of the garbling population on a Russian archive.
mis = [{"t": 0.0, "end": 30.0, "kind": "speech", "segment_type": "host_speech",
        "text": "Играла Гражданская Абарона, прекрасно"}]
got_mis = propose_name_fixes(mis, [], ["Гражданская оборона"])
ok(got_mis and "Гражданская оборона" in got_mis[0].text,
   f"A2: a same-script MISSPELLING is still recovered — {got_mis}")

# 2d. a foreign act whose album Shazam returned in Cyrillic keeps its TITLE recovery: gate 1
#     drops only the artist field, not the row.
foreign_cyr = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Pierre Bastien",
                "title": "Eloj Du Piqueupe", "album": "Сборник французской музыки"}]
got_fc = propose_name_fixes(
    [{"t": 0.0, "end": 30.0, "kind": "speech", "segment_type": "host_speech",
      "text": "Играл Пьер Бастиен, песня Элож Дю Пикёп"}], foreign_cyr)
ok(got_fc and "Eloj Du Piqueupe" in got_fc[0].text,
   f"A2: a Cyrillic album does not cost the row its other recoveries — {got_fc}")

# 2b. The same-script rule has to hold on its own, not merely as a side effect of gate 1.
#     A track whose ARTIST is Cyrillic passes the local-act test (its title/album are Latin)
#     and would still offer a same-script "recovery".
cyr_artist = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Иллюзии",
               "title": "Maria", "album": "Blue"}]
got_ca = propose_name_fixes(BLK, cyr_artist)
ok(not got_ca, f"A2: an inflection from a Cyrillic ARTIST is refused — {got_ca}")

# 2c. and the same for the canon pool (source B), which never sees a track at all. It needs a
#     MULTI-WORD phrase — `CANON_MIN_WORDS` keeps single words off the canon path, which made
#     the first draft of this check inert against its own mutant.
CANON_BLK = [{"t": 0.0, "end": 30.0, "kind": "speech", "segment_type": "host_speech",
              "text": "Играла группа Аквариум Живая, отличная вещь"}]
got_canon = propose_name_fixes(CANON_BLK, [], ["Аквариум Живой"])
ok(not got_canon, f"A2: an inflection from the CANON pool is refused too — {got_canon}")

# 2e-2h. Four more live cases from the first --write run on N175 (2026-09-10). Every one of
# them was written into the moderator queue and would have been one click from the archive.
def HOST(t):
    return [{"t": 0.0, "end": 30.0, "kind": "speech",
             "segment_type": "host_speech", "text": t}]
TT = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Towa Tei & UA",
       "title": "Last Century Modern", "album": "Sound Museum"}]
got_tt = propose_name_fixes(HOST("Японец по имени Тобо Тэй, кстати говоря"), TT)
ok(not got_tt, f"A2: a person is not the duo he recorded with (ADR-0016 §5) — {got_tt}")

SN = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "The Blue Hawaiians",
       "title": "Savage Night", "album": "Savage Night"}]
got_sn = propose_name_fixes(HOST("Альбом Savage Night, прекрасная запись"), SN)
ok(not any("Альбом" not in p.text for p in got_sn),
   f"A2: a replacement never deletes «Альбом» from the sentence — {got_sn}")

SC = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Scarnella",
       "title": "The Most Useless Thing", "album": "Scarnella"}]
got_sc = propose_name_fixes(HOST("Скандальный этот проект, конечно"), SC)
ok(not got_sc, f"A2: a Russian ADJECTIVE is a description, not a name — {got_sc}")

NA = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Wafir",
       "title": "Lluvia", "album": "Nilo Azul"}]
got_na = propose_name_fixes(HOST("Играет Нилса Клайна гитара"), NA)
ok(not got_na, f"A2: a one-word name does not become a two-word album at 0.83 — {got_na}")

# ...and the cross-width floor has to sit BETWEEN the wrong one and the right one: «Элвиса»
# -> "El Vez" is the same 1-word-to-2 shape as «Нилса» -> "Nilo Azul" and scores 0.91, so a
# floor set any higher than that throws away a correct recovery.
EV = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "El Vez",
       "title": "Never Been to Spain", "album": "Graciasland"}]
got_ev = propose_name_fixes(HOST("Пластинка Элвиса, отличная вещь"), EV)
ok(got_ev and "El Vez" in got_ev[0].text,
   f"A2: a 1-to-2 match at 0.91 survives the cross-width floor — {got_ev}")

# ...while the like-for-like matches BELOW the base floor survive: raising MIN_SCORE instead
# would have cost three correct proposals to remove two wrong ones.
CR = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Cheikha Rimitti",
       "title": "Nouar", "album": "Sidi Mansour"}]
got_cr = propose_name_fixes(HOST("Пела Шейка Ремити, великая женщина"), CR)
ok(got_cr and "Cheikha Rimitti" in got_cr[0].text,
   f"A2: a 2-to-2 match at 0.80 is still recovered — {got_cr}")

# 2i-2j. From the second --write run: one block named the artist AND the man he imitates.
EVZ = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "El Vez",
        "title": "Never Been to Spain", "album": "Graciasland"}]
got_evz = propose_name_fixes(
    HOST("о мексиканском артисте, который изображает Элвиса, а зовут его Эльвез"), EVZ)
ok(got_evz and "Эльвез" not in got_evz[0].text and "Элвиса" in got_evz[0].text,
   f"A2: the imitated man keeps his name; only the ARTIST is corrected — {got_evz}")

# ...but the SAME name said twice in one block is corrected both times: «Пьер Бастиен» and
# «Пьера Бастиена» differ by 0.005, which is noise, so score alone would have dropped one and
# left the block half-corrected.
PB2 = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Pierre Bastien",
        "title": "Eloj Du Piqueupe", "album": "Musiques Paralloidres"}]
got_pb2 = propose_name_fixes(
    HOST("Играл Пьер Бастиен, запись Пьера Бастиена прекрасна"), PB2)
ok(got_pb2 and got_pb2[0].text.count("Pierre Bastien") == 2,
   f"A2: one name said twice is corrected twice — {got_pb2}")

# 3. and the wins must survive both gates — a foreign act, everything Latin.
win = [{"t": 0.0, "end": 30.0, "kind": "speech", "segment_type": "host_speech",
        "text": "Играл Пьер Бастиен, прекрасная запись"}]
wt = [{"start_sec": 40.0, "end_sec": 200.0, "artist": "Pierre Bastien",
       "title": "Eloj Du Piqueupe", "album": "Musiques Paralloidres"}]
got = propose_name_fixes(win, wt)
ok(got and "Pierre Bastien" in got[0].text,
   f"A2: a foreign act is still recovered — {got}")

print(f"\nverify_namefix_unit: OK ({checks} checks)")

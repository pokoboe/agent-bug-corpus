"""Auto-romanize foreign proper nouns in the reading text — Concern A of the proper-noun
canonicalization redesign (2026-07-26, owner directive).

The reading text is refined IN-SCRIPT (the XLM-R punctuator truecases Cyrillic; the LLM refine is
explicitly told not to translate), so a Russian DJ's «Мэллоу»/«Эйрплейн»/«Си-кью» stay phonetic
Cyrillic even when we know the real act. Transliteration can't help — it produces "mellou", not
"Mellow" (measured). Only world knowledge can, so this pass asks the LLM (the same knowledge the
#3B announce recognizer uses) to MAP each foreign proper noun to its real Latin spelling, and
applies the substitutions to the block text directly — automatic, public, no override.
Russian/native names are left untouched. `temperature=0` → deterministic per input.

Safety: the LLM only produces the `{cyrillic -> latin}` MAP; code applies the substitutions
(word-bounded, longest-first), so the model can never rewrite or mangle the prose. Pure core
(`parse_names`/`build_map`/`apply_map`) + injected LLM for tests.
"""

import json
import re

from app.core.config import get_settings
from app.llm import get_llm
from app.pipeline.reading import chunk_speech_texts

_SYS = "You romanize foreign proper nouns in a Russian radio transcript."
_PROMPT = (
    "The text below is a Russian radio transcript. Find every FOREIGN (non-Russian) proper noun "
    "written phonetically in Cyrillic — band, artist, album, song, label, film, or place names — "
    "and give its real standard Latin/English spelling from your knowledge (e.g. «Мэллоу» -> "
    "Mellow, «Эйрплейн» -> Airplane, «Дрэгонфлай» -> Dragonfly, «Си-кью» -> CQ, «Пичес» -> "
    "Peaches). Do NOT include Russian names or ordinary words — only foreign proper names that "
    'actually appear. Return JSON of the exact form {"names": [{"cyrillic": "...", "latin": '
    '"..."}]}.\n\nText:\n'
)

_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")


def parse_names(raw: str) -> list[tuple[str, str]]:
    """Pure: parse the LLM output into `[(cyrillic, latin)]`, robust to array / {"names":[...]} /
    JSON embedded in prose."""
    try:
        data = json.loads(raw)
    except Exception:  # noqa: BLE001 — tolerate prose around the JSON
        m = re.search(r"[\[{].*[\]}]", raw or "", re.DOTALL)
        if not m:
            return []
        try:
            data = json.loads(m.group(0))
        except Exception:  # noqa: BLE001
            return []
    if isinstance(data, dict):
        # {"names": [...]} / {"tracks": [...]}, else the first list-valued key (the fallback
        # announce.parse_tracks already uses), else a plain {cyrillic: latin} map.
        if isinstance(data.get("names"), list):
            data = data["names"]
        elif isinstance(data.get("tracks"), list):
            data = data["tracks"]
        elif any(isinstance(v, list) for v in data.values()):
            data = next(v for v in data.values() if isinstance(v, list))
        elif data and all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
            return [(k.strip(), v.strip()) for k, v in data.items()]
        else:
            data = [data]
    out: list[tuple[str, str]] = []
    for d in data if isinstance(data, list) else []:
        if isinstance(d, dict):
            out.append(((d.get("cyrillic") or "").strip(), (d.get("latin") or "").strip()))
    return out


def build_map(pairs: list[tuple[str, str]]) -> dict[str, str]:
    """Pure: keep only real Cyrillic->Latin substitutions. Source must contain Cyrillic; target must
    be Latin (drops an LLM slip that echoed the Cyrillic back or returned another Cyrillic form)."""
    out: dict[str, str] = {}
    for cyr, lat in pairs:
        if not cyr or not lat or cyr == lat:
            continue
        if not _CYRILLIC.search(cyr) or _CYRILLIC.search(lat):
            continue
        out[cyr] = lat
    return out


def apply_map_n(text: str, mapping: dict[str, str]) -> tuple[str, int]:
    """Pure: as `apply_map`, but also returns how many substitutions were ACTUALLY made. The map
    is built once per show, so a name mapped from one chunk may not occur in a given block —
    `len(mapping)` counts names PROPOSED, not text CHANGED, and must not be reported as work."""
    total = 0
    for cyr in sorted(mapping, key=len, reverse=True):
        text, n = re.subn(rf"(?<!\w){re.escape(cyr)}(?!\w)", lambda _m, v=mapping[cyr]: v, text)
        total += n
    return text, total


def apply_map(text: str, mapping: dict[str, str]) -> str:
    """Pure: substitute each Cyrillic surface with its Latin form, longest-first (so a multi-word
    name wins over its parts), word-bounded (never inside a longer word). The replacement is passed
    as a function, so a backslash or group reference in the Latin form is never read as an
    re backreference."""
    return apply_map_n(text, mapping)[0]


async def romanize_blocks(blocks: list[dict], settings=None, language: str | None = None,
                          *, llm=None) -> tuple[list[dict], int]:
    """Rewrite foreign proper nouns in every speech block to their Latin spelling.

    Builds one global map over the host-speech chunks, then applies it to all speech blocks so the
    same name reads consistently everywhere. Returns (blocks, substitutions_applied).

    COPY-ON-WRITE, never in place: `runner._synthesize` hands the SAME block list to the
    announcement recognizer's Phase-C grounding, whose whole job is to check that a proposal is
    something the DJ REALLY said. Mutating these dicts would make that check validate LLM-authored
    text against itself — a romanize slip could then ground, resolve in MusicBrainz and land in
    `track_overrides` as a confident identity. Only the RETURNED list carries the rewrites.

    Russian only: the prompt asserts the text is a Russian transcript and its sole exclusion is
    "no Russian names", so on another Cyrillic-script language (uk/bg/sr/mk) that language's OWN
    proper nouns would read as foreign and be romanized away.
    """
    settings = settings or get_settings()
    if not (language or "").lower().startswith("ru"):
        return blocks, 0  # the prompt is Russian-specific — see the docstring
    speech = [b for b in blocks if b.get("kind") == "speech" and (b.get("text") or "").strip()]
    if not speech:
        return blocks, 0
    llm = llm or get_llm()
    mapping: dict[str, str] = {}
    for chunk in chunk_speech_texts(blocks, settings.synth_chunk_words):
        if not _CYRILLIC.search(chunk):  # nothing phonetic-Cyrillic to romanize
            continue
        try:
            raw = await llm.generate(_PROMPT + chunk, system=_SYS, format="json",
                                     temperature=0, num_predict=1024)
        except Exception:  # noqa: BLE001 — additive: a downed/slow LLM just leaves the text as-is
            continue
        mapping.update(build_map(parse_names(raw)))
    if not mapping:
        return blocks, 0
    out: list[dict] = []
    applied = 0
    for b in blocks:
        if b.get("kind") != "speech" or not (b.get("text") or "").strip():
            out.append(b)
            continue
        text, n = apply_map_n(b["text"], mapping)
        if n:
            nb = dict(b)  # copy ONLY what actually changed; the caller's dicts stay pristine
            nb["text"] = text
            out.append(nb)
            applied += n
        else:
            out.append(b)
    return out, applied

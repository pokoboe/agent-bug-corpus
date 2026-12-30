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
        data = data.get("names", data.get("tracks", [data]))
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


def apply_map(text: str, mapping: dict[str, str]) -> str:
    """Pure: substitute each Cyrillic surface with its Latin form, longest-first (so a multi-word
    name wins over its parts), word-bounded (never inside a longer word). The replacement is passed
    as a function so a `\\`/`\\g` in the Latin form is never interpreted as an re backreference."""
    for cyr in sorted(mapping, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(cyr)}(?!\w)", lambda _m, v=mapping[cyr]: v, text)
    return text


async def romanize_blocks(blocks: list[dict], settings=None, language: str | None = None,
                          *, llm=None) -> tuple[list[dict], int]:
    """Rewrite foreign proper nouns in every speech block to their Latin spelling (in place).
    Builds one global map over the host-speech chunks, then applies it to all speech blocks so the
    same name reads consistently everywhere. Best-effort; returns (blocks, names_applied)."""
    from app.pipeline.reading import chunk_speech_texts  # local: avoid a reading<->romanize cycle

    settings = settings or get_settings()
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
    if mapping:
        for b in speech:
            b["text"] = apply_map(b["text"], mapping)
    return blocks, len(mapping)

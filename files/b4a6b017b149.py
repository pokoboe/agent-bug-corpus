"""Tiered text-enrichment stack (ADR-0035 Phase A) — Tier 0/1: rules + punctuation.

Replaces the LLM's most mechanical (and most fragile — the `[[N]]` marker protocol
corrupted 68% of blocks on the Fugs reference show) job: turning raw ASR block text
("прогулка По дикой стране Так мы") into punctuated, correctly-cased prose. A 100-400 MB
token-classifier does this on CPU in seconds; the LLM keeps judgment tasks only.

Design rules (ADR-0035):
  * `Punctuator` is a Protocol behind a language-keyed registry — backends are swappable,
    a language is an entry, never a rewrite.
  * Fallback chain: no backend for the language -> the caller falls back to LLM refine ->
    raw. Degrade quality, never availability.
  * NEVER destroy content: a punctuated block that loses/gains too many words is
    discarded for that block (same philosophy as the NEW-3 refine guard).

Tier 0 note: destructive rules (repeat-collapse, filler removal) were considered and
REJECTED for v1 — radio speech legitimately repeats ("Да, да, да, просто я под
впечатлением") and per-language filler lexicons need their own eval. Tier 0 is currently
whitespace normalization only; the punctuator does the heavy lifting.
"""

import time
from typing import Protocol


class Punctuator(Protocol):
    """Restore punctuation + capitalization for a batch of raw ASR texts."""

    def punctuate(self, texts: list[str], language: str) -> list[str]: ...


class EntityTagger(Protocol):
    """Tag person/musician/band mentions in refined text (ADR-0035 Phase B)."""

    def tag_mentions(self, texts: list[str]) -> list[dict]: ...


def get_entity_tagger(settings) -> EntityTagger | None:
    """Registry: resolve the NER backend (None = engine off; the caller keeps the LLM
    people). GLiNER is multilingual zero-shot — one backend covers the whole language
    roster, so unlike the punctuator there is no per-language gate."""
    if getattr(settings, "entity_ner_engine", "") != "gliner":
        return None
    from app.text.ner_gliner import GlinerTagger

    return GlinerTagger.get(settings)


def punctuator_supports(language: str | None) -> bool:
    """Cheap language check WITHOUT loading model weights — the dispatcher must know
    whether to even enter the tier path (the fallback decision happens before any load)."""
    from app.text.punct_xlmr import supports

    return supports(language)


def get_punctuator(language: str | None, settings) -> Punctuator | None:
    """Registry: resolve the punctuation backend for a language (None = no backend; the
    caller falls back to LLM refine). Currently one multilingual backend (XLM-R
    punct+truecase, 47 languages) covers the whole roster; per-language backends slot in
    here when a language needs a better specialist."""
    if not punctuator_supports(language):
        return None
    from app.text.punct_xlmr import XlmRPunctuator

    return XlmRPunctuator.get(settings)


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def enrich_blocks(blocks: list[dict], language: str | None, settings) -> dict | None:
    """Tier 0+1 in place over the speech blocks: whitespace rules, then punctuation +
    true-casing. Returns stage metrics, or None when no backend serves `language`
    (caller falls back to LLM refine). Pure w.r.t. I/O: CPU model inference only.

    Per-block safety guard: if the punctuated text's word count drifts outside
    [text_stack_min_word_ratio, text_stack_max_word_ratio] of the raw, that block keeps
    its raw text (`guarded` in metrics) — correct beats polished, always."""
    punct = get_punctuator(language, settings)
    if punct is None:
        return None
    idxs = [
        i for i, b in enumerate(blocks)
        if b.get("kind") == "speech" and (b.get("text") or "").strip()
    ]
    if not idxs:
        return {"engine": punct.name, "blocks": 0, "changed": 0, "guarded": 0, "seconds": 0.0}
    t0 = time.perf_counter()
    outs = punct.punctuate([_normalize_ws(blocks[i]["text"]) for i in idxs], language or "")
    changed = guarded = 0
    for i, out in zip(idxs, outs):
        raw = blocks[i]["text"]
        out = _normalize_ws(out or "")
        ratio = len(out.split()) / max(1, len(raw.split()))
        if not out or not (settings.text_stack_min_word_ratio <= ratio
                           <= settings.text_stack_max_word_ratio):
            guarded += 1
            continue
        if out != raw:
            blocks[i]["text"] = out
            changed += 1
    return {
        "engine": punct.name,
        "blocks": len(idxs),
        "changed": changed,
        "guarded": guarded,
        "seconds": round(time.perf_counter() - t0, 2),
    }

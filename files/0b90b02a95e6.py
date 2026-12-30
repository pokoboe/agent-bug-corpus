"""Synthesis layer (M1, ADR-0015; hardened per ADR-0016 §2–3) — the product: raw ASR
transcript -> readable ARTICLE + SUMMARY, via the local LLM.

Two phases the runner records as separate progress stages:
  * `refine_chunks`/`refine_article` — speaker-labelled segments -> coherent prose,
    chunked to fit ctx; each chunk sees the previous chunk's refined TAIL as
    non-emitted context (tail-stitch) so sentences flow across seams without the
    text duplication naive overlapping chunks would cause.
  * `summarize_article` — map-reduce: short shows summarize in one pass; long ones
    summarize each refined chunk, then reduce — no part of the show is dropped
    (replaces the old hard `synth_summary_max_chars` truncation).

Pure of DB/Storage (the runner persists). Best-effort at the call site: the article is
ADDITIVE — if the LLM is unavailable or errors, the recording keeps its transcript and
the job still completes.
"""

import re
from dataclasses import dataclass

from app.llm import get_llm


@dataclass(frozen=True)
class PromptSet:
    """The synthesis system prompts + tail-stitch template for ONE language.

    Picked by the ASR-detected `recording.language` (`prompts_for`). Each set keeps a
    "preserve the original language — do not translate" rule, so the English set is a
    safe fallback for any language we don't ship a dedicated set for.
    """

    refine_system: str
    summary_system: str
    part_note_system: str
    reduce_system: str
    stitch_template: str
    marker_rule: str  # appended to refine_system when cleaning marker-prefixed blocks
    classify_system: str  # ADR-0025 L2: host-talk-over-music vs sung-lyrics classifier
    # ADR-0033 P2-C: the INVERSE classifier — given suspected blocks (low ASR confidence,
    # no recognized track), return the ones that are SUNG LYRICS (safe default: empty = none).
    classify_lyrics_system: str = ""


# --- Russian (the original corpus) ---
_RU = PromptSet(
    refine_system=(
        "Ты — редактор расшифровок радиопередач и подкастов. Тебе дают сырую "
        "авто-расшифровку (ASR) аудиопередачи: без нормальной пунктуации, с "
        "ошибками распознавания, повторами, словами-паразитами, иногда с мусором (артефакты "
        "тишины/музыки, случайные фразы). Преобразуй её в связный, читаемый текст.\n"
        "Правила:\n"
        "1. Расставь пунктуацию. Заглавная буква — ТОЛЬКО в начале предложения и в именах "
        "собственных; обычные слова в середине предложения (тут, который, откуда, и, а, но …) "
        "пиши со строчной. Исправь очевидные ошибки распознавания.\n"
        "2. ОБЪЕДИНИ обрывочные строки в цельные предложения и абзацы. НЕ сохраняй "
        "построчную/пословную разбивку исходника — пиши нормальной прозой, как в статье.\n"
        "3. Убери слова-паразиты, заминки, повторы и оговорки разговорной речи, сохраняя смысл.\n"
        "4. УДАЛИ мусор автоматического распознавания: титры и подписи вроде «Субтитры "
        "создавал …», «Субтитры делал …», «Продолжение следует», «Спасибо за просмотр», "
        "«Редактор субтитров …», и подобные фразы, которых не было в речи.\n"
        "5. НЕ добавляй информацию, которой нет, и НЕ пересказывай — только чисти и оформляй.\n"
        "6. Сохрани метки говорящих в начале их реплик, если они есть.\n"
        "7. Сохраняй язык оригинала — не переводи.\n"
        "Выводи ТОЛЬКО очищенный текст, без своих комментариев."
    ),
    summary_system=(
        "Ты — редактор. На основе текста радиопередачи/подкаста напиши краткое саммари на "
        "русском (3–6 предложений): о чём передача, кто ведущий и гости, какие основные темы "
        "обсуждались, какая музыка звучала. Пиши связно и по делу. Ничего не выдумывай — "
        "только то, что есть в тексте. Выводи ТОЛЬКО саммари."
    ),
    part_note_system=(
        "Ты — редактор. Тебе дают ЧАСТЬ текста одной радиопередачи/подкаста. Напиши краткий "
        "конспект этой части (2–4 предложения): кто говорит, какие темы обсуждаются, какая "
        "музыка звучала или упоминалась. Ничего не выдумывай — только то, что есть в тексте. "
        "Выводи ТОЛЬКО конспект."
    ),
    reduce_system=(
        "Ты — редактор. Тебе дают конспекты последовательных частей ОДНОЙ радиопередачи/"
        "подкаста. Сведи их в единое краткое саммари на русском (3–6 предложений): о чём "
        "передача, кто ведущий и гости, основные темы, какая музыка звучала. Пиши связно и "
        "по делу. Ничего не выдумывай — только то, что есть в конспектах. Выводи ТОЛЬКО саммари."
    ),
    stitch_template=(
        "Конец УЖЕ обработанной предыдущей части (только контекст — НЕ повторяй и НЕ "
        "переписывай его в ответе):\n«{tail}»\n\n"
        "Обработай СЛЕДУЮЩУЮ часть расшифровки так, чтобы текст гладко продолжал контекст "
        "выше. Выводи ТОЛЬКО обработку новой части:\n\n{chunk}"
    ),
    marker_rule=(
        "Каждый фрагмент начинается с маркера вида [[12]]. СОХРАНИ каждый маркер [[N]] в "
        "точности как дано, в начале своего фрагмента и в том же порядке. Очищай ТОЛЬКО "
        "текст после маркера. Не добавляй, не удаляй и не меняй номера маркеров."
    ),
    classify_system=(
        "Тебе дают пронумерованные фрагменты расшифровки радиопередачи — все из моментов, "
        "когда играла МУЗЫКА. Некоторые из них — это ТЕКСТ ПЕСНИ (вокал), а другие — РЕЧЬ "
        "ВЕДУЩЕГО поверх музыки (объявления, анонсы, позывные станции, подводки). Верни ТОЛЬКО "
        "маркеры [[N]] тех фрагментов, где это РЕЧЬ ВЕДУЩЕГО (а не пение), по одному в строке. "
        "Если все фрагменты — текст песни, не выводи ничего."
    ),
    classify_lyrics_system=(
        "Тебе дают пронумерованные фрагменты расшифровки радиопередачи. Некоторые из них — это "
        "ТЕКСТ ПЕСНИ (вокал, пение, часто с повторами строк), а другие — обычная РЕЧЬ человека "
        "(разговор, объявление, интервью, подводка). Верни ТОЛЬКО маркеры [[N]] тех фрагментов, "
        "которые являются ТЕКСТОМ ПЕСНИ (пением), по одному в строке. Если все фрагменты — "
        "обычная речь, не выводи ничего."
    ),
)

# --- English (also the fallback for any other language; rule 7 keeps it on-language) ---
_EN = PromptSet(
    refine_system=(
        "You are an editor of radio-show and podcast transcripts. You are given a raw "
        "automatic (ASR) transcript of an audio program: no proper punctuation, recognition "
        "errors, repetitions, filler words, sometimes garbage (silence/music artifacts, "
        "stray phrases). Turn it into coherent, readable text.\n"
        "Rules:\n"
        "1. Add punctuation. Capitalize ONLY the first word of a sentence and proper nouns; do "
        "NOT capitalize ordinary words mid-sentence. Fix obvious recognition errors.\n"
        "2. MERGE fragmented lines into whole sentences and paragraphs. Do NOT keep the "
        "line-by-line/word-by-word splitting of the source — write normal prose, like an article.\n"
        "3. Remove filler words, hesitations, repetitions and slips of spoken speech, "
        "keeping the meaning.\n"
        "4. REMOVE automatic-recognition garbage: captions/credits like 'Subtitles by …', "
        "'Thanks for watching', 'Subtitles created by …', and similar phrases that were "
        "not spoken.\n"
        "5. Do NOT add information that isn't there, and do NOT paraphrase — only clean "
        "and format.\n"
        "6. Keep speaker labels at the start of their lines if present.\n"
        "7. Preserve the original language of the speech — do not translate.\n"
        "Output ONLY the cleaned text, with no comments of your own."
    ),
    summary_system=(
        "You are an editor. Based on the text of a radio show/podcast, write a short summary "
        "(3–6 sentences) in the same language as the text: what the show is about, who the "
        "host and guests are, the main topics discussed, what music was played. Be coherent "
        "and to the point. Don't make anything up — only what's in the text. Output ONLY "
        "the summary."
    ),
    part_note_system=(
        "You are an editor. You are given a PART of the text of a single radio show/podcast. "
        "Write a short synopsis of this part (2–4 sentences) in the same language as the text: "
        "who is speaking, what topics are discussed, what music played or was mentioned. Don't "
        "make anything up — only what's in the text. Output ONLY the synopsis."
    ),
    reduce_system=(
        "You are an editor. You are given synopses of consecutive parts of ONE radio show/"
        "podcast. Combine them into a single short summary (3–6 sentences) in the same language "
        "as the synopses: what the show is about, who the host and guests are, the main topics, "
        "what music played. Be coherent and to the point. Don't make anything up — only what's "
        "in the synopses. Output ONLY the summary."
    ),
    stitch_template=(
        "End of the ALREADY-processed previous part (context only — do NOT repeat or rewrite "
        "it in your answer):\n«{tail}»\n\n"
        "Process the NEXT part of the transcript so the text flows smoothly from the context "
        "above. Output ONLY the processing of the new part:\n\n{chunk}"
    ),
    marker_rule=(
        "Each section begins with a marker like [[12]]. KEEP every [[N]] marker exactly as "
        "given, at the start of its section and in the same order. Clean ONLY the text after "
        "each marker. Do not add, remove, or renumber markers."
    ),
    classify_system=(
        "You are given numbered fragments of a radio-show transcript — all from moments when "
        "MUSIC was playing. Some are SUNG SONG LYRICS (vocals); others are the HOST TALKING "
        "over the music (announcements, station IDs, intros, back-announcements). Return ONLY "
        "the [[N]] markers of the fragments that are the HOST TALKING (not singing), one marker "
        "per line. If every fragment is song lyrics, output nothing."
    ),
    classify_lyrics_system=(
        "You are given numbered fragments of a radio-show transcript. Some are SUNG SONG LYRICS "
        "(vocals/singing, often with repeated lines); others are PEOPLE TALKING (conversation, "
        "announcement, interview, intro). Return ONLY the [[N]] markers of the fragments that are "
        "SUNG LYRICS (singing), one per line. If every fragment is ordinary speech, output nothing."
    ),
)

# Map-reduce summary (ADR-0016 §2) + tail-stitch (ADR-0016 §3) prompts live in PromptSet.
_PROMPTS: dict[str, PromptSet] = {"ru": _RU, "en": _EN}
# English prompts double as the fallback (rule 7 preserves the source language).
_DEFAULT_LANG = "en"


def prompts_for(language: str | None) -> PromptSet:
    """PromptSet for an ASR language code ('en', 'ru', 'en-US', …); English fallback."""
    code = (language or "").strip().lower().replace("_", "-").split("-")[0]
    return _PROMPTS.get(code, _PROMPTS[_DEFAULT_LANG])


def build_labeled_text(segments: list[dict]) -> str:
    """Speaker-labelled transcript text: `[Label] text`, merging consecutive same-speaker
    lines. `segments` = [{label, content}] in time order."""
    lines: list[str] = []
    last = None
    for s in segments:
        txt = (s.get("content") or "").strip()
        if not txt:
            continue
        label = s.get("label")
        prefix = f"[{label}] " if label and label != last else ""
        last = label
        lines.append(prefix + txt)
    return "\n".join(lines)


def _split_long_line(line: str, max_words: int) -> list[str]:
    """A single line longer than max_words (e.g. a long monologue turn) split into
    word-bounded pieces so no chunk overflows the model context."""
    words = line.split()
    if len(words) <= max_words:
        return [line]
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


def _chunks(text: str, max_words: int) -> list[str]:
    """Split into ~max_words chunks on line boundaries (keeps speaker turns intact);
    over-long lines are further split by words so a chunk never exceeds the context."""
    out: list[str] = []
    cur: list[str] = []
    n = 0
    for raw in text.split("\n"):
        for line in _split_long_line(raw, max_words):
            w = len(line.split())
            if cur and n + w > max_words:
                out.append("\n".join(cur))
                cur, n = [], 0
            cur.append(line)
            n += w
    if cur:
        out.append("\n".join(cur))
    return out or [text]


async def llm_available(settings) -> bool:
    """True if synthesis is enabled AND the LLM backend is reachable."""
    return bool(settings.llm_enabled) and await get_llm().available()


def _tail(text: str, max_words: int) -> str:
    """Last `max_words` words of refined output — the stitch context for the next chunk."""
    words = text.split()
    return " ".join(words[-max_words:])


async def refine_chunks(segments: list[dict], settings, language: str | None = None) -> list[str]:
    """Raw labelled transcript -> refined prose PARTS (one per context-sized chunk).
    Each chunk after the first sees the previous refined tail as non-emitted context
    (tail-stitch, ADR-0016 §3). Prompts are picked by `language`. Raises on LLM error."""
    text = build_labeled_text(segments)
    if len(text.split()) < 20:  # too little speech to bother
        return []
    p = prompts_for(language)
    llm = get_llm()
    parts: list[str] = []
    for chunk in _chunks(text, settings.synth_chunk_words):
        stitch = settings.synth_stitch_words
        if parts and stitch > 0:
            prompt = p.stitch_template.format(tail=_tail(parts[-1], stitch), chunk=chunk)
        else:
            prompt = chunk
        out = (await llm.generate(prompt, system=p.refine_system)).strip()
        if out:
            parts.append(out)
    return parts


async def refine_article(segments: list[dict], settings, language: str | None = None) -> str:
    """Raw labelled transcript -> coherent prose (the joined refined parts)."""
    return "\n\n".join(await refine_chunks(segments, settings, language)).strip()


# --- marker-preserving refine (reading view): clean text but keep [[N]] anchors so the
# cleaned output maps back to time-anchored blocks (worker/app/pipeline/reading.py). ---
_MARK_RE = re.compile(r"\[\[(\d+)\]\]")


def split_markers(text: str) -> dict[int, str]:
    """Parse '[[N]] body [[M]] body…' -> {N: body}. Text before the first marker is
    dropped (it has no anchor). Tolerant of the model dropping/garbling some markers."""
    parts = _MARK_RE.split(text)  # [pre, n1, body1, n2, body2, …]
    out: dict[int, str] = {}
    it = iter(parts[1:])
    for num, body in zip(it, it):
        try:
            out[int(num)] = body.strip()
        except ValueError:
            continue
    return out


async def refine_marked_chunk(
    marked: str, prev_tail: str, prompts: PromptSet, settings
) -> dict[int, str]:
    """Refine one chunk of '[[idx]] raw text' blocks -> {idx: cleaned text}. Tail-stitch
    keeps flow across chunk seams; the marker_rule keeps the anchors intact."""
    llm = get_llm()
    system = prompts.refine_system + "\n" + prompts.marker_rule
    if prev_tail and settings.synth_stitch_words > 0:
        prompt = prompts.stitch_template.format(tail=prev_tail, chunk=marked)
    else:
        prompt = marked
    out = (await llm.generate(prompt, system=system)).strip()
    return split_markers(out)


async def reclassify_lyric_blocks(blocks: list[dict], prompts: PromptSet, settings) -> int:
    """ADR-0025 L2 (LLM) + ADR-0033 P2-C. Two best-effort passes, each with a SAFE DEFAULT —
    an LLM error or empty answer leaves the heuristic tag, so the model can only IMPROVE on the
    geometry, never silently hide a block:
      1. blocks the heuristic tagged `sung_lyrics` -> flip back to `host_speech` any that are
         really the host talking over music (a mid-track announcement geometry mistook for lyrics).
      2. blocks tagged `host_speech` that are SUSPECTED lyrics — low mean ASR confidence (sung
         vocals transcribe poorly) + enough words — e.g. a vocal song with NO recognized track,
         which the track-overlap heuristic can't catch. Flip the ones the model calls sung lyrics
         to `sung_lyrics`. This is the fix for lyrics leaking into the reading as speech.
    In place; returns the total count of blocks whose tag changed."""
    llm = get_llm()
    changed = 0

    async def _ask(indices: list[int], system: str) -> set[int]:
        """The subset of `indices` the LLM marked, batched under the word cap. Empty on error."""
        picked: set[int] = set()
        cur: list[int] = []
        words = 0
        for i in [*indices, -1]:  # sentinel flush
            w = 0 if i < 0 else len(blocks[i]["text"].split())
            if cur and (i < 0 or words + w > settings.synth_chunk_words):
                marked = "\n\n".join(f"[[{j}]] {blocks[j]['text']}" for j in cur)
                try:
                    out = (await llm.generate(marked, system=system)).strip()
                    picked.update(int(n) for n in _MARK_RE.findall(out) if int(n) in cur)
                except Exception:  # noqa: BLE001 — keep heuristic tag on any LLM hiccup
                    pass
                cur, words = [], 0
            if i >= 0:
                cur.append(i)
                words += w
        return picked

    # Pass 1: sung_lyrics the heuristic over-tagged -> host_speech (host announcements).
    # NEW-6 blocks (`bleed`) are EXEMPT: a rap intro or a sermon record reads like speech,
    # so the model reliably calls it host talk — but the voice evidence (this is the same
    # voice that performs inside the adjacent music region) outranks the text guess.
    cand1 = [i for i, b in enumerate(blocks)
             if b.get("kind") == "speech" and b.get("segment_type") == "sung_lyrics"
             and not b.get("bleed") and (b.get("text") or "").strip()]
    if cand1:
        for j in await _ask(cand1, prompts.classify_system):
            if blocks[j].get("segment_type") == "sung_lyrics":
                blocks[j]["segment_type"] = "host_speech"
                changed += 1

    # Pass 2 (ADR-0033 P2-C): low-confidence host_speech the heuristic missed -> sung_lyrics.
    thr = float(settings.reading_lyric_suspect_conf)
    if prompts.classify_lyrics_system and thr > 0:
        cand2 = [i for i, b in enumerate(blocks)
                 if b.get("kind") == "speech" and b.get("segment_type") == "host_speech"
                 and b.get("conf") is not None and float(b["conf"]) < thr
                 and len((b.get("text") or "").split()) >= settings.reading_lyric_suspect_min_words]
        if cand2:
            for j in await _ask(cand2, prompts.classify_lyrics_system):
                if blocks[j].get("segment_type") == "host_speech":
                    blocks[j]["segment_type"] = "sung_lyrics"
                    changed += 1
    return changed


def _pack(notes: list[str], max_chars: int) -> list[list[str]]:
    """Group consecutive notes into batches whose joined length stays under max_chars."""
    batches: list[list[str]] = [[]]
    n = 0
    for note in notes:
        if batches[-1] and n + len(note) > max_chars:
            batches.append([])
            n = 0
        batches[-1].append(note)
        n += len(note) + 2
    return batches


async def summarize_article(
    article_or_parts: str | list[str], settings, language: str | None = None
) -> str:
    """Article (or its refined parts) -> short summary, map-reduce (ADR-0016 §2).

    Fits in one pass -> the original single-call path (no behavior change for short
    shows). Longer -> summarize each part into a note (map), collapse note batches
    while they exceed the cap, then reduce into the final summary. Nothing is
    truncated away. Prompts picked by `language`. Raises on LLM error (caller decides)."""
    parts = (
        [article_or_parts] if isinstance(article_or_parts, str) else list(article_or_parts)
    )
    article = "\n\n".join(p for p in parts if p and p.strip()).strip()
    if not article:
        return ""
    pr = prompts_for(language)
    llm = get_llm()
    cap = settings.synth_summary_max_chars
    if len(article) <= cap:
        return (await llm.generate(article, system=pr.summary_system)).strip()
    # map: one note per context-sized piece (re-split parts that are themselves too big)
    pieces = [p for part in parts for p in _chunks(part, settings.synth_chunk_words)]
    notes = [(await llm.generate(p, system=pr.part_note_system)).strip() for p in pieces]
    notes = [n for n in notes if n]
    if not notes:
        return ""
    # reduce: collapse batches of notes until the final reduce input fits the cap
    # (bounded — a model that fails to shorten must not loop forever)
    for _ in range(3):
        if len(notes) <= 1 or len("\n\n".join(notes)) <= cap:
            break
        notes = [
            (await llm.generate("\n\n".join(b), system=pr.reduce_system)).strip()
            for b in _pack(notes, cap)
        ]
        notes = [n for n in notes if n]
        if not notes:
            return ""
    return (await llm.generate("\n\n".join(notes), system=pr.reduce_system)).strip()


async def synthesize(segments: list[dict], settings, language: str | None = None) -> dict:
    """Convenience for prototypes/tests: {'article','summary'} or {} (best-effort)."""
    if not await llm_available(settings):
        return {}
    try:
        parts = await refine_chunks(segments, settings, language)
        if not parts:
            return {}
        return {
            "article": "\n\n".join(parts).strip(),
            "summary": await summarize_article(parts, settings, language),
        }
    except Exception:  # noqa: BLE001 — synthesis is additive; never raise to the caller
        return {}

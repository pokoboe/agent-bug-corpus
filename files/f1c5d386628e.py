"""NEW-4 Phase A: detect station INSERTS — news bulletins, promos/trailers, idents.

A broadcast hour contains station furniture that is neither the host nor music:
news bulletins on the :00/:30 grid, promos for other shows (music-bedded, repeated
verbatim), and station idents. Without a class of their own they land as
`host_speech` (polluting people/topics/summary) or as unrecognized "tracks".

Everything here is PURE and heuristic (no LLM, no I/O) so it runs identically in
the finalize stage and in `tooling/resynthesize.py`, and its decisions are cheap
weak labels for the future tiny-model classifier (ADR-0038). Cue lexicons cover
en/ru/es and are always applied together (shows mix languages; patterns are
distinctive enough not to collide).

Priority on overlap: news > promo > ident.
"""

import re

# --- cue lexicons -------------------------------------------------------------------

# A line that OPENS a bulletin: station/network news + a clock time, or a newsreader
# self-introduction right next to a "news" line.
_NEWS_ANCHOR = re.compile(
    r"\bnews\b[^.]{0,30}\bat\s+\d{1,2}([:.]\d{2})?\b"
    r"|\bnews\s+(headlines|update|desk)\b"
    r"|\bвыпуск\s+новостей\b|\bновости\b[^.]{0,25}\bв\s+студии\b|\bвремя\s+новостей\b"
    r"|\bnoticias\b[^.]{0,25}\b(a las|de la[s]?)\b",
    re.IGNORECASE,
)
# "I'm <name>" / «в студии <имя>» — corroborates an anchor within _INTRO_NEAR_S.
_NEWS_INTRO = re.compile(
    r"\bi'?m\s+[a-zа-яё]+\s+[a-zа-яё]+\b|\bв\s+студии\b|\bles\s+habla\b", re.IGNORECASE
)
# Current-affairs content words — a real bulletin scores several of these.
_NEWS_CONTENT = re.compile(
    r"\b(police|government|minister[s]?|hospital|council|court|election|arrested|"
    r"weather|sport|motorway|inquiry|официальн|полици|правительств|министр|суд|"
    r"больниц|погод|арестован|выбор|gobierno|policia|tribunal|ministro)\w*\b",
    re.IGNORECASE,
)
# The host HANDING OVER to the news — sits shortly before the bulletin, boosts it.
_NEWS_HANDOFF = re.compile(
    r"\btime\s+for\b[^.]{0,25}\bnews\b|\bа\s+сейчас\s+новости\b|\bhora\s+de\s+las\s+noticias\b",
    re.IGNORECASE,
)
# Promo / trailer taglines.
_PROMO = re.compile(
    r"\bavailable\s+(now\s+)?(at|on)\b|\bcatch\s+up\s+(on|at|any\s*time)\b|\blisten\s+again\b"
    r"|\bслушайте\s+(программ|шоу|подкаст)\w*\b|\bне\s+пропустите\b|\bзапись\s+доступна\b"
    r"|\bdisponible\s+en\b|\bno\s+te\s+pierdas\b",
    re.IGNORECASE,
)
# Station ident lines (any position; the old head-of-show `_STATION_RE` still applies there).
_IDENT = re.compile(
    r"\b(this\s+is|you'?re?\s+listening\s+to)\b[^.]{0,40}\b(radio|fm|music)\b"
    r"|^\s*(bbc\s+)?(radio\s+)?(six|6)\s+music\s*\.?\s*$"
    r"|^\s*это\s+радио\b|^\s*радио\s+[\wа-яё]+\s*$|^\s*estas?\s+escuchando\b",
    re.IGNORECASE,
)

_norm_re = re.compile(r"[^\w\s]", re.UNICODE)

NEWS_MAX_S = 12 * 60.0     # a bulletin never runs longer than this
NEWS_MIN_S = 45.0          # or shorter than this
_GAP_BREAK_S = 25.0        # a silence this long ends the bulletin walk
_MUSIC_BREAK_S = 60.0      # a recognized-music region this long ends it too
_INTRO_NEAR_S = 20.0
_HANDOFF_NEAR_S = 90.0
_GRID_TOL_MIN = 3          # |min mod 30| tolerance for the broadcast-grid prior
_PROMO_GROUP_GAP_S = 90.0
_PROMO_MIN_REPEATS = 2


def _norm(text: str) -> str:
    return _norm_re.sub("", (text or "").lower()).strip()


def _mid(seg: dict) -> float:
    s = float(seg.get("start") or 0.0)
    return (s + max(float(seg.get("end") or s), s)) / 2


def _on_grid(sec: float) -> bool:
    m = (sec / 60.0) % 30.0
    return m <= _GRID_TOL_MIN or m >= 30 - _GRID_TOL_MIN


def detect_insert_spans(
    segments: list[dict], track_spans: list[dict]
) -> tuple[list[dict], set[int]]:
    """Detect insert spans over raw ASR segments ([{start, end, text}] in time order).

    `track_spans` = [{start_sec, end_sec, title?}] — titled spans are RECOGNIZED songs
    (a bulletin never contains one; repeated refrains live inside one), untitled spans
    are unrecognized music (a promo's music bed usually shows up as one).

    Returns (spans, ident_idx): spans = [{start, end, kind: insert_news|insert_promo,
    cue}], non-overlapping, news wins; ident_idx = indexes of standalone station-ident
    LINES outside those spans (line-level `station_id`, no span expansion).
    """
    texts = [(seg.get("text") or "").strip() for seg in segments]
    all_spans = [
        (float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])) for t in track_spans
    ]
    titled = [
        (a, b) for (a, b), t in zip(all_spans, track_spans) if t.get("title")
    ]
    long_music = [(a, b) for a, b in titled if b - a >= _MUSIC_BREAK_S]

    # --- news bulletins ---------------------------------------------------------
    spans: list[dict] = []
    i = 0
    while i < len(segments):
        text = texts[i]
        if not text or not _NEWS_ANCHOR.search(text):
            i += 1
            continue
        a_start = float(segments[i].get("start") or 0.0)
        # corroboration: newsreader intro nearby, host handoff shortly before, or grid slot
        near = [
            t for j, t in enumerate(texts)
            if t and abs(float(segments[j].get("start") or 0) - a_start) <= _INTRO_NEAR_S
        ]
        handoff = any(
            _NEWS_HANDOFF.search(t) for j, t in enumerate(texts)
            if t and 0 <= a_start - float(segments[j].get("start") or 0) <= _HANDOFF_NEAR_S
        )
        corroborated = (
            any(_NEWS_INTRO.search(t) for t in near) or handoff or _on_grid(a_start)
        )
        # walk forward while speech is continuous and no long recognized song starts
        end = max(float(segments[i].get("end") or a_start), a_start)
        content_hits = len(_NEWS_CONTENT.findall(text))
        j = i + 1
        while j < len(segments):
            s = float(segments[j].get("start") or 0.0)
            if s - end > _GAP_BREAK_S or s - a_start > NEWS_MAX_S:
                break
            # a long recognized song starting here ends the bulletin
            if any(a <= s <= b or end <= a <= s for a, b in long_music):
                break
            if texts[j]:
                content_hits += len(_NEWS_CONTENT.findall(texts[j]))
                end = max(end, float(segments[j].get("end") or s))
            j += 1
        dur = end - a_start
        strong = content_hits >= 4
        if dur >= NEWS_MIN_S and (strong or (content_hits >= 2 and corroborated)):
            # include ident lines immediately before the anchor (the bulletin's intro sting)
            start = a_start
            for k in range(i - 1, -1, -1):
                ks = float(segments[k].get("start") or 0.0)
                if a_start - ks > 30.0:
                    break
                if texts[k] and _IDENT.search(texts[k]):
                    start = ks
            spans.append({"start": round(start, 2), "end": round(end, 2),
                          "kind": "insert_news", "cue": text[:80]})
            i = j
        else:
            i += 1

    # --- promos / trailers ------------------------------------------------------
    # A cue line is either an explicit promo tagline, or a line REPEATED verbatim in the
    # show OUTSIDE any recognized song (repeated refrains live inside their titled span;
    # a trailer's slogan repeats over an untitled music bed or plain speech).
    norm_counts: dict[str, int] = {}
    for t in texts:
        n = _norm(t)
        if 4 <= len(n.split()) <= 18:
            norm_counts[n] = norm_counts.get(n, 0) + 1

    def in_news(sec: float) -> bool:
        return any(sp["start"] <= sec <= sp["end"] for sp in spans)

    cue_idx = []
    for idx, t in enumerate(texts):
        mid = _mid(segments[idx])
        if not t or in_news(mid):
            continue
        repeated = (
            norm_counts.get(_norm(t), 0) >= _PROMO_MIN_REPEATS
            and not any(a <= mid <= b for a, b in titled)
        )
        if _PROMO.search(t) or repeated:
            cue_idx.append(idx)

    for group in _group_near(cue_idx, segments, _PROMO_GROUP_GAP_S):
        if len(group) < _PROMO_MIN_REPEATS:
            continue
        # Repetition alone is not enough: sung refrains repeat too (inside short recognized
        # songs or unrecognized regions). A promo group must contain >= 1 EXPLICIT tagline.
        if not any(_PROMO.search(texts[k]) for k in group):
            continue
        g_start = float(segments[group[0]].get("start") or 0.0)
        g_end = max(float(segments[k].get("end") or 0.0) for k in group)
        # a promo bedded inside an UNRECOGNIZED music region claims the whole region
        for (a, b), t in zip(all_spans, track_spans):
            if not t.get("title") and a <= _mid(segments[group[0]]) <= b:
                g_start, g_end = min(g_start, a), max(g_end, b)
        spans.append({"start": round(g_start, 2), "end": round(g_end, 2),
                      "kind": "insert_promo", "cue": texts[group[0]][:80]})

    spans.sort(key=lambda sp: sp["start"])

    # --- standalone ident lines -------------------------------------------------
    ident_idx = {
        idx for idx, t in enumerate(texts)
        if t and len(t.split()) <= 10 and _IDENT.search(t)
        and not any(sp["start"] <= _mid(segments[idx]) <= sp["end"] for sp in spans)
    }
    return spans, ident_idx


def _group_near(indices: list[int], segments: list[dict], gap_s: float) -> list[list[int]]:
    groups: list[list[int]] = []
    for idx in indices:
        s = float(segments[idx].get("start") or 0.0)
        if groups and s - float(segments[groups[-1][-1]].get("end") or 0.0) <= gap_s:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    return groups


def override_segment_types(
    segments: list[dict], seg_types: list[str], spans: list[dict], ident_idx: set[int]
) -> list[str]:
    """Apply detected inserts on top of the geometry classification (per ASR segment)."""
    out = list(seg_types)
    for i, seg in enumerate(segments):
        mid = _mid(seg)
        for sp in spans:
            if sp["start"] <= mid <= sp["end"]:
                out[i] = sp["kind"]
                break
        else:
            if i in ident_idx:
                out[i] = "station_id"
    return out


def override_block_types(blocks: list[dict], spans: list[dict]) -> int:
    """Tag reading SPEECH blocks whose midpoint falls in an insert span. In place."""
    changed = 0
    for b in blocks:
        if b.get("kind") != "speech":
            continue
        mid = (float(b["t"]) + float(b["end"])) / 2
        for sp in spans:
            if sp["start"] <= mid <= sp["end"] and b.get("segment_type") != sp["kind"]:
                b["segment_type"] = sp["kind"]
                changed += 1
                break
    return changed


def promo_covered_track_indexes(track_spans: list[dict], spans: list[dict]) -> set[int]:
    """Indexes of UNRECOGNIZED music regions that are >= 70% covered by a promo span —
    trailers with a music bed that the fingerprinter mistook for a song. The caller drops
    them from the tracklist (they are inserts, not tracks)."""
    promo = [sp for sp in spans if sp["kind"] == "insert_promo"]
    out: set[int] = set()
    for i, t in enumerate(track_spans):
        if t.get("title"):
            continue
        a, b = float(t["start_sec"]), float(t.get("end_sec") or t["start_sec"])
        dur = max(b - a, 1e-6)
        covered = sum(max(0.0, min(b, sp["end"]) - max(a, sp["start"])) for sp in promo)
        if covered / dur >= 0.7:
            out.add(i)
    return out

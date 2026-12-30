"""Embedded audio-tag extraction (#5b).

Reads ID3 / Vorbis / MP4 tags from the uploaded file via mutagen so the runner can
(a) upgrade a filename-derived title to "Artist — Title" and (b) persist the tags on
the recording. Pure + best-effort: an unreadable or untagged file yields an empty dict
and never raises — the transcribe job must never fail over metadata.
"""

from __future__ import annotations

# EmbeddedMetadata field -> mutagen "easy" tag key (normalized: MP3/FLAC/MP4/OGG).
_EASY_KEYS = {
    "title": "title",
    "artist": "artist",
    "album": "album",
    "album_artist": "albumartist",
    "date": "date",
    "genre": "genre",
    "track": "tracknumber",
}

# Raw ID3 frame fallback for containers mutagen doesn't expose an "easy" view for
# (WAVE / AIFF carrying an ID3 chunk).
_ID3_FRAMES = {
    "title": "TIT2",
    "artist": "TPE1",
    "album": "TALB",
    "album_artist": "TPE2",
    "date": "TDRC",
    "genre": "TCON",
    "track": "TRCK",
}


def _first(val) -> str | None:
    """mutagen returns lists; take the first non-empty, stringified + trimmed."""
    if isinstance(val, (list, tuple)):
        val = val[0] if val else None
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def extract_audio_metadata(path: str | None) -> dict:
    """Best-effort embedded tags -> dict of present EmbeddedMetadata fields ({} on any
    failure / no tags). Includes duration_sec + codec from the stream header."""
    if not path:
        return {}
    try:
        from mutagen import File as MutagenFile
    except Exception:  # noqa: BLE001 — mutagen missing → no metadata, not an error
        return {}
    try:
        f = MutagenFile(path, easy=True)
    except Exception:  # noqa: BLE001 — unknown/corrupt container
        return {}
    if f is None:
        return {}

    out: dict = {}
    tags = getattr(f, "tags", None)
    if tags is not None and hasattr(tags, "get"):
        # Normalized "easy" keys (MP3/FLAC/MP4/OGG); EasyID3KeyError subclasses
        # KeyError so .get() returns None for non-easy tag stores.
        for field, key in _EASY_KEYS.items():
            v = _first(tags.get(key))
            if v:
                out[field] = v
        # Raw ID3 frames for anything still missing (WAVE/AIFF ID3 chunks).
        for field, frame in _ID3_FRAMES.items():
            if field in out:
                continue
            fr = tags.get(frame)
            v = _first(getattr(fr, "text", fr)) if fr is not None else None
            if v:
                out[field] = v

    info = getattr(f, "info", None)
    length = getattr(info, "length", None)
    if length:
        out["duration_sec"] = round(float(length), 3)
    mime = getattr(f, "mime", None)
    if mime:
        raw = mime[0] if isinstance(mime, list) and mime else str(mime)
        out["codec"] = raw.split("/")[-1]
    return out


# Generic compilation/placeholder artist tags — not worth prepending to a title.
_GENERIC_ARTISTS = {
    "various artists", "various", "va", "v/a",
    "unknown artist", "unknown", "verschiedene interpreten",
}


def compose_title(meta: dict) -> str | None:
    """Build "Artist — Title" (or just the title) from embedded tags. Returns None when
    the file has no usable title tag — the filename-derived title then stands."""
    title = _first(meta.get("title"))
    if not title or len(title) < 2:
        return None
    artist = _first(meta.get("artist"))
    if artist and artist.casefold() in _GENERIC_ARTISTS:
        artist = None  # "Various Artists — X" is noise; keep just the title
    if artist and artist.lower() not in title.lower():
        return f"{artist} — {title}"
    return title

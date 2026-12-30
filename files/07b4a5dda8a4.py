"""Merge a human override onto the stored one (SPEC-0017). Pure.

An override row carries several independent corrections (a block's text AND its two edges; a
track's identity fields AND its two edges). Each request changes some of them, so the correction
fields the client did not send keep the stored value. An explicit `None` is a real value: it
clears the field (for `text` it means "a human read this and kept the machine text", ADR-0040).
Every other column (the key, `created_by` = the last editor) always comes from the request.

Only a HUMAN row is merged onto (`confirmed` / `rejected`). The same key can hold a machine
suggestion (`proposed`, ADR-0040 / Phase A) — taking its text, artist or mbid into a confirmed
row would publish an unconfirmed machine guess nobody approved (code review of c56ccf5). A save
onto a proposed row starts from the request alone; the suggestion is superseded by the verdict.
"""

from __future__ import annotations

READING_FIELDS: tuple[str, ...] = ("text", "start_override", "end_override", "status")
TRACK_FIELDS: tuple[str, ...] = (
    "artist", "title", "album", "label", "mbid", "start_override", "end_override", "status",
)
HUMAN_STATUSES = frozenset({"confirmed", "rejected"})


def merge_override_row(
    existing: dict | None, fresh: dict, sent: set[str], fields: tuple[str, ...]
) -> dict:
    """`fresh` = the row built from the request; `sent` = the request's explicitly set fields;
    `fields` = the correction columns that may keep a stored value."""
    out = dict(fresh)
    if existing and existing.get("status") in HUMAN_STATUSES:
        for key in fields:
            if key in fresh and key not in sent:
                out[key] = existing.get(key)
    return out

"""SPEC-0017 — an override upsert keeps what the client did not send.

`save_reading_override` / `save_track_override` built the row from the request alone, so saving
a block's timing wiped the text a human had corrected on the same block (and saving its start
wiped its end). The show page's timing seam writes one edge of two blocks; this is the guard.

Property, over every subset of fields: after merging, a field the client SENT has the sent value
(an explicit None clears it — "keep the machine text" stays expressible); a field it did NOT
send keeps the stored value; with no stored row, unsent fields are None.

    $env:PYTHONPATH='backend;.'
    backend/venv/Scripts/python tooling/verify_override_merge.py
"""

from __future__ import annotations

import itertools
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "backend"))
sys.path.insert(0, _ROOT)

from app.services.override_merge import (  # noqa: E402
    READING_FIELDS,
    TRACK_FIELDS,
    merge_override_row,
)


def check(merge) -> list[str]:
    bad: list[str] = []
    for fields in (READING_FIELDS, TRACK_FIELDS):
        for stored_status in ("confirmed", "rejected", "proposed"):
            stored = {f: f"stored-{f}" for f in fields} | {"status": stored_status}
            # a machine suggestion (`proposed`) is never merged onto: nothing of it may reach a
            # confirmed row (code review of c56ccf5 — a timing save published the machine text)
            human = stored_status != "proposed"
            bad += _one(merge, fields, stored, human)
    return bad


def _one(merge, fields, stored, human) -> list[str]:
    bad: list[str] = []
    if True:
        for n in range(len(fields) + 1):
            for sent in itertools.combinations(fields, n):
                for value in ("new", None):
                    fresh = {f: (value if f in sent else None) for f in fields}
                    for existing in (stored, None):
                        out = merge(existing, fresh, set(sent), fields)
                        for f in fields:
                            keep = existing is not None and human
                            want = value if f in sent else (existing[f] if keep else None)
                            if out.get(f) != want:
                                bad.append(
                                    f"{f}: sent={sorted(sent)} value={value!r} "
                                    f"existing={'yes' if existing else 'no'} "
                                    f"-> {out.get(f)!r}, want {want!r}"
                                )
    return bad


def main() -> int:
    bad = check(merge_override_row)
    # the case that motivated it, by name
    out = merge_override_row(
        {"text": "Sand", "start_override": None, "end_override": 40.0, "created_by": "first",
         "status": "confirmed"},
        {"text": None, "start_override": 37.9, "end_override": None, "created_by": "last"},
        {"start_override"}, READING_FIELDS,
    )
    if out["text"] != "Sand" or out["end_override"] != 40.0:
        bad.append(f"timing save wiped the text or the other edge: {out}")
    if out["created_by"] != "last":
        bad.append(f"created_by must be the last editor, not merged: {out}")
    # the reviewer's case: only a machine proposal is stored under the key
    out = merge_override_row(
        {"text": "Peaches", "start_override": None, "end_override": None, "status": "proposed"},
        {"text": None, "start_override": 12.0, "end_override": None, "status": "confirmed"},
        {"start_override", "status"}, READING_FIELDS,
    )
    if out["text"] is not None:
        bad.append(f"a timing save confirmed the machine's proposed text: {out}")
    for b in bad[:10]:
        print("FAIL", b)
    print("verify_override_merge:", "OK" if not bad else f"{len(bad)} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

"""Unit checks for the setlist fusion (ADR-0036 §1) — pure parts only, no network/model.

Covers instant location (folded, punctuation-tolerant, artist-pairing window,
char-offset time interpolation, recap cues), the garble-tolerant duplicate/pin split,
the pin-interval ORDER constraint, and the directional MB-preferring assignment.
The live behavior is validated by `tooling/eval_setlist.py` (real show + MusicBrainz).

Run: $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_setlist_unit.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from types import SimpleNamespace  # noqa: E402

from app.pipeline.setlist import (  # noqa: E402
    assign,
    drop_duplicates,
    find_instants,
    fuse_setlist,
    speech_runs,
    track_pins,
)

S = SimpleNamespace(
    setlist_enabled=True, setlist_fwd_margin_s=600.0, setlist_bwd_margin_s=240.0,
    setlist_pair_window_chars=800, setlist_dup_adjacent_s=240.0,
    setlist_pin_max_dist_s=900.0,
)
FAILURES: list[str] = []


def check(name: str, cond: bool) -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    if not cond:
        FAILURES.append(name)


def runs_of(*blocks):
    return speech_runs(list(blocks))


def sp(t, end, text):
    return {"kind": "speech", "t": t, "end": end, "text": text}


MUS = {"kind": "music", "t": 0.0, "end": 0.0}

# --- speech_runs ---------------------------------------------------------------------
print("speech_runs:")
runs = runs_of(sp(0, 60, "hello"), MUS, sp(200, 260, "   "), sp(300, 350, "aa"), sp(350, 400, "bb"))
check("music splits runs, empty blocks dropped, neighbors merge",
      len(runs) == 2 and runs[0]["text"] == "hello" and runs[1]["text"] == "aa\nbb")

# --- find_instants -------------------------------------------------------------------
print("find_instants:")
runs = runs_of(sp(100, 200, "And now a song by a band called The Weirdos. "
                            "It's a song called Life of Crime, an unimpeachable song."))
inst = find_instants("The Weirdos", "Life of Crime", runs, 800)
check("intro instant found, interpolated inside the block",
      len(inst) == 1 and 100.0 <= inst[0][0] <= 200.0 and inst[0][1] is False)
inst = find_instants("weirdos", "life of crime!", runs, 800)
check("case/punctuation tolerant", len(inst) == 1)
inst = find_instants("UK Subs", "Same Thing", runs_of(
    sp(0, 60, "a tremendous UK Sub's b-side. It's a song called Same Thing.")), 800)
check("token tail tolerance (UK Sub's ~ UK Subs)", len(inst) == 1)
inst = find_instants("Squatwiler", "Very Cool Hot for Teacher (cover)", runs_of(
    sp(0, 60, "a band called Squatwiler did a cover of Very Cool Hot for Teacher.")), 800)
check("parenthetical title decoration stripped", len(inst) == 1)
far = runs_of(sp(0, 100, "Tenacious D will be performing at the benefit. " + "x " * 500
                 + " The last song was The Contender, a great track."))
check("artist far from title -> no pairing (wrong-LLM-pair killer)",
      find_instants("Tenacious D", "The Contender", far, 800) == [])
cross = runs_of(sp(0, 60, "The next track was by a band called Q and Not You."),
                sp(60, 120, "They played Coachella, and the song is called Ex-pollination."))
check("artist and title pair across adjacent blocks in one run",
      len(find_instants("Q and Not You", "Ex-pollination", cross, 800)) == 1)
cross_song = runs_of(sp(0, 60, "The next track was by a band called Q and Not You."), MUS,
                     sp(200, 260, "The song was called Ex-pollination."))
check("no pairing across a music marker",
      find_instants("Q and Not You", "Ex-pollination", cross_song, 800) == [])
recap = runs_of(sp(300, 360, "That was the Mark of Cain doing a song called The Contender."))
inst = find_instants("Mark of Cain", "The Contender", recap, 800)
check("recap cue flags the instant", len(inst) == 1 and inst[0][1] is True)
both = runs_of(sp(0, 60, "Here's the Ruts with In a Rut."), MUS,
               sp(500, 560, "You just heard the Ruts doing In a Rut."))
inst = find_instants("The Ruts", "In a Rut", both, 800)
check("multiple instants collected with per-instant direction",
      len(inst) == 2 and inst[0][1] is False and inst[1][1] is True)
multi = runs_of(sp(0, 60, "Didi Ramone did a song called Mashed Potato with backing vocals."))
check("multi-artist credit matches on its first segment",
      len(find_instants("Didi Ramone, Debbie Harry", "Mashed Potato", multi, 800)) == 1)

# --- drop_duplicates ------------------------------------------------------------------
print("drop_duplicates:")
tracks = [
    {"start_sec": 322.0, "end_sec": 500.0, "artist": "Buzzcocks", "title": "Harmony In My Head"},
    {"start_sec": 5321.0, "end_sec": 5360.0, "artist": "Dee Dee King", "title": "Mash Potato Time"},
    {"start_sec": 5667.0, "end_sec": 5820.0, "artist": "Lambert, Hendricks", "title": "Twisted"},
]
cands = [
    {"artist": "Buzzcocks", "title": "Harmony in my head", "instants": [(100.0, False)]},
    # artist tokens share NOTHING with "Dee Dee King" — only time adjacency catches it
    {"artist": "Didi Ramone", "title": "Mashed Potato", "instants": [(5250.0, False)]},
    # same-slot garble with a non-matching title stays FREE (not a duplicate)
    {"artist": "Slim Gaylord", "title": "Yip Rock Crazy", "instants": [(5260.0, False)]},
]
free = drop_duplicates(cands, tracks, adj_s=240.0)
check("artist-overlap + adjacency duplicates dropped, garble survives",
      [c["artist"] for c in free] == ["Slim Gaylord"])

# --- track_pins ----------------------------------------------------------------------
print("track_pins:")
runs = runs_of(
    sp(80, 130, "We start with Harmony in my Head by the Buzzcocks. "
                "Next up the Weirdos with Life of Crime."), MUS,
    sp(660, 720, "That was Harmony in my head by the Buzzcocks, folks."), MUS,
    sp(1240, 1350, "Here's Harmony in my Head by the Buzzcocks. And now Bloodstains "
                   "by the wonderful band Agent Orange."),
)
tracks = [
    {"start_sec": 322.0, "end_sec": 580.0, "artist": "Buzzcocks", "title": "Harmony In My Head"},
    {"start_sec": 580.0, "end_sec": 660.0, "artist": "Weirdos", "title": "Life of Crime"},
    {"start_sec": 1356.0, "end_sec": 1500.0, "artist": "Agent Orange",
     "title": "Bloodstains (Original Version)"},
]
pins = track_pins(tracks, runs, 800, 900.0)
by_track = {tr: inst for inst, tr in pins}
check("every recognized track pinned from its own announcement",
      set(by_track) == {322.0, 580.0, 1356.0})
check("recap co-occurrence never pins; DP keeps the order-consistent intro",
      80.0 <= by_track[322.0] <= 130.0)
check("chain stays increasing across tracks",
      by_track[322.0] < by_track[580.0] < by_track[1356.0])
check("parenthetical track title still pins", 1240.0 <= by_track[1356.0] <= 1350.0)

# --- assign: direction, pins, MB preference ------------------------------------------
print("assign:")
# Order constraint: cand B announced AFTER pin P must land after P's track, cand A before.
slots = [{"start_sec": 700.0, "end_sec": 800.0}, {"start_sec": 1200.0, "end_sec": 1300.0}]
pins = [(150.0, 900.0)]  # a recognized track at 900 announced at t=150
a = {"artist": "A", "title": "TA", "instants": [(100.0, False)], "resolved": None}
b = {"artist": "B", "title": "TB", "instants": [(700.0, False)], "resolved": None}
props = assign([a, b], slots, pins, fwd_s=600.0, bwd_s=240.0)
got = {p["artist"]: p["start_sec"] for p in props}
check("pin interval routes by announcement order",
      got.get("A") == 700.0 and got.get("B") == 1200.0)

# Recaps are EXEMPT from pin ordering (hosts recap in arbitrary order: the 2853s
# "that was Mark of Cain... first you heard Tenor Saw" case).
slots = [{"start_sec": 2331.0, "end_sec": 2853.0}]
pins = [(2870.0, 2143.0)]  # Tenor Saw recapped AFTER Mark of Cain in the same breath
moc = {"artist": "Mark of Cain", "title": "The Contender",
       "instants": [(2854.0, True)], "resolved": None}
props = assign([moc], slots, pins, fwd_s=600.0, bwd_s=240.0)
check("recap ignores pin ordering", len(props) == 1 and props[0]["start_sec"] == 2331.0)

# MB-resolved candidate outranks an earlier-instant fallback for a contested slot.
slots = [{"start_sec": 5827.0, "end_sec": 5885.0}]
slim = {"artist": "Slim Gaylord", "title": "Yip Rock Crazy",
        "instants": [(5250.0, False)], "resolved": None}
mm = {"artist": "Minutemen", "title": "Joe McCarthy's Ghost", "instants": [(5290.0, False)],
      "resolved": {"artist": "Minutemen", "title": "Joe McCarthy's Ghost", "mbid": "x"}}
props = assign([slim, mm], slots, [], fwd_s=600.0, bwd_s=240.0)
check("MB-resolved wins a contested slot", len(props) == 1 and props[0]["artist"] == "Minutemen"
      and props[0]["mbid"] == "x")

# Recap anchors BACKWARD only; intro can't reach backward.
slots = [{"start_sec": 2331.0, "end_sec": 2500.0}]
rec = {"artist": "R", "title": "TR", "instants": [(2550.0, True)], "resolved": None}
intro = {"artist": "I", "title": "TI", "instants": [(2550.0, False)], "resolved": None}
props = assign([intro], slots, [], fwd_s=600.0, bwd_s=240.0)
check("intro after the slot never anchors backward", props == [])
props = assign([rec], slots, [], fwd_s=600.0, bwd_s=240.0)
check("recap anchors backward within margin", len(props) == 1 and props[0]["artist"] == "R")
far_rec = {"artist": "R", "title": "TR", "instants": [(2900.0, True)], "resolved": None}
check("recap beyond bwd margin stays unplaced",
      assign([far_rec], slots, [], 600.0, 240.0) == [])

# Forward margin bound + no double assignment.
slots = [{"start_sec": 700.0, "end_sec": 800.0}]
late = {"artist": "L", "title": "TL", "instants": [(50.0, False)], "resolved": None}
check("intro beyond fwd margin stays unplaced", assign([late], slots, [], 600.0, 240.0) == [])
slots = [{"start_sec": 700.0, "end_sec": 800.0}, {"start_sec": 750.0, "end_sec": 900.0}]
one = {"artist": "O", "title": "TO", "instants": [(650.0, False)], "resolved": None}
props = assign([one], slots, [], 600.0, 240.0)
check("a candidate claims at most one slot", len(props) == 1)

# --- fuse_setlist end-to-end (injected resolver, no network) --------------------------
print("fuse_setlist:")
blocks = [
    {"kind": "speech", "t": 0.0, "end": 100.0,
     "text": "First a song by The Alphas called Red Dawn. Then Betas with Blue Night."},
    {"kind": "music", "t": 100.0, "end": 300.0},
    {"kind": "speech", "t": 640.0, "end": 700.0, "text": "More talk."},
]
tracks = [
    {"start_sec": 100.0, "end_sec": 300.0, "artist": "The Alphas", "title": "Red Dawn"},
    {"start_sec": 310.0, "end_sec": 600.0, "artist": None, "title": None},
]
music = [
    {"artist": "The Alphas", "title": "Red Dawn"},      # duplicate of the recognized track
    {"artist": "Betas", "title": "Blue Night"},          # the missing one
    {"artist": "unknown", "title": "Something"},        # junk artist
    {"artist": "Ghost", "title": "Never Spoken"},       # not grounded in the reading
]
def _fake_resolve(a, t):
    return {"artist": a, "title": t, "mbid": "m1"} if a == "Betas" else None


props = fuse_setlist(music, blocks, tracks, S, resolve=_fake_resolve)
check("end-to-end: exactly the missing track proposed",
      len(props) == 1 and props[0]["artist"] == "Betas" and props[0]["start_sec"] == 310.0
      and props[0]["mbid"] == "m1")
check("empty candidates -> no proposals", fuse_setlist([], blocks, tracks, S) == [])

# CATALOG GATE (2026-07-22). "Betas - Blue Night" is grounded in the reading, is not a
# duplicate and is not junk — the only thing wrong with it is that MusicBrainz has no such
# record. Gated (the default), it must NOT reach the moderator as a proposal: un-validated
# LLM text lifted out of a garbled transcript is what made REC-0496f4db's tracklist noise.
S_gated = SimpleNamespace(**{**vars(S), "announce_unresolved_fallback": False})
check("catalog gate: an MB-unresolvable candidate is not proposed",
      fuse_setlist(music, blocks, tracks, S_gated, resolve=lambda a, t: None) == [])
# ...and the escape hatch still works for a catalogue MB doesn't cover.
S_open = SimpleNamespace(**{**vars(S), "announce_unresolved_fallback": True})
open_props = fuse_setlist(music, blocks, tracks, S_open, resolve=lambda a, t: None)
check("fallback ON still proposes the unresolved candidate",
      len(open_props) == 1 and open_props[0]["artist"] == "Betas"
      and open_props[0]["mbid"] is None)
# The gate must never drop a candidate MB DID resolve.
check("catalog gate keeps a resolved candidate",
      len(fuse_setlist(music, blocks, tracks, S_gated, resolve=_fake_resolve)) == 1)

print()
if FAILURES:
    print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("ALL CHECKS PASS")

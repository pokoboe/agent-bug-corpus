"""Offline unit checks for NEW-6 performance_bleed_flips (worker/app/pipeline/reading.py).

Pure — no DB. Run in the worker venv:
  $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_bleed_unit.py
"""

import sys

from app.pipeline.reading import performance_bleed_flips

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


def it(t: float, end: float, spk) -> dict:
    return {"t": t, "end": end, "speaker": spk}


HOST, SINGER, GUEST = 1, 2, 3

# The Dee Dee King shape: host outro · a-cappella intro · [span with singer] · rap tail.
items = [
    it(5300, 5312, HOST),      # 0 host sign-off
    it(5313, 5316, SINGER),    # 1 a-cappella intro
    it(5317, 5320, SINGER),    # 2 a-cappella intro
    it(5322, 5330, SINGER),    # 3 inside span
    it(5331, 5341, SINGER),    # 4 inside span
    it(5343, 5350, SINGER),    # 5 rap tail past the edge
    it(5351, 5358, SINGER),    # 6 rap tail
    it(5365, 5370, HOST),      # 7 host resumes
]
span = [(5321.0, 5342.0)]
flips = performance_bleed_flips(items, span, HOST)
ok(flips == {1, 2, 5, 6}, "intro + tail chains flip; host and in-span items untouched")

# The real REC-ad3b4040 shape: Whisper strands a sub-second unassigned sliver ("It's")
# right on the region edge. It must not cut the intro chain (it did, first pass).
items_frag = [
    it(5300, 5312, HOST),
    it(5313, 5316, SINGER),
    it(5317, 5320, SINGER),
    it(5321, 5321.2, None),    # degenerate fragment ON the edge
    it(5322, 5330, SINGER),
    it(5331, 5341, SINGER),
]
flips_frag = performance_bleed_flips(items_frag, [(5320.94, 5342.0)], HOST)
ok(1 in flips_frag and 2 in flips_frag, "sub-second unassigned sliver doesn't break the chain")
ok(3 in flips_frag, "the sliver itself is carried into the flip")
ok(0 not in flips_frag, "host outro before the intro stays host_speech")

# Hard negative: a GUEST talks right before the song but never sings inside it.
items2 = [it(100, 110, GUEST), it(112, 118, GUEST),
          it(122, 130, SINGER), it(131, 139, SINGER)]
ok(performance_bleed_flips(items2, [(120.0, 140.0)], HOST) == set(),
   "adjacent interview guest (absent inside the span) never flips")

# min_inside guard: one lone in-span item is not proof of a performer.
items3 = [it(90, 95, SINGER), it(101, 105, SINGER)]
ok(performance_bleed_flips(items3, [(100.0, 140.0)], HOST) == set(),
   "single in-span item fails min_inside")

# gap break: same voice but a 20s silence detaches the chain.
items4 = [it(80, 95, SINGER), it(122, 128, SINGER), it(129, 138, SINGER)]
ok(performance_bleed_flips(items4, [(120.0, 140.0)], HOST) == set(),
   "20s gap before the span edge breaks the chain")

# max_bleed cap: the chain stops at the first item starting > 45s before the edge
# (item 1 starts 49s out) — a long same-voice run can't swallow the whole show.
items5 = [it(50, 70, SINGER), it(71, 90, SINGER), it(91, 119, SINGER),
          it(122, 128, SINGER), it(129, 138, SINGER)]
flips5 = performance_bleed_flips(items5, [(120.0, 140.0)], HOST)
ok(flips5 == {2}, "bleed capped at max_bleed_s from the edge")

print(f"\nverify_bleed_unit: OK ({checks} checks)")

"""Offline unit checks for the Shazam-resilience wins (ADR-0031), no stack/network:
  1. cache-on-rerun reshape (`reuse_tracks_from_db`) + the music-stage reuse branch (no Shazam).
  2. connection-retry exponential backoff (`_recognize_backoff_s`).
  3. Windows loop fix — importing app.main installs the SelectorEventLoop policy.

Run:  PYTHONPATH="worker;." worker/venv/Scripts/python tooling/verify_music_resilience_unit.py
"""
import asyncio
import os
import sys
import uuid

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "worker"))
sys.path.insert(0, _ROOT)

from app.pipeline.stages.music import (  # noqa: E402
    MusicRecognition,
    _recognize_backoff_s,
    reuse_tracks_from_db,
)

from shared.contracts.pipeline import StageInput  # noqa: E402
from shared.enums import StageName  # noqa: E402

failures: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(name)


print("1. cache-on-rerun reshape + reuse branch")
rows = [{"start_sec": "1.0", "end_sec": "5.0", "title": "T", "artist": "A", "album": "Al",
         "isrc": "ISRC1", "provider_payload": {"x": 1}, "boundary_confidence": 0.8},
        {"start_sec": "5.0", "end_sec": "9.0", "title": None, "artist": None, "album": None,
         "isrc": None, "provider_payload": None, "boundary_confidence": None}]
shaped = reuse_tracks_from_db(rows)
check("reshape: provider_payload -> raw, floats, all keys",
      shaped[0] == {"start_sec": 1.0, "end_sec": 5.0, "title": "T", "artist": "A", "album": "Al",
                    "isrc": "ISRC1", "raw": {"x": 1}, "boundary_confidence": 0.8}, str(shaped[0]))
check("reshape: unrecognized row tolerated",
      shaped[1]["title"] is None and shaped[1]["raw"] is None)
check("reshape: empty/None -> []",
      reuse_tracks_from_db(None) == [] and reuse_tracks_from_db([]) == [])

# the music stage returns reuse tracks WITHOUT touching Shazam (no audio supplied at all)
si = StageInput(job_id=uuid.uuid4(), recording_id=uuid.uuid4(),
                stage=StageName.MUSIC_RECOGNITION, params={"reuse_tracks": shaped})
res = asyncio.run(MusicRecognition().run(si))
check("reuse branch returns the tracks", res.data.get("tracks") == shaped)
check("reuse branch marks engine=reused (no Shazam)", res.data.get("engine") == "reused")
check("reuse branch metric", res.metrics.get("reused_tracks") == 2)
# no reuse + no audio -> empty (does NOT crash, no network)
si2 = StageInput(job_id=uuid.uuid4(), recording_id=uuid.uuid4(), stage=StageName.MUSIC_RECOGNITION)
res2 = asyncio.run(MusicRecognition().run(si2))
check("no reuse + no audio -> empty, no call", res2.data.get("tracks",
                                                             []) == [] or "tracks" not in res2.data)

# ABSENCE must stay distinguishable from "the segmenter found nothing". These branches ran no
# segmenter at all, so they carry no `segmentation` key and `get_segmentation` returns None;
# a reader that treated a missing key as "no music" would silently invent an empty show.
check("reuse branch records NO segmentation (it ran no segmenter)",
      "segmentation" not in res.data, str(sorted(res.data)))
check("no-audio branch records NO segmentation",
      "segmentation" not in res2.data, str(sorted(res2.data)))

# And the branch that DOES segment must record it. No offline suite drove that branch before —
# it needs audio, and past it lies Shazam — so the one mutation that stayed green was "the
# stage stops recording the segmentation at all". Only recognition is stubbed here; the
# segmenter, the block split and the payload all run for real.
class _NoShazam(MusicRecognition):
    async def _recognize(self, samples, s, starts):
        return [], {"recognize_s": 0.0, "n_windows": len(starts), "n_calls": 0,
                    "n_matches": 0, "n_errors": 0, "last_error": None, "n_retries": 0}


rng = np.random.default_rng(7)
tone = (0.2 * np.sin(2 * np.pi * 220 * np.arange(16000 * 90) / 16000)).astype("float32")
si3 = StageInput(job_id=uuid.uuid4(), recording_id=uuid.uuid4(),
                 stage=StageName.MUSIC_RECOGNITION,
                 audio_samples=tone + 0.01 * rng.standard_normal(tone.size).astype("float32"))
# BOTH engines, every run - not whichever one happens to be the default. `segmentation_engine`
# selects between two branches and only the default one was ever executed offline, so the `vad`
# branch shipped writing into `metrics` fifty lines before `metrics` was bound and raised
# UnboundLocalError on every job. It was inert for as long as `structure` was the default and
# surfaced the moment SPEC-0007 flipped it. Pinning the setting here means neither branch can go
# dark again, whichever way the default points.
from app.core.config import get_settings as _gs  # noqa: E402
from app.pipeline.structure import MusicRegion as _MusicRegion  # noqa: E402

_real_engine = _gs().segmentation_engine
_real_margin = _gs().segmentation_talk_music_margin


def _with(engine, margin, fn):
    """Run `fn` with both settings pinned, then put them back."""
    object.__setattr__(_gs(), "segmentation_engine", engine)
    object.__setattr__(_gs(), "segmentation_talk_music_margin", margin)
    try:
        return fn()
    finally:
        object.__setattr__(_gs(), "segmentation_engine", _real_engine)
        object.__setattr__(_gs(), "segmentation_talk_music_margin", _real_margin)


# The MARGIN is pinned as well as the engine. Pinning only the engine left the
# `panns_status()` call one revert away from never executing offline again — the same
# "a check that reads the setting under test measures the setting" trap the engine loop
# was added to close. (/code-review, SPEC-0007.)
for _engine, _margin in (("structure", 0.0), ("vad", 0.0), ("vad", 0.20)):
    _tag = f"{_engine}/margin={_margin}"
    res3 = _with(_engine, _margin, lambda: asyncio.run(_NoShazam().run(si3)))
    seg = res3.data.get("segmentation")
    check(f"[{_tag}] the segmenting branch RECORDS its boundaries", isinstance(seg, dict),
          str(sorted(res3.data)))
    check(f"[{_tag}] the recorded segmentation names its engine and carries regions",
          bool(seg) and seg.get("engine") and len(seg.get("regions") or []) >= 1, str(seg)[:160])
    check(f"[{_tag}] region counts agree with the metrics the stage reports",
          bool(seg) and len(seg["regions"]) == res3.metrics.get("n_regions")
          and len(seg["blocks"]) == res3.metrics.get("n_blocks"),
          f"{len(seg['regions']) if seg else None}/{len(seg['blocks']) if seg else None} "
          f"vs {res3.metrics.get('n_regions')}/{res3.metrics.get('n_blocks')}")
    # A stage row that cannot say which discriminator ran cannot tell "judged everything and
    # dropped none" from "the weights were never fetched on this worker".
    check(f"[{_tag}] the stage reports which discriminator ran",
          isinstance(res3.metrics.get("segmentation_discriminator"), str),
          str(res3.metrics.get("segmentation_discriminator")))
    # A healthy worker that simply had nothing to judge must NOT report a provisioning
    # failure. `panns_status()` is process-global and says "not-loaded" until some run
    # reaches the scorer; the 90 s tone has no talk run, so the raw string would claim
    # the weights are missing on a machine where they are fine.
    check(f"[{_tag}] a show with nothing to judge does not claim missing weights",
          res3.metrics.get("segmentation_discriminator") != "not-loaded",
          str(res3.metrics.get("segmentation_discriminator")))
    check(f"[{_tag}] the structure chain and a disabled margin are DISTINGUISHABLE",
          res3.metrics.get("segmentation_discriminator")
          == ("n/a" if _engine == "structure" else
              ("margin-0" if _margin == 0.0 else
               res3.metrics.get("segmentation_discriminator"))),
          str(res3.metrics.get("segmentation_discriminator")))

print("1b. the vad branch's two downstream contracts")
# Both are about what the branch HANDS ON, which no audio fixture can force: VAD on synthetic
# tone yields exactly one region and never an empty list or a gap. So the segmenter is stubbed
# and the STAGE is real.
import app.pipeline.stages.music as _M  # noqa: E402

_real_vmr = _M.vad_music_regions


def _stub_regions(out):
    def run():
        _M.vad_music_regions = lambda *a, **k: list(out)
        try:
            return asyncio.run(_NoShazam().run(si3))
        finally:
            _M.vad_music_regions = _real_vmr
    return _with("vad", 0.20, run)


# (1) An empty region list is a VERDICT under `vad` - a show with no music at all. The
# fallback that turns [] into one whole-file region is guarded on `stage_input.structure
# is None`, which the vad branch never reads; `_analyze_structure` is best-effort and
# returns None on any exception, so one librosa failure on a talk-only broadcast used to
# relabel the WHOLE recording as music and sweep Shazam across pure speech.
_empty = _stub_regions([])
check("[vad] no music found stays NO music (not one whole-file region)",
      _empty.metrics.get("n_regions") == 0, str(_empty.metrics.get("n_regions")))
check("[vad] and the recorded segmentation agrees",
      (_empty.data.get("segmentation") or {}).get("regions") == [],
      str((_empty.data.get("segmentation") or {}).get("regions")))

# (2) `islands = []` silently deleted the +0.6 term in `assign_boundary_confidence`, which
# is what keeps two same-title tracks either side of a DJ break from being merged across it.
_two = _stub_regions([_MusicRegion(0.0, 30.0), _MusicRegion(50.0, 90.0)])
_isl = (_two.data.get("segmentation") or {}).get("islands")
check("[vad] the gap between two music regions is handed on as an ISLAND",
      bool(_isl) and any(abs(float(i["start"]) - 30.0) < 0.01 for i in _isl), str(_isl))
check("[vad] n_islands is reported, not hardcoded to zero",
      _two.metrics.get("n_islands") == len(_isl or []), str(_two.metrics.get("n_islands")))

print("2. connection-retry exponential backoff")
check("attempt 0 = base", _recognize_backoff_s(0, 0.7, 30.0) == 0.7)
check("exponential growth", _recognize_backoff_s(1, 0.7, 30.0) == 1.4
      and _recognize_backoff_s(2, 0.7, 30.0) == 2.8)
check("capped", _recognize_backoff_s(20, 0.7, 30.0) == 30.0)
check("negative attempt clamped", _recognize_backoff_s(-3, 0.7, 30.0) == 0.7)

print("3. Windows loop fix (SelectorEventLoop policy)")
import app.main  # noqa: E402,F401 — import installs the policy as a side effect

if sys.platform == "win32":
    pol = asyncio.get_event_loop_policy()
    check("Windows uses SelectorEventLoop policy",
          isinstance(pol, asyncio.WindowsSelectorEventLoopPolicy), type(pol).__name__)
else:
    check("non-Windows: skipped (no policy change)", True)

print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {failures}")
    sys.exit(1)
print("ALL CHECKS PASSED")

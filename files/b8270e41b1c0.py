"""Offline unit check of the chunked-transcribe language repair decision
(`chunked._majority_language`) — picks the show's language weighted by transcribed CONTENT so a
short mis-detected (often English-translated) chunk can't outvote the bulk of the show. No stack.

Run:  PYTHONPATH="worker;." worker/venv/Scripts/python tooling/verify_chunked_lang_unit.py
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "worker"))
sys.path.insert(0, _ROOT)

from app.pipeline.chunked import _majority_language  # noqa: E402

failures: list[str] = []


def check(name: str, cond: bool, detail: str = ""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def chunk(lang, n_segs, prob=0.95):
    return {"language": lang, "language_probability": prob,
            "segments": [{"start": 0, "end": 1}] * n_segs}


print("chunked._majority_language")

# 1. all Russian -> ru
check("all ru -> ru", _majority_language([chunk("ru", 100), chunk("ru", 80)]) == "ru")

# 2. the real bug: a mis-detected English intro chunk + the bulk in Russian -> ru wins on content
#    (English chunk ~180 segs, Russian chunks ~1180 segs total)
asr = [chunk("en", 180, 0.9)] + [chunk("ru", 300), chunk("ru", 400), chunk("ru", 480)]
check("english outlier outvoted by russian bulk", _majority_language(asr) == "ru",
      str(_majority_language(asr)))

# 3. if English genuinely dominates the content, it wins (no false correction of a real EN show)
check("english bulk -> en", _majority_language([chunk("en", 900), chunk("ru", 50)]) == "en")

# 4. a 0-segment chunk (silence) with a stray language is ignored
check("zero-seg chunk ignored",
      _majority_language([chunk("en", 0, 0.99), chunk("ru", 40)]) == "ru")

# 5. probability breaks an equal-segment tie
check("probability tiebreak",
      _majority_language([chunk("ru", 50, 0.99), chunk("de", 50, 0.30)]) == "ru")

# 6. single chunk -> its language
check("single chunk", _majority_language([chunk("ru", 10)]) == "ru")

# 7. nothing transcribed -> None
check("empty -> None", _majority_language([None, {"language": None, "segments": []}]) is None)


# --- the language a whole show is FORCED to needs more evidence than one window ------------
# REC-0f9d2aa6 (ФМ Достоевский, a RUSSIAN show, tango-heavy) offered exactly one qualifying
# speech region — 5.0 s at the tail of an 8-minute UNRECOGNIZED music region. That single
# sample said 'es' at p=0.956, the runner forced it on every chunk, and 3 of 80 transcript
# segments came back with any Cyrillic. The structure map below is the real one, measured.
import asyncio  # noqa: E402

import numpy as np  # noqa: E402
from app.pipeline.stages.asr import _language_windows, detect_language  # noqa: E402

_STRUCT = [
    {"kind": "music", "start": 4.0, "end": 499.0},
    {"kind": "speech", "start": 499.0, "end": 504.0},    # the only region >= 5 s
    {"kind": "music", "start": 504.0, "end": 1114.0},
    {"kind": "speech", "start": 1114.0, "end": 1117.0},  # too short to qualify
    {"kind": "music", "start": 1117.0, "end": 2673.0},
]
_SAMPLES = np.zeros(16000 * 2700, dtype="float32")
check("REC-0f9d2aa6's structure map yields exactly one usable window",
      len(_language_windows(_SAMPLES, _STRUCT, 5)) == 1)
# Below the floor this must return None WITHOUT loading Whisper — no GPU in this suite.
check("one window is not a vote: no language is forced (per-chunk auto-detect instead)",
      asyncio.run(detect_language(_SAMPLES, _STRUCT)) is None)

# --- VAD is the PRIMARY speech finder; the structure map is only the fallback --------------
# Measured against the owner's hand-made split of N175 (2026-09-03): the spectral map finds
# 0.7% of the real host speech and touches 1 of 14 DJ breaks, Silero VAD finds 94.6% at 91.4%
# precision and touches 14 of 14. So a structure map that LIES must not be believed when real
# speech is audible. Here the map claims the only speech is at 0-10 s (silence); the speech is
# actually at 20 s, and the chosen window must contain it.
from faster_whisper.audio import decode_audio  # noqa: E402

_SPEECH = decode_audio(os.path.join(_ROOT, "tests", "fixtures", "sample_speech.wav"), 16000)
_MIXED = np.zeros(16000 * 60, dtype="float32")
_MIXED[16000 * 20 : 16000 * 20 + len(_SPEECH)] = _SPEECH
_LYING = [{"kind": "speech", "start": 0.0, "end": 10.0},
          {"kind": "music", "start": 10.0, "end": 60.0}]
_win = _language_windows(_MIXED, _LYING, 5)
check("VAD overrides a lying structure map (window holds the real speech, not the silence)",
      len(_win) == 1 and float(np.abs(_win[0]).max()) > 0.01,
      f"{len(_win)} window(s), peak {float(np.abs(_win[0]).max()) if _win else 0:.4f}")
check("the fallback still works when VAD hears nothing (silent audio -> map's one region)",
      len(_language_windows(_SAMPLES, _STRUCT, 5)) == 1)

print()
if failures:
    print(f"FAILED: {len(failures)} check(s): {failures}")
    sys.exit(1)
print("ALL CHECKS PASSED")

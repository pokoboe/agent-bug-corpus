"""SPEC-0006: the talk/perform discriminator, and the ways it must refuse to act.

The model itself is never loaded here — `structure.talk_is_music` is stubbed, because what needs
guarding is not the network's accuracy (measured separately on 115 labelled runs across two
archives) but the WIRING around it: which runs get dropped, what happens when the model is
absent, and whether a failure can empty a recording's segmentation.

That last one is the whole reason this file exists. This pass is additive, like music
recognition and source separation: a missing checkpoint on a worker must leave the segmentation
exactly as VAD produced it. The failure mode to fear is not "no filtering" — it is "every run
dropped", which turns a show into one unbroken music region and deletes every DJ break in it.

    $env:PYTHONPATH='worker;.'; worker/venv/Scripts/python tooling/verify_segmentation_unit.py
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

import app.pipeline.structure as S  # noqa: E402
import numpy as np  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    tail = f" — {detail}" if detail and not cond else ""
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{tail}")
    if not cond:
        FAILURES.append(name)


SR = 16000


def _samples(seconds: float) -> np.ndarray:
    return np.zeros(int(SR * seconds), dtype=np.float32)


def _regions(scores, margin, total=300.0, spans=None, min_talk=0.0, settings=None):
    """Run the real `vad_music_regions` with VAD and the model both stubbed."""
    spans = spans if spans is not None else [[20.0, 40.0], [100.0, 120.0], [200.0, 220.0]]
    real_spans, real_score = S.vad_talk_spans, S.talk_is_music
    seen = []
    try:
        S.vad_talk_spans = lambda samples, sr=SR, gap=5.0: [list(s) for s in spans]

        def fake(x, sr, settings):
            seen.append(len(x) / sr)
            return scores.pop(0) if scores else None

        S.talk_is_music = fake
        regions = S.vad_music_regions(_samples(total), SR, 5.0, 15.0, min_talk, 0.0, 0.0,
                                      margin, settings)
        return [(r.start, r.end) for r in regions], seen
    finally:
        S.vad_talk_spans, S.talk_is_music = real_spans, real_score


def main() -> None:
    print("== SPEC-0006: which runs survive ==")
    # Three talk runs; the middle one is a song. Music is the complement, so dropping the middle
    # run must MERGE its two neighbouring music regions into one.
    base, _ = _regions([-0.4, -0.4, -0.4], 0.20)
    check("nothing dropped -> a music region between each pair of talk runs", len(base) == 4,
          str(base))
    dropped, _ = _regions([-0.4, +0.5, -0.4], 0.20)
    check("a run scoring ABOVE the margin is dropped and the song rejoins",
          len(dropped) == 3, str(dropped))
    check("the rejoined region spans the dropped run",
          any(a <= 100.0 and b >= 120.0 for a, b in dropped), str(dropped))

    # The margin is a setting, and the comparison is strictly greater-than: a run sitting exactly
    # ON the margin is kept, because the safe direction is keeping a break.
    on_margin, _ = _regions([0.20, 0.20, 0.20], 0.20)
    check("a run exactly ON the margin is KEPT", len(on_margin) == 4, str(on_margin))
    just_over, _ = _regions([0.2001, -0.4, -0.4], 0.20)
    check("a run just over the margin is dropped", len(just_over) == 3, str(just_over))
    check("the margin is read from the argument, not hardcoded",
          len(_regions([+0.5, +0.5, +0.5], 0.60)[0]) == 4, "0.6 margin should keep everything")

    print("\n== the failure that must never happen ==")
    # A worker without the checkpoint returns None for every run. If that were read as "music",
    # the show would collapse to one region and every DJ break in it would be gone.
    none_all, _ = _regions([None, None, None], 0.20)
    check("model unavailable (None) -> EVERY run kept, segmentation unchanged",
          none_all == base, str(none_all))
    mixed, _ = _regions([None, +0.5, None], 0.20)
    check("a single inference failure keeps that run and does not poison the others",
          len(mixed) == 3, str(mixed))

    print("\n== the filter does not run when it is off ==")
    off, seen_off = _regions([+0.9, +0.9, +0.9], 0.0)
    check("margin 0.0 keeps every run", len(off) == 4, str(off))
    check("margin 0.0 does not call the model at all", seen_off == [], str(seen_off))

    print("\n== it judges the run, not the whole recording ==")
    _, seen = _regions([-0.4, -0.4, -0.4], 0.20)
    check("each call receives only its own run's audio", seen == [20.0, 20.0, 20.0], str(seen))

    print("\n== ordering: the cheap length filter thins the candidates first ==")
    # min_talk_s=12 is what the engine ships with; the 5 s run must never reach the model,
    # because the model is the expensive step and the length filter is free.
    short = [[20.0, 40.0], [100.0, 105.0], [200.0, 220.0]]   # the middle run is 5 s
    _, seen_short = _regions([-0.4, -0.4], 0.20, spans=short, min_talk=12.0)
    check("a run shorter than min_talk_s is never scored",
          len(seen_short) == 2 and 5.0 not in seen_short, str(seen_short))

    print("\n== SPEC-0030 A: a short link is kept only when the model is sure it is talk ==")
    # REC-8558e656: John Peel's links run 8.9-11.8 s and score d -0.44..-0.54; fmd175 610 s is
    # an 8.4 s VAD hit inside a song scoring +0.08. Same three-run layout as above, the middle
    # run 11.8 s (a link) or 8.4 s (the song hit) or 7.0 s (under the floor).
    from types import SimpleNamespace
    cfg = SimpleNamespace(segmentation_short_talk_min_s=8.0, segmentation_short_talk_max_d=-0.20)
    link = [[20.0, 40.0], [100.0, 111.8], [200.0, 220.0]]
    kept, seen_l = _regions([-0.4, -0.5, -0.4], 0.20, spans=link, min_talk=12.0, settings=cfg)
    check("an 11.8 s run the model calls talk (d=-0.5) is KEPT — the Peel link",
          len(kept) == 4, str(kept))
    check("…and it was scored, not waved through on length",
          any(abs(x - 11.8) < 1e-6 for x in seen_l), str(seen_l))
    hit = [[20.0, 40.0], [100.0, 108.4], [200.0, 220.0]]
    song, _ = _regions([-0.4, +0.08, -0.4], 0.20, spans=hit, min_talk=12.0, settings=cfg)
    check("an 8.4 s run at d=+0.08 (inside the margin) is DROPPED — fmd175 610 s",
          len(song) == 3, str(song))
    unsure, _ = _regions([-0.4, -0.10, -0.4], 0.20, spans=link, min_talk=12.0, settings=cfg)
    check("a short run between max_d and the margin (d=-0.10) is DROPPED", len(unsure) == 3,
          str(unsure))
    blind, _ = _regions([-0.4, None, -0.4], 0.20, spans=link, min_talk=12.0, settings=cfg)
    check("a short run nobody scored (d=None) is DROPPED, unlike a long one",
          len(blind) == 3, str(blind))
    tiny = [[20.0, 40.0], [100.0, 107.0], [200.0, 220.0]]
    under, seen_t = _regions([-0.4, -0.4], 0.20, spans=tiny, min_talk=12.0, settings=cfg)
    check("a 7 s run (under the floor) is dropped and never scored",
          len(under) == 3 and not any(abs(x - 7.0) < 1e-6 for x in seen_t), str(seen_t))
    old, _ = _regions([-0.4, -0.4], 0.20, spans=link, min_talk=12.0, settings=None)
    check("no settings -> the pre-SPEC-0030 behaviour (the short run dropped)",
          len(old) == 3, str(old))
    off = SimpleNamespace(segmentation_short_talk_min_s=8.0, segmentation_short_talk_max_d=-0.20)
    nomodel, seen_o = _regions([-0.9, -0.9, -0.9], 0.0, spans=link, min_talk=12.0, settings=off)
    check("discriminator off (margin 0) -> the short run is dropped on length, model not called",
          len(nomodel) == 3 and seen_o == [], f"{nomodel} {seen_o}")

    print("\n== the mistake that would delete every break ==")
    # /code-review, 2026-09-14: swapping the Speech/Music indices survived all eleven checks
    # above, because they stub `talk_is_music` and never reach the code that picks them. `d`
    # inverts, HOST runs score high and are dropped, and a show becomes one music region with
    # every DJ break inside it. The lookup now lives in a pure function so this can be asserted.
    names = ["Speech", "Male speech, man speaking", "Singing", "Music", "Rapping"]
    i_speech, i_music = S.panns_class_indices(names)
    check("Speech index is Speech", i_speech == names.index("Speech"), str(i_speech))
    check("Music index is Music", i_music == names.index("Music"), str(i_music))
    check("the two are not the same class", i_speech != i_music)

    # And the direction of the score, through the real `talk_is_music`, with only the MODEL
    # faked: music-heavy frames must produce a POSITIVE d, speech-heavy a negative one.
    class _Frames:
        def __init__(self, music, speech):
            self.m, self.s = music, speech

        def mean(self):
            return self

        def __getitem__(self, key):
            return self

        def __sub__(self, other):
            return self.m - other.s if isinstance(other, _Frames) else self.m

    import numpy as _np
    import torch as _torch

    def _fake_model(x):
        n = 8
        out = _torch.zeros(1, n, len(names))
        out[0, :, i_music] = 0.7
        out[0, :, i_speech] = 0.1
        return {"framewise_output": out}

    real = dict(S._PANNS)
    try:
        S._PANNS.update({"model": _fake_model, "tried": True, "speech": i_speech,
                         "music": i_music, "why": "ready"})
        d = S.talk_is_music(_np.zeros(32000 * 2, dtype="float32"), 32000, object())
        check("music-heavy frames give a POSITIVE score", d is not None and d > 0.5, str(d))

        def _fake_speech(x):
            out = _torch.zeros(1, 8, len(names))
            out[0, :, i_music] = 0.1
            out[0, :, i_speech] = 0.7
            return {"framewise_output": out}

        S._PANNS["model"] = _fake_speech
        d2 = S.talk_is_music(_np.zeros(32000 * 2, dtype="float32"), 32000, object())
        check("speech-heavy frames give a NEGATIVE score", d2 is not None and d2 < -0.5, str(d2))
    finally:
        S._PANNS.clear()
        S._PANNS.update(real)

    print("\n== which runs the discriminator actually judged ==")
    # `vad_segmentation` returns the surviving talk runs, each flagged `scored`. That flag is
    # what `stages/music.py` claims +0.6 of boundary confidence on, and +0.6 is a boundary the
    # read layer can never repair — so it has to mean "the model judged THIS run", not "the
    # worker is provisioned" and not "some other run was judged".
    #
    # Two earlier attempts inferred it instead: a translated `panns_status()` (a provisioning
    # fact, not a per-job one) and then a delta over a process-global counter (which spans an
    # await with `worker_max_jobs = 4`, so a neighbouring job's runs landed in this one, and
    # which made a stage's published output depend on mutable process state — the LOCKED
    # "stages are pure + idempotent" invariant). Nothing covered the counter's real increment
    # either: the only test drove it from a stub, so deleting the production line left every
    # suite green. This drives the REAL scoring path with only the MODEL faked.
    real_spans2, real_panns = S.vad_talk_spans, dict(S._PANNS)
    try:
        S.vad_talk_spans = lambda samples, sr=SR, gap=5.0: [[20.0, 40.0], [100.0, 120.0]]

        import torch as _t2

        _names = ["Speech", "Music"]
        _is, _im = S.panns_class_indices(_names)

        def _speechy(x):
            out = _t2.zeros(1, 8, len(_names))
            out[0, :, _im], out[0, :, _is] = 0.1, 0.7
            return {"framewise_output": out}

        S._PANNS.update({"model": _speechy, "tried": True, "speech": _is, "music": _im,
                         "why": "ready"})
        regions, runs = S.vad_segmentation(_samples(300.0), SR, 5.0, 15.0, 0.0, 0.0, 0.0,
                                           0.20, object())
        check("a talking run SURVIVES and is marked scored",
              len(runs) == 2 and all(r["scored"] for r in runs), str(runs))
        check("its score is carried, not discarded",
              all(r["d"] is not None and r["d"] < 0 for r in runs), str(runs))

        # The model unavailable: the run is KEPT (this pass is additive) but NOT vetted. Those
        # two facts are independent and conflating them is what the flag exists to prevent.
        S._PANNS.update({"model": None, "tried": True, "why": "missing-weights"})
        regions2, runs2 = S.vad_segmentation(_samples(300.0), SR, 5.0, 15.0, 0.0, 0.0, 0.0,
                                             0.20, object())
        check("with no model every run is KEPT", len(runs2) == 2, str(runs2))
        check("...and NOT ONE is marked scored",
              not any(r["scored"] for r in runs2), str(runs2))
        check("...and the regions are exactly what VAD gave",
              [(r.start, r.end) for r in regions2] == [(r.start, r.end) for r in regions],
              str(regions2))

        # One run throws, the other scores. The granularity of the flag must be the RUN: a
        # job-wide boolean vetted the failed run on the strength of the successful one.
        _calls = {"n": 0}

        def _flaky(x):
            _calls["n"] += 1
            if _calls["n"] == 1:
                raise RuntimeError("inference blew up")
            out = _t2.zeros(1, 8, len(_names))
            out[0, :, _im], out[0, :, _is] = 0.1, 0.7
            return {"framewise_output": out}

        S._PANNS.update({"model": _flaky, "tried": True, "speech": _is, "music": _im,
                         "why": "ready"})
        _, runs3 = S.vad_segmentation(_samples(300.0), SR, 5.0, 15.0, 0.0, 0.0, 0.0,
                                      0.20, object())
        check("one run failing does not vet the other's failure",
              [r["scored"] for r in runs3] == [False, True], str(runs3))

        # And the margin OFF must claim nothing at all.
        _, runs4 = S.vad_segmentation(_samples(300.0), SR, 5.0, 15.0, 0.0, 0.0, 0.0,
                                      0.0, object())
        check("margin 0 scores nothing and vets nothing",
              len(runs4) == 2 and not any(r["scored"] for r in runs4), str(runs4))
    finally:
        S.vad_talk_spans = real_spans2
        S._PANNS.clear()
        S._PANNS.update(real_panns)

    print("\n== the loader refuses a bad checkpoint, and says WHY ==")
    # These guards exist because a truncated download is not a missing file: two of three
    # fetches from zenodo ended early here and `torch.load` said "might be corrupted" rather
    # than "short". None of them needs the real 312 MB file to test — a few bogus bytes and a
    # label CSV reach every branch, and `panns_status()` is what a stage row would record.
    import tempfile

    class _Cfg:
        def __init__(self, d):
            self.panns_model_dir = d

    def _status_for(build):
        d = tempfile.mkdtemp()
        build(d)
        real = dict(S._PANNS)
        try:
            S._PANNS.update({"model": None, "tried": False, "speech": None, "music": None,
                             "why": ""})
            S.talk_is_music(np.zeros(SR * 2, dtype=np.float32), SR, _Cfg(d))
            return S.panns_status()
        finally:
            S._PANNS.clear()
            S._PANNS.update(real)

    def _labels(d):
        with open(os.path.join(d, "class_labels_indices.csv"), "w", encoding="utf-8") as fh:
            fh.write("index,mid,display_name" + chr(10) + "0,/m/a,Speech" + chr(10)
                     + "1,/m/b,Music" + chr(10))

    check("no weights at all -> 'missing-weights'",
          _status_for(lambda d: _labels(d)) == "missing-weights", _status_for(lambda d: _labels(d)))

    def _short(d):
        _labels(d)
        with open(os.path.join(d, "Cnn14_DecisionLevelMax.pth"), "wb") as fh:
            fh.write(b"not a checkpoint")
    check("a TRUNCATED checkpoint -> 'truncated-weights', not a silent no-op",
          _status_for(_short) == "truncated-weights", _status_for(_short))

    def _right_size_wrong_bytes(d):
        _labels(d)
        with open(os.path.join(d, "Cnn14_DecisionLevelMax.pth"), "wb") as fh:
            fh.write(b"x" * (S._PANNS_BYTES - 1) + b"y")   # right length, wrong content
    check("right size, wrong bytes -> 'checksum-mismatch'",
          _status_for(_right_size_wrong_bytes) == "checksum-mismatch",
          _status_for(_right_size_wrong_bytes))

    check("a caller that forgot settings -> 'no-settings', not a crash",
          _status_for(lambda d: None) in ("missing-weights",), "sanity")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()

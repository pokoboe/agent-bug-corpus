"""SPEC-0008: does non-speech in the input change how many PEOPLE the archive publishes?

The spec's whole premise is that singing turns, by taking part in the silhouette, can push
`_estimate_labels` onto the wrong side of a near-tie and publish two hosts as one person. That
premise was measured on one real recording (96d9e5d1: K=3 scores 0.430 and lumps the hosts, K=7
scores 0.446 and separates them — 0.016 apart). A measurement on one recording is a fact about
that recording; this asks whether the MECHANISM reproduces on input we control.

Nothing is stubbed except the embeddings, which are built as points on a sphere with a known
answer: two speech clusters, deliberately similar to each other, plus a third cluster far from
both standing in for sung vocals.

    $env:PYTHONPATH='worker;.'
    worker/venv/Scripts/python tooling/verify_speaker_clustering_unit.py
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

import numpy as np  # noqa: E402
from app.pipeline.stages.diarization import _estimate_labels  # noqa: E402

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    tail = f" — {detail}" if detail and not cond else ""
    print(f"  {'PASS' if cond else 'FAIL'}  {name}{tail}")
    if not cond:
        FAILURES.append(name)


DIM = 64
MAX_K, MIN_SIL = 8, 0.18


def cluster(rng, centre, n, spread):
    """`n` unit vectors scattered around `centre` by `spread`."""
    v = np.asarray(centre, dtype="float64")[None, :] + spread * rng.standard_normal((n, DIM))
    return list(v / np.linalg.norm(v, axis=1, keepdims=True))


def air(labels, durs):
    out: dict = {}
    for lb, d in zip(labels, durs):
        out[int(lb)] = out.get(int(lb), 0.0) + d
    return {k: v for k, v in sorted(out.items(), key=lambda kv: -kv[1]) if v >= 30}


def main() -> None:
    rng = np.random.default_rng(11)
    a, b, c = np.zeros(DIM), np.zeros(DIM), np.zeros(DIM)
    # Geometry taken from the MEASUREMENT, not invented. On 96d9e5d1 the two host centroids
    # sit at cosine 0.192 and the singing centroid at 0.141 / 0.112 from them — so singing is
    # NOT a far outlier, it is a third cluster at about the same distance, which is exactly why
    # it competes for a slot. A first draft of this file put the hosts at cosine 0.62 and the
    # singing orthogonal; at that geometry the hosts are inseparable with or without the
    # filter, and the check failed for a reason that had nothing to do with the defect.
    a[0] = 1.0
    b[0], b[1] = 0.192, (1 - 0.192 ** 2) ** 0.5
    c[0], c[1], c[2] = 0.13, 0.13, (1 - 2 * 0.13 ** 2) ** 0.5

    # SPREAD is measured too, not fitted. On the real turns the mean cosine of a turn to its
    # own cluster centroid is 0.72-0.85; for `DIM` independent gaussian perturbations of a unit
    # vector that cohesion is 1/sqrt(1 + DIM*sigma^2), so sigma = 0.104 reproduces ~0.77. Every
    # number in this fixture therefore comes from the recording, and none of them was moved
    # until the check went green.
    SPREAD = 0.104
    host_a = cluster(rng, a, 38, SPREAD)
    host_b = cluster(rng, b, 22, SPREAD)
    sung = cluster(rng, c, 34, SPREAD)
    d_a, d_b, d_s = [9.7] * 38, [7.1] * 22, [2.1] * 34   # the measured medians

    print("1. the premise: does non-speech move the answer?")
    with_sung = host_a + host_b + sung
    dur_with = d_a + d_b + d_s
    lab_w, info_w = _estimate_labels(with_sung, MAX_K, MIN_SIL)
    got_w = air(lab_w, dur_with)
    print(f"   WITH singing   -> {info_w}, clusters over 30 s: "
          + ", ".join(f"{v:.0f}s" for v in got_w.values()))

    without = host_a + host_b
    dur_without = d_a + d_b
    lab_o, info_o = _estimate_labels(without, MAX_K, MIN_SIL)
    got_o = air(lab_o, dur_without)
    print(f"   WITHOUT singing-> {info_o}, clusters over 30 s: "
          + ", ".join(f"{v:.0f}s" for v in got_o.values()))

    # The filter's job, stated as a property rather than as a K: after removing the non-speech
    # turns, the two hosts must land in DIFFERENT clusters. Checked by label agreement, not by
    # counting clusters, because K alone does not say WHO ended up together.
    def separated(labels, n_a):
        la, lb = labels[:n_a], labels[n_a:]
        return len(set(la) & set(lb)) == 0

    check("without the singing turns, the two hosts are SEPARATED",
          separated(lab_o, len(host_a)), f"labels {sorted(set(lab_o))}")
    check("and both keep real air-time", len(got_o) >= 2, str(got_o))

    lumped = not separated(lab_w, len(host_a))
    print(f"\n   with the singing present the hosts are "
          f"{'LUMPED (the defect reproduces)' if lumped else 'still separated'}")
    if not lumped:
        print("   NOTE: the mechanism did NOT reproduce on synthetic input. SPEC-0008's "
              "premise rests on the measurement on 96d9e5d1, where it is real; this file "
              "cannot claim to be the RED check for it, and says so rather than being "
              "quietly weakened until it passes.")

    print("\n2. the music filter itself (SPEC-0008)")
    from types import SimpleNamespace

    from app.pipeline.chunked import speech_turn_indices, spread_labels

    cfg = SimpleNamespace(reading_suppress_frac=0.60, speaker_music_filter_max_frac=0.80)

    def turns_at(spans):
        return [{"start": a, "end": b} for a, b in spans]

    # Two talk runs outside the music, one sung run inside it.
    t = turns_at([(0, 20), (100, 120), (50, 60)])
    md = {"segmentation": {"regions": [{"start": 40.0, "end": 90.0, "kind": "music"}]}}
    keep, info = speech_turn_indices(t, md, cfg)
    check("a turn inside a music region is dropped from the count",
          keep == [0, 1] and info["n_music_turns"] == 1, f"{keep} {info}")
    check("and the drop is COUNTED, not silent",
          info["music_turns_s"] == 10.0 and info["filter_applied"] is True, str(info))

    # THE OWNER'S SCENARIO A: the segmenter caught the DJ break, so the host's turn is OUTSIDE
    # the region by construction and the filter never sees it. This is the case that makes the
    # design safe, so it is asserted rather than assumed.
    t2 = turns_at([(0, 20), (45, 85), (100, 120)])
    md2 = {"segmentation": {"regions": [{"start": 40.0, "end": 45.0, "kind": "music"},
                                        {"start": 85.0, "end": 95.0, "kind": "music"}]}}
    keep2, info2 = speech_turn_indices(t2, md2, cfg)
    check("a DJ break the segmenter EXCLUDED from a region survives the filter",
          keep2 == [0, 1, 2] and info2["n_music_turns"] == 0, f"{keep2} {info2}")

    print("\n3. the escape hatches, which exist because a guard that cannot fire is this "
          "register's favourite defect")
    # Nearly all music: John Peel has 160 s of speech in 48 minutes.
    # TWO survivors on purpose: the first draft of this fixture left only one, so it tripped
    # the OTHER hatch and the check passed for the wrong reason. 10 s of speech against 400 s
    # of music is 97.6 % removed, well over the 80 % ceiling.
    t3 = turns_at([(0, 5), (10, 15), (100, 500)])
    md3 = {"segmentation": {"regions": [{"start": 90.0, "end": 600.0, "kind": "music"}]}}
    keep3, info3 = speech_turn_indices(t3, md3, cfg)
    check("removing most of the air-time ABANDONS the filter",
          keep3 == [0, 1, 2] and info3["filter_applied"] is False, f"{keep3} {info3}")
    check("and says WHY", info3["filter_skipped"] == "most-of-the-air-time-is-music",
          str(info3))

    t4 = turns_at([(0, 20), (50, 60), (70, 80)])
    md4 = {"segmentation": {"regions": [{"start": 40.0, "end": 90.0, "kind": "music"}]}}
    keep4, info4 = speech_turn_indices(t4, md4, cfg)
    check("fewer than two survivors ABANDONS the filter",
          keep4 == [0, 1, 2] and info4["filter_skipped"] == "fewer-than-two-speech-turns",
          f"{keep4} {info4}")

    keep5, info5 = speech_turn_indices(t, {"segmentation": {"regions": []}}, cfg)
    check("no music regions at all -> unchanged, and recorded as such",
          keep5 == [0, 1, 2] and info5["filter_skipped"] == "no-music-regions", str(info5))

    print("\n4. every turn still carries a label (the timeline must not gain a hole)")
    lab = spread_labels(t, [0, 1], [0, 1])
    check("a filtered turn inherits its nearest kept neighbour's label",
          len(lab) == 3 and set(lab) <= {0, 1}, str(lab))
    check("and the filter can NEVER invent a speaker",
          set(lab) <= {0, 1}, str(lab))
    check("with nothing filtered the labels pass through untouched",
          spread_labels(t, [0, 1, 2], [0, 1, 0]) == [0, 1, 0], str(lab))

    print("\n2. the refusals, which must hold whatever the clustering does")
    one, _ = _estimate_labels(cluster(rng, a, 1, 0.3), MAX_K, MIN_SIL)
    check("a single turn cannot be two speakers", len(set(one)) == 1, str(one))
    two, _ = _estimate_labels(cluster(rng, a, 2, 0.3), MAX_K, MIN_SIL)
    check("two turns cannot exceed two speakers", len(set(two)) <= 2, str(two))
    # One voice must not shatter: this is what `min_sil` exists for and what a filter that
    # removed too much would break.
    solo, info_s = _estimate_labels(cluster(rng, a, 40, 0.30), MAX_K, MIN_SIL)
    check("one voice stays ONE speaker (the monologue case)",
          len(set(solo)) == 1, f"{info_s} -> {sorted(set(solo))}")

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()

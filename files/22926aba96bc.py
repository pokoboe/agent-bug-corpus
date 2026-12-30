"""Audio structure analysis — the spine of the segment-first pipeline (ADR-0014).

Classifies the timeline into `speech | music | silence` segments so the runner can route
each region to the right specialist (ASR on speech only, Shazam per music block, nothing
on silence). The classic path is lightweight and dependency-free: numpy spectral features,
no torch (ADR-0011).

**That is no longer true of the whole module, and since SPEC-0007 it is not true of the
DEFAULT path either.** SPEC-0006 added `talk_is_music`, which loads a 312 MB PANNs checkpoint
through torch on CPU; it is reached when `segmentation_talk_music_margin > 0`, and that is now
**0.20**, so torch loads on every job that uses the `vad` engine — which is the default. The
header twice said otherwise (first 'NO torch' flatly, then 'off by default') and was twice
wrong; this is the third correction and it names the hazard rather than the flag.

**The hazard: CPU is a correctness requirement, not a performance choice.** Measured in this
venv with `large-v3` resident on CUDA through CTranslate2, a CUDA torch op kills the process
with exit code 127 (`Could not load symbol cudnnGetLibConfig`) and `except Exception` never
runs. CPU torch in the same process is fine. That is why demucs is subprocessed and why this
need not be — see `_panns`.

The speech/music discriminator rests on three classic, robust features (Scheirer & Slaney
'97 lineage):
  * 4 Hz envelope modulation — speech energy modulates strongly at the ~4 Hz syllabic
    rate; music does not. This is the primary discriminator.
  * low-energy-frame ratio (LER) — speech has many short pauses (gappy energy); music is
    more continuous.
  * ZCR variance — speech alternates voiced/unvoiced (high variance); music is steadier.

Output: list[{start, end, kind}] in seconds, smoothed and merged, min-duration enforced.
"""

import logging
import re
import threading

import numpy as np

from app.pipeline.types import MusicRegion, require

logger = logging.getLogger(__name__)

_SR = 16000

# --- DJ-cue lexicon (ADR-0024): host intros/outros are full of these; lyrics are not. ---
# Strong cues (2 pts) are unambiguous host phrases; weak cues (1 pt) need a second hit.
# Multilingual + language-free: en and ru cues don't collide with each other's lyrics, so we
# always score against the union. A talk island needs >= music_talk_cue_min points total.
_DJ_CUES_STRONG = [
    r"that was", r"you(?:'?re| are) listening", r"you just heard", r"you heard",
    r"my name is", r"coming up", r"here'?s (?:a|the|some|another|the next)",
    r"from the (?:album|lp|new|latest)", r"off the (?:album|lp)", r"the album is called",
    r"brand[- ]new", r"stay tuned", r"we'?ll be (?:right )?back", r"rock show",
    r"radio (?:one|1)", r"you'?re (?:hanging out|tuned)", r"request",
    r"прозвуч", r"в эфире", r"у микрофон", r"на очеред", r"из (?:альбома|нового альбома|ep)",
    r"предлагаю вашему вниманию", r"завершает наш обзор", r"наш обзор продолжает",
]
_DJ_CUES_WEAK = [
    r"\balbum\b", r"\bsingle\b", r"\brecorded\b", r"\blabel\b", r"\bb\.?b\.?c\b",
    r"\bstudio\b", r"\bconcert\b", r"\bplaylist\b", r"dedicat",
    r"\bальбом", r"\bкомпозици", r"\bлейбл", r"\bмузыкант", r"\bпластинк", r"\bвыпущен",
]
_RE_STRONG = re.compile("|".join(_DJ_CUES_STRONG), re.IGNORECASE)
_RE_WEAK = re.compile("|".join(_DJ_CUES_WEAK), re.IGNORECASE)


def _cue_score(text: str) -> int:
    """DJ-cue points in a run's joined text: strong hit = 2, weak hit = 1."""
    return 2 * len(_RE_STRONG.findall(text or "")) + len(_RE_WEAK.findall(text or ""))
_FLEN = 512          # 32 ms analysis frame
_FHOP = 256          # 16 ms hop -> ~62.5 Hz envelope sampling
_WIN_S = 1.0         # decision window
_MIN_SEG_S = 3.0     # merge anything shorter than this into its neighbour


def _frame_features(samples: np.ndarray):
    """Per-frame RMS, ZCR, spectral flux at 16 ms hop (vectorised)."""
    if len(samples) < _FLEN:
        samples = np.pad(samples, (0, _FLEN - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(samples, _FLEN)[::_FHOP]
    win = np.hanning(_FLEN).astype("float32")
    wf = frames * win
    rms = np.sqrt(np.mean(wf * wf, axis=1) + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    mag = np.abs(np.fft.rfft(wf, axis=1)).astype("float32")
    flux = np.sqrt(np.sum(np.diff(mag, axis=0, prepend=mag[:1]) ** 2, axis=1))
    return rms, zcr, flux


def _modulation_4hz(env: np.ndarray, env_hz: float) -> float:
    """Fraction of the energy-envelope spectrum that sits in the 3–6 Hz (syllabic) band."""
    e = env - env.mean()
    if len(e) < 8 or not np.any(e):
        return 0.0
    spec = np.abs(np.fft.rfft(e * np.hanning(len(e))))
    freqs = np.fft.rfftfreq(len(e), d=1.0 / env_hz)
    total = float(spec.sum()) + 1e-9
    band = float(spec[(freqs >= 3.0) & (freqs <= 6.0)].sum())
    return band / total


def analyze_structure(
    samples,
    sr: int = _SR,
    ler_thr: float = 0.30,
    mod_thr: float = 0.18,
    silence_rel_db: float = 33.0,
) -> list[dict]:
    """Segment audio into speech/music/silence. Thresholds tuned on real radio; exposed so
    the eval harness can sweep them."""
    samples = np.asarray(samples, dtype="float32")
    rms, zcr, flux = _frame_features(samples)
    env_hz = sr / _FHOP
    per_win = max(1, int(_WIN_S * env_hz))
    n_win = max(1, len(rms) // per_win)

    # Silence floor: relative to the loud parts (robust to absolute level).
    loud = np.percentile(rms, 95) + 1e-9
    sil_floor = loud * (10 ** (-silence_rel_db / 20.0))

    kinds: list[str] = []
    for w in range(n_win):
        a, b = w * per_win, (w + 1) * per_win
        r = rms[a:b]
        if float(np.median(r)) < sil_floor:
            kinds.append("silence")
            continue
        ler = float(np.mean(r < 0.5 * (r.mean() + 1e-9)))
        # modulation over a ±1 window context for a stable estimate
        ctx = rms[max(0, a - per_win):min(len(rms), b + per_win)]
        mod = _modulation_4hz(ctx, env_hz)
        zvar = float(np.var(zcr[a:b]))
        speechy = (mod >= mod_thr) + (ler >= ler_thr) + (zvar >= 0.02)
        kinds.append("speech" if speechy >= 2 else "music")

    kinds = _median_smooth(kinds, k=5)
    return _to_segments(kinds, _WIN_S, len(samples) / sr)


def refine_music_regions(structure, asr_segments, settings) -> list[MusicRegion]:
    """Music regions for recognition, refined by ASR coverage (ADR-0022).

    The spectral discriminator mislabels vocal rock / live concerts as speech. ASR is the
    tell: a structure "speech" span where almost no real speech survived ASR is actually
    music. Returns the music regions (`[{start,end,kind:'music'}]`, merged, >= min block).

    Coverage is by TIME on already-filtered segments, ignoring low-confidence rows so a
    confident Whisper hallucination over music can't keep the span classified as speech.
    Silence is never reclassified (only structure 'speech' spans are re-examined).
    """
    # The docstring above still says `[{start,end,kind:'music'}]` in the register and the
    # ADRs; the values are unchanged, the container is now `MusicRegion` (review section 4).

    if not structure:
        return []
    floor = settings.music_asr_conf_floor
    segs = [
        s for s in (asr_segments or [])
        if (s.get("confidence") if s.get("confidence") is not None else 1.0) >= floor
    ]

    def coverage(rs: float, re: float) -> float:
        dur = re - rs
        if dur <= 0:
            return 1.0
        covered = 0.0
        for s in segs:
            a, b = max(rs, float(s["start"])), min(re, float(s["end"]))
            if b > a:
                covered += b - a
        return covered / dur

    reclassed: list[dict] = []
    for r in structure:
        kind = r.get("kind")
        if (kind == "speech"
                and coverage(float(r["start"]), float(r["end"]))
                < settings.music_asr_speech_cover):
            kind = "music"
        reclassed.append({"start": float(r["start"]), "end": float(r["end"]), "kind": kind})

    merged: list[dict] = []
    for r in reclassed:
        if merged and merged[-1]["kind"] == r["kind"]:
            merged[-1]["end"] = r["end"]
        else:
            merged.append(dict(r))
    return [
        MusicRegion(r["start"], r["end"]) for r in merged
        if r["kind"] == "music" and (r["end"] - r["start"]) >= settings.music_min_block_s
    ]


def detect_talk_islands(asr_segments, settings, host_turns=None) -> list[dict]:
    """Host-speech intervals that bound songs (ADR-0024/0025) — `[{start,end}]`, ordered.

    DJ talk between songs is the reliable boundary the energy split + spectral discriminator
    miss on compressed FM rips. Segments are chained into runs (gaps <= `music_talk_gap_s`).

    **Diarization is the PRIMARY signal (ADR-0024 amend).** If `host_turns` show the dominant
    speaker (the host) is talking over a run, that run is a boundary with NO cue words required
    (it just needs to be >= `music_talk_host_min_s` — host announcements between songs are often
    short). This is the robust signal: the host recurs across the whole show, a singer is
    confined to one song. The DJ-cue lexicon is only a FALLBACK for runs that diarization can't
    confirm as host (single-cluster shows, missing diarization): such a run needs to be
    >= `music_talk_min_s` AND score >= `music_talk_cue_min`. Lyrics (non-host, no cues) are
    never flagged either way.
    """
    segs = sorted(
        (
            {"start": float(s["start"]), "end": float(s.get("end") or s["start"]),
             "text": (s.get("text") or "")}
            for s in (asr_segments or []) if (s.get("text") or "").strip()
        ),
        key=lambda s: s["start"],
    )
    if not segs:
        return []
    runs: list[list[dict]] = [[segs[0]]]
    for s in segs[1:]:
        if s["start"] - runs[-1][-1]["end"] <= settings.music_talk_gap_s:
            runs[-1].append(s)
        else:
            runs.append([s])

    host_iv = [(float(t["start"]), float(t["end"])) for t in (host_turns or [])]

    def host_covers(a: float, b: float) -> bool:
        if not host_iv:
            return False
        dur = max(b - a, 1e-6)
        cov = sum(max(0.0, min(b, te) - max(a, ts)) for ts, te in host_iv)
        return cov / dur >= 0.5

    islands: list[dict] = []
    for run in runs:
        start, end = run[0]["start"], run[-1]["end"]
        host = host_covers(start, end)
        # Host-covered runs use the lower length bar and need no cues; otherwise the cue path.
        if (end - start) < (settings.music_talk_host_min_s if host else settings.music_talk_min_s):
            continue
        if host or _cue_score(" ".join(r["text"] for r in run)) >= settings.music_talk_cue_min:
            islands.append({"start": round(start, 2), "end": round(end, 2)})
    return islands


def subtract_talk_islands(regions, islands, min_block_s: float) -> list[MusicRegion]:
    """Remove host-talk intervals from each music region (ADR-0024): splits a region at a DJ
    break and trims an intro/outro off its head/tail. Sub-spans shorter than `min_block_s`
    are dropped (a music sliver between two talk bursts isn't a track). Pure."""
    require(MusicRegion, regions, "subtract_talk_islands(regions=)")
    if not islands:
        return list(regions)
    iv = sorted(((float(i["start"]), float(i["end"])) for i in islands), key=lambda x: x[0])
    out: list[MusicRegion] = []
    for r in regions:
        rs, re_ = r.start, r.end
        cursor = rs
        for a, b in iv:
            a, b = max(a, rs), min(b, re_)
            if b <= a:
                continue
            if a - cursor >= min_block_s:
                out.append(MusicRegion(round(cursor, 2), round(a, 2)))
            cursor = max(cursor, b)
        if re_ - cursor >= min_block_s:
            out.append(MusicRegion(round(cursor, 2), round(re_, 2)))
    out.sort(key=lambda x: x.start)
    return out


def _median_smooth(kinds: list[str], k: int = 5) -> list[str]:
    if len(kinds) < k:
        return kinds
    out = list(kinds)
    half = k // 2
    for i in range(len(kinds)):
        lo, hi = max(0, i - half), min(len(kinds), i + half + 1)
        window = kinds[lo:hi]
        out[i] = max(set(window), key=window.count)
    return out


def _to_segments(kinds: list[str], win_s: float, total_s: float) -> list[dict]:
    if not kinds:
        return [{"start": 0.0, "end": round(total_s, 2), "kind": "speech"}]
    segs: list[dict] = []
    start = 0
    for i in range(1, len(kinds) + 1):
        if i == len(kinds) or kinds[i] != kinds[start]:
            segs.append({
                "start": round(start * win_s, 2),
                "end": round(min(i * win_s, total_s), 2),
                "kind": kinds[start],
            })
            start = i
    # enforce min duration: absorb tiny segments into the previous one
    merged: list[dict] = []
    for s in segs:
        if merged and (s["end"] - s["start"]) < _MIN_SEG_S:
            merged[-1]["end"] = s["end"]
        elif merged and merged[-1]["kind"] == s["kind"]:
            merged[-1]["end"] = s["end"]
        else:
            merged.append(dict(s))
    # second pass: coalesce now-adjacent same-kind
    out: list[dict] = []
    for s in merged:
        if out and out[-1]["kind"] == s["kind"]:
            out[-1]["end"] = s["end"]
        else:
            out.append(dict(s))
    return out


def window_features(samples, sr: int = _SR) -> list[dict]:
    """Per-decision-window raw features (for threshold diagnostics / tuning)."""
    samples = np.asarray(samples, dtype="float32")
    rms, zcr, flux = _frame_features(samples)
    env_hz = sr / _FHOP
    per_win = max(1, int(_WIN_S * env_hz))
    n_win = max(1, len(rms) // per_win)
    loud = np.percentile(rms, 95) + 1e-9
    out = []
    for w in range(n_win):
        a, b = w * per_win, (w + 1) * per_win
        r = rms[a:b]
        ctx = rms[max(0, a - per_win):min(len(rms), b + per_win)]
        out.append({
            "t": round(w * _WIN_S, 1),
            "rms_rel_db": round(20 * np.log10((float(np.median(r)) + 1e-9) / loud), 1),
            "ler": round(float(np.mean(r < 0.5 * (r.mean() + 1e-9))), 3),
            "mod4": round(_modulation_4hz(ctx, env_hz), 3),
            "zvar": round(float(np.var(zcr[a:b])), 4),
        })
    return out


def summarize(segments: list[dict]) -> dict:
    """Coverage by kind (seconds) — for metrics/telemetry."""
    agg: dict[str, float] = {}
    for s in segments:
        agg[s["kind"]] = round(agg.get(s["kind"], 0.0) + (s["end"] - s["start"]), 1)
    return agg


# ADR-0045 / SPEC-0006. Built once per process and kept: construction plus a 312 MB checkpoint
# costs ~16 s, and a show has ~20 runs to score. `_PANNS_LOCK` is not decoration — the worker
# runs `worker_max_jobs` at a time and `vad_music_regions` is dispatched through
# `asyncio.to_thread`, so without it a second job entering during the load reads `tried=True`
# with `model` still None and segments its whole recording as if the feature were off. Two shows
# a second apart would get different rules, and nothing in the stage row would say which.
_PANNS: dict = {"model": None, "tried": False, "speech": None, "music": None, "why": ""}
_PANNS_LOCK = threading.Lock()
_PANNS_SR = 32000          # CNN14 is trained at 32 kHz; the pipeline carries 16 kHz
# The checkpoint this code was measured against. A truncated download is NOT a missing file: two
# of three fetches from zenodo ended early here (22 MB and 28 MB of 312) and `torch.load` said
# "the file might be corrupted" rather than "this file is short". Size is checked because it is
# free; the digest because size alone would accept a file truncated at exactly the right length.
_PANNS_BYTES = 327428481
_PANNS_SHA256 = "dd3b4043a87d4ec13df8082c0fcfee3fb5084151808e47e060987a95eabdd142"
# One forward pass over a whole merged run is unbounded: runs merge across 5 s gaps, so a
# monologue can run to minutes, which at 32 kHz is tens of thousands of mel frames and gigabytes
# of transient conv activations. Chunked, cost is linear and peak memory is fixed — and the
# filter stops failing silently on exactly the longest runs, the ones most worth judging.
_PANNS_WINDOW_S = 30.0


def panns_class_indices(names: list[str]) -> tuple[int, int]:
    """(speech_idx, music_idx) from AudioSet's label list. Pure, and separated ON PURPOSE.

    Swapping these two is the single most destructive mistake available here: `d` inverts, every
    HOST run scores high and is dropped, and a show collapses toward one unbroken music region
    with every DJ break inside it gone. Left inline it was unreachable by any check that stubs
    the scorer — `/code-review` demonstrated the swap passing all eleven of them — so it lives
    here where a two-line test can go red on it.
    """
    return names.index("Speech"), names.index("Music")


def panns_status() -> str:
    """Why the discriminator is or is not available — for the stage metrics.

    Without this, `pipeline_stages` cannot tell "the model ran and dropped nothing" from "the
    model was never there", and the second is the overwhelmingly likely state on any machine
    where the weights were not fetched. A best-effort pass nobody can see is one that will be
    dead for a month before anyone notices.
    """
    if not _PANNS["tried"]:
        return "not-loaded"
    return "ready" if _PANNS["model"] is not None else (_PANNS["why"] or "unavailable")


def _panns(settings):
    """(model, speech_idx, music_idx) or (None, ..) — best-effort, never raises. CPU ONLY.

    CPU is a correctness requirement, not a performance compromise. Measured in this venv with
    `large-v3` resident on CUDA through CTranslate2: importing torch afterwards is fine and CPU
    inference is fine, but a CUDA torch op kills the process with exit 127
    (`Could not load symbol cudnnGetLibConfig`) and `except Exception` never runs. That is why
    demucs is subprocessed and why this does not have to be. It costs ~1 s per run, ~24 s for a
    55-minute show, against a ~1 h transcribe.
    """
    with _PANNS_LOCK:
        if _PANNS["tried"]:
            return _PANNS["model"], _PANNS["speech"], _PANNS["music"]
        why = ""
        try:
            import csv
            import hashlib
            import os

            import torch
            from panns_inference.models import Cnn14_DecisionLevelMax

            root = getattr(settings, "panns_model_dir", None)
            if not root:
                why = "no-settings"      # a caller that did not pass settings through
                raise RuntimeError(why)
            ck_path = os.path.join(root, "Cnn14_DecisionLevelMax.pth")
            lab_path = os.path.join(root, "class_labels_indices.csv")
            if not (os.path.exists(ck_path) and os.path.exists(lab_path)):
                why = "missing-weights"
                raise RuntimeError(why)
            size = os.path.getsize(ck_path)
            if size != _PANNS_BYTES:
                why = "truncated-weights"
                raise RuntimeError(why)
            digest = hashlib.sha256()
            with open(ck_path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 22), b""):
                    digest.update(chunk)
            if digest.hexdigest() != _PANNS_SHA256:
                why = "checksum-mismatch"
                raise RuntimeError(why)
            with open(lab_path, encoding="utf-8") as fh:
                names = [row["display_name"] for row in csv.DictReader(fh)]
            model = Cnn14_DecisionLevelMax(
                sample_rate=_PANNS_SR, window_size=1024, hop_size=320,
                mel_bins=64, fmin=50, fmax=14000, classes_num=len(names))
            # weights_only=True: a 312 MB third-party pickle, and torch is flipping this default
            # precisely because unpickling one executes code.
            model.load_state_dict(
                torch.load(ck_path, map_location="cpu", weights_only=True)["model"])
            model.eval()
            # Bound intra-op threads: `vad_music_regions` runs inside `asyncio.to_thread` beside
            # in-flight Shazam sockets, and the comment above that dispatch records what CPU
            # starvation cost once — 42 windows, 42 errors, 126 retries, 891 s.
            torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
            i_speech, i_music = panns_class_indices(names)
            _PANNS.update({"model": model, "speech": i_speech, "music": i_music,
                           "why": "ready"})
        except Exception as exc:  # noqa: BLE001 — additive, like music recognition
            _PANNS.update({"model": None, "why": why or type(exc).__name__})
            logger.warning(
                "segmentation discriminator unavailable (%s) — VAD runs will NOT be filtered",
                _PANNS["why"])
        finally:
            _PANNS["tried"] = True
        return _PANNS["model"], _PANNS["speech"], _PANNS["music"]


def talk_is_music(x, sr: int, settings) -> float | None:
    """`Music` minus `Speech` over the run, or None when the model is unavailable.

    **Is this voice TALKING or PERFORMING?** — the question ADR-0045 was amended to on
    acceptance. Not "is there music present": a DJ speaking over a bed is a break WITH music
    under it, and asking the other question deletes it. AudioSet carries `Speech` and `Music` as
    separate labels, so the two are compared against each other rather than one being detected.

    Above zero the model leans music, below it speech. The margin is a setting because the
    populations OVERLAP. Measured ON THE PRODUCTION PATH — 16 kHz pipeline samples resampled up
    to the model's 32 kHz — over 115 ear- and hand-labelled runs across two archives and two
    languages: HOST tops out at **+0.042**, MUSIC reaches -0.130, and ZERO DJ breaks are deleted
    at any margin from +0.10.

    (An earlier evaluation decoded the mp3 at 32 kHz directly and read HOST up to +0.116. Those
    numbers describe a signal the pipeline does not carry and are not what to tune against: the
    16 kHz path has roughly double the headroom under 0.20.)
    """
    model, i_speech, i_music = _panns(settings)
    if model is None:
        return None
    try:
        import numpy as np
        import torch
        import torchaudio

        wav = torch.from_numpy(np.asarray(x, dtype="float32"))
        if sr != _PANNS_SR:
            wav = torchaudio.functional.resample(wav, sr, _PANNS_SR)
        if wav.numel() < _PANNS_SR:
            return None  # under a second: nothing to judge
        step = int(_PANNS_WINDOW_S * _PANNS_SR)
        diffs, weights = [], []
        with torch.no_grad():
            for start in range(0, wav.numel(), step):
                piece = wav[start:start + step]
                if piece.numel() < _PANNS_SR:
                    break          # a trailing sliver carries no evidence
                frames = model(piece[None, :])["framewise_output"][0]
                diffs.append(float(frames[:, i_music].mean() - frames[:, i_speech].mean()))
                weights.append(piece.numel())
        if not diffs:
            return None
        return sum(d * w for d, w in zip(diffs, weights)) / sum(weights)
    except Exception:  # noqa: BLE001
        return None


def talk_pulse(x, sr: int = _SR) -> float:
    """How periodic is this span? ~0 for a person talking, high for a song. Pure.

    ADR-0045's discriminator. VAD answers "is there a voice" with 48/48 recall across three hand
    splits and no way to tell a DJ break from a sung or rapped passage; this answers "is there
    MUSIC under the voice", which is the question the precision failure turns on.

    It is the autocorrelation peak of the half-wave-rectified energy onset envelope over musical
    tempo lags (0.25-1.2 s, i.e. 50-240 BPM). A beat repeats; speech does not.

    Measured on every VAD run of all three hand splits (`tooling/probe_talk_discriminator.py`),
    labelled by the owner's split — AUC against the HOST/MUSIC populations:

        pulse       0.965 overall   N175 1.000   N176 0.950   N540 1.000
        mod4        0.946           1.000        0.929        0.984
        dur_s       0.088 (inverted 0.912) - the `min_talk_s` discriminator shipping today
        flatness    0.325 - near a coin toss on two of three shows, rejected

    N540 is the show that matters: its Track#9 is rap, "music that is phonetically speech", the
    counter-example that refuted candidate F. Pulse scores it 1.000 — a beat is a beat whether
    the voice over it is sung or spoken, which is exactly why this feature and not a
    sung-vs-spoken one.
    """
    import numpy as np

    if len(x) < sr:
        return 0.0
    hop = 160
    n = 1 + (len(x) - 512) // hop
    if n <= 1:
        return 0.0
    idx = np.arange(512)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(np.asarray(x)[idx] ** 2, axis=1) + 1e-12)
    onset = np.diff(rms, prepend=rms[0])
    onset[onset < 0] = 0.0
    onset = onset - onset.mean()
    if onset.std() <= 1e-9:
        return 0.0
    onset = onset / onset.std()
    ac = np.correlate(onset, onset, mode="full")[len(onset) - 1:]
    ac = ac / (ac[0] + 1e-12)
    env_hz = sr / hop
    lo, hi = int(0.25 * env_hz), int(min(1.2 * env_hz, len(ac) - 1))
    return float(ac[lo:hi].max()) if hi > lo else 0.0


def talk_zcr_var(x, sr: int = _SR) -> float:
    """Variance of zero-crossing rate across the span. Pure.

    ADR-0045's SECOND discriminator, complementary to `talk_pulse`. Speech alternates voiced and
    unvoiced sounds — vowels, then fricatives, then a pause — so its ZCR swings; sustained
    singing over an instrumental bed does not. It therefore catches exactly what a beat feature
    cannot: N176's Track#11, 111 of that show's 128 residual false-speech seconds, vocals with
    no beat under them.

    Measured on the post-`min_talk_s` population of all three hand splits, AUC (inverted, MUSIC
    scores LOW): 0.996 overall, 1.000 / 0.990 / 1.000 per show.

    **REFUTED 2026-09-14 — do not enable it.** Screening 100 unlabelled shows put it on N351,
    where it dropped 9 of 14 runs including the show's opening. The owner listened: all of them
    are HOST SPEECH, and the 106-second one is "речь ведущего на фоне тихой фоновой музыки и к
    тому же с какими то шумами — плохая запись с тюнера". This feature fires on RECORDING
    QUALITY, not on singing: a noisy capture with a quiet bed raises the noise floor, the ZCR
    stops swinging between voiced and unvoiced, and the variance collapses — for speech. N351's
    whole distribution lies below every labelled show's HOST minimum because the whole recording
    is noisy. An AUC of 0.996 on the fixtures is what a feature looks like when it has learned
    their recording conditions rather than their subject.

    QUALITY, not on singing: a noisy capture with a quiet bed raises the noise floor, the
    ZCR stops swinging between voiced and unvoiced, and the variance collapses - for speech.
    (min HOST 0.00567 vs max MUSIC 0.00272; 0.01334 vs 0.00491) but on N176 they OVERLAP — min
    HOST 0.00577 against max MUSIC 0.00604 — and the cut only works there because the one
    overlapping run is removed by `talk_pulse` instead. That is a threshold sitting in a window
    found by looking at the answer, and it is why ADR-0045 asks for a fourth hand-split show as a
    holdout before this is trusted rather than merely measured.
    """
    import numpy as np

    if len(x) < sr:
        return 1.0  # too short to judge: score it as speech-like and keep it
    hop = 160
    n = 1 + (len(x) - 512) // hop
    if n <= 1:
        return 1.0
    idx = np.arange(512)[None, :] + hop * np.arange(n)[:, None]
    fr = np.asarray(x)[idx]
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    return float(np.var(zcr))


def vad_talk_spans(samples, sr: int = _SR, merge_gap_s: float = 5.0) -> list[list[float]]:
    """The merged VAD speech runs, before any length filter. Pure.

    Split out of `vad_music_regions` so a discriminator probe can score the SAME spans the
    engine will classify (ADR-0045 step 1). The alternative was a second copy of the merge in
    `tooling/`, and this module's own history is the argument against that: a duplicated pass is
    what silently re-tagged published recordings once already.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(
        samples,
        VadOptions(min_speech_duration_ms=500, min_silence_duration_ms=2000,
                   max_speech_duration_s=30.0, speech_pad_ms=200),
        sampling_rate=sr,
    )
    talk: list[list[float]] = []
    for t in spans:
        a, b = t["start"] / sr, t["end"] / sr
        if talk and a - talk[-1][1] <= merge_gap_s:
            talk[-1][1] = b
        else:
            talk.append([a, b])
    return talk


def vad_segmentation(
    samples, sr: int = _SR, merge_gap_s: float = 5.0, min_music_s: float = 15.0,
    min_talk_s: float = 0.0, max_talk_pulse: float = 0.0,
    min_talk_zcr_var: float = 0.0, talk_music_margin: float = 0.0, settings=None,
) -> tuple[list[MusicRegion], list[dict]]:
    """`(music regions, EVERY talk run VAD found)`. See `vad_music_regions` for the design.

    Each run is `{"start", "end", "scored": bool, "d": float | None, "kept": bool, "drop": str}`.
    **`kept` is not optional reading** — the list includes the runs every filter rejected, so a
    caller that treats the second element as "the DJ breaks" without testing `kept` gets the
    sung-vocal runs the discriminator threw away. `drop` is why: `short` / `pulse` / `zcr` /
    `music`. `scored` says the DISCRIMINATOR actually judged this run — not that the worker is
    provisioned, and not that some other run was judged.

    **Why the caller needs it, and why it is returned rather than inferred.**
    `assign_boundary_confidence` adds +0.6 where a talk run ends on a track start, and +0.6 is
    permanently above `fusion.MERGE_BELOW`, so the read layer can never rejoin those two tracks.
    That is right where the run really is a DJ break and wrong where VAD fired on sung vocals —
    raw VAD measured 69.5 % speech precision on N176 — so the boost may only be claimed for runs
    the discriminator vetted.

    A first attempt inferred that from a process-global counter in `_PANNS`, read as a delta
    around the call. Three things were wrong with it, all found by review: the delta spans an
    `await` and `worker_max_jobs` is 4, so a neighbouring job's scored runs landed in this one;
    the stage's published output then depended on mutable process state, breaking the LOCKED
    "stages are pure + idempotent" invariant — the same audio could publish a different
    tracklist depending on what a concurrent job happened to do; and one scored run vetted every
    run in the job, including the ones that threw. A per-run flag in the return value has none
    of those properties: it is this call's own fact, it needs no lock, and it is exactly as
    granular as the risk.
    """
    return _vad_segmentation(
        samples, sr, merge_gap_s, min_music_s, min_talk_s, max_talk_pulse,
        min_talk_zcr_var, talk_music_margin, settings)


def vad_music_regions(
    samples, sr: int = _SR, merge_gap_s: float = 5.0, min_music_s: float = 15.0,
    min_talk_s: float = 0.0, max_talk_pulse: float = 0.0,
    min_talk_zcr_var: float = 0.0, talk_music_margin: float = 0.0, settings=None,
) -> list[MusicRegion]:
    """Music regions from the SPEECH detector alone: VAD spans are talk, music is the rest.

    This is the edge that breaks the pipeline's dependency CYCLE (see
    `docs/pipeline-architecture-review.md` §6). The chain it replaces —
    `refine_music_regions` + `detect_talk_islands` + `subtract_talk_islands` — reads the ASR
    transcript, while `plan_chunks` decides what ASR sees from the structure map. That loop is
    why an ASR-only change moved DJ-break recall by two, and why no fix on either side could
    state a blast radius. This function reads audio and nothing else — EXCEPT when
    `talk_music_margin > 0`, SPEC-0006's discriminator, which stats two files, reads a label
    CSV and holds a 320 MB model resident. It stays free of the ASR dependency that made the
    §6 cycle — the claim that matters here — but it is no longer pure, and a caller that needs
    purity must leave the margin at 0.0.

    ADOPTED 2026-09-14 (SPEC-0007) — the DEFAULT engine, with `talk_music_margin = 0.20`.
    Not for scoring better on its own: without the discriminator it is roughly level with the
    chain on N175 (14/14 DJ breaks vs 13/14, 94.6 % vs 97.1 % agreement) and clearly worse on
    N176. The payoff is that everything downstream becomes reasonable-about, and the
    discriminator is what made the precision safe enough to take it.

    **The surviving talk runs matter downstream even though nothing is left to subtract** —
    `assign_boundary_confidence` reads them as islands, and handing it an empty list lets the
    read layer merge two tracks across a real DJ break. A caller that needs them must use
    `vad_segmentation`, which also says which runs the discriminator actually judged; this
    wrapper exists for the eval tools, which only want the regions.

    NOT pure at the default margin — it stats two files, reads a label CSV and holds a 320 MB
    model resident. Pure only at `talk_music_margin = 0.0`.
    """
    return _vad_segmentation(
        samples, sr, merge_gap_s, min_music_s, min_talk_s, max_talk_pulse,
        min_talk_zcr_var, talk_music_margin, settings)[0]


def _vad_segmentation(samples, sr, merge_gap_s, min_music_s, min_talk_s, max_talk_pulse,
                      min_talk_zcr_var, talk_music_margin, settings):
    total = len(samples) / sr
    talk = vad_talk_spans(samples, sr, merge_gap_s)

    # A merged run shorter than `min_talk_s` is not a DJ break - it is the detector firing on
    # sung vocals. Measured on the two hand splits, VAD's speech RECALL generalises (95.1% on
    # N175, 95.4% on N176) but its PRECISION does not (90.2% -> 69.5%): the second show has
    # more vocal music, and every one of those false spans carves a hole in a song. Real breaks
    # in both shows run 16-72 s, so length looked like it would separate the two populations
    # without reading text - it does on N175 and only partly on N176, where sustained vocals
    # merge into runs as long as a real break (ADR-0042, acceptance run 2).
    # 0.0 keeps every run, which is the behaviour this parameter was added under.
    # `runs` is built from every VAD hit, BEFORE any filter, each carrying why it was dropped.
    # Building it after the length filter meant a run removed for being short never appeared,
    # so `n_talk_runs` silently answered "runs that reached the discriminator" when a reader
    # asked "breaks VAD found", and `segmentation_flip_preview` could not tell a row that
    # flipped because its short run vanished from one with no run at all — the annotation a
    # commit message had claimed to restore. (/code-review, 2026-09-16.)
    runs = [{"start": round(a, 2), "end": round(b, 2), "scored": False, "d": None,
             "kept": True, "drop": ""} for a, b in talk]

    def _drop(r, why):
        r["kept"], r["drop"] = False, why

    # `talk` is not narrowed again past this point: every filter marks `runs` and both return
    # paths build the regions from `[r for r in runs if r["kept"]]`. Keeping a parallel `talk`
    # list meant `talk_pulse` and `talk_zcr_var` ran TWICE per run whenever they were enabled —
    # and on different bounds, since `runs` carries `round(x, 2)` while `talk` held the raw span,
    # so a 11.997 s run was dropped by one copy and kept by the other. (/code-review, 2026-09-16.)
    # SPEC-0030 A: a run in [short_min, min_talk_s) is not dropped on length alone — it goes to
    # the discriminator below and survives only on a CONFIDENT talk score. Only with the
    # discriminator on: without a model there is nothing to be confident with, and the length
    # rule stands as it was. `settings` is None in the eval tools that predate this.
    short_min = float(getattr(settings, "segmentation_short_talk_min_s", 0.0) or 0.0)
    short_max_d = float(getattr(settings, "segmentation_short_talk_max_d", -1.0))
    if talk_music_margin <= 0:
        short_min = 0.0
    on_trial: set[int] = set()  # indexes of short runs the model must clear
    if min_talk_s > 0:
        for i, r in enumerate(runs):
            length = r["end"] - r["start"]
            if length < min_talk_s:
                if short_min > 0 and length >= short_min:
                    on_trial.add(i)
                else:
                    _drop(r, "short")
    # ADR-0045: drop a run with a BEAT under it. Length (`min_talk_s`) is a proxy for the same
    # thing and a weaker one — measured AUC 0.912 against pulse's 0.965, and on N176 sustained
    # vocals merge into runs as long as a real break, which is where ADR-0042 lost its precision.
    # 0.0 disables, which is the behaviour every caller had before this parameter existed.
    if max_talk_pulse > 0:
        for r in runs:
            if r["kept"] and talk_pulse(
                    samples[int(r["start"] * sr):int(r["end"] * sr)], sr) > max_talk_pulse:
                _drop(r, "pulse")
    # The complement: a run whose ZCR barely moves is sustained singing, not a person talking.
    # `talk_pulse` catches music with a beat; this catches music without one, which is the whole
    # of N176's residual. 0.0 disables.
    if min_talk_zcr_var > 0:
        for r in runs:
            if r["kept"] and talk_zcr_var(
                    samples[int(r["start"] * sr):int(r["end"] * sr)], sr) < min_talk_zcr_var:
                _drop(r, "zcr")
    # SPEC-0006, the discriminator ADR-0045 was accepted for: drop a run whose voice is
    # PERFORMING rather than talking. Runs last, so the cheap length filter has already thinned
    # the candidates and the model scores ~20 runs rather than every VAD hit. A `None` score —
    # no model, or an inference error — keeps the run: this pass is additive and a missing model
    # must leave the segmentation exactly as VAD produced it, never empty it.
    if talk_music_margin > 0:
        for i, r in enumerate(runs):
            if not r["kept"]:
                continue        # already dropped by length / pulse / zcr — never scored
            d = talk_is_music(
                samples[int(r["start"] * sr):int(r["end"] * sr)], sr, settings)
            # A `None` score — no model, or an inference error — KEEPS the run and leaves
            # `scored` False. Those two facts are independent: the run stays because this pass
            # is additive, and it stays unvetted because nothing judged it.
            r["d"] = d
            r["scored"] = d is not None
            if i in on_trial:
                # A short run is the exception to "None keeps": it was only spared the length
                # rule to be judged, so an unjudged one goes back to being too short.
                if d is None or d > short_max_d:
                    _drop(r, "short")
            elif d is not None and d > talk_music_margin:
                _drop(r, "music")

    # EVERY run VAD found is returned, each flagged `kept` and `drop`. Returning only the
    # survivors made `n_talk_scored` count survivors, so a show where the discriminator judged
    # all 12 runs and dropped all 12 recorded `0 scored` — byte-identical to a worker with no
    # checkpoint. That is the false all-clear this field was added to remove.
    # (/code-review, 2026-09-16.)
    return _regions_from([r for r in runs if r["kept"]], total, min_music_s), runs


def _regions_from(talk, total_s: float, min_music_s: float) -> list[MusicRegion]:
    """Music = the complement of the surviving talk runs. Pure."""
    out: list[MusicRegion] = []
    cursor = 0.0
    for r in talk:
        if r["start"] - cursor >= min_music_s:
            out.append(MusicRegion(round(cursor, 2), round(r["start"], 2)))
        cursor = max(cursor, r["end"])
    if total_s - cursor >= min_music_s:
        out.append(MusicRegion(round(cursor, 2), round(total_s, 2)))
    return out

"""A made-up voice for the one test that needs speech in the audio.

The original test uses nine seconds of a real broadcast, which is not ours to publish. This makes
vowel-like sounds instead: a speech detector hears a voice, and nobody is saying anything.
"""

import wave
from pathlib import Path

import numpy as np

RATE = 16000
VOWELS = [(730, 1090, 2440), (270, 2290, 3010), (300, 870, 2240), (530, 1840, 2480),
          (570, 840, 2410)]


def voice(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(7)
    out: list[np.ndarray] = []
    while sum(map(len, out)) < seconds * RATE:
        n = int(RATE * rng.uniform(0.14, 0.26))
        pitch = np.linspace(rng.uniform(105, 150), rng.uniform(95, 135), n)
        x = np.diff(np.floor(np.cumsum(pitch) / RATE), prepend=0) + 0.01 * rng.standard_normal(n)
        for freq, width in zip(VOWELS[rng.integers(5)], (80, 100, 140)):
            r = np.exp(-np.pi * width / RATE)
            a1, a2 = 2 * r * np.cos(2 * np.pi * freq / RATE), -r * r
            y = np.zeros(n)
            for i in range(n):
                y[i] = x[i] + a1 * y[i - 1] * (i > 0) + a2 * y[i - 2] * (i > 1)
            x = y / np.abs(y).max()
        out += [x * np.sqrt(np.hanning(n)) * 0.5, rng.standard_normal(RATE // 20) * 0.03]
    return np.concatenate(out)[: int(seconds * RATE)]


def write(path: Path, seconds: float = 9.4) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(voice(seconds), -1, 1) * 32767).astype("<i2").tobytes())

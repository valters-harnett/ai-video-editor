"""Audio loading, loudness envelope and speech-island detection.

Everything here works on a mono float32 signal at 16 kHz and a loudness envelope with one value
per 10 ms frame (dBFS). The envelope is what every cut decision is made on: a cut point is only
ever placed where the envelope sits near the room floor, never inside a word.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

SR = 16000          # sample rate used for analysis and transcription
HOP = 160           # 10 ms at 16 kHz
FPS = SR // HOP     # envelope frames per second (100)
DIGITAL_SILENCE = -120.0

Span = List[float]  # [start_seconds, end_seconds]


def load_audio(src: str | Path, sr: int = SR) -> np.ndarray:
    """Decode any media file to mono float32 at `sr` Hz using ffmpeg."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, np.float32).copy()


def envelope(a: np.ndarray, hop: int = HOP) -> np.ndarray:
    """RMS loudness in dBFS for every `hop` samples (10 ms at 16 kHz)."""
    n = len(a) // hop
    if n == 0:
        return np.full(1, -180.0)
    fr = np.asarray(a[: n * hop], dtype=np.float64).reshape(n, hop)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)


def room_floor(env: np.ndarray, pct: float = 10) -> float:
    """Level of the room tone: a low percentile of the envelope, ignoring digitally silent frames
    (gated or muted audio) so they don't drag the floor down to -180 dB."""
    live = env[env > DIGITAL_SILENCE]
    return float(np.percentile(live if len(live) else env, pct))


def merge_spans(spans: Sequence[Sequence[float]], gap: float, min_len: float = 0.0) -> List[Span]:
    """Merge spans separated by less than `gap` seconds, then drop spans shorter than `min_len`."""
    merged: List[Span] = []
    for s, e in sorted((float(s), float(e)) for s, e in spans):
        if merged and s - merged[-1][1] < gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [m for m in merged if m[1] - m[0] >= min_len]


def widen(spans: Sequence[Sequence[float]], env: np.ndarray, quiet: float) -> List[Span]:
    """Grow each span outwards until the envelope falls to `quiet` dB, so soft onsets and word
    tails stay inside the island (a VAD usually clips both)."""
    out: List[Span] = []
    last = len(env) - 1
    for s, e in spans:
        i, j = int(round(s * FPS)), int(round(e * FPS))
        i, j = max(0, min(i, last)), max(0, min(j, last))
        while i > 0 and env[i - 1] > quiet:
            i -= 1
        while j < last and env[j] > quiet:
            j += 1
        out.append([i / FPS, j / FPS])
    return out


def energy_vad(env: np.ndarray, floor: float, above: float = 18.0, min_speech: float = 0.06) -> List[Span]:
    """Loudness-only voice activity: frames more than `above` dB over the floor.
    Used when Silero VAD is not wanted (tests, music-free tone checks, very clean studio audio)."""
    hot = env > floor + above
    spans, start = [], None
    for i, h in enumerate(hot):
        if h and start is None:
            start = i
        elif not h and start is not None:
            spans.append([start / FPS, i / FPS])
            start = None
    if start is not None:
        spans.append([start / FPS, len(env) / FPS])
    return [s for s in spans if s[1] - s[0] >= min_speech]


def silero_vad(a: np.ndarray, gap: float, threshold: float = 0.35) -> List[Span]:
    """Silero VAD as shipped inside faster-whisper (no extra download)."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    opts = VadOptions(threshold=threshold, min_silence_duration_ms=int(gap * 1000),
                      min_speech_duration_ms=60, speech_pad_ms=0)
    return [[v["start"] / SR, v["end"] / SR] for v in get_speech_timestamps(a, opts)]


def find_islands(a: np.ndarray, gap: float = 0.18, min_len: float = 0.12, vad: str = "silero",
                 quiet_db: float = 9.0) -> Tuple[List[Span], np.ndarray, float]:
    """Split audio into speech islands: runs of speech separated by pauses of at least `gap` seconds.

    Island edges come from the audio (VAD + loudness), not from Whisper word timings, so a cut placed
    on an island edge always lands in silence.
    Returns (islands, envelope, room_floor_db).
    """
    env = envelope(a)
    floor = room_floor(env)
    if vad == "silero":
        raw = silero_vad(a, gap)
    elif vad == "energy":
        raw = energy_vad(env, floor)
    else:
        raise ValueError(f"unknown vad '{vad}' (silero or energy)")
    spans = widen(raw, env, floor + quiet_db)
    return merge_spans(spans, gap, min_len), env, floor

"""Synthetic loudness envelopes (10 ms frames) for testing cut logic without media."""
import numpy as np

FLOOR = -60.0
SPEECH = -20.0


def env_with(speech, dur=10.0, floor=FLOOR, level=SPEECH, extra=()):
    """speech: [(start_s, end_s)] at `level` dB; extra: [(start_s, end_s, level)]."""
    env = np.full(int(dur * 100), floor, dtype=float)
    for s, e in speech:
        env[int(s * 100):int(e * 100)] = level
    for s, e, lv in extra:
        env[int(s * 100):int(e * 100)] = lv
    return env

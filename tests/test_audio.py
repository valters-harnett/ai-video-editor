import numpy as np

from aive.audio import envelope, energy_vad, merge_spans, room_floor, widen
from helpers import env_with


def test_envelope_levels():
    sr = 16000
    t = np.arange(sr) / sr
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    env = envelope(tone)
    assert len(env) == 100
    # RMS of a 0.5 sine = 0.354 -> about -9 dBFS
    assert abs(float(np.median(env)) - (-9.03)) < 0.2
    assert envelope(np.zeros(1600, np.float32)).max() < -150


def test_room_floor_ignores_digital_silence():
    env = np.concatenate([np.full(500, -180.0), np.full(400, -55.0), np.full(100, -20.0)])
    assert abs(room_floor(env) - (-55.0)) < 1e-6


def test_merge_spans_joins_short_gaps_and_drops_tiny():
    spans = [[0.0, 1.0], [1.1, 2.0], [3.0, 3.05], [4.0, 5.0]]
    assert merge_spans(spans, gap=0.18, min_len=0.12) == [[0.0, 2.0], [4.0, 5.0]]


def test_widen_grows_to_quiet():
    env = env_with([(1.0, 2.0)], extra=[(0.9, 1.0, -40.0), (2.0, 2.1, -40.0)])
    out = widen([[1.0, 2.0]], env, quiet=-51.0)
    assert out == [[0.9, 2.1]]


def test_energy_vad_finds_speech():
    env = env_with([(1.0, 2.0), (3.5, 4.0)])
    spans = energy_vad(env, floor=-60.0)
    assert spans == [[1.0, 2.0], [3.5, 4.0]]

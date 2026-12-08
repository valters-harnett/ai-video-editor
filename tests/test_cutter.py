import pytest

from aive.cutter import Cutter, join_times, plan_spans, tighten
from helpers import FLOOR, env_with

ISL = [
    {"s": 1.0, "e": 2.0, "text": "First line."},
    {"s": 3.0, "e": 4.0, "text": "Second line,"},
    {"s": 5.5, "e": 6.5, "text": "and the end."},
]


def is_quiet(c, t):
    return c.env[c._i(t)] < c.breath


def test_place_cuts_in_silence_with_padding():
    c = Cutter(env_with([(1.0, 2.0), (3.0, 4.0), (5.5, 6.5)]))
    st, en = c.place(3.0, 4.0, pre=0.15, post=0.45, lo=2.05, hi=5.45)
    assert 2.66 <= st < 3.0 and is_quiet(c, st)
    assert 4.3 <= en <= 4.6 and is_quiet(c, en)


def test_place_never_reaches_into_neighbour():
    c = Cutter(env_with([(1.0, 2.0), (3.0, 4.0), (4.3, 5.0)]))
    st, en = c.place(3.0, 4.0, pre=0.15, post=0.45, lo=2.05, hi=4.25)
    assert en <= 4.25 and is_quiet(c, en)


def test_place_does_not_start_inside_a_breath():
    # an in-breath (above breath level, below speech) just before the line
    env = env_with([(1.0, 2.0), (3.0, 4.0)], extra=[(2.6, 2.85, FLOOR + 25)])
    c = Cutter(env)
    st, _ = c.place(3.0, 4.0, pre=0.15, post=0.45, lo=2.05, hi=5.0)
    assert not (2.6 <= st < 2.85), st
    assert is_quiet(c, st)


def test_plan_spans_caps_long_pause_inside_range():
    c = Cutter(env_with([(1.0, 2.0), (3.0, 4.0), (5.5, 6.5)]))
    spans = plan_spans(["0", "1-2"], ISL, c)
    assert [lab for *_, lab in spans] == ["0", "1-2", "1-2"]
    # the 1.5 s pause between islands 1 and 2 is cut in its middle, keeping 0.35 s each side
    assert spans[1][1] == pytest.approx(4.35)
    assert spans[2][0] == pytest.approx(5.15)
    for s, e, _ in spans:
        assert is_quiet(c, s) and is_quiet(c, e - 0.01)


def test_plan_spans_partial_take_stays_inside_island():
    env = env_with([(1.0, 1.4), (1.6, 2.0)])  # a real pause inside island 0 at 1.4-1.6
    c = Cutter(env)
    isl = [{"s": 1.0, "e": 2.0, "text": "So- so this is it."}]
    (s, e, lab), = plan_spans(["0@1.5-2.0"], isl, c)
    assert 1.4 <= s < 1.6 and e > 2.0 and lab == "0@1.5-2.0"


def test_plan_spans_rejects_unknown_island():
    c = Cutter(env_with([(1.0, 2.0)]))
    with pytest.raises(ValueError):
        plan_spans(["5"], ISL[:1], c)


def test_tighten_reaches_target_silence():
    env = env_with([(1.0, 2.0), (4.0, 5.0)])
    spans = [(0.5, 2.8, "a"), (3.2, 5.5, "b")]
    out = tighten(spans, env, target=0.24)
    tail = out[0][1] - 2.0
    lead = 4.0 - out[1][0]
    assert tail + lead == pytest.approx(0.24, abs=0.02)
    assert tail >= 0.07 and lead >= 0.07


def test_tighten_leaves_short_gaps_alone():
    env = env_with([(1.0, 2.0), (4.0, 5.0)])
    spans = [(0.9, 2.1, "a"), (3.9, 5.1, "b")]
    assert tighten(spans, env, target=0.24) == spans


def test_join_times_with_speed():
    segs = [[0, 1], [2, 4], [5, 6]]
    assert join_times(segs) == [1.0, 3.0]
    assert join_times(segs, speed=2.0) == [0.5, 1.5]


def test_neighbouring_takes_never_overlap():
    # islands 0.25 s apart: each pads into the same pause
    env = env_with([(1.0, 2.0), (2.3, 3.0)])
    c = Cutter(env)
    isl = [{"s": 1.0, "e": 2.0, "text": "One."}, {"s": 2.3, "e": 3.0, "text": "Two."}]
    spans = plan_spans(["0", "1"], isl, c)
    assert spans[0][1] <= spans[1][0]


def test_tighten_never_clips_a_soft_word_ending():
    # loud word 1.0-2.0 then a soft "s" tail 2.0-2.2 (above the room, below the speech threshold)
    env = env_with([(1.0, 2.0), (4.0, 5.0)], extra=[(2.0, 2.2, FLOOR + 15)])
    spans = [(0.5, 2.9, "a"), (3.4, 5.5, "b")]
    blind = tighten(spans, env, target=0.24)
    assert blind[0][1] < 2.2  # loudness alone would cut into the tail
    safe = tighten(spans, env, target=0.24, islands=[(1.0, 2.2), (4.0, 5.0)])
    assert safe[0][1] >= 2.2 + 0.07

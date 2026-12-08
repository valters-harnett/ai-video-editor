from aive.check import (dead_air, is_failure, join_report, line_issues, norm, planned_words, repeats,
                        script_diff)
from helpers import env_with


def test_join_in_silence_passes_and_join_in_word_fails():
    env = env_with([(0.0, 1.0), (1.5, 3.0)], dur=3.0)
    good, bad = join_report(env, [1.25, 0.5], speech=-40.0)
    assert good["ok"] and abs(good["tail"] - 0.25) < 0.02 and abs(good["lead"] - 0.25) < 0.02
    assert not bad["ok"]


def test_join_too_tight_fails():
    env = env_with([(0.0, 1.0), (1.15, 3.0)], dur=3.0)
    (j,) = join_report(env, [1.05], speech=-40.0)
    assert not j["ok"]  # only 0.05 s before the cut


def test_dead_air():
    env = env_with([(0.0, 1.0), (3.0, 4.0)], dur=4.0)
    assert dead_air(env, quiet=-50.0) == [1.0]
    assert dead_air(env_with([(0.0, 1.0), (1.5, 2.0)], dur=2.0), quiet=-50.0) == []


def test_repeats_and_issues():
    assert repeats(norm("the the market")) == ["the the"]
    assert "inside the inside the" in repeats(norm("inside the inside the room"))
    assert repeats(norm("I said that that was fine")) == []
    issues = line_issues("Um so the- the market", [("market", 0.9)])
    assert "filler" in issues and "cut-off word" in issues and any(i.startswith("repeat") for i in issues)
    assert not is_failure(["unsure: market"])
    assert is_failure(["filler", "unsure: x"])


def test_script_diff():
    planned = ["a", "b", "c"]
    assert script_diff(planned, ["a", "b", "c"]) == []
    (pa, pb, flag), = script_diff(planned, ["a", "um", "b", "c"])
    assert flag and pb == "um"
    (pa, pb, flag), = script_diff(planned, ["a", "bee", "c"])
    assert not flag and (pa, pb) == ("b", "bee")


def test_planned_words():
    isl = [{"words": [{"w": " Hello", "s": 0.1, "e": 0.4}, {"w": " there.", "s": 0.5, "e": 0.8}]},
           {"words": [{"w": " Dropped", "s": 2.0, "e": 2.4}]}]
    assert planned_words([[0.0, 1.0]], isl) == ["hello", "there"]


def test_join_limits_follow_tight_target():
    from aive.check import join_limits
    assert join_limits(0) == (0.2, 0.1)
    tail, lead = join_limits(0.24)
    assert tail == 0.12 and abs(lead - 0.096) < 1e-9

import pytest

from aive.takes import group_takes, is_cut_off, parse_take, read_takes, suggest_takes


def test_parse_take_forms():
    t = parse_take("7")
    assert (t.first, t.last, t.partial) == (7, 7, False)
    t = parse_take("2-5")
    assert t.ids == [2, 3, 4, 5]
    t = parse_take("4@12.5-15.25")
    assert (t.first, t.start, t.end, t.partial) == (4, 12.5, 15.25, True)


@pytest.mark.parametrize("bad", ["x", "5-2", "3@4-2", "1-2-3", ""])
def test_parse_take_rejects(bad):
    with pytest.raises(ValueError):
        parse_take(bad)


def test_read_takes_comments():
    assert read_takes("# head\n1 2-3  # note\n\n4@1-2\n") == ["1", "2-3", "4@1-2"]


def test_is_cut_off():
    assert is_cut_off("So today I want to-")
    assert not is_cut_off("This is fine.")


def isl(*texts):
    return [{"id": i, "text": t} for i, t in enumerate(texts)]


def test_suggest_keeps_last_clean_take():
    islands = isl(
        "So today I want to- uh",                                     # cut off + restarted
        "Today I want to show you how I edit.",                        # first full take
        "Today I want to show you how I edit a video.",                # retake -> keep this one
        "Hmm.",                                                        # filler
        "It starts with one idea,",                                    # mid-sentence ...
        "every cut lands in silence.",                                 # ... continues
        "Okay let me start again.",                                    # chatter
        "That is the whole trick.",
    )
    items, report = suggest_takes(islands)
    assert items == ["2", "4-5", "7"]
    assert any("retaken at #002" in r for r in report)
    assert any("only fillers" in r for r in report)
    assert any("chatter" in r for r in report)


def test_group_takes_breaks_at_sentence_end():
    islands = isl("One.", "Two,", "three.", "Four.")
    assert group_takes([0, 1, 2, 3], islands) == ["0", "1-2", "3"]


def test_suggest_drops_lone_lead_in():
    items, _ = suggest_takes(isl("First line.", "Okay.", "Let me start again.", "Second line."))
    assert items == ["0", "3"]

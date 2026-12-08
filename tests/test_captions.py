from aive.captions import (apply_fixes, ass_color, ass_time, coverage_gaps, group_times, group_words,
                           merge_fragments, srt_time, to_ass, to_srt)


def W(text, s, e):
    return {"w": text, "s": s, "e": e}


WORDS = [W("Cut", 0.0, 0.3), W("only", 0.3, 0.6), W("in", 0.6, 0.7), W("silence.", 0.7, 1.2),
         W("Check", 1.5, 1.8), W("every", 1.8, 2.1), W("join", 2.1, 2.4), W("twice", 2.4, 2.8),
         W("always.", 2.8, 3.3)]


def test_group_words_breaks_at_sentence_and_limit():
    g = group_words(WORDS, max_words=4)
    assert [[w["w"] for w in x] for x in g] == [["Cut", "only", "in", "silence."],
                                               ["Check", "every", "join", "twice"], ["always."]]


def test_group_words_breaks_at_pause():
    g = group_words([W("a", 0, 0.2), W("b", 1.0, 1.2)], max_words=4)
    assert len(g) == 2


def test_times():
    assert srt_time(3661.5) == "01:01:01,500"
    assert ass_time(3661.5) == "1:01:01.50"
    assert ass_color("#FFD400") == "&H0000D4FF"


def test_group_times_never_overlap():
    g = group_words(WORDS, max_words=4)
    t = group_times(g)
    for (s1, e1), (s2, _) in zip(t, t[1:]):
        assert e1 <= s2


def test_to_ass_highlight_has_one_event_per_word():
    g = group_words(WORDS, max_words=4)
    ass = to_ass(g, 1920, 1080, highlight="#FFD400")
    events = [l for l in ass.splitlines() if l.startswith("Dialogue:")]
    assert len(events) == len(WORDS)
    assert "{\\c&H0000D4FF&}Cut{\\c&H00FFFFFF&} only in silence." in events[0]
    assert "PlayResX: 1920" in ass


def test_to_ass_word_mode_and_escape():
    ass = to_ass([[W("{x}", 0, 0.5)]], 1080, 1920, mode="word")
    assert "(x)" in ass and "{x}" not in ass.split("[Events]")[1]


def test_to_srt():
    srt = to_srt(group_words(WORDS, max_words=4), upper=True)
    assert srt.startswith("1\n00:00:00,000 --> ")
    assert "CUT ONLY IN SILENCE." in srt


def test_merge_fragments():
    ws = [W("$1", 0, 0.2), W(",560", 0.2, 0.4), W("30", 0.5, 0.6), W("%", 0.6, 0.7),
          W("2", 0.8, 0.9), W(".6%", 0.9, 1.0), W("end.", 1.1, 1.2)]
    assert [w["w"] for w in merge_fragments(ws)] == ["$1,560", "30%", "2.6%", "end."]


def test_apply_fixes_keeps_punctuation():
    out = apply_fixes([W("wisper,", 0, 1)], {"Wisper": "Whisper"})
    assert out[0]["w"] == "Whisper,"


def test_coverage_gaps():
    spans = [(0.0, 1.2), (2.0, 3.0), (4.0, 4.3)]
    words = [W("a", 0.0, 1.1), W("b", 2.0, 2.2)]
    assert [(s, e) for s, e, _ in coverage_gaps(spans, words)] == [(2.0, 3.0)]

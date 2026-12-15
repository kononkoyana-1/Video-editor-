from vedit.render import timeline
from vedit.subtitles import (_color, _ts, build_ass, group_words, load_style, output_words,
                             parse_fixes)


def W(i, w, s, e):
    return {"i": i, "w": w, "start": s, "end": e, "p": 1.0}


REELS = load_style("reels")


def test_color_and_timestamp():
    assert _color("#FFE14D") == "&H004DE1FF"
    assert _color("#000000", 1.0) == "&HFF000000"
    assert _ts(3725.456) == "1:02:05.46"


def test_parse_fixes():
    assert parse_fixes(["a:5=Привет", "a:7-8=монтаж видео", "b:1="]) == {
        "a": {5: "Привет", 7: "монтаж видео", 8: ""}, "b": {1: ""}}


def test_timeline_snaps_to_frames():
    plan = {"clips": [{"src": "a", "start": 0.11, "end": 1.0}, {"src": "a", "start": 2.0, "end": 2.01}]}
    tl = timeline(plan, 10)
    assert tl == [("a", 0.1, 0.9, 0.0)]  # второй кусок короче кадра — выброшен


def test_output_words_shift_hide_and_fix():
    t = {"words": [W(0, "раз", 1.0, 1.4), W(1, "э", 1.5, 1.7), W(2, "два", 5.0, 5.4)]}
    plan = {"clips": [{"src": "a", "start": 0.9, "end": 1.8}, {"src": "a", "start": 4.9, "end": 5.5}]}
    words = output_words(plan, 10, parse_fixes(["a:2=Два"]), transcripts={"a": t})
    assert [w["text"] for w in words] == ["раз", "Два"]  # «э» не показывается
    assert words[1]["start"] == 1.0  # 0.9 c первого куска + (5.0 − 4.9)


def _ws(*texts, step=0.3):
    return [{"src": "a", "i": i, "text": t, "start": i * step, "end": i * step + 0.25}
            for i, t in enumerate(texts)]


def test_grouping_limits_and_punctuation():
    groups = group_words(_ws("один", "два", "три", "четыре"), REELS)
    assert [len(g) for g in groups] == [3, 1]
    groups = group_words(_ws("Привет.", "Как", "дела"), REELS)
    assert [len(g) for g in groups] == [1, 2]
    groups = group_words(_ws("суперкалифраджилистик", "да"), REELS)  # > max_chars
    assert [len(g) for g in groups] == [1, 1]


def test_grouping_breaks_on_pause():
    words = _ws("раз", "два")
    words[1]["start"], words[1]["end"] = 2.0, 2.3
    assert [len(g) for g in group_words(words, REELS)] == [1, 1]


def test_ass_highlight_event_per_word():
    ass = build_ass(group_words(_ws("один", "два,", "три"), REELS), REELS, 1080, 1920)
    events = [line for line in ass.splitlines() if line.startswith("Dialogue")]
    assert len(events) == 3
    assert "{\\c&H004DE1FF}ДВА{\\r}" in events[1]  # верхний регистр, запятая убрана
    assert "PlayResY: 1920" in ass


def test_ass_without_highlight_one_event_per_group():
    style = load_style("screen")
    ass = build_ass(group_words(_ws("один", "два"), style), style, 1080, 1920)
    assert sum(line.startswith("Dialogue") for line in ass.splitlines()) == 1


def test_stretched_word_kept_and_dropped_word_hidden():
    """Whisper растянул слово на паузу, refine вырезал паузу — слово остаётся в субтитрах;
    вырезанное --drop слово не возвращается, даже если его край попал в запас соседнего."""
    from vedit.subtitles import output_words
    words = [{"i": 0, "w": "раз", "start": 0.0, "end": 0.4}, {"i": 1, "w": "лучше", "start": 0.5, "end": 1.4},
             {"i": 2, "w": "краска", "start": 1.5, "end": 2.1}, {"i": 3, "w": "два", "start": 2.3, "end": 2.6}]
    tr = {"a": {"source": "/x/a.mp4", "duration": 3, "words": words}}
    plan = {"clips": [{"src": "a", "start": 0.0, "end": 0.6}, {"src": "a", "start": 1.0, "end": 1.62},
                      {"src": "a", "start": 2.2, "end": 2.7}], "dropped": {"a": [2]}}
    got = [w["text"] for w in output_words(plan, 50, transcripts=tr)]
    assert got == ["раз", "лучше", "два"]

from vedit.plan import build_plan, find_fillers, load_fillers, norm, parse_drops, render_text


def W(i, w, s, e):
    return {"i": i, "w": w, "start": s, "end": e, "p": 1.0}


def T(words, source="/x/a.mp4", duration=10.0):
    return {"source": source, "duration": duration, "words": words,
            "segments": [{"start": words[0]["start"], "end": words[-1]["end"], "text": "",
                          "words": [0, len(words) - 1]}]}


F = load_fillers()


def test_norm():
    assert norm("Ну,") == "ну"
    assert norm("Э-э...") == "э-э"
    assert norm("Ёжик") == "ежик"


def test_find_fillers_kinds_and_phrases():
    words = [W(0, "Э,", 0, .2), W(1, "как", .3, .4), W(2, "бы", .4, .5), W(3, "дом", .6, .9)]
    found = find_fillers(words, F)
    assert found[0] == {"ids": [0], "kind": "always", "text": "Э,"}
    assert found[1]["ids"] == [1, 2] and found[1]["kind"] == "contextual"
    assert len(found) == 2


def test_long_pause_is_cut_and_padded():
    t = T([W(0, "раз", 1.0, 1.5), W(1, "два", 1.6, 2.0), W(2, "три", 4.0, 4.5)])
    plan = build_plan([t])
    assert [(c["start"], c["end"]) for c in plan["clips"]] == [(0.9, 2.1), (3.9, 4.6)]
    assert plan["stats"]["long_pauses_cut"] == 1


def test_always_filler_cut_even_inside_short_gap():
    t = T([W(0, "мы", 1.0, 1.3), W(1, "э", 1.35, 1.6), W(2, "пошли", 1.65, 2.0)])
    clips = build_plan([t])["clips"]
    assert len(clips) == 2
    assert clips[0]["end"] <= 1.35 and clips[1]["start"] >= 1.6


def test_contextual_kept_unless_dropped():
    t = T([W(0, "ну", 1.0, 1.2), W(1, "привет", 1.25, 1.8)])
    assert build_plan([t])["clips"] == [{"src": "a", "start": 0.9, "end": 1.9}]
    clips = build_plan([t], drops=parse_drops(["a:0"]))["clips"]
    assert clips[0]["start"] >= 1.2


def test_select_orders_sources_and_ranges():
    a = T([W(0, "один", 1, 2), W(1, "два", 5, 6)], "/x/a.mp4")
    b = T([W(0, "три", 1, 2)], "/x/b.mp4")
    plan = build_plan([a, b], selects=["b", "a:4-7"])
    assert [c["src"] for c in plan["clips"]] == ["b", "a"]
    assert plan["clips"][1]["start"] >= 4


def test_render_text_marks():
    t = T([W(0, "э", 0, .2), W(1, "ну", .3, .4), W(2, "да", 2.0, 2.2)])
    text = render_text(t, F)
    assert "[э#0]" in text and "{ну#1}" in text and "⏸1.6" in text


def test_parse_drops():
    assert parse_drops(["a:1,a:3-4", "b:2"]) == {"a": {1, 3, 4}, "b": {2}}

from types import SimpleNamespace

import vedit.export as ex
import vedit.faces as fc
from vedit import platforms as pf
from vedit.subtitles import build_ass, dialogue_times, load_style, resolve_style, subs_rect


def test_dialogue_times_read_back_from_ass(tmp_path):
    groups = [[{"text": "один", "start": 1.0, "end": 1.5}], [{"text": "два", "start": 20.5, "end": 21.25}]]
    style = load_style("reels")
    f = tmp_path / "s.ass"
    f.write_text(build_ass(groups, style, 1080, 1920), encoding="utf-8")
    times = dialogue_times(f)
    assert times[0][0] == 1.0 and times[-1][1] >= 21.25


def test_face_under_subtitles_only_while_subtitles_shown(monkeypatch):
    """Субтитры только на 20–25 с: лицо в той же области на 2–10 с — не «под субтитрами»."""
    p = pf.get("reels")
    sty = resolve_style(None, 1080, 1920, None, p, True)
    x0, y0, x1, y1 = subs_rect(sty, 1080, 1920)
    face = {"x": (x0 + x1) / 2 / 1080, "y": (y0 + y1) / 2 / 1920, "w": 0.2, "h": 0.1, "score": 0.9}
    samples = [{"t": t / 2, "faces": [face] if 4 <= t <= 20 else []} for t in range(60)]
    monkeypatch.setattr(ex, "probe", lambda _: SimpleNamespace(width=1080, height=1920, duration=30.0))
    monkeypatch.setattr(fc, "detect", lambda *a, **k: {"samples": samples})
    shown = ex.check_version("x.mp4", p, sty, None, subs_times=[(20.0, 25.0)])
    assert "under_subtitles" not in shown["face"]
    always = ex.check_version("x.mp4", p, sty, None)
    assert always["face"]["under_subtitles"]["share"] == 1.0

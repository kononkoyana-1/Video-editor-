"""Этап 5: кадрирование по лицу, раскладки «экран + камера», зумы на акцентах."""

import json
import math
import wave

import numpy as np
import pytest

import vedit.compose as cp
import vedit.track as tr
from vedit.subtitles import load_style, text_lines

CFG = cp.load_format()


# ---------- окно ----------

def test_base_window_and_fit():
    assert tr.base_window(1920, 1080, 9 / 16) == (607.5, 1080)
    assert tr.base_window(1080, 1920, 16 / 9) == (1080, 607.5)
    assert tr.fit_zoom(1920, 1080, 9 / 16) == pytest.approx(607.5 / 1920)
    assert tr.fit_zoom(1080, 1920, 9 / 16) == pytest.approx(1.0)  # 9:16 в 9:16 — как есть


def test_clamp_center_keeps_window_inside():
    assert tr.clamp_center(10, 600, 1920) == 300
    assert tr.clamp_center(1900, 600, 1920) == 1620
    assert tr.clamp_center(500, 2500, 1920) == 960  # окно шире исходника — по центру


def test_face_center_rule_of_thirds_and_headroom():
    # окно 300 высотой в кадре 1080: глаза на трети сверху
    cx, cy = tr.face_center(960, 500, 450, 169, 300, 1920, 1080, eyes=1 / 3, headroom=0.05)
    assert (500 - (cy - 150)) / 300 == pytest.approx(1 / 3)
    # макушка близко к глазам — окно опускается вниз не дальше, чем позволяет запас над головой
    cx, cy = tr.face_center(960, 500, 380, 169, 300, 1920, 1080, eyes=1 / 3, headroom=0.05)
    assert cy - 150 == pytest.approx(380 - 0.05 * 300)


# ---------- кого показывать ----------

def F(x, h=0.2, y=0.45, w=None):
    return {"x": x, "y": y, "w": w or h * 9 / 16, "h": h, "eye_y": y - h * 0.1, "score": 0.9}


def test_subject_two_people_fit_or_bigger():
    W, H, vw = 1920, 1080, 607.5
    both = tr.subject_of([F(0.45), F(0.55)], W, H, vw)
    assert both[0] == pytest.approx(0.5 * W)                 # влезают вдвоём — между ними
    far = tr.subject_of([F(0.2, h=0.25), F(0.8, h=0.15)], W, H, vw)
    assert far[0] == pytest.approx(0.2 * W)                  # не влезают — крупный
    far2 = tr.subject_of([F(0.8, h=0.15), F(0.2, h=0.25)], W, H, vw)
    assert far2[0] == pytest.approx(0.2 * W)                 # крупный, даже если найден вторым
    sticky = tr.subject_of([F(0.2, h=0.21), F(0.8, h=0.2)], W, H, vw, prev_x=0.8 * W)
    assert sticky[0] == pytest.approx(0.8 * W)               # почти равны — остаёмся на прежнем
    tiny = tr.subject_of([F(0.5, h=0.3), F(0.9, h=0.05)], W, H, vw)
    assert tiny[0] == pytest.approx(0.5 * W)                 # мелкое лицо на фоне не в счёт


# ---------- сглаживание ----------

M = tr.Motion(dead=(40.0,), groups=((0,),), settle=0.7, vmax=(900.0,), amax=(1800.0,),
              lead=0.2, hold=1.0, lost="center")


def test_dead_zone_ignores_small_moves():
    vals = np.array([[500.0], [510], [495], [530], [505], [700], [690]])
    out = tr.dead_zone(vals, M)
    assert list(out[:5, 0]) == [500] * 5
    assert out[5, 0] == 700 and out[6, 0] == 700


def test_fill_missing_hold_then_fallback_and_reveal():
    t = np.arange(0, 4, 0.2)
    v = np.full((len(t), 1), np.nan)
    v[:5] = 300.0       # лицо до 0.8 с, потом пропало насовсем
    out = tr.fill_missing(t, v, np.array([960.0]), M)
    assert out[6, 0] == 300 and out[-1, 0] == 960     # держим hold, потом — запасное место
    v2 = v.copy()
    v2[15:] = 1500.0    # появилось на 3.0 с
    out2 = tr.fill_missing(t, v2, np.array([960.0]), M)
    assert out2[11, 0] == 1500                         # за reveal секунд до появления уже едем туда


def test_spring_smooth_no_overshoot():
    target = np.concatenate([np.full(10, 0.0), np.full(80, 600.0)])[:, None]
    x, _ = tr.spring(target, 1 / 30, M)
    v = np.diff(x[:, 0]) * 30
    a = np.diff(v) * 30
    assert x[:, 0].max() <= 600 + 1e-6                 # без перелёта
    assert x[-1, 0] == pytest.approx(600, abs=2)       # доехали
    assert np.abs(v).max() <= 900 + 1e-6
    assert np.abs(a).max() <= 1800 * 1.01 + 1e-6      # разгон и торможение мягкие


def test_follow_continues_state_across_join():
    t = np.arange(0, 2, 0.2)
    x1, st = tr.follow(t, np.full((len(t), 1), 300.0), np.arange(0, 2, 1 / 30), [960.0], M)
    x2, _ = tr.follow(t + 2, np.full((len(t), 1), 800.0), 2 + np.arange(0, 2, 1 / 30), [960.0], M, st)
    assert abs(x2[0, 0] - x1[-1, 0]) < 900 / 30 + 1e-6  # нет скачка на стыке одного дубля


# ---------- зумы ----------

def test_accent_envelope_shape():
    ev = [{"t": 2.0, "scale": 1.15, "in": 0.3, "hold": 0.8, "out": 0.35}]
    t = np.arange(0, 5, 1 / 30)
    z, w = tr.accent_envelope(t, ev)
    assert z.min() == pytest.approx(1.0) and z.max() == pytest.approx(1.15)
    assert z[int(1.5 * 30)] == pytest.approx(1.0)                   # до наезда
    assert z[int(2.0 * 30)] == pytest.approx(1.15)                  # слово уже крупно
    assert z[int(3.5 * 30)] == pytest.approx(1.0)                   # вернулись
    assert np.abs(np.diff(z)).max() < 0.15 / (0.3 * 30) * 1.6       # плавно (ease-in-out)
    assert w.max() == pytest.approx(1.0)


def test_space_events_min_interval():
    ev = [{"t": x} for x in (1.0, 3.0, 6.0, 9.0, 10.0)]
    kept, dropped = tr.space_events(ev, 4.5)
    assert [e["t"] for e in kept] == [1.0, 6.0]
    assert [e["t"] for e in dropped] == [3.0, 9.0, 10.0]


def test_parse_zooms_and_pairs():
    assert cp.parse_zooms(["a:12", "a:30=snap,b:3"]) == [("a", 12, None), ("a", 30, "snap"), ("b", 3, None)]
    assert cp.parse_pairs(["scr.mp4"], ["a", "b"]) == {"a": "scr.mp4", "b": "scr.mp4"}
    assert cp.parse_pairs(["a=s1.mp4", "b=s2.mp4"], ["a", "b"]) == {"a": "s1.mp4", "b": "s2.mp4"}


def test_zoom_events_mapped_through_plan():
    words = [{"i": i, "w": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.3} for i in range(40)]
    plan = {"sources": {}, "clips": []}
    jobs = [("a", 0.0, 5.0, 0.0), ("a", 10.0, 6.0, 5.0)]
    fp_events = []

    # без видео: проверяем только расчёт времени — через тот же код, что в plan_format
    tr_words = {"a": {"words": words}}
    for tag, idx, _ in cp.parse_zooms(["a:4", "a:24", "a:14"]):
        w = next(x for x in tr_words[tag]["words"] if x["i"] == idx)
        at = next((pos + w["start"] - s for t, s, d, pos in jobs if t == tag and s - 0.05 <= w["start"] < s + d), None)
        fp_events.append(at)
    assert fp_events == [2.0, 7.0, None]  # слово 14 (7.0 с) вырезано из ролика


# ---------- раскладки и безопасные зоны ----------

def _overlap(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


@pytest.mark.parametrize("layout", cp.layout_names())
@pytest.mark.parametrize("style_name", ["reels", "screen"])
def test_layout_subtitles_stay_in_their_band(layout, style_name):
    W, H = 1080, 1920
    panels, lay = cp.build_panels(layout, W, H, CFG)
    style = load_style(style_name)
    band = lay["subs_band"]
    assert 0.1 <= band[0] < band[1] <= 0.8              # вне зон интерфейса Reels/TikTok
    for p in panels:
        assert 0 <= p.x and p.x + p.w <= W and 0 <= p.y and p.y + p.h <= H
        if p.role == "camera" or not p.fill:
            # субтитры не закрывают голову и экран (кроме pip-full, где экран — весь кадр)
            assert _overlap((band[0] * H, band[1] * H), (p.y, p.y + p.h)) <= 2, (layout, p.role)
    lines = text_lines(style, W)
    margin = cp.subs_margin(style, band, W, H, lines)
    top, bottom = cp.subs_box(style, margin, W, H, lines)
    assert band[0] * H - 2 <= top and bottom <= band[1] * H + 2, (layout, style_name, top, bottom)


def test_screen_activity_targets_zoom_on_changes():
    W, H = 1920, 1080
    smp = [{"t": k * 0.25, "frac": 0.001, "roi": [0.05, 0.15, 0.30, 0.30]} for k in range(8)]
    tg = tr.activity_targets(smp, W, H, 1080 / 960, max_zoom=2.5)
    zfit = tr.fit_zoom(W, H, 1080 / 960)
    assert math.exp(tg[3, 2]) > zfit * 1.5                       # приблизили
    assert tg[3, 0] < W * 0.3                                    # к области изменений слева
    smp[4]["frac"] = 0.8                                         # переключили окно
    tg = tr.activity_targets(smp, W, H, 1080 / 960, max_zoom=2.5)
    assert math.exp(tg[4, 2]) == pytest.approx(zfit)             # показываем экран целиком
    nothing = tr.activity_targets([{"t": 0, "frac": 0, "roi": None}], W, H, 1.0, 2.5)
    assert np.isnan(nothing).all()


def test_frame_change_roi():
    a = np.zeros((90, 160), np.uint8)
    b = a.copy()
    b[10:20, 100:140] = 200
    frac, roi = tr.frame_change(a, b)
    assert frac > 0 and roi == pytest.approx((100 / 160, 10 / 90, 140 / 160, 20 / 90), abs=0.01)
    assert tr.frame_change(a, a)[1] is None


def _wav(path, samples, sr=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def test_sync_offset_by_audio(tmp_path):
    from synth import speech
    s = speech(12.0, seed=3)[::3]  # 16 кГц
    shift = int(0.8 * 16000)
    _wav(tmp_path / "a.wav", s)
    _wav(tmp_path / "b.wav", np.concatenate([np.zeros(shift, np.float32), s])[: len(s)])
    off, q = cp.sync_offset(tmp_path / "a.wav", tmp_path / "b.wav")
    assert off == pytest.approx(0.8, abs=0.02) and q > 0.5


# ---------- на видео: лицо, кадрирование, раскладка ----------

def _need_video_stack():
    pytest.importorskip("skimage")
    pytest.importorskip("mediapipe")
    pytest.importorskip("cv2")
    from vedit.faces import ensure_face_model
    try:
        ensure_face_model()
    except Exception as e:  # нет сети к storage.googleapis.com
        pytest.skip(f"модель лиц недоступна: {e}")


def _path(t):
    """Лицо качается, уходит вправо, пропадает на 4.0–5.0 с, появляется слева."""
    if 4.0 <= t < 5.0:
        return None
    if t < 2:
        return (0.40 + 0.01 * math.sin(t * 6), 0.5)
    if t < 4:
        return (0.40 + 0.35 * (t - 2) / 2, 0.5)
    return (0.30, 0.5)


@pytest.fixture(scope="module")
def cam(tmp_path_factory):
    _need_video_stack()
    from synth import camera_video
    return camera_video(tmp_path_factory.mktemp("cam") / "cam.mp4", [_path], W=640, H=360, dur=7.0,
                        face=0.6)


def test_faces_detect_follows_synthetic_face(cam):
    from vedit import faces as fc
    res = fc.detect(cam, use_cache=False)
    s = {round(x["t"], 1): x["faces"] for x in res["samples"]}
    assert len(res["samples"]) == pytest.approx(35, abs=2)            # 5 раз в секунду
    assert s[1.0] and abs(s[1.0][0]["x"] - _path(1.0)[0]) < 0.04
    assert s[3.6] and abs(s[3.6][0]["x"] - _path(3.6)[0]) < 0.04
    assert not s[4.4]                                                 # пропало
    summ = fc.summarize(res)
    assert summ["people"] == 1 and summ["gaps"] and summ["gaps"][0]["start"] == pytest.approx(4.0, abs=0.25)
    assert "пропадает" in summ["verdict"]


def test_reframe_keeps_face_and_moves_smoothly(cam):
    from vedit import faces as fc
    fps = 30
    plan = {"sources": {"cam": str(cam)}, "clips": [{"src": "cam", "start": 0.0, "end": 7.0}]}
    fp = cp.plan_format(plan, [("cam", 0.0, 7.0, 0.0)], 1080, 1920, fps, reframe="auto")
    win = fp.clips[0].windows[0]
    scale = 1080 / win[:, 2]
    step = np.abs(np.diff(win[:, 0])) * scale[1:]        # сдвиг кадра результата, px за кадр
    acc = np.abs(np.diff(win[:, 0], 2)) * scale[2:]
    rc = CFG["reframe"]
    assert step.max() <= rc["max_speed"] * 1080 / fps * 1.01   # без скачков (в том числе при пропаже)
    assert acc.max() <= rc["max_accel"] * 1080 / fps ** 2 * 1.05
    det = fc.detect(cam)
    for smp in det["samples"]:
        if smp["faces"]:
            k = min(int(round(smp["t"] * fps)), len(win) - 1)
            off = abs(smp["faces"][0]["x"] * 640 - win[k, 0]) / (win[k, 2] / 2)
            assert off < 0.9, (smp["t"], off)               # лицо в кадре 9:16 всё время


def test_render_reframe_and_vertical_untouched(cam, tmp_path):
    from vedit.media import probe
    from vedit.render import render
    plan = {"sources": {"cam": str(cam)}, "clips": [{"src": "cam", "start": 0.5, "end": 2.5},
                                                    {"src": "cam", "start": 3.0, "end": 4.5}]}
    rep = render(plan, tmp_path / "v.mp4", 270, 480, 15, audio="raw", look="off")
    assert rep["format"]["pipeline"] == "python" and rep["format"]["views"] == {"cam.mp4": "face"}
    info = probe(tmp_path / "v.mp4")
    assert (info.width, info.height) == (270, 480) and info.duration == pytest.approx(3.5, abs=0.1)
    # вертикальный исходник в вертикальный кадр — без кадрирования, обычный путь ffmpeg
    assert not cp.needs_pipe({"sources": {"v": str(tmp_path / "v.mp4")}}, 1080, 1920, "auto", None, [])
    assert cp.needs_pipe(plan, 1080, 1920, "auto", None, [])
    assert not cp.needs_pipe(plan, 1080, 1920, "center", None, [])  # центр — быстрый путь ffmpeg


def test_render_pip_layout_with_synced_screen(cam, tmp_path):
    from synth import screen_video
    from vedit.media import probe
    from vedit.render import render
    scr = screen_video(tmp_path / "scr.mp4", W=640, H=360, dur=7.0, audio_shift=0.5)
    plan = {"sources": {"cam": str(cam)}, "clips": [{"src": "cam", "start": 0.5, "end": 3.5}]}
    rep = render(plan, tmp_path / "pip.mp4", 270, 480, 15, audio="raw", look="off",
                 layout="pip", screen=[str(scr)])
    f = rep["format"]
    assert f["sync"]["cam"]["offset"] == pytest.approx(0.5, abs=0.03)
    assert [p["role"] for p in f["panels"]] == ["screen", "camera"]
    info = probe(tmp_path / "pip.mp4")
    assert (info.width, info.height) == (270, 480)
    with pytest.raises(ValueError):  # pip без записи экрана — ошибка с понятным текстом
        render(plan, tmp_path / "x.mp4", 270, 480, 15, audio="raw", look="off", layout="pip")

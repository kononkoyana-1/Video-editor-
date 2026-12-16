import subprocess

import numpy as np
import pytest

import vedit.look as lk

P = lk.load_presets()
CFG = P["correction"]


# ---------- чистая математика ----------

def test_frame_times_spread_over_ranges():
    assert lk.frame_times(10, 5) == [1.0, 3.0, 5.0, 7.0, 9.0]
    t = lk.frame_times(100, 4, [(10, 12), (50, 52)])
    assert all(10 <= x <= 12 or 50 <= x <= 52 for x in t)
    assert sum(1 for x in t if x < 20) == 2


def test_exposure_curve_keeps_ends_and_is_monotonic():
    x = np.linspace(0, 1, 1001)
    for ev in (-1.0, 0.5, 1.5, 2.0):
        y = lk.exposure_curve(x.copy(), ev)
        assert y[0] == pytest.approx(0) and y[-1] == pytest.approx(1)
        assert np.all(np.diff(y) >= -1e-9), ev
    assert lk.exposure_curve(np.array([0.3]), 1.0)[0] > 0.35  # подъём
    assert lk.exposure_curve(np.array([0.45]), -1.0)[0] < 0.4  # спуск
    # света не выжигаются: всё, что не было белым, остаётся ниже пересвета
    assert lk.exposure_curve(np.array([0.9]), 1.5)[0] < lk.CLIP_LEVEL


def test_wb_gains_shift_cast_and_keep_luma():
    g = lk._wb_gains(-0.5, 0.0)
    assert np.log2(g[0] / g[2]) == pytest.approx(-0.5)
    assert float(g @ lk.LUMA) == pytest.approx(1.0)


def test_neutral_untouched_without_correction():
    grey = np.array([[0.2, 0.2, 0.2], [0.5, 0.5, 0.5], [1, 1, 1]])
    out = lk.apply_look(grey, {"ev": 0, "cast": 0, "tint": 0}, {}, CFG)
    assert np.allclose(out, grey, atol=1e-6)


def test_white_stays_white_under_wb_and_lift():
    corr = {"ev": 1.0, "cast": -0.6, "tint": 0.2}
    out = lk.apply_look(np.array([[1.0, 1.0, 1.0]]), corr, {}, CFG)
    assert np.allclose(out, 1.0, atol=1e-6)  # экран планшета не окрашивается


def test_styles_differ_as_named():
    mid = np.array([[0.5, 0.5, 0.5], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]])
    zero = {"ev": 0, "cast": 0, "tint": 0}
    warm = lk.apply_look(mid, zero, P["styles"]["warm"], CFG)
    cool = lk.apply_look(mid, zero, P["styles"]["cool"], CFG)
    assert warm[0, 0] > warm[0, 2] and cool[0, 0] < cool[0, 2]
    con = lk.apply_look(mid, zero, P["styles"]["contrast"], CFG)
    soft = lk.apply_look(mid, zero, P["styles"]["soft"], CFG)
    assert con[2, 0] - con[1, 0] > 0.5 > soft[2, 0] - soft[1, 0]
    assert soft[1, 0] > 0.25  # матовые тени


def test_cube_file_format(tmp_path):
    lut = lk.build_lut({"ev": 0, "cast": 0, "tint": 0}, {}, CFG, size=3)
    text = lk.write_cube(tmp_path / "a.cube", lut, size=3).read_text().splitlines()
    assert "LUT_3D_SIZE 3" in text and len(text) == 4 + 27
    assert text[5] == "0.500000 0.000000 0.000000"  # R меняется быстрее всего


def S(ev=0.0, cast=0.0, tint=0.0, screen=False, bright=False, night=False):
    return {"ev": ev, "cast": cast, "tint": tint, "screen_recording": screen, "bright_object": bright,
            "night": night}


def test_single_source_corrected_partially():
    c = lk.plan_corrections({"a": S(-1.0, 0.6, 0.0)}, cfg=CFG)["a"]
    assert c["ev"] == pytest.approx(0.8)          # 80 % экспозиции
    assert c["cast"] == pytest.approx(-0.39)      # 65 % баланса: атмосфера остаётся
    assert lk.plan_corrections({"a": S(-1.0, 0.6)}, cfg=CFG, wb=0)["a"]["cast"] == 0
    assert c["tint"] == 0


def test_sources_aligned_to_each_other():
    st = {"a": S(-1.0, 0.4), "b": S(0.0, -0.1), "scr": S(2.0, 0, screen=True)}
    c = lk.plan_corrections(st, {"a": 1, "b": 1, "scr": 1}, CFG)
    after_a = st["a"]["cast"] + c["a"]["cast"]
    after_b = st["b"]["cast"] + c["b"]["cast"]
    assert after_a == pytest.approx(after_b, abs=1e-3)  # склейки не прыгают по цвету
    assert st["a"]["ev"] + c["a"]["ev"] == pytest.approx(st["b"]["ev"] + c["b"]["ev"], abs=1e-3)
    assert c["scr"]["skip"] == "screen" and c["scr"]["ev"] == 0


def test_night_scene_untouched_and_not_averaged():
    st = {"day": S(-0.5, 0.2), "night": S(-3.2, 0.46, 0.3, night=True)}
    c = lk.plan_corrections(st, {"day": 1, "night": 1}, CFG)
    assert c["night"] == {"ev": 0.0, "cast": 0.0, "tint": 0.0, "protect": False, "skip": None}
    alone = lk.plan_corrections({"day": S(-0.5, 0.2)}, cfg=CFG)["day"]
    assert c["day"] == alone  # ночь не тянет дневные куски к своей темноте


def test_night_detected_in_summary():
    dark = {"mean": 0.04, "shadows": 0.0, "highlights": 0.1, "clipped_pct": 0.0, "crushed_pct": 34.0,
            "bright_pct": 0.1, "ev": -3.2, "cast": 0.4, "tint": 0.3}
    s = lk.summarize([dark] * 3)
    assert s["night"] and "ночная сцена" in s["verdict"]
    assert not lk.summarize([dict(dark, ev=-1.0)] * 3)["night"]


def test_limits_and_bright_object():
    c = lk.plan_corrections({"a": S(-4.0, 3.0, bright=True)}, cfg=CFG)["a"]
    assert c["ev"] == CFG["bright_object_max_lift"] and c["protect"]
    assert c["cast"] == -CFG["max_wb"]
    assert lk.plan_corrections({"a": S(-0.1)}, cfg=CFG)["a"]["ev"] == 0  # мелочь не трогаем


def test_describe():
    s = {"ev": -0.8, "cast": 0.3, "tint": 0.0, "clipped_pct": 3.2, "crushed_pct": 0.0}
    assert lk.describe(s) == "темно на 0.8 ступени, тёплый сдвиг, пересвет 3%"


def test_resolve_style():
    assert lk.resolve_style("auto", P)[0] == "natural"
    assert lk.resolve_style("off", P) == (None, {})
    with pytest.raises(ValueError):
        lk.resolve_style("sepia", P)


# ---------- на синтетике ffmpeg ----------

def _make(path, vf, src="testsrc2=s=640x360:r=30:d=2"):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, "-vf", vf,
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _apply(src, dst, filt):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", filt,
                    "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(dst)], check=True)
    return dst


# «Комната»: серая стена (по ней оценивается баланс белого) и цветные предметы, шум камеры
ROOM = ("drawbox=x=40:y=60:w=120:h=200:color=0xb03028:t=fill,"     # красный
        "drawbox=x=200:y=120:w=110:h=160:color=0x3c8a46:t=fill,"   # зелёный
        "drawbox=x=350:y=40:w=90:h=120:color=0x2a4a9a:t=fill,"     # синий
        "drawbox=x=470:y=150:w=120:h=170:color=0xd8a888:t=fill,"   # кожа
        "drawbox=x=0:y=320:w=640:h=40:color=0x302820:t=fill,"      # тёмный пол
        "noise=alls=12:allf=t")
ROOM_SRC = "color=c=0x707070:s=640x360:r=30:d=2"


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("look")
    font = lk.FONT
    return {
        "normal": _make(d / "normal.mp4", ROOM, ROOM_SRC),
        # тёплый свет и недодержка
        "shifted": _make(d / "shifted.mp4", f"{ROOM},colorchannelmixer=rr=1:gg=0.96:bb=0.9,eq=gamma=0.7",
                         ROOM_SRC),
        "screen": _make(d / "screen.mp4",
                        f"drawbox=x=0:y=0:w=640:h=40:color=0x2b2b2b:t=fill,drawtext=fontfile={font}"
                        ":text='Dashboard':fontsize=30:x=20:y=80:fontcolor=black",
                        "color=c=white:s=640x360:r=30:d=2"),
        # тёмная тёплая кухня и яркий белый экран планшета с чёрным и серым текстом
        "kitchen": _make(d / "kitchen.mp4",
                         "geq=r='70*(0.5+0.8*X/W)':g='48*(0.5+0.8*X/W)':b='28*(0.5+0.8*X/W)',"
                         "drawbox=x=220:y=110:w=220:h=150:color=0xf4f6ff:t=fill,"
                         "drawbox=x=240:y=130:w=120:h=24:color=0x111111:t=fill,"
                         "drawbox=x=240:y=180:w=150:h=24:color=0x8a8a8a:t=fill,"
                         "noise=alls=10:allf=t",
                         "color=c=black:s=640x360:r=30:d=2"),
        "dir": d,
    }


def test_analysis_finds_shift_and_darkness(clips):
    normal = lk.analyze(clips["normal"], n=4)
    shifted = lk.analyze(clips["shifted"], n=4)
    assert not normal["screen_recording"] and not shifted["screen_recording"]
    assert abs(normal["ev"]) < 0.3
    assert abs(normal["cast"]) < 0.1
    assert shifted["ev"] < normal["ev"] - 0.5
    assert shifted["cast"] > normal["cast"] + 0.3
    assert "темно" in shifted["verdict"] and "тёплый" in shifted["verdict"]


def test_correction_reduces_shift_without_new_clipping(clips):
    before = lk.analyze(clips["shifted"], n=4)
    corr = lk.plan_corrections({"s": before}, cfg=CFG)["s"]
    cube = lk.write_cube(clips["dir"] / "s.cube", lk.build_lut(corr, {}, CFG))
    after = lk.analyze(_apply(clips["shifted"], clips["dir"] / "s_fixed.mp4", lk.lut_filter(cube)), n=4)
    assert abs(after["cast"]) < abs(before["cast"]) * 0.5, (before["cast"], after["cast"])  # ~65 %

    def wall(p):  # серая стена — прямой замер сдвига
        m = (lk.grab_frames(p, [1.0], width=640)[0][10:50, 500:630].reshape(-1, 3) ** lk.GAMMA).mean(0)
        return np.log2(m[0] / m[2])
    w0, w1 = wall(clips["shifted"]), wall(clips["dir"] / "s_fixed.mp4")
    assert w1 < w0 * 0.6, (w0, w1)  # убрано ≥ 40 % (цель 65 %, минус кодек и недооценка)
    assert abs(after["ev"]) < abs(before["ev"])
    assert after["clipped_pct"] <= before["clipped_pct"] + 0.1


def test_screen_recording_detected(clips):
    s = lk.analyze(clips["screen"], n=3)
    assert s["screen_recording"]
    assert lk.plan_corrections({"x": s}, cfg=CFG)["x"]["skip"] == "screen"


def _regions(path):
    img = lk.grab_frames(path, [1.0], width=640)[0] @ lk.LUMA
    return {"white": float(np.median(img[230:250, 400:430])),
            "black_text": float(np.median(img[135:150, 250:350])),
            "grey_text": float(np.median(img[185:200, 250:350])),
            "room": float(np.median(img[300:350, 20:200]))}


def test_screen_in_dark_room_stays_readable(clips):
    s = lk.analyze(clips["kitchen"], n=3)
    assert s["bright_object"] and s["ev"] < -1
    corr = lk.plan_corrections({"k": s}, cfg=CFG)["k"]
    assert corr["protect"] and corr["ev"] > 0
    cube = lk.write_cube(clips["dir"] / "k.cube", lk.build_lut(corr, {}, CFG))
    out = _apply(clips["kitchen"], clips["dir"] / "k_fixed.mp4",
                 lk.lut_filter(cube, CFG["screen_mask"], 640))
    a, b = _regions(clips["kitchen"]), _regions(out)
    assert b["room"] > a["room"] * 1.2                    # комната светлее
    assert b["white"] < lk.CLIP_LEVEL                     # экран не выжжен
    for t in ("black_text", "grey_text"):                 # текст так же контрастен
        assert b["white"] - b[t] >= 0.9 * (a["white"] - a[t]), t
    after = lk.analyze(out, n=3)
    assert after["clipped_pct"] <= s["clipped_pct"] + 0.1


def test_black_borders_ignored():
    img = np.full((100, 60, 3), 0.5, np.float32)
    img[:30] = 0
    img[70:] = 0
    assert lk.trim_borders(img).shape == (40, 60, 3)
    assert lk.frame_stats(img)["crushed_pct"] == 0
    night = np.full((50, 50, 3), 0.01, np.float32)
    assert lk.trim_borders(night).shape == night.shape


def test_render_applies_look_and_screen_turns_it_off(clips, tmp_path):
    from vedit.render import render
    src = tmp_path / "dark.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(clips["shifted"]), "-f", "lavfi",
                    "-i", "sine=f=300:d=2", "-c:v", "copy", "-c:a", "aac", "-shortest", str(src)], check=True)
    plan = {"sources": {"a": str(src)}, "clips": [{"src": "a", "start": 0.0, "end": 1.5}]}
    r = render(plan, tmp_path / "auto.mp4", audio="raw")
    assert r["look"]["look"] == "natural"
    corr = r["look"]["sources"]["a"]["correction"]
    assert corr["ev"] > 0 and corr["cast"] < 0
    before, after = lk.analyze(src, n=3), lk.analyze(tmp_path / "auto.mp4", n=3)
    assert after["ev"] > before["ev"] + 0.3 and after["cast"] < before["cast"]
    assert render(plan, tmp_path / "scr.mp4", audio="screen")["look"] == {"look": "off"}
    assert render(plan, tmp_path / "w.mp4", audio="raw", look="warm")["look"]["look"] == "warm"

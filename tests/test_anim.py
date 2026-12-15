import json
import subprocess

import pytest

from vedit import anim
from vedit.anim import (EASES, SceneError, parse_color, render, render_frame, scene_from_dict, shake_offset,
                        value_at)


def scene(layers, **kw):
    return scene_from_dict({"size": [200, 100], "fps": 10, "duration": 1, "background": "#000000",
                            "layers": layers, **kw})


def test_eases_start_at_0_end_at_1():
    for name, f in EASES.items():
        assert f(1.0) == pytest.approx(1.0), name
        if name != "step":
            assert f(0.0) == pytest.approx(0.0, abs=1e-9), name
    assert EASES["out_back"](0.7) > 1.0  # перелёт
    assert EASES["step"](0.99) == 0.0


def test_value_at_keys():
    keys = [[1.0, 0], [2.0, 100, "linear"], [3.0, 50, "step"]]
    assert value_at("x", 7, 0.5) == 7
    assert value_at("x", keys, 0.0) == 0         # до первого ключа
    assert value_at("x", keys, 1.5) == pytest.approx(50)
    assert value_at("x", keys, 2.9) == 100       # step: держится до ключа
    assert value_at("x", keys, 3.0) == 50
    assert value_at("x", keys, 9.0) == 50        # после последнего


def test_value_at_colors_lists_and_text():
    c = value_at("fill", [[0, "#000000"], [1, "#FFFFFF", "linear"]], 0.5)
    assert c == pytest.approx((0.5, 0.5, 0.5, 1.0))
    assert value_at("scale", [[0, [1, 1]], [1, [3, 2], "linear"]], 0.5) == pytest.approx([2, 1.5])
    assert value_at("text", [[0, "ДА…"], [1, "ДА ОТВАЛИТЕ!"]], 0.5) == "ДА…"
    # points — список списков, но не ключи
    pts = [[0, 0], [10, 0], [5, 8]]
    assert value_at("points", pts, 0.5) is pts


def test_parse_color():
    assert parse_color("#FF0000") == (1.0, 0.0, 0.0, 1.0)
    assert parse_color("#00000080")[3] == pytest.approx(128 / 255)
    assert parse_color("#fff") == (1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        parse_color("red")


def test_shake_is_deterministic_and_bounded():
    spec = {"amp": 10, "freq": 20, "from": 1, "to": 2}
    assert shake_offset(spec, 0.5) == (0.0, 0.0, 0.0)
    assert shake_offset(spec, 1.3) == shake_offset(spec, 1.3)
    assert all(abs(shake_offset(spec, 1 + i / 100)[0]) <= 10 for i in range(100))
    assert shake_offset(spec, 1.999)[0] == pytest.approx(0, abs=0.2)  # затухает к концу


@pytest.mark.parametrize("layers,msg", [
    ([{"type": "blob"}], "type"),
    ([{"type": "rect", "w": 1}], "нужны w и h"),
    ([{"type": "rect", "w": 1, "h": 1, "colour": "#fff"}], "неизвестные свойства"),
    ([{"type": "rect", "w": 1, "h": 1, "fill": "red"}], "цвет"),
    ([{"type": "rect", "w": 1, "h": 1, "x": [[1, 0], [0, 5]]}], "время ключей"),
    ([{"type": "rect", "w": 1, "h": 1, "x": [[0, 0], [1, 5, "wobble"]]}], "сглаживание"),
    ([{"type": "text", "text": "a", "font": "Comic Sans"}], "шрифт"),
    ([{"type": "image", "src": "нет.png"}], "не найден"),
    ([{"type": "group", "children": [{"type": "polygon", "points": [[0, 0], [1, 1]]}]}], "3 точек"),
])
def test_scene_errors(layers, msg):
    with pytest.raises(SceneError, match=msg):
        scene(layers)


def test_scene_rejects_odd_size():
    with pytest.raises(SceneError, match="чётными"):
        scene_from_dict({"size": [201, 100], "duration": 1})


def test_render_frame_draws_and_animates():
    sc = scene([
        {"type": "rect", "x": [[0, 50], [1, 150, "linear"]], "y": 50, "w": 40, "h": 40, "fill": "#FF0000"},
        {"type": "ellipse", "x": 100, "y": 50, "w": 20, "h": 20, "fill": "#00FF00", "start": 0.5},
    ])
    f0 = render_frame(sc, 0.0)
    assert f0.shape == (100, 200, 4)
    assert tuple(f0[50, 50, :3]) == (255, 0, 0)       # квадрат в начале
    assert tuple(f0[50, 150, :3]) == (0, 0, 0)
    assert tuple(f0[50, 100, :3]) != (0, 255, 0)      # круг ещё не появился
    f1 = render_frame(sc, 0.99)
    assert tuple(f1[50, 150, :3]) == (255, 0, 0)      # квадрат доехал
    assert tuple(f1[50, 100, :3]) == (0, 255, 0)      # круг поверх
    small = render_frame(sc, 0.0, scale=0.5)
    assert small.shape == (50, 100, 4)


def test_group_transform_opacity_and_text():
    sc = scene([{"type": "group", "x": 100, "y": 50, "scale": 2, "opacity": 0.5, "children": [
        {"type": "rect", "x": 0, "y": 0, "w": 10, "h": 10, "fill": "#FFFFFF"}]},
        {"type": "text", "text": "ДА!", "x": 30, "y": 50, "size": 30, "fill": "#FFFFFF",
         "stroke": "#000000", "stroke_width": 2}])
    f = render_frame(sc, 0.0)
    assert 120 <= f[50, 108, 0] <= 135                # 2× масштаб: край на 110; полупрозрачный
    assert f[50, 113, 0] == 0
    assert f[30:70, 5:55, 0].max() == 255             # текст нарисован


def test_glow_and_shadow_render():
    sc = scene([{"type": "ellipse", "x": 100, "y": 50, "w": 20, "h": 20, "fill": "#FFFFFF",
                 "glow": {"color": "#FF0000", "radius": 20}}])
    f = render_frame(sc, 0.0)
    assert f[50, 114, 0] > 40 and f[50, 114, 1] < 10  # красное свечение за краем круга


def test_render_mp4(tmp_path):
    sc = scene([{"type": "rect", "x": [[0, 20], [1, 180]], "y": 50, "w": 20, "h": 20, "fill": "#FFE14D"}])
    out = render(sc, tmp_path / "a.mp4")
    info = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height,nb_frames,pix_fmt",
         "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout)["streams"][0]
    assert (info["width"], info["height"], info["pix_fmt"], info["nb_frames"]) == (200, 100, "yuv420p", "10")


def test_demo_scene_is_valid():
    sc = anim.load_scene(anim.ROOT / "presets" / "anim" / "demo.yaml")
    f = render_frame(sc, 3.0, scale=0.2)
    assert f[..., :3].std() > 10

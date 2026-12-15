"""Анимация из описания сцены (`scene.yaml`): слои, ключевые кадры, рендер через Skia → ffmpeg.

Claude пишет сцену, этот модуль её рисует. Формат — в `presets/anim.yaml` (комментарии) и скилле
`.claude/skills/video-anim/SKILL.md`. Кратко:

    size: [1080, 1920]
    fps: 30
    duration: 6
    background: "#1b1440"
    layers:
      - {type: rect, x: 540, y: 960, w: 1080, h: 1920, fill: "#22195a"}
      - type: text
        text: ДА ОТВАЛИТЕ!
        x: 540
        y: [[1.0, 1500], [1.3, 1400, out_back]]   # ключи: [время, значение, сглаживание]
        start: 1.0                                 # слой виден с 1.0 с

Свойство — либо значение, либо список ключей `[[t, v], [t, v, ease], …]` (время — от начала сцены,
сглаживание относится к участку, который приходит в этот ключ). До первого ключа — значение первого,
после последнего — последнего. Анимируются числа, списки чисел и цвета `#RRGGBB[AA]`.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
DEFAULT_FONT = "Montserrat ExtraBold"

TYPES = {"rect", "ellipse", "polygon", "text", "image", "svg", "group"}
# свойства, у которых значение — список списков, но это не ключи
STATIC_LISTS = {"points"}
COMMON = {"id", "type", "x", "y", "rotation", "scale", "opacity", "anchor", "start", "end",
          "shake", "shadow", "glow", "children", "note"}
PROPS = {
    "rect": {"w", "h", "fill", "stroke", "stroke_width", "radius"},
    "ellipse": {"w", "h", "fill", "stroke", "stroke_width"},
    "polygon": {"points", "fill", "stroke", "stroke_width"},
    "text": {"text", "font", "size", "fill", "stroke", "stroke_width", "align", "reveal",
             "line_height", "uppercase"},
    "image": {"src", "w", "h"},
    "svg": {"src", "w", "h"},
    "group": set(),
}


# ── сглаживание ─────────────────────────────────────────────────────────────────────────────────

def _out_back(u: float, s: float = 1.70158) -> float:
    u -= 1
    return u * u * ((s + 1) * u + s) + 1


def _out_elastic(u: float) -> float:
    if u in (0.0, 1.0):
        return u
    return 2 ** (-10 * u) * math.sin((u * 10 - 0.75) * (2 * math.pi / 3)) + 1


def _out_bounce(u: float) -> float:
    n, d = 7.5625, 2.75
    if u < 1 / d:
        return n * u * u
    if u < 2 / d:
        u -= 1.5 / d
        return n * u * u + 0.75
    if u < 2.5 / d:
        u -= 2.25 / d
        return n * u * u + 0.9375
    u -= 2.625 / d
    return n * u * u + 0.984375


EASES = {
    "linear": lambda u: u,
    "in": lambda u: u ** 3,
    "out": lambda u: 1 - (1 - u) ** 3,
    "in_out": lambda u: 4 * u ** 3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2,
    "out_back": _out_back,          # с перелётом — «выпрыгивание»
    "in_back": lambda u: 1 - _out_back(1 - u),
    "out_elastic": _out_elastic,    # пружина
    "out_bounce": _out_bounce,      # падение с отскоком
    "step": lambda u: 0.0 if u < 1 else 1.0,  # мгновенная смена в момент ключа
}
DEFAULT_EASE = "in_out"


# ── значения и ключи ────────────────────────────────────────────────────────────────────────────

def parse_color(v) -> tuple[float, float, float, float]:
    """`#RGB`, `#RRGGBB`, `#RRGGBBAA` → (r, g, b, a) в 0..1."""
    if isinstance(v, (list, tuple)) and len(v) in (3, 4):
        r, g, b, *a = v
        return (float(r), float(g), float(b), float(a[0]) if a else 1.0)
    s = str(v).strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in s):
        raise ValueError(f"цвет «{v}»: нужен #RRGGBB или #RRGGBBAA")
    vals = [int(s[i:i + 2], 16) / 255 for i in range(0, len(s), 2)]
    return (*vals, 1.0) if len(vals) == 3 else tuple(vals)


def _is_color(v) -> bool:
    return isinstance(v, str) and v.startswith("#")


def is_keys(name: str, v) -> bool:
    return (name not in STATIC_LISTS and isinstance(v, list) and len(v) > 0
            and all(isinstance(k, list) and 2 <= len(k) <= 3 and isinstance(k[0], (int, float))
                    for k in v))


def _lerp(a, b, u):
    if _is_color(a) or _is_color(b):
        ca, cb = parse_color(a), parse_color(b)
        return tuple(x + (y - x) * u for x, y in zip(ca, cb))
    if isinstance(a, (list, tuple)):
        return [x + (y - x) * u for x, y in zip(a, b)]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * u
    return a if u < 1 else b  # текст и прочее — смена в момент ключа


def value_at(name: str, v, t: float):
    """Значение свойства в момент t."""
    if not is_keys(name, v):
        return v
    if t <= v[0][0]:
        return v[0][1]
    for k0, k1 in zip(v, v[1:]):
        if t < k1[0]:
            span = k1[0] - k0[0]
            u = 1.0 if span <= 0 else (t - k0[0]) / span
            ease = EASES[k1[2] if len(k1) > 2 else DEFAULT_EASE]
            return _lerp(k0[1], k1[1], ease(u))
    return v[-1][1]


def shake_offset(spec: dict | list | None, t: float) -> tuple[float, float, float]:
    """Тряска: dx, dy, поворот (°). Детерминированная — одинакова при каждом рендере.

    spec: {amp: px, freq: Гц, from: с, to: с, rot: °} или список таких.
    """
    if not spec:
        return 0.0, 0.0, 0.0
    dx = dy = dr = 0.0
    for s in spec if isinstance(spec, list) else [spec]:
        t0, t1 = s.get("from", 0.0), s.get("to", 1e9)
        if not t0 <= t < t1:
            continue
        # затухание к концу участка, чтобы тряска не обрывалась
        fade = min(1.0, (t1 - t) / 0.15) if t1 < 1e9 else 1.0
        f, amp = s.get("freq", 18.0), s.get("amp", 10.0) * fade
        w = 2 * math.pi * f * t
        dx += amp * (math.sin(w) * 0.6 + math.sin(w * 1.73 + 1.3) * 0.4)
        dy += amp * (math.sin(w * 1.31 + 2.1) * 0.6 + math.sin(w * 2.17 + 0.4) * 0.4)
        dr += s.get("rot", 0.0) * fade * math.sin(w * 0.91 + 0.7)
    return dx, dy, dr


# ── сцена ───────────────────────────────────────────────────────────────────────────────────────

class SceneError(ValueError):
    pass


@dataclass
class Scene:
    size: tuple[int, int]
    fps: int
    duration: float
    background: str
    layers: list[dict]
    base: Path = field(default_factory=Path.cwd)  # папка, от которой считаются пути картинок

    @property
    def frames(self) -> int:
        return max(1, round(self.duration * self.fps))


def _check_value(where: str, name: str, v) -> None:
    if not is_keys(name, v):
        return
    times = [k[0] for k in v]
    if times != sorted(times):
        raise SceneError(f"{where}.{name}: время ключей должно расти: {times}")
    for k in v:
        if len(k) > 2 and k[2] not in EASES:
            raise SceneError(f"{where}.{name}: сглаживание «{k[2]}» неизвестно; есть: {', '.join(EASES)}")
    for k in v:
        if _is_color(k[1]):
            try:
                parse_color(k[1])
            except ValueError as e:
                raise SceneError(f"{where}.{name}: {e}") from None


def _check_layers(layers, where: str, base: Path) -> None:
    if not isinstance(layers, list):
        raise SceneError(f"{where}: нужен список слоёв")
    for i, L in enumerate(layers):
        name = f"{where}[{i}]" + (f"({L['id']})" if isinstance(L, dict) and "id" in L else "")
        if not isinstance(L, dict) or L.get("type") not in TYPES:
            raise SceneError(f"{name}: type должен быть одним из {sorted(TYPES)}")
        allowed = COMMON | PROPS[L["type"]]
        extra = set(L) - allowed
        if extra:
            raise SceneError(f"{name}: неизвестные свойства {sorted(extra)}; у {L['type']} есть "
                             f"{sorted(allowed - {'id', 'type', 'note'})}")
        for k, v in L.items():
            _check_value(name, k, v)
            if k in ("fill", "stroke") and isinstance(v, str):
                try:
                    parse_color(v)
                except ValueError as e:
                    raise SceneError(f"{name}.{k}: {e}") from None
        if L["type"] in ("rect", "ellipse") and ("w" not in L or "h" not in L):
            raise SceneError(f"{name}: нужны w и h")
        if L["type"] == "polygon" and len(L.get("points", [])) < 3:
            raise SceneError(f"{name}: нужно не меньше 3 точек в points")
        if L["type"] == "text" and "text" not in L:
            raise SceneError(f"{name}: нет text")
        if L["type"] in ("image", "svg"):
            src = base / str(L.get("src", ""))
            if not src.is_file():
                raise SceneError(f"{name}: файл {src} не найден")
        if L["type"] == "text":
            _font(L.get("font", DEFAULT_FONT), name)
        if L["type"] == "group":
            _check_layers(L.get("children", []), f"{name}.children", base)


def load_scene(path: str | Path) -> Scene:
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return scene_from_dict(data, p.parent)


def scene_from_dict(data: dict, base: Path | None = None) -> Scene:
    base = base or Path.cwd()
    extra = set(data) - {"size", "fps", "duration", "background", "layers", "note"}
    if extra:
        raise SceneError(f"сцена: неизвестные поля {sorted(extra)}")
    size = data.get("size", [1080, 1920])
    if not (isinstance(size, list) and len(size) == 2 and all(isinstance(x, int) and x > 0 for x in size)):
        raise SceneError("size: нужно [ширина, высота] в пикселях")
    if size[0] % 2 or size[1] % 2:
        raise SceneError("size: ширина и высота должны быть чётными (H.264, yuv420p)")
    if "duration" not in data or not data["duration"] > 0:
        raise SceneError("duration: длительность сцены в секундах, > 0")
    bg = data.get("background", "#000000")
    try:
        parse_color(bg)
    except ValueError as e:
        raise SceneError(f"background: {e}") from None
    layers = data.get("layers", [])
    _check_layers(layers, "layers", base)
    return Scene(tuple(size), int(data.get("fps", 30)), float(data["duration"]), bg, layers, base)


# ── отрисовка ───────────────────────────────────────────────────────────────────────────────────

_FONT_CACHE: dict = {}


def _font_index() -> dict:
    import skia
    if "index" not in _FONT_CACHE:
        idx = {}
        for f in sorted(FONTS_DIR.glob("*.[ot]tf")):
            tf = skia.Typeface.MakeFromFile(str(f))
            if tf is None:
                continue
            idx[f.stem.lower()] = tf
            idx[f.stem.replace("-", " ").lower()] = tf
            idx.setdefault(tf.getFamilyName().lower(), tf)
        _FONT_CACHE["index"] = idx
    return _FONT_CACHE["index"]


def _font(name: str, where: str = "font"):
    tf = _font_index().get(str(name).lower())
    if tf is None:
        raise SceneError(f"{where}: шрифт «{name}» не найден в fonts/; есть: "
                         f"{sorted({k for k in _font_index() if ' ' in k})}")
    return tf


def _skcolor(v):
    import skia
    r, g, b, a = parse_color(v)
    return skia.Color4f(r, g, b, a)


def _paint(color, opacity: float = 1.0, stroke: float | None = None):
    import skia
    p = skia.Paint(AntiAlias=True)
    c = _skcolor(color) if not isinstance(color, tuple) else skia.Color4f(*color)
    p.setColor4f(skia.Color4f(c.fR, c.fG, c.fB, c.fA * opacity))
    if stroke:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    return p


_IMG_CACHE: dict = {}


def _image(path: Path):
    import skia
    key = (str(path), path.stat().st_mtime)
    if key not in _IMG_CACHE:
        _IMG_CACHE[key] = skia.Image.open(str(path))
    return _IMG_CACHE[key]


def _svg(path: Path):
    import skia
    key = ("svg", str(path), path.stat().st_mtime)
    if key not in _IMG_CACHE:
        _IMG_CACHE[key] = skia.SVGDOM.MakeFromStream(skia.Stream.MakeFromFile(str(path)))
    return _IMG_CACHE[key]


def _text_lines(L: dict, t: float):
    import skia
    text = str(value_at("text", L["text"], t))
    if L.get("uppercase"):
        text = text.upper()
    reveal = value_at("reveal", L.get("reveal", 1.0), t)
    if reveal < 1:  # печать по буквам
        text = text[: int(round(len(text) * max(0.0, reveal)))]
    font = skia.Font(_font(L.get("font", DEFAULT_FONT)), value_at("size", L.get("size", 72), t))
    font.setEdging(skia.Font.Edging.kAntiAlias)
    font.setSubpixel(True)
    lines = text.split("\n")
    widths = [font.measureText(s) for s in lines]
    return font, lines, widths


def layer_box(L: dict, t: float, scene: Scene) -> tuple[float, float]:
    """Размер слоя в его собственных координатах — для якоря (anchor)."""
    typ = L["type"]
    if typ in ("rect", "ellipse"):
        return value_at("w", L["w"], t), value_at("h", L["h"], t)
    if typ == "polygon":
        xs = [p[0] for p in L["points"]]
        ys = [p[1] for p in L["points"]]
        return max(xs), max(ys)
    if typ == "text":
        font, lines, widths = _text_lines(L, t)
        lh = font.getSize() * L.get("line_height", 1.15)
        return max(widths + [0]), lh * len(lines)
    if typ == "image":
        img = _image(scene.base / L["src"])
        return _fit(L, t, img.width(), img.height())
    if typ == "svg":
        dom = _svg(scene.base / L["src"])
        cs = dom.containerSize()
        return _fit(L, t, cs.width() or 100, cs.height() or 100)
    return 0.0, 0.0  # group: якорь — его точка (x, y)


def _fit(L: dict, t: float, iw: float, ih: float) -> tuple[float, float]:
    w, h = value_at("w", L.get("w"), t), value_at("h", L.get("h"), t)
    if w and h:
        return w, h
    if w:
        return w, ih * w / iw
    if h:
        return iw * h / ih, h
    return iw, ih


def _effect_filter(L: dict, t: float):
    import skia
    filters = []
    sh = value_at("shadow", L.get("shadow"), t)
    if sh:
        filters.append(skia.ImageFilters.DropShadow(
            sh.get("dx", 0), sh.get("dy", 8), sh.get("blur", 12) / 2, sh.get("blur", 12) / 2,
            _skcolor(sh.get("color", "#00000099")).toColor()))
    gl = L.get("glow")
    if gl:
        r = value_at("radius", gl.get("radius", 20), t)
        filters.append(skia.ImageFilters.DropShadow(
            0, 0, r / 2, r / 2, _skcolor(value_at("color", gl.get("color", "#FFFFFF"), t)).toColor()))
    if not filters:
        return None
    f = filters[0]
    for g in filters[1:]:
        f = skia.ImageFilters.Compose(g, f)
    return f


def _visible(L: dict, t: float) -> bool:
    return L.get("start", -1e9) <= t < L.get("end", 1e9)


def _matrix(L: dict, t: float, scene: Scene):
    """Матрица слоя (в координатах родителя) и его размер. None — слой сейчас не рисуется."""
    import skia
    scale = value_at("scale", L.get("scale", 1.0), t)
    sx, sy = (scale, scale) if isinstance(scale, (int, float)) else scale
    if abs(sx) < 1e-6 or abs(sy) < 1e-6:
        return None
    x, y = value_at("x", L.get("x", 0), t), value_at("y", L.get("y", 0), t)
    dx, dy, dr = shake_offset(L.get("shake"), t)
    w, h = layer_box(L, t, scene)
    ax, ay = value_at("anchor", L.get("anchor", [0.5, 0.5]), t)
    m = skia.Matrix.Translate(x + dx, y + dy)
    m.preRotate(value_at("rotation", L.get("rotation", 0.0), t) + dr)
    m.preScale(sx, sy)
    m.preTranslate(-ax * w, -ay * h)
    return m, w, h


def _margin(L: dict, t: float) -> float:
    """Насколько эффекты (тень, свечение, обводка) выходят за рамку слоя."""
    m = value_at("stroke_width", L.get("stroke_width", 0), t) * (2 if L["type"] == "text" else 1)
    sh = value_at("shadow", L.get("shadow"), t)
    if sh:
        m = max(m, sh.get("blur", 12) * 1.5 + max(abs(sh.get("dx", 0)), abs(sh.get("dy", 8))))
    gl = L.get("glow")
    if gl:
        m = max(m, value_at("radius", gl.get("radius", 20), t) * 1.5)
    return m


def _bounds(L: dict, t: float, scene: Scene, w: float, h: float):
    """Рамка того, что рисует слой, в его собственных координатах (после якоря)."""
    import skia
    if L["type"] != "group":
        return skia.Rect.MakeWH(w, h)
    r = skia.Rect.MakeEmpty()
    for c in L.get("children", []):
        if not _visible(c, t):
            continue
        mm = _matrix(c, t, scene)
        if mm is None:
            continue
        cb = mm[0].mapRect(_bounds(c, t, scene, mm[1], mm[2]))
        e = _margin(c, t)
        cb.outset(e, e)
        r.join(cb)
    return r


def draw_layer(canvas, L: dict, t: float, scene: Scene) -> None:
    import skia
    if not _visible(L, t):
        return
    opacity = value_at("opacity", L.get("opacity", 1.0), t)
    if opacity <= 0.001:
        return
    mm = _matrix(L, t, scene)
    if mm is None:
        return
    m, w, h = mm
    canvas.save()
    canvas.concat(m)

    filt = _effect_filter(L, t)
    layered = filt is not None or (opacity < 1 and L["type"] in ("group", "text", "image", "svg"))
    if layered:
        lp = skia.Paint(Alphaf=opacity)
        if filt is not None:
            lp.setImageFilter(filt)
        # рамка слоя: без неё размытие тени/свечения считается по всему кадру (в разы медленнее)
        b = _bounds(L, t, scene, w, h)
        e = _margin(L, t)
        b.outset(e, e)
        canvas.saveLayer(b, lp)
        op = 1.0
    else:
        op = opacity

    typ = L["type"]
    fill, stroke = value_at("fill", L.get("fill"), t), value_at("stroke", L.get("stroke"), t)
    sw = value_at("stroke_width", L.get("stroke_width", 0), t)
    if typ in ("rect", "ellipse", "polygon"):
        if typ == "rect":
            rad = value_at("radius", L.get("radius", 0), t)
            shape = lambda p: canvas.drawRoundRect(skia.Rect.MakeWH(w, h), rad, rad, p)  # noqa: E731
        elif typ == "ellipse":
            shape = lambda p: canvas.drawOval(skia.Rect.MakeWH(w, h), p)  # noqa: E731
        else:
            path = skia.Path()
            path.addPoly([skia.Point(*pt) for pt in L["points"]], True)
            shape = lambda p: canvas.drawPath(path, p)  # noqa: E731
        if fill:
            shape(_paint(fill, op))
        if stroke and sw:
            shape(_paint(stroke, op, sw))
    elif typ == "text":
        font, lines, widths = _text_lines(L, t)
        lh = font.getSize() * L.get("line_height", 1.15)
        align = L.get("align", "center")
        asc = -font.getMetrics().fAscent
        for i, (s, lw) in enumerate(zip(lines, widths)):
            ox = {"left": 0, "center": (w - lw) / 2, "right": w - lw}[align]
            by = i * lh + asc + (lh - font.getSize()) / 2
            blob = skia.TextBlob.MakeFromString(s, font) if s else None
            if blob is None:
                continue
            if stroke and sw:
                canvas.drawTextBlob(blob, ox, by, _paint(stroke, op, sw * 2))
            canvas.drawTextBlob(blob, ox, by, _paint(fill or "#FFFFFF", op))
    elif typ == "image":
        img = _image(scene.base / L["src"])
        canvas.drawImageRect(img, skia.Rect.MakeWH(w, h),
                             skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear),
                             skia.Paint(Alphaf=op, AntiAlias=True))
    elif typ == "svg":
        dom = _svg(scene.base / L["src"])
        cs = dom.containerSize()
        canvas.save()
        canvas.scale(w / (cs.width() or 100), h / (cs.height() or 100))
        dom.render(canvas)
        canvas.restore()
    elif typ == "group":
        for child in L.get("children", []):
            draw_layer(canvas, child, t, scene)

    if layered:
        canvas.restore()
    canvas.restore()


def render_frame(scene: Scene, t: float, scale: float = 1.0) -> np.ndarray:
    """Кадр в момент t → массив H×W×4 (RGBA, uint8). scale < 1 — уменьшенный кадр для просмотра."""
    import skia
    W, H = (max(2, round(scene.size[0] * scale)), max(2, round(scene.size[1] * scale)))
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    surface = skia.Surface(arr, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    with surface as canvas:
        canvas.clear(_skcolor(scene.background))
        canvas.scale(W / scene.size[0], H / scene.size[1])
        for L in scene.layers:
            draw_layer(canvas, L, t, scene)
    return arr


def render(scene: Scene, out: str | Path, log: str | Path | None = None, crf: int = 18) -> Path:
    """Вся сцена → .mp4 (H.264, yuv420p, без звука). Кадры идут в ffmpeg по трубе."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    W, H = scene.size
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
           "-r", str(scene.fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    logf = open(log, "w") if log else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=logf)
        try:
            for i in range(scene.frames):
                proc.stdin.write(render_frame(scene, i / scene.fps).tobytes())
        finally:
            proc.stdin.close()
            code = proc.wait()
    finally:
        if log:
            logf.close()
    if code:
        raise RuntimeError(f"ffmpeg завершился с кодом {code}" + (f", лог: {log}" if log else ""))
    return out


def sheet(scene: Scene, out: str | Path, times: list[float] | None = None, n: int = 12,
          cols: int = 6, width: int = 200) -> list[float]:
    """Сетка уменьшенных кадров (для проверки глазами). Возвращает моменты кадров."""
    from PIL import Image
    if not times:
        times = [round(scene.duration * (i + 0.5) / n, 2) for i in range(n)]
    scale = width / scene.size[0]
    tiles = [Image.fromarray(render_frame(scene, t, scale)).convert("RGB") for t in times]
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    img = Image.new("RGB", (tw * min(cols, len(tiles)), th * rows), "black")
    for i, tile in enumerate(tiles):
        img.paste(tile, ((i % cols) * tw, (i // cols) * th))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    img.save(out, quality=88)
    return times

"""Субтитры: слова из расшифровки → время в готовом ролике → группы по 1–N слов → ASS.

Время берётся из той же сетки кусков, по которой режет render, — поэтому субтитры
совпадают с речью до кадра. Исправления распознавания (--fix) не трогают расшифровку.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import yaml

from .plan import find_fillers, load_fillers
from .render import timeline
from .transcribe import load

STYLES = Path(__file__).resolve().parent.parent / "presets" / "subtitles.yaml"
SENTENCE_END = re.compile(r"[.?!…]+[»\"')]*$")
CLAUSE_END = re.compile(r"[,;:—]+[»\"')]*$")
STRIP = re.compile(r"[.,;:…«»\"()\[\]—–]")
GAP_BREAK = 0.5   # пауза в результате, после которой начинается новая группа
MIN_WORD_OVERLAP = 0.08  # с: слово в ролике, если от его звука осталось хотя бы столько (или 40 %)
HOLD = 0.25       # сколько держать группу после последнего слова, если дальше тишина


def load_style(name: str, path: str | Path = STYLES) -> dict:
    styles = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if name not in styles:
        raise ValueError(f"нет стиля «{name}»; есть {sorted(styles)}")
    return styles[name]


def default_style(width: int, height: int) -> str:
    return "reels" if height > width else "youtube"


def parse_fixes(items: list[str]) -> dict[str, dict[int, str]]:
    """['take1:5=Привет', 'take1:7-8=монтаж видео', 'take1:9='] → {тег: {индекс: текст}}.

    Для диапазона весь текст получает первое слово, остальные скрываются; пустой текст — скрыть.
    """
    out: dict[str, dict[int, str]] = {}
    for item in items:
        ref, text = item.split("=", 1)
        tag, ids = ref.rsplit(":", 1)
        a, _, b = ids.partition("-")
        rng = range(int(a), int(b or a) + 1)
        for k, i in enumerate(rng):
            out.setdefault(tag, {})[i] = text.strip() if k == 0 else ""
    return out


def output_words(plan: dict, fps: int, fixes: dict[str, dict[int, str]] | None = None,
                 transcripts: dict[str, dict] | None = None) -> list[dict]:
    """Слова, попавшие в ролик, со временем в ролике. «Э/эм» не показываются никогда."""
    fixes = fixes or {}
    if transcripts is None and "transcripts" not in plan:
        raise ValueError("в плане нет ссылок на расшифровки — пересоздайте его командой vedit plan")
    transcripts = transcripts or {tag: load(p) for tag, p in plan["transcripts"].items()}
    fillers = load_fillers()
    hidden = {tag: {i for f in find_fillers(t["words"], fillers) if f["kind"] == "always"
                    for i in f["ids"]} | set(plan.get("dropped", {}).get(tag, []))
              for tag, t in transcripts.items()}

    # Слово — к куску, с которым у него больше всего общего звука (а не по середине): Whisper растягивает
    # слово на паузу перед ним, refine вырезает эту паузу — середина слова попадает в вырезанное, а звук
    # слова остаётся в соседнем куске (живое видео: «чем», «первый», «лучше» пропадали из субтитров).
    tl = timeline(plan, fps)
    words = []
    for tag in {t for t, *_ in tl}:
        spans = [(s, s + d, pos) for t, s, d, pos in tl if t == tag]
        for w in transcripts[tag]["words"]:
            if w["i"] in hidden[tag]:
                continue
            best, ov = None, 0.0
            for s, e, pos in spans:
                o = min(w["end"], e) - max(w["start"], s)
                if o > ov:
                    best, ov = (s, e, pos), o
            if best is None or ov < min(MIN_WORD_OVERLAP, 0.4 * (w["end"] - w["start"])):
                continue
            s, e, pos = best
            text = fixes.get(tag, {}).get(w["i"], w["w"])
            if not text:
                continue
            words.append({
                "src": tag, "i": w["i"], "text": text,
                "start": round(pos + max(w["start"], s) - s, 3),
                "end": round(pos + min(w["end"], e) - s, 3),
            })
    words.sort(key=lambda w: w["start"])
    return words


def _clean(text: str, style: dict) -> str:
    text = text.replace("{", "").replace("}", "").replace("\\", "")
    if style.get("strip_punctuation"):
        text = STRIP.sub("", text)
    if style.get("uppercase"):
        text = text.upper()
    return text.strip()


def group_words(words: list[dict], style: dict) -> list[list[dict]]:
    groups: list[list[dict]] = []
    cur: list[dict] = []
    chars = 0
    for w in words:
        n = len(_clean(w["text"], style))
        if n == 0:
            continue
        if cur and (
            len(cur) >= style["max_words"]
            or chars + 1 + n > style["max_chars"]
            or w["start"] - cur[-1]["end"] > GAP_BREAK
            or SENTENCE_END.search(cur[-1]["text"])
            or (CLAUSE_END.search(cur[-1]["text"]) and len(cur) >= 2)
        ):
            groups.append(cur)
            cur, chars = [], 0
        cur.append(w)
        chars += n + (1 if chars else 0)
    if cur:
        groups.append(cur)
    return groups


def _color(hex_rgb: str, alpha: float = 0.0) -> str:
    """#RRGGBB → &HAABBGGRR (ASS)."""
    h = hex_rgb.lstrip("#")
    return f"&H{round(alpha * 255):02X}{h[4:6]}{h[2:4]}{h[0:2]}".upper()


def _ts(t: float) -> str:
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def dialogue_times(path: str | Path) -> list[tuple[float, float]]:
    """Когда на экране есть субтитры: (начало, конец) каждой строки Dialogue в .ass, секунды."""
    def sec(ts: str) -> float:
        h, m, x = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(x)
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("Dialogue:"):
            f = line.split(":", 1)[1].split(",")
            out.append((sec(f[1].strip()), sec(f[2].strip())))
    return out


def build_ass(groups: list[list[dict]], style: dict, width: int, height: int) -> str:
    k = width / style["ref_width"]
    box = bool(style.get("box"))
    back = _color(style["outline_color"], style.get("box_alpha", 0.0)) if box else "&H80000000"
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,{style['font']},{round(style['size'] * k)},{_color(style['color'])},{_color(style['color'])},{_color(style['outline_color'], style.get('box_alpha', 0.0) if box else 0.0)},{back},0,0,0,0,100,100,0,0,{3 if box else 1},{round(style['outline'] * k)},{round(style.get('shadow', 0) * k)},2,{round(width * style.get('margin_l', style['margin_h']))},{round(width * style.get('margin_r', style['margin_h']))},{round(height * style['margin_v'])},204

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    hl = _color(style["highlight"]) if style.get("highlight") else None
    pop = r"{\fscx85\fscy85\t(0,90,\fscx100\fscy100)}" if style.get("pop") else ""
    lines = []
    for gi, g in enumerate(groups):
        g_start = g[0]["start"]
        nxt = groups[gi + 1][0]["start"] if gi + 1 < len(groups) else None
        g_end = g[-1]["end"] + HOLD
        if nxt is not None:
            g_end = min(g_end, nxt)
        g_end = max(g_end, g[-1]["end"], g_start + 0.05)
        texts = [_clean(w["text"], style) for w in g]
        if not hl:
            lines.append((g_start, g_end, pop + " ".join(texts)))
            continue
        for wi in range(len(g)):
            start = g_start if wi == 0 else g[wi]["start"]
            end = g[wi + 1]["start"] if wi + 1 < len(g) else g_end
            if end - start < 0.01:
                continue
            body = " ".join(f"{{\\c{hl}}}{t}{{\\r}}" if j == wi else t for j, t in enumerate(texts))
            lines.append((start, end, (pop if wi == 0 else "") + body))
    events = "".join(f"Dialogue: 0,{_ts(a)},{_ts(b)},Main,,0,0,0,,{t}\n" for a, b, t in lines)
    return header + events


def preview(groups: list[list[dict]], style: dict) -> str:
    """Текст субтитров для вычитки: время, текст, ссылки на слова (для --fix)."""
    out = []
    for g in groups:
        refs = ",".join(f"{w['src']}:{w['i']}" for w in g)
        out.append(f"{g[0]['start']:6.2f}  {' '.join(_clean(w['text'], style) for w in g):<40} {refs}")
    return "\n".join(out)


CHAR_W = 0.62  # ширина знака Montserrat ExtraBold в кеглях (заглавные — шире)


def _margins(style: dict) -> tuple[float, float]:
    return style.get("margin_l", style["margin_h"]), style.get("margin_r", style["margin_h"])


def text_lines(style: dict, width: int) -> int:
    """Сколько строк займёт самая длинная группа (ширина знака Montserrat ExtraBold ≈ 0.62 кегля)."""
    k = width / style["ref_width"]
    ml, mr = _margins(style)
    room = width * (1 - ml - mr)
    return max(1, math.ceil(style["max_chars"] * CHAR_W * style["size"] * k / room))


def subs_rect(style: dict, width: int, height: int, chars: int | None = None) -> tuple[float, float, float, float]:
    """Где окажется самая длинная группа субтитров (x0, y0, x1, y1), px — для проверки зон."""
    from .compose import subs_box
    k = width / style["ref_width"]
    ml, mr = _margins(style)
    lines = text_lines(style, width)
    y0, y1 = subs_box(style, style["margin_v"], width, height, lines)
    room_x0, room_x1 = width * ml, width * (1 - mr)
    text_w = min(room_x1 - room_x0, (chars or style["max_chars"]) * CHAR_W * style["size"] * k)
    mid = (room_x0 + room_x1) / 2
    return mid - text_w / 2, y0, mid + text_w / 2, y1


def platform_style(platform: dict, style_name: str | None = None) -> tuple[str, dict]:
    """Стиль субтитров под платформу: её стиль по умолчанию и поля по её безопасным зонам."""
    from .platforms import subs_overrides
    name = style_name or platform["subs_style"]
    return name, {**load_style(name), **subs_overrides(platform)}


def resolve_style(style_name: str | None, width: int, height: int, layout: str | None = None,
                  platform: dict | None = None, highlight: bool | None = None) -> dict:
    """Итоговый стиль: стиль (или стиль платформы с её зонами) → подсветка → полоса раскладки."""
    if platform is not None:
        _, style = platform_style(platform, style_name)
    else:
        style = dict(load_style(style_name or default_style(width, height)))
    if highlight is False:
        style["highlight"] = None
    if layout:
        # раскладка «экран + камера»: субтитры — в свободную полосу между панелями
        from .compose import build_panels, load_format, subs_margin
        _, lay = build_panels(layout, width, height, load_format())
        if lay["subs_band"]:
            style["margin_v"] = subs_margin(style, lay["subs_band"], width, height,
                                            text_lines(style, width))
    return style


def make_subs(plan: dict, out: str | Path, style_name: str | None, width: int, height: int,
              fps: int, fixes: dict[str, dict[int, str]] | None = None,
              layout: str | None = None, platform: dict | None = None,
              highlight: bool | None = None) -> tuple[str, list]:
    style = resolve_style(style_name, width, height, layout, platform, highlight)
    groups = group_words(output_words(plan, fps, fixes), style)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(build_ass(groups, style, width, height), encoding="utf-8")
    return preview(groups, style), groups

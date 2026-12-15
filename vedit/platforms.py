"""Пресеты платформ (presets/platforms.yaml): размер, лимиты длительности, безопасные зоны, кодек.

Здесь только чтение пресетов и геометрия зон — без ffmpeg, легко тестировать.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

PRESETS = Path(__file__).resolve().parent.parent / "presets" / "platforms.yaml"
ALIASES = {"instagram": "reels", "yt": "youtube", "youtube_shorts": "shorts", "vk": "vk_clips",
           "vkclips": "vk_clips", "vk-clips": "vk_clips", "tt": "tiktok"}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_all(path: str | Path = PRESETS) -> dict[str, dict]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    defaults = data.pop("defaults", {})
    return {name: {"name": name, **_merge(defaults, p)} for name, p in data.items()}


def names(path: str | Path = PRESETS) -> list[str]:
    return list(load_all(path))


def get(name: str, path: str | Path = PRESETS) -> dict:
    allp = load_all(path)
    key = ALIASES.get(name.strip().lower(), name.strip().lower())
    if key not in allp:
        raise ValueError(f"нет платформы «{name}»; есть {', '.join(allp)}")
    return allp[key]


def parse_list(spec: str | list[str] | None, path: str | Path = PRESETS) -> list[dict]:
    """'reels,tiktok youtube' или ['reels', 'tiktok'] → пресеты по порядку, без повторов."""
    if not spec:
        return []
    items = spec if isinstance(spec, list) else [spec]
    out, seen = [], set()
    for item in items:
        for part in item.replace(" ", ",").split(","):
            if part.strip():
                p = get(part, path)
                if p["name"] not in seen:
                    seen.add(p["name"])
                    out.append(p)
    return out


def vertical(p: dict) -> bool:
    return p["height"] > p["width"]


# ---------- субтитры и зоны ----------

def subs_overrides(p: dict) -> dict:
    """Поля стиля субтитров под зоны платформы: низ текста над нижней зоной, поля — по боковым зонам."""
    safe = p["safe"]
    return {"margin_v": round(safe["bottom"] + p.get("subs_gap", 0.02), 4),
            "margin_l": max(safe["left"], 0.04), "margin_r": max(safe["right"], 0.04)}


def zone_rects(p: dict, W: int | None = None, H: int | None = None) -> dict[str, tuple[float, float, float, float]]:
    """Опасные зоны в пикселях (x0, y0, x1, y1): top, bottom, left, right."""
    W, H = W or p["width"], H or p["height"]
    s = p["safe"]
    return {"top": (0, 0, W, s["top"] * H), "bottom": (0, H * (1 - s["bottom"]), W, H),
            "left": (0, 0, s["left"] * W, H), "right": (W * (1 - s["right"]), 0, W, H)}


def overlap(a: tuple, b: tuple) -> float:
    """Доля площади a, попавшая в b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
    return max(0.0, w) * max(0.0, h) / area


def zones_hit(box: tuple, p: dict, W: int | None = None, H: int | None = None,
              min_share: float = 0.05) -> list[str]:
    """В какие опасные зоны заходит прямоугольник (больше min_share его площади)."""
    return [k for k, z in zone_rects(p, W, H).items() if overlap(box, z) > min_share]


def duration_verdict(dur: float, p: dict, target: float | None = None) -> dict:
    """Длительность против выбранной (target) и лимита платформы."""
    out: dict = {"duration": round(dur, 2), "limit": p.get("limit"), "sweet": p.get("sweet")}
    notes = []
    if p.get("limit") and dur > p["limit"]:
        notes.append(f"длиннее лимита {p['title']} ({p['limit']} с) на {dur - p['limit']:.1f} с")
    sweet = p.get("sweet")
    if sweet and not sweet[0] <= dur <= sweet[1]:
        notes.append(f"вне рекомендуемых {sweet[0]}–{sweet[1]} с")
    if target:
        diff = (dur - target) / target
        out["target"] = target
        out["vs_target_pct"] = round(diff * 100, 1)
        if abs(diff) > 0.10:
            notes.append(f"{'длиннее' if diff > 0 else 'короче'} выбранных {target:g} с на {abs(diff) * 100:.0f} %")
    out["ok"] = not notes
    if notes:
        out["notes"] = notes
    return out

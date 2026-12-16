"""Свет и цвет: анализ кадров и коррекция одной 3D-таблицей (LUT) на весь исходник.

Как устроено:
1. **Анализ.** 10–20 кадров равномерно по ролику (или по кускам из плана), уменьшенных до 320 px.
   По каждому — яркость (средняя, тени/света по гистограмме), пересвет/провалы, экспозиция
   (логарифмическое среднее яркости против «средне-серого» 0.18 — в ступенях) и цветовой сдвиг
   (баланс по почти нейтральным пикселям, найденным после грубой оценки «серым миром»).
   Итог по ролику — медиана по кадрам: одна коррекция на весь исходник, без мерцания.
2. **Коррекция** считается для всех исходников вместе: каждый приводится к общей цели, поэтому
   склейки не прыгают по цвету. Цель — не «идеально нейтрально», а остаток среднего сдвига:
   баланс белого исправляется на ~65 %, экспозиция на ~80 % — атмосфера остаётся.
3. **Таблица.** Коррекция и стиль (presets/look.yaml) сводятся в одну 3D-таблицу .cube (33³),
   которую ffmpeg применяет фильтром lut3d. Таблицу считает Python по формулам ниже — так нет
   чужих LUT с неясной лицензией, стили — читаемые числа в YAML, а коррекция и стиль
   применяются за один проход без двойного округления.
   Защита светов — это «маска по яркости» внутри таблицы: подъём экспозиции идёт через кривую
   с плечом (белое остаётся белым, светлые детали не сливаются), а баланс белого плавно
   ослабевает к светам — яркий экран в кадре не окрашивается и не выжигается.
"""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .media import probe

PRESETS = Path(__file__).resolve().parent.parent / "presets" / "look.yaml"
FONT = Path(__file__).resolve().parent.parent / "fonts" / "Montserrat-ExtraBold.ttf"
GAMMA = 2.2
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)
THUMB = 320           # ширина кадра для анализа
LUT_SIZE = 33
CLIP_LEVEL = 0.98     # яркость ≥ — пересвет
CRUSH_LEVEL = 0.02    # яркость ≤ — провал


def load_presets(path: str | Path = PRESETS) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def style_names(path: str | Path = PRESETS) -> list[str]:
    return list(load_presets(path)["styles"])


# ---------- кадры ----------

def frame_times(duration: float, n: int, ranges: list[tuple[float, float]] | None = None) -> list[float]:
    """n моментов равномерно по ролику или по суммарной длине кусков (без самых краёв)."""
    ranges = ranges or [(0.0, duration)]
    ranges = [(a, b) for a, b in ranges if b - a > 0.05]
    total = sum(b - a for a, b in ranges)
    if total <= 0:
        return [0.0]
    out = []
    for k in range(n):
        pos = total * (k + 0.5) / n
        for a, b in ranges:
            if pos <= b - a:
                out.append(round(a + pos, 3))
                break
            pos -= b - a
    return out


def grab_frames(path: str | Path, times: list[float], width: int = THUMB,
                vf: str | None = None, cwd: str | None = None, pre: str | None = None,
                exact: bool = False) -> list[np.ndarray]:
    """Кадры как RGB float32 0…1 (H×W×3). vf — доп. фильтры (например lut3d) для предпросмотра.

    width=0 — без уменьшения; pre — фильтр до уменьшения (например crop).
    exact — точно в момент t (для предпросмотра), иначе ближайший ключевой кадр (для статистики, быстро).
    """
    info = probe(path)
    if width:
        height = max(2, round(width * info.height / info.width / 2) * 2)
        chain = f"scale={width}:{height}:flags=area"
    else:  # без уменьшения: размер после crop=min(iw,640):min(ih,360)
        width, height = min(info.width, 640), min(info.height, 360)
        chain = "null"
    chain = (f"{pre}," if pre else "") + chain + (f",{vf}" if vf else "") + ",format=rgb24"

    size = width * height * 3

    def one(t: float) -> np.ndarray:
        # Только ключевые кадры (первый после t): для статистики точный момент не нужен, а точный
        # поиск декодирует всё от ключевого кадра — до нескольких секунд видео на каждый кадр.
        # После последнего ключевого кадра ffmpeg ничего не отдаёт — отступаем назад.
        t = min(max(t, 0.0), max(info.duration - 0.05, 0.0))
        for at in (t, t - 3, t - 10, 0.0):
            keys = [] if exact else ["-skip_frame", "nokey"]
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", *keys, "-ss", f"{max(at, 0):.3f}",
                 "-i", str(path), "-frames:v", "1", "-an", "-vf", chain,
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                check=True, capture_output=True, cwd=cwd).stdout
            if len(raw) >= size:
                break
        else:
            raise RuntimeError(f"{path}: не удалось достать кадр около {t:.1f} с")
        return np.frombuffer(raw[:size], np.uint8).reshape(height, width, 3).astype(np.float32) / 255.0

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, times))


# ---------- статистика кадра ----------

def _luma(img: np.ndarray) -> np.ndarray:
    return img @ LUMA


def color_cast(img: np.ndarray) -> tuple[float, float, float]:
    """Цветовой сдвиг в ступенях: (тёплый+/холодный− = log2 R/B, зелёный+/пурпурный−, доля опорных пикселей).

    Опора — светлые почти нейтральные участки (стены, бумага, белая посуда): они отражают свет,
    а не свой цвет. Оценка уточняется дважды: после поправки нейтральными должны остаться они же.
    Нет таких участков — «серый мир» по средним тонам, но с половинным доверием: он путает
    цвет предметов (коричневый стол, зелёная стена) с цветом света.
    """
    y = _luma(img).reshape(-1)
    enc = img.reshape(-1, 3).astype(np.float64)
    lin = enc ** GAMMA
    mid = (y > 0.08) & (y < 0.92)
    if mid.mean() < 0.02:
        return 0.0, 0.0, 0.0

    def sat(x: np.ndarray) -> np.ndarray:
        mx, mn = x.max(axis=1), x.min(axis=1)
        return (mx - mn) / (mx + 1e-6)

    lit = mid & (y > 0.15)
    s0 = sat(enc)
    ref = lit & (s0 < 0.4)
    grey_world = ref.mean() < 0.01
    if grey_world:
        ref = mid
    else:  # из кандидатов — наименее насыщенная половина: стены и бумага, а не бежевые предметы
        ref = ref & (s0 <= np.median(s0[ref]))
    for _ in range(2):
        mean = np.exp(np.median(np.log(lin[ref] + 1e-4), axis=0))
        bal = (lin * (mean[1] / mean)) ** (1 / GAMMA)
        neutral = lit & (sat(bal) < 0.15)
        if neutral.mean() < 0.01:
            break
        ref, grey_world = neutral, False
    # медиана, а не среднее: примесь «почти нейтральных» предметов (кожа, пол) не тянет оценку
    r, g, b = (lin[ref] + 1e-4).T
    cast = float(np.median(np.log2(r / b)))
    tint = float(np.median(np.log2(g / np.sqrt(r * b))))
    trust = 0.5 if grey_world else 1.0
    return cast * trust, tint * trust, float(ref.mean())


def screen_score(img: np.ndarray) -> float:
    """Доля «идеально ровных» пикселей среди средних тонов (кадр в исходном разрешении).

    У камеры их почти нет — шум матрицы; у записи экрана — почти все (ровные заливки).
    Если средних тонов почти нет (белый документ на весь экран) — смотрим на всё кроме чёрного.
    """
    q = np.round(_luma(img) * 255)
    flat = (np.diff(q, axis=1)[:-1, :] == 0) & (np.diff(q, axis=0)[:, :-1] == 0)
    q = q[:-1, :-1]
    inner = (q > 6) & (q < 249)
    if inner.mean() < 0.05:
        inner = q > 6
        if inner.mean() < 0.05:
            return 0.0
    return float((flat & inner).sum() / inner.sum())


def color_count(img: np.ndarray) -> int:
    """Число разных цветов: у интерфейса — сотни-тысячи, у камеры — десятки тысяч."""
    q = np.round(img * 255).astype(np.int32)
    return int(np.unique(q[..., 0] * 65536 + q[..., 1] * 256 + q[..., 2]).size)


def trim_borders(img: np.ndarray, level: float = 0.04) -> np.ndarray:
    """Срезает чёрные поля (9:16 из горизонтального кадра) — иначе они считаются «провалами»."""
    y = _luma(img)
    rows = np.where(np.percentile(y, 99, axis=1) > level)[0]
    cols = np.where(np.percentile(y, 99, axis=0) > level)[0]
    if len(rows) < img.shape[0] * 0.1 or len(cols) < img.shape[1] * 0.1:
        return img  # кадр почти весь тёмный — это не поля, а ночь
    return img[rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def frame_stats(img: np.ndarray, target_key: float = 0.18) -> dict:
    img = trim_borders(img)
    y = _luma(img)
    ylin = np.clip(y, 0, 1) ** GAMMA
    key = float(np.exp(np.mean(np.log(np.maximum(ylin, 0.01)))))  # глубокие тени не тянут вниз
    cast, tint, ref = color_cast(img)
    return {
        "mean": float(y.mean()),
        "shadows": float(np.percentile(y, 5)),
        "highlights": float(np.percentile(y, 95)),
        "clipped_pct": float((y >= CLIP_LEVEL).mean() * 100),
        "crushed_pct": float((y <= CRUSH_LEVEL).mean() * 100),
        "bright_pct": float((y >= 0.85).mean() * 100),
        "ev": float(np.log2(key / target_key)),
        "cast": cast,
        "tint": tint,
        "wb_ref_pct": ref * 100,
    }


def summarize(frames: list[dict], cfg: dict | None = None) -> dict:
    """Медианы по кадрам + признаки + короткий вывод."""
    cfg = cfg or load_presets()["analysis"]
    keys = ["mean", "shadows", "highlights", "clipped_pct", "crushed_pct", "bright_pct",
            "ev", "cast", "tint"]
    s = {k: round(float(np.median([f[k] for f in frames])), 3) for k in keys}
    evs = [f["ev"] for f in frames]
    s["ev_spread"] = round(float(np.max(evs) - np.min(evs)), 2)
    s["screen_recording"] = False  # уточняет analyze() по кадрам без уменьшения
    s["night"] = (s["ev"] <= cfg.get("night_ev", -2.0)
                  and s["crushed_pct"] >= cfg.get("night_crushed_pct", 20))
    s["bright_object"] = (s["ev"] <= cfg["bright_object_ev"]
                          and s["bright_pct"] >= cfg["bright_object_pct"])
    s["verdict"] = describe(s)
    return s


def describe(s: dict) -> str:
    parts = []
    if s.get("screen_recording"):
        parts.append("похоже на запись экрана — цвет не трогаем")
    elif s.get("night"):
        parts.append("ночная сцена — экспозицию и баланс не трогаем, только стиль")
    ev = s["ev"]
    if abs(ev) < 0.25:
        parts.append("экспозиция в норме")
    else:
        parts.append(f"{'темно' if ev < 0 else 'светло'} на {abs(ev):.1f} ступени")
    cast, tint = s["cast"], s["tint"]
    if abs(cast) < 0.1:
        wb = "баланс белого нейтральный"
    else:
        wb = ("сильный " if abs(cast) > 0.4 else "") + ("тёплый" if cast > 0 else "холодный") + " сдвиг"
    if abs(tint) >= 0.1:
        wb += (", " if wb else "") + ("зеленит" if tint > 0 else "уходит в пурпур")
    parts.append(wb)
    if s["clipped_pct"] >= 0.5:
        parts.append(f"пересвет {s['clipped_pct']:.0f}%")
    if s["crushed_pct"] >= 2:
        parts.append(f"провалы в тенях {s['crushed_pct']:.0f}%")
    if s.get("bright_object"):
        parts.append("яркий объект (экран/окно) в тёмном кадре — света защищены")
    if s.get("ev_spread", 0) > 1.5:
        parts.append(f"свет сильно меняется по ролику ({s['ev_spread']:.1f} ст.)")
    return ", ".join(parts)


def analyze(path: str | Path, n: int = 15, ranges: list[tuple[float, float]] | None = None,
            presets: dict | None = None) -> dict:
    presets = presets or load_presets()
    cfg = presets["analysis"]
    info = probe(path)
    times = frame_times(info.duration, n, ranges)
    frames = [frame_stats(img, cfg["target_key"]) for img in grab_frames(path, times)]
    # признак записи экрана — по кускам кадра без уменьшения (уменьшение сглаживает шум камеры)
    crop = "crop=min(iw\\,640):min(ih\\,360)"
    crops = grab_frames(path, times[1::max(1, len(times) // 3)][:3], width=0, vf=None, pre=crop)
    flat = float(np.median([screen_score(c) for c in crops]))
    colors = int(np.median([color_count(c) for c in crops]))
    s = summarize(frames, cfg)
    s["screen_recording"] = flat >= cfg["screen_flat"] and colors <= cfg["screen_colors"]
    s["bright_object"] = s["bright_object"] and not s["screen_recording"]
    s["night"] = s["night"] and not s["screen_recording"]
    s["verdict"] = describe(s)
    s["frames"] = len(frames)
    s["per_frame"] = [{"t": t, "ev": round(f["ev"], 2), "cast": round(f["cast"], 2),
                       "clipped_pct": round(f["clipped_pct"], 1)} for t, f in zip(times, frames)]
    return s


# ---------- коррекция ----------

def plan_corrections(stats: dict[str, dict], weights: dict[str, float] | None = None,
                     cfg: dict | None = None, wb: float | None = None) -> dict[str, dict]:
    """Поправки для каждого исходника. Все приводятся к одной цели — склейки не прыгают.

    Цель = (1 − сила) × средний сдвиг по исходникам (взвешенно по длительности).
    Для одного исходника это просто «исправить на силу%», для нескольких — ещё и выравнивание.
    Записи экрана не трогаются и в среднее не входят. Ночные сцены (салют, огни) в среднее
    не входят и получают нулевую поправку: темнота и цвет огней задуманы, стиль применяется. wb — сила поправки баланса белого
    вместо пресета (0 — баланс не трогать, только выравнивание экспозиции).
    """
    cfg = cfg or load_presets()["correction"]
    wb_strength = cfg["wb_strength"] if wb is None else wb
    active = {k: v for k, v in stats.items()
              if not v.get("screen_recording") and not v.get("night")}
    out = {k: {"ev": 0.0, "cast": 0.0, "tint": 0.0, "protect": False,
               "skip": "screen" if v.get("screen_recording") else None}
           for k, v in stats.items() if k not in active}
    if not active:
        return out
    w = {k: (weights or {}).get(k, 1.0) or 1.0 for k in active}
    tot = sum(w.values())

    def target(field: str, strength: float) -> float:
        return (1 - strength) * sum(active[k][field] * w[k] for k in active) / tot

    t_ev = target("ev", cfg["exposure_strength"])
    t_cast = target("cast", wb_strength)
    t_tint = target("tint", wb_strength)
    evs = [s["ev"] for s in active.values()]
    close = max(evs) - min(evs) < cfg["deadband_ev"]  # исходники и так близки — мелочь не трогаем
    for k, s in active.items():
        ev = t_ev - s["ev"]
        if close and abs(ev) < cfg["deadband_ev"]:
            ev = 0.0
        protect = bool(s.get("bright_object"))
        lift_max = cfg["bright_object_max_lift"] if protect else cfg["max_lift_ev"]
        ev = min(max(ev, -cfg["max_cut_ev"]), lift_max)
        lim = cfg["max_wb"] if wb_strength else 0.0
        cast = min(max(t_cast - s["cast"], -lim), lim)
        tint = min(max(t_tint - s["tint"], -lim), lim)
        cast = 0.0 if abs(cast) < 0.03 else cast
        tint = 0.0 if abs(tint) < 0.03 else tint
        out[k] = {"ev": round(ev, 2), "cast": round(cast, 3), "tint": round(tint, 3),
                  "protect": protect, "skip": None}
    return out


def _smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _wb_gains(cast: float, tint: float) -> np.ndarray:
    """Множители R, G, B (в линейном свете), сдвигающие log2 R/B на cast и зелень на tint,
    при неизменной яркости."""
    lr, lg, lb = cast / 2, tint, -cast / 2
    g = np.array([2 ** lr, 2 ** lg, 2 ** lb])
    return g / float(g @ LUMA)


def exposure_curve(x: np.ndarray, ev: float, end_slope: float = 0.8) -> np.ndarray:
    """Тоновая кривая в «гамма»-значениях 0…1: 0→0 и 1→1 всегда (света не выжигаются).

    Подъём: в тенях и средних тонах — умножение (как экспозиция), в светах — плавное плечо
    (кубический Эрмит, монотонный) до белого с наклоном end_slope: детали в светлом
    (текст на экране) не сливаются. Спуск: степенная кривая — белое остаётся белым.
    """
    x = np.clip(x, 0, 1)
    if abs(ev) < 1e-3:
        return x
    g = 2 ** (ev / GAMMA)
    if ev < 0:
        gamma = 1 + np.log(g) / np.log(0.45)  # средне-серый 0.45 темнеет как при −ev ступеней
        return x ** gamma
    yk = 0.75
    while True:
        xk = yk / g
        delta = (1 - yk) / (1 - xk)
        if (g / delta) ** 2 + (end_slope / delta) ** 2 <= 9 or yk < 0.3:
            break
        yk -= 0.02
    out = x * g
    hi = x > xk
    t = (x[hi] - xk) / (1 - xk)
    h = 1 - xk
    m0, m1 = g * h, end_slope * h
    out[hi] = ((2 * t ** 3 - 3 * t ** 2 + 1) * yk + (t ** 3 - 2 * t ** 2 + t) * m0
               + (-2 * t ** 3 + 3 * t ** 2) * 1.0 + (t ** 3 - t ** 2) * m1)
    return np.clip(out, 0, 1)


def _contrast(x: np.ndarray, c: float) -> np.ndarray:
    """S-кривая вокруг середины, концы на месте. c>0 — контрастнее, c<0 — мягче."""
    if not c:
        return x
    s = 0.5 - 0.5 * np.cos(np.pi * x)
    return np.clip(x + c * (s - x), 0, 1)


def apply_look(rgb: np.ndarray, corr: dict, style: dict, cfg: dict) -> np.ndarray:
    """Вся цветокоррекция для массива RGB (…×3, 0…1): то, что попадёт в LUT."""
    x = np.clip(rgb.astype(np.float64), 0, 1)
    y = x @ LUMA
    # 1. баланс белого — в линейном свете, плавно ослабевая к светам (маска по яркости)
    lo, hi = cfg["highlight_protect"]
    if corr.get("cast") or corr.get("tint"):
        w = 1 - _smoothstep(lo, hi, y)[..., None]
        gains = _wb_gains(corr.get("cast", 0), corr.get("tint", 0))
        x = np.clip((x ** GAMMA) * gains ** w, 0, 1) ** (1 / GAMMA)
    # 2. экспозиция — тоновая кривая с плечом
    end = cfg["protect_end_slope"] if corr.get("protect") else cfg["end_slope"]
    x = exposure_curve(x, corr.get("ev", 0.0), end)
    # 3. стиль
    if style.get("temperature") or style.get("tint"):
        gains = _wb_gains(style.get("temperature", 0), style.get("tint", 0))
        x = np.clip((x ** GAMMA) * gains, 0, 1) ** (1 / GAMMA)
    x = _contrast(x, style.get("contrast", 0))
    bp = style.get("black_point", 0)
    if bp:
        x = np.clip((x - bp) / (1 - bp), 0, 1)
    sat = style.get("saturation", 1.0)
    if sat != 1.0:
        yy = (x @ LUMA)[..., None]
        x = np.clip(yy + sat * (x - yy), 0, 1)
    lift, roll = style.get("black_lift", 0), style.get("highlight_rolloff", 0)
    if lift or roll:
        x = lift + (1 - lift - roll) * x
    return np.clip(x, 0, 1)


def build_lut(corr: dict, style: dict, cfg: dict, size: int = LUT_SIZE) -> np.ndarray:
    v = np.linspace(0, 1, size)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")  # в .cube быстрее всего меняется R
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    return apply_look(grid, corr, style, cfg)


def write_cube(path: str | Path, lut: np.ndarray, size: int = LUT_SIZE, title: str = "vedit") -> Path:
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{a:.6f} {b:.6f} {c:.6f}" for a, b, c in lut]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")
    return Path(path)


def lut_filter(cube: str | Path, mask: dict | None = None, width: int = 1080) -> str:
    """Фильтр ffmpeg: таблица; с mask — ещё и пространственная защита ярких областей.

    Маска по яркости: яркость кадра размывается (окрестность ~sigma% ширины), и там, где
    окрестность яркая (экран планшета, окно), берётся исходный кадр, а не исправленный.
    Так серый текст на белом экране не «выцветает» от подъёма, хотя такой же серый на стене
    поднимается. Таблица сама по себе так не умеет: она видит только цвет пикселя.
    """
    lut = f"lut3d=file={cube}:interp=tetrahedral"
    if not mask:
        return lut
    # маска размытая — считаем её в ¼ разрешения и растягиваем обратно (в разы быстрее)
    sigma = max(1.0, width * mask["sigma_pct"] / 100 / 4)
    lo, hi = (round(v * 255) for v in mask["range"])
    ramp = f"clip((val-{lo})*255/{hi - lo}\\,0\\,255)"
    y = "0.2126:0.7152:0.0722:0"
    return (f"format=gbrp,split=3[lk_a][lk_o][lk_m];[lk_a]{lut}[lk_c];"
            f"[lk_m]scale=iw/4:ih/4:flags=area,colorchannelmixer={y}:{y}:{y},gblur=sigma={sigma:.1f},"
            f"lutrgb=r='{ramp}':g='{ramp}':b='{ramp}',gblur=sigma={sigma / 2:.1f}[lk_s];"
            f"[lk_s][lk_o]scale2ref=flags=bilinear[lk_k][lk_o2];"
            f"[lk_c][lk_o2][lk_k]maskedmerge")


def resolve_style(look: str, presets: dict | None = None) -> tuple[str | None, dict]:
    """--look → (имя стиля или None, параметры стиля). auto = natural; off → (None, {})."""
    presets = presets or load_presets()
    if look == "off":
        return None, {}
    name = presets["default_style"] if look == "auto" else look
    if name not in presets["styles"]:
        raise ValueError(f"--look: auto | off | {' | '.join(presets['styles'])}, а не «{look}»")
    return name, presets["styles"][name] or {}


def prepare_luts(sources: dict[str, str], look: str, out_dir: str | Path,
                 ranges: dict[str, list[tuple[float, float]]] | None = None,
                 n: int = 15, presets: dict | None = None,
                 width: int = 1080, wb: float | None = None,
                 widths: dict[str, int] | None = None) -> tuple[dict[str, str], dict]:
    """Анализ исходников и таблицы для них. Возвращает ({тег: фильтр ffmpeg}, отчёт).

    width — ширина кадра, к которому применяется фильтр (от неё — размер маски экрана);
    widths — своя для каждого исходника (кадрирование: цвет по кадру исходника целиком).
    """
    presets = presets or load_presets()
    name, style = resolve_style(look, presets)
    if name is None:
        return {}, {"look": "off"}
    ranges = ranges or {}
    stats = {tag: analyze(p, n, ranges.get(tag), presets) for tag, p in sources.items()}
    weights = {tag: sum(b - a for a, b in ranges.get(tag, [])) or 1.0 for tag in sources}
    corr = plan_corrections(stats, weights, presets["correction"], wb)
    luts = {}
    for tag in sources:
        if corr[tag]["skip"]:
            continue
        c = corr[tag]
        if not (c["ev"] or c["cast"] or c["tint"] or style):
            c["skip"] = "nothing to fix"  # нечего править — фильтр не ставим, рендер не дольше
            continue
        cube = write_cube(Path(out_dir) / f"look_{len(luts):02d}.cube",
                          build_lut(corr[tag], style, presets["correction"]), title=f"{tag} {name}")
        mask = presets["correction"]["screen_mask"] if corr[tag]["protect"] else None
        luts[tag] = lut_filter(cube, mask, (widths or {}).get(tag, width))
    report = {"look": name, "sources": {
        tag: {"before": stats[tag]["verdict"], "ev": stats[tag]["ev"], "cast": stats[tag]["cast"],
              "clipped_pct": stats[tag]["clipped_pct"], "correction": corr[tag]}
        for tag in sources}}
    return luts, report


# ---------- предпросмотр ----------

def preview(path: str | Path, out: str | Path, styles: list[str], n_frames: int = 3,
            presets: dict | None = None, width: int = 400, wb: float | None = None) -> Path:
    """Сетка кадров: строка «до», затем по строке на стиль (с автокоррекцией). PNG."""
    import tempfile
    presets = presets or load_presets()
    info = probe(path)
    times = frame_times(info.duration, n_frames)
    stats = {"src": analyze(path, presets=presets)}
    corr = plan_corrections(stats, cfg=presets["correction"], wb=wb)["src"]
    rows = []

    def label(text: str) -> str:
        return (f"drawtext=fontfile={FONT}:text='{text}':x=10:y=10:fontsize=22:fontcolor=white"
                f":box=1:boxcolor=black@0.6:boxborderw=6")

    with tempfile.TemporaryDirectory(prefix="vedit_look_") as tmp:
        rows.append(grab_frames(path, times, width, label("before"), exact=True))
        for s in styles:
            name, style = resolve_style(s, presets)
            if name is None:
                continue
            c = {"ev": 0, "cast": 0, "tint": 0} if corr["skip"] else corr
            cube = write_cube(Path(tmp) / f"{name}.cube", build_lut(c, style, presets["correction"]))
            mask = presets["correction"]["screen_mask"] if c.get("protect") else None
            rows.append(grab_frames(path, times, width,
                                    f"{lut_filter(cube, mask, width)},{label(name)}", exact=True))
    pad = 4
    h, w = rows[0][0].shape[:2]
    grid = np.ones(((h + pad) * len(rows) - pad, (w + pad) * n_frames - pad, 3), np.float32)
    for i, row in enumerate(rows):
        for j, img in enumerate(row):
            grid[i * (h + pad): i * (h + pad) + h, j * (w + pad): j * (w + pad) + w] = img
    data = (grid * 255).round().astype(np.uint8)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{grid.shape[1]}x{grid.shape[0]}", "-i", "-", "-frames:v", "1", str(out)],
                   input=data.tobytes(), check=True)
    return Path(out)

"""Траектории окна кадрирования: за лицом и за областью изменений на экране. Чистая математика.

Окно («вид») — прямоугольник в исходнике с пропорциями панели результата (9:16 на весь кадр,
круг 1:1 в «картинке в картинке», полоса в split). Размер окна задаёт зум: z = 1 — самое большое
окно, целиком внутри исходника (для 16:9 → 9:16 — на всю высоту); z < 1 — окно шире исходника
(весь экран с полями), z > 1 — наезд.

За кем идёт окно — «объект»: для лица это (x центра, высота глаз, верх головы), для экрана —
(x, y центра области изменений, log зума). Траектория строится так:
1. цели по кадрам анализа (5 раз в секунду), медиана по трём соседним — без выбросов детектора;
2. пропало лицо — держим последнее положение `hold` секунд, потом плавно к центру (или стоим);
3. «мёртвая зона»: цель меняется, только если объект ушёл дальше порога (мелкие движения головы
   не двигают кадр);
4. пружина с критическим затуханием (без перелёта и раскачки) с упреждением `lead` и пределом
   скорости — кадр трогается чуть раньше движения и едет плавно, без рывков.
На стыке кусков из разных мест исходника траектория начинается заново (там и так склейка);
соседние куски одного дубля (вырезана пауза) продолжают её без скачка.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

HEAD_ABOVE_BOX = 0.35  # рамка BlazeFace — от бровей до подбородка; макушка выше на ~треть высоты рамки
# Рамка BlazeFace — только лицо. В профиль затылок и волосы торчат за рамку в сторону, противоположную
# носу: на живом видео у человека в профиль у края кадра срезались волосы.
PROFILE_TURN = 0.12  # нос смещён от центра рамки больше чем на столько её ширины — голова повёрнута
HAIR_BACK = 0.6      # тогда добавляем со стороны затылка столько ширин рамки


def face_extent(f: dict) -> tuple[float, float]:
    """Горизонтальные края головы (доли кадра): рамка лица + затылок, если голова повёрнута."""
    x0, x1 = f["x"] - f["w"] / 2, f["x"] + f["w"] / 2
    turn = f.get("turn", 0.0)
    if turn > PROFILE_TURN:
        x0 -= HAIR_BACK * f["w"]     # смотрит вправо — затылок слева
    elif turn < -PROFILE_TURN:
        x1 += HAIR_BACK * f["w"]
    return x0, x1


# ---------- окно ----------

def base_window(W: float, H: float, aspect: float) -> tuple[float, float]:
    """Самое большое окно с пропорцией aspect (ширина/высота) внутри W×H — это z = 1."""
    if W / H > aspect:
        return H * aspect, H
    return W, W / aspect


def fit_zoom(W: float, H: float, aspect: float) -> float:
    """Зум, при котором окно вмещает исходник целиком (≤ 1; поля внутри панели)."""
    bw, bh = base_window(W, H, aspect)
    return min(bw / W, bh / H)


def clamp_center(c, v, size):
    """Центр окна размера v так, чтобы окно не вылезало за [0, size]; окно больше — по центру."""
    c = np.asarray(c, float)
    v = np.asarray(v, float)
    lo, hi = v / 2, size - v / 2
    return np.where(v >= size, size / 2, np.clip(c, lo, np.maximum(lo, hi)))


def face_center(sx, se, st, vw, vh, W, H, eyes: float = 1 / 3, headroom: float = 0.05):
    """Центр окна для лица: глаза на верхней трети, над макушкой — запас headroom·высоты окна."""
    sx, se, st, vh = (np.asarray(a, float) for a in (sx, se, st, vh))
    cy = se + vh * (0.5 - eyes)
    cy = np.minimum(cy, st - headroom * vh + vh / 2)
    return clamp_center(sx, vw, W), clamp_center(cy, vh, H)


# ---------- кого показывать ----------

def subject_of(faces: list[dict], W: float, H: float, vw: float, prev_x: float | None = None,
               margin: float = 0.12) -> tuple[float, float, float] | None:
    """Лица кадра (доли) → (x, глаза, макушка) в пикселях исходника или None.

    Несколько человек: влезают в окно вместе (с запасом margin по краям) — показываем всех;
    нет — самого крупного; если прежний объект почти такой же крупный (≥ 75 %), остаёмся на нём,
    чтобы кадр не метался между двумя людьми.
    """
    if not faces:
        return None
    big = max(f["h"] for f in faces)
    faces = [f for f in faces if f["h"] >= 0.5 * big]  # мелкие лица на фоне не в счёт
    if len(faces) >= 2:
        x0 = min(face_extent(f)[0] for f in faces) * W
        x1 = max(face_extent(f)[1] for f in faces) * W
        if (x1 - x0) * (1 + 2 * margin) <= vw:
            return ((x0 + x1) / 2, float(np.mean([f["eye_y"] for f in faces])) * H,
                    min(f["y"] - f["h"] * (0.5 + HEAD_ABOVE_BOX) for f in faces) * H)
    cand = [f for f in faces if f["h"] >= 0.75 * big]
    f = (min(cand, key=lambda g: abs(g["x"] * W - prev_x)) if prev_x is not None
         else max(faces, key=lambda g: g["h"]))
    return f["x"] * W, f["eye_y"] * H, (f["y"] - f["h"] * (0.5 + HEAD_ABOVE_BOX)) * H


# ---------- сглаживание ----------

@dataclass
class Motion:
    dead: tuple          # мёртвая зона по каждой координате (в её единицах)
    groups: tuple        # координаты, которые обновляются вместе: ((0,), (1, 2))
    settle: float = 0.8  # время успокоения пружины, с
    vmax: tuple | None = None  # предел скорости по координатам, ед./с
    amax: tuple | None = None  # предел ускорения, ед./с² — кадр трогается и тормозит мягко
    lead: float = 0.2    # упреждение, с
    hold: float = 2.0    # лицо пропало: сколько держать последнее положение, с
    lost: str = "center"  # потом: center — плавно к запасному положению, stay — стоять
    reveal: float = 1.0  # объект появится через столько секунд — кадр едет к нему заранее


def _median3(vals: np.ndarray) -> np.ndarray:
    out = vals.copy()
    for i in range(1, len(vals) - 1):
        win = vals[i - 1:i + 2]
        if not np.isnan(win).any(axis=1).any():
            out[i] = np.median(win, axis=0)
    return out


def fill_missing(times: np.ndarray, vals: np.ndarray, fallback: np.ndarray, m: Motion) -> np.ndarray:
    """Пропуски (NaN): держим последнее значение hold секунд, потом — fallback (или стоим).

    В начале, пока объекта ещё не было, берётся первое найденное значение дальше (кадр сразу
    стоит там, где появится человек), а если его нет вовсе — fallback. Ролик собирается не вживую:
    если объект появится в пределах reveal секунд, кадр заранее едет туда, где он появится.
    """
    ok = ~np.isnan(vals).any(axis=1)
    out = vals.copy()
    first = vals[ok][0] if ok.any() else fallback
    nxt = np.full(len(times), -1)
    j = -1
    for i in range(len(times) - 1, -1, -1):
        if ok[i]:
            j = i
        nxt[i] = j
    last, last_t = None, None
    for i, t in enumerate(times):
        if ok[i]:
            last, last_t = vals[i], t
            continue
        if nxt[i] >= 0 and times[nxt[i]] - t <= m.reveal:
            out[i] = vals[nxt[i]]
        elif last is None:
            out[i] = first
        elif t - last_t <= m.hold or m.lost == "stay":
            out[i] = last
        else:
            out[i] = fallback
    return out


def dead_zone(vals: np.ndarray, m: Motion) -> np.ndarray:
    """Цель меняется, только когда объект ушёл дальше мёртвой зоны (группой координат)."""
    out = vals.copy()
    for i in range(1, len(vals)):
        out[i] = out[i - 1]
        for g in m.groups:
            g = list(g)
            if np.any(np.abs(vals[i, g] - out[i - 1, g]) > np.asarray(m.dead)[g]):
                out[i, g] = vals[i, g]
    return out


def spring(target: np.ndarray, dt: float, m: Motion, state: tuple | None = None
           ) -> tuple[np.ndarray, tuple]:
    """Пружина с критическим затуханием по кадрам результата. Возвращает (положения, состояние)."""
    omega = 4.0 / max(m.settle, 1e-3)
    x = target[0].copy() if state is None else state[0].copy()
    v = np.zeros_like(x) if state is None else state[1].copy()
    vmax = None if m.vmax is None else np.asarray(m.vmax, float)
    amax = None if m.amax is None else np.asarray(m.amax, float)
    out = np.empty_like(target)
    for i in range(len(target)):
        a = omega * omega * (target[i] - x) - 2 * omega * v
        if amax is not None:
            a = np.clip(a, -amax, amax)
            # тормозить заранее: на остатке пути скорость должна успеть погаснуть с ускорением amax
            room = np.sqrt(2 * amax * np.abs(target[i] - x))
            v_cap = np.where(np.sign(v) == np.sign(target[i] - x), room, np.inf)
            v = np.clip(v + a * dt, -v_cap - amax * dt, v_cap + amax * dt)
        else:
            v = v + a * dt
        if vmax is not None:
            v = np.clip(v, -vmax, vmax)
        x = x + v * dt
        out[i] = x
    return out, (x, v)


def follow(times, vals, out_times, fallback, m: Motion, state: tuple | None = None
           ) -> tuple[np.ndarray, tuple]:
    """Цели по кадрам анализа (NaN — нет объекта) → сглаженная траектория на кадрах результата."""
    times = np.asarray(times, float)
    out_times = np.asarray(out_times, float)
    fallback = np.asarray(fallback, float)
    if len(times) == 0:
        tgt = np.tile(fallback, (len(out_times), 1))
    else:
        vals = np.asarray(vals, float).reshape(len(times), -1)
        vals = dead_zone(fill_missing(times, _median3(vals), fallback, m), m)
        idx = np.searchsorted(times, out_times + m.lead, side="right") - 1
        tgt = vals[np.clip(idx, 0, len(times) - 1)]
    dt = float(out_times[1] - out_times[0]) if len(out_times) > 1 else 1 / 30
    return spring(tgt, dt, m, state)


# ---------- зумы на акцентах ----------

def ease(u):
    u = np.clip(u, 0.0, 1.0)
    return 0.5 - 0.5 * np.cos(np.pi * u)


def accent_envelope(out_times, events: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Множитель зума по кадрам и вес наезда 0…1: 1 → scale (плавно, in с) → держим hold → обратно за out с.

    events: [{"t": момент слова в ролике, "scale", "in", "hold", "out"}]. Наезд заканчивается к
    началу слова: акцент звучит уже крупно. Вес нужен, чтобы окно на время наезда сместилось на лицо.
    """
    t = np.asarray(out_times, float)
    z = np.ones_like(t)
    w = np.zeros_like(t)
    for e in events:
        up = ease((t - (e["t"] - e["in"])) / e["in"])
        down = 1 - ease((t - e["t"] - e["hold"]) / e["out"])
        k = np.minimum(up, down)
        z = np.maximum(z, 1 + (e["scale"] - 1) * k)
        w = np.maximum(w, k)
    return z, w


def space_events(events: list[dict], min_interval: float) -> tuple[list[dict], list[dict]]:
    """Не чаще одного зума в min_interval секунд: лишние (поздние) отбрасываются."""
    kept, dropped = [], []
    for e in sorted(events, key=lambda e: e["t"]):
        if kept and e["t"] - kept[-1]["t"] < min_interval:
            dropped.append(e)
        else:
            kept.append(e)
    return kept, dropped


# ---------- область изменений на экране ----------

def frame_change(prev: np.ndarray, cur: np.ndarray, thr: int = 12) -> tuple[float, tuple | None]:
    """Два серых кадра → (доля изменившихся пикселей, рамка изменений в долях или None)."""
    d = np.abs(cur.astype(np.int16) - prev.astype(np.int16)) > thr
    frac = float(d.mean())
    ys, xs = np.nonzero(d)
    if len(xs) < 6:
        return frac, None
    h, w = d.shape
    x0, x1 = np.percentile(xs, [1, 99]) if len(xs) > 200 else (xs.min(), xs.max())
    y0, y1 = np.percentile(ys, [1, 99]) if len(ys) > 200 else (ys.min(), ys.max())
    return frac, (x0 / w, y0 / h, (x1 + 1) / w, (y1 + 1) / h)


def activity_targets(samples: list[dict], W: float, H: float, aspect: float, max_zoom: float,
                     margin: float = 0.15, scene: float = 0.35, window: tuple = (-0.75, 1.25),
                     min_roi: float = 0.2, zmin: float | None = None) -> np.ndarray:
    """Кадры анализа экрана → цели (x, y, log z) по кадрам; NaN — изменений не было.

    Рамка — объединение изменений в окне времени вокруг кадра (курсор и печать в одном месте не
    дёргают кадр туда-сюда). Смена всей картинки (≥ scene доли пикселей — переключили окно) —
    показываем экран целиком. Зум — чтобы область с запасом margin влезла в окно, не меньше чем
    «весь экран» (zmin, по умолчанию — весь экран с полями) и не больше max_zoom от него; область уже
    min_roi ширины не приближается сильнее.
    """
    bw, bh = base_window(W, H, aspect)
    zfull = fit_zoom(W, H, aspect)
    zfit = zfull if zmin is None else zmin
    zmax = max(zfit, zfull * max_zoom)
    times = np.array([s["t"] for s in samples], float)
    out = np.full((len(samples), 3), np.nan)
    for i, t in enumerate(times):
        near = [s for s in samples if window[0] <= s["t"] - t <= window[1]]
        if any(s["frac"] >= scene for s in near):
            out[i] = (W / 2, H / 2, math.log(zfit))
            continue
        boxes = [s["roi"] for s in near if s["roi"]]
        if not boxes:
            continue
        x0, y0 = min(b[0] for b in boxes) * W, min(b[1] for b in boxes) * H
        x1, y1 = max(b[2] for b in boxes) * W, max(b[3] for b in boxes) * H
        rw = max((x1 - x0) * (1 + 2 * margin), min_roi * W)
        rh = max((y1 - y0) * (1 + 2 * margin), min_roi * H)
        z = float(np.clip(min(bw / rw, bh / rh), zfit, zmax))
        out[i] = ((x0 + x1) / 2, (y0 + y1) / 2, math.log(z))
    return out

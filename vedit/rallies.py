"""Розыгрыши в спортивной записи без речи (бадминтон, теннис, пинг-понг): удары по звуку + движение в кадре.

Удар ракетки — короткий резкий щелчок в полосе 2.5–9 кГц, на 10+ дБ над фоном зала (скользящая медиана 2 с:
соседние корты и гул зала её поднимают, но не дают щелчков). Удары с промежутками ≤ max_gap складываются
в розыгрыш; дальние удары тише и иногда теряются — поэтому промежуток с запасом (2.5 с при ритме 0.7–1.5 с).
Розыгрыш = [первый удар − pre, последний удар + post]: видно замах подачи и чем кончилось.
Оценка = число ударов × относительное движение в кадре (доля изменившихся пикселей на корте против медианы
файла): длинный и подвижный розыгрыш выше, перекидка на месте ниже.

Решение, какие розыгрыши взять, — за Claude: команда предлагает лучшие под --target и печатает --select
для `vedit plan` (куски `=keep`: целиком, без вырезки пауз).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SR = 22050
HOP = 110                 # 5 мс
BAND = (2500, 9000)       # Гц: щелчок ракетки, выше голоса и гула зала
THRESHOLD = 10.0          # дБ над скользящим фоном
ATTACK = 6.0              # дБ роста за 15 мс: удар, а не нарастающий шум
BG_WINDOW = 2.0           # с, окно фона
MIN_SPACING = 0.2         # с между ударами
MAX_GAP = 2.5             # с между ударами одного розыгрыша (2.6 с в живой записи — уже новый розыгрыш)
MIN_HITS = 3
PRE, POST = 1.0, 1.2      # с до первого и после последнего удара
MOTION_FPS = 10
MOTION_SIZE = (90, 160)   # (ш, в) уменьшенного кадра
MOTION_TOP = 0.3          # верх кадра (потолок, лампы) не считать


def _rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """Скользящая медиана по блокам (быстро и без scipy): медиана блоков по win//10 отсчётов."""
    blk = max(1, win // 10)
    nb = len(x) // blk
    if nb == 0:
        return np.full_like(x, np.median(x) if len(x) else 0.0)
    blocks = x[:nb * blk].reshape(nb, blk).mean(1)
    k = 10
    pad = np.pad(blocks, (k // 2, k - k // 2 - 1), mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
    out = np.repeat(med, blk)
    return np.pad(out, (0, len(x) - len(out)), mode="edge")


def find_hits(samples: np.ndarray, sr: int = SR, threshold: float = THRESHOLD) -> list[dict]:
    """Удары: [{t, db}] — резкие всплески уже отфильтрованного по полосе звука."""
    hop = max(1, int(sr * HOP / SR))
    n = len(samples) // hop
    if n < 10:
        return []
    e = np.sqrt((samples[:n * hop].astype(np.float64).reshape(n, hop) ** 2).mean(1)) + 1e-7
    db = 20 * np.log10(e)
    rise = db - _rolling_median(db, int(BG_WINDOW * sr / hop))
    step = hop / sr
    near = max(1, int(0.1 / step))
    att = max(1, int(0.015 / step))
    hits: list[dict] = []
    for i in range(att, n):
        if rise[i] < threshold or db[i] - db[i - att] < ATTACK:
            continue
        if rise[i] < rise[max(0, i - near):i + near + 1].max():
            continue
        t = i * step
        if hits and t - hits[-1]["t"] < MIN_SPACING:
            if rise[i] > hits[-1]["db"]:
                hits[-1] = {"t": round(t, 3), "db": round(float(rise[i]), 1)}
            continue
        hits.append({"t": round(t, 3), "db": round(float(rise[i]), 1)})
    return hits


def group_rallies(hits: list[dict], duration: float, max_gap: float = MAX_GAP, min_hits: int = MIN_HITS,
                  pre: float = PRE, post: float = POST) -> list[dict]:
    """Удары → розыгрыши {start, end, hits, first, last}; соседние после полей не перекрываются."""
    groups: list[list[float]] = []
    for h in hits:
        if groups and h["t"] - groups[-1][-1] <= max_gap:
            groups[-1].append(h["t"])
        else:
            groups.append([h["t"]])
    out: list[dict] = []
    for g in groups:
        if len(g) < min_hits:
            continue
        s, e = max(0.0, g[0] - pre), min(duration, g[-1] + post)
        if out and s < out[-1]["end"]:
            mid = (out[-1]["last"] + g[0]) / 2
            out[-1]["end"], s = round(mid, 3), mid
        out.append({"start": round(s, 3), "end": round(e, 3), "hits": len(g),
                    "first": g[0], "last": g[-1]})
    return out


def motion_series(frames: np.ndarray, thr: int = 15) -> np.ndarray:
    """Доля изменившихся пикселей между соседними кадрами (кадры — серые uint8 [N, H, W])."""
    if len(frames) < 2:
        return np.zeros(len(frames))
    f = frames.astype(np.int16)
    d = (np.abs(np.diff(f, axis=0)) > thr).mean((1, 2))
    return np.concatenate([[d[0]], d])


def score_rallies(rallies: list[dict], motion: np.ndarray, fps: float = MOTION_FPS) -> list[dict]:
    """Оценка = удары × движение в розыгрыше / медиана движения файла."""
    base = float(np.median(motion)) if len(motion) else 0.0
    for r in rallies:
        seg = motion[int(r["start"] * fps):int(r["end"] * fps) + 1]
        rel = float(seg.mean()) / base if len(seg) and base > 0 else 1.0
        r["motion"] = round(rel, 2)
        r["score"] = round(r["hits"] * rel, 1)
    return rallies


def choose(rallies: list[dict], target: float, tol: float = 0.1) -> list[dict]:
    """Лучшие по оценке, пока сумма не дошла до target (не больше target·(1+tol)); порядок — как в съёмке."""
    picked, total = [], 0.0
    for r in sorted(rallies, key=lambda r: -r["score"]):
        d = r["end"] - r["start"]
        if total + d > target * (1 + tol):
            continue
        picked.append(r)
        total += d
        if total >= target * (1 - tol):
            break
    return sorted(picked, key=lambda r: (r["order"], r["start"]))


# ---------- файлы ----------

def load_band(path: str | Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR),
         "-af", f"highpass=f={BAND[0]},lowpass=f={BAND[1]}", "-f", "s16le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def load_motion(path: str | Path) -> np.ndarray:
    w, h = MOTION_SIZE
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={MOTION_FPS},scale={w}:{h},format=gray",
         "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w)[:, int(h * MOTION_TOP):]
    return motion_series(fr)


def analyze(path: str | Path, order: int = 0, threshold: float = THRESHOLD, max_gap: float = MAX_GAP,
            min_hits: int = MIN_HITS) -> dict:
    from .media import probe
    dur = probe(str(path)).duration
    hits = find_hits(load_band(path), threshold=threshold)
    rallies = group_rallies(hits, dur, max_gap=max_gap, min_hits=min_hits)
    score_rallies(rallies, load_motion(path))
    tag = Path(path).stem
    for r in rallies:
        r["src"], r["order"] = tag, order
    return {"file": str(path), "tag": tag, "duration": round(dur, 2), "hits": len(hits), "rallies": rallies}


def rally_line(r: dict) -> str:
    return (f"{r['src']}:{r['start']:.1f}-{r['end']:.1f}  {r['end'] - r['start']:4.1f} с  "
            f"ударов {r['hits']:2d}  движение ×{r['motion']:.2f}  оценка {r['score']}")

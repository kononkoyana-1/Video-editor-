"""Лица в кадре: MediaPipe Face Detection (BlazeFace full range, CPU) по кадрам 5 раз в секунду.

Модель квадратная (192×192): горизонтальный кадр в неё вписывается с полями, и лицо среднего
плана становится слишком мелким. Поэтому кадр смотрится трижды — целиком и двумя квадратами
(левый и правый край), — а совпадающие находки сливаются. Квадраты перекрываются на ~22 %
ширины: лицо шириной до 1/8 кадра целиком попадает хотя бы в один, крупнее — находится в целом кадре.

Результат — доли кадра (0…1), без пикселей: x, y центра, w, h рамки, eye_y — высота глаз,
score — уверенность. Кэшируется в ~/.cache/vedit/faces (ключ — путь, размер, время изменения файла).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .media import probe

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_full_range/float16/1/blaze_face_full_range.tflite")
MODEL_SHA256 = "3698b18f063835bc609069ef052228fbe86d9c9a6dc8dcb7c7c2d69aed2b181b"
MODEL_FILE = "blaze_face_full_range.tflite"
FPS = 5.0           # сколько раз в секунду смотреть
DECODE_H = 480      # высота кадра для детекции
MIN_SCORE = 0.5
MIN_FACE = 0.04     # лицо ниже 4 % высоты кадра — «слишком мелкое», не считается
CACHE_VERSION = 2  # 2: поворот головы (turn)


def cache_dir() -> Path:
    return Path(os.environ.get("VEDIT_CACHE", Path.home() / ".cache" / "vedit"))


def ensure_face_model() -> Path:
    """Скачивает модель один раз (storage.googleapis.com, лицензия Apache 2.0)."""
    path = cache_dir() / MODEL_FILE
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == MODEL_SHA256:
        return path
    data = urllib.request.urlopen(MODEL_URL, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("модель лиц скачалась повреждённой (контрольная сумма не совпала)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class _Detector:
    """По детектору на поток: объекты MediaPipe не потокобезопасны."""

    def __init__(self, min_score: float = MIN_SCORE):
        os.environ.setdefault("GLOG_minloglevel", "2")  # журнал MediaPipe — только ошибки
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        self.local = threading.local()
        self.all: list = []
        self.model = str(ensure_face_model())
        self.min_score = min_score

    def _get(self):
        det = getattr(self.local, "det", None)
        if det is None:
            from mediapipe.tasks.python import BaseOptions, vision
            opts = vision.FaceDetectorOptions(
                base_options=BaseOptions(model_asset_path=self.model,
                                         delegate=BaseOptions.Delegate.CPU),
                min_detection_confidence=self.min_score)
            det = self.local.det = vision.FaceDetector.create_from_options(opts)
            self.all.append(det)
        return det

    def close(self) -> None:
        for det in self.all:  # закрыть явно: при выходе из Python MediaPipe падает в __del__
            det.close()
        self.all.clear()

    def detect(self, img: np.ndarray) -> list[dict]:
        """Лица на RGB-кадре uint8 → список словарей в долях кадра."""
        import mediapipe as mp
        h, w = img.shape[:2]
        crops = [(0, 0, w, h)]
        if w > h * 1.2:
            crops += [(0, 0, h, h), (w - h, 0, h, h)]
        elif h > w * 1.2:
            crops += [(0, 0, w, w), (0, h - w, w, w)]
        found = []
        det = self._get()
        for x0, y0, cw, ch in crops:
            part = np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=part))
            for d in res.detections:
                b = d.bounding_box
                kp = d.keypoints or []
                eye = (kp[0].y + kp[1].y) / 2 * ch if len(kp) >= 2 else b.origin_y + b.height * 0.4
                # поворот: нос (точка 2) левее/правее центра рамки, в ширинах рамки (+ — смотрит вправо)
                turn = ((kp[2].x * cw - (b.origin_x + b.width / 2)) / max(b.width, 1)) if len(kp) >= 3 else 0.0
                found.append({
                    "x": (x0 + b.origin_x + b.width / 2) / w, "y": (y0 + b.origin_y + b.height / 2) / h,
                    "w": b.width / w, "h": b.height / h, "eye_y": (y0 + eye) / h,
                    "score": float(d.categories[0].score), "turn": round(float(turn), 3),
                })
        return nms(found)


@contextlib.contextmanager
def quiet_stderr():
    """LiteRT пишет INFO-строки прямо в дескриптор 2 из C++ — глушим его на время детекции."""
    try:
        fd = os.dup(2)
    except OSError:
        yield
        return
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(fd, 2)
        os.close(fd)
        os.close(devnull)


def _iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x"] + a["w"] / 2, b["x"] + b["w"] / 2) - max(a["x"] - a["w"] / 2, b["x"] - b["w"] / 2))
    iy = max(0.0, min(a["y"] + a["h"] / 2, b["y"] + b["h"] / 2) - max(a["y"] - a["h"] / 2, b["y"] - b["h"] / 2))
    inter = ix * iy
    return inter / (a["w"] * a["h"] + b["w"] * b["h"] - inter + 1e-9)


def nms(faces: list[dict], iou: float = 0.3) -> list[dict]:
    """Одно лицо, найденное в нескольких квадратах, — одна запись (самая уверенная)."""
    out: list[dict] = []
    for f in sorted(faces, key=lambda f: -f["score"]):
        if all(_iou(f, g) < iou for g in out):
            out.append({k: round(v, 4) for k, v in f.items()})
    return sorted(out, key=lambda f: -f["h"])


def _frames(path: str | Path, fps: float, start: float, dur: float | None, height: int, width: int):
    """Кадры (t, RGB uint8) из ffmpeg, fps раз в секунду, начиная со start."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-i", str(path), "-an", "-vf", f"fps={fps},scale={width}:{height}:flags=area",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = width * height * 3
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    k = 0
    try:
        while True:
            raw = proc.stdout.read(size)
            if len(raw) < size:
                break
            yield start + k / fps, np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            k += 1
    finally:
        proc.stdout.close()
        proc.wait()


def _key(path: Path, fps: float, ranges: list[tuple[float, float]] | None) -> str:
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{fps}|{DECODE_H}|{ranges}|v{CACHE_VERSION}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def merge_ranges(ranges: list[tuple[float, float]], margin: float = 1.0) -> list[tuple[float, float]]:
    """Куски плана с запасом по краям, пересекающиеся — слиты."""
    out: list[list[float]] = []
    for a, b in sorted(ranges):
        a, b = max(0.0, a - margin), b + margin
        if out and a <= out[-1][1] + margin:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(a, 2), round(b, 2)) for a, b in out]


_MEMO: dict[tuple[str, float], list[dict]] = {}  # анализы этого процесса: export считает лица один раз


def _covers(res: dict, ranges: list[tuple[float, float]] | None) -> bool:
    """Покрывает ли готовый анализ все запрошенные отрезки."""
    have = res.get("ranges")
    if have is None:
        return True
    if ranges is None:
        return False
    return all(any(a >= x - 1e-6 and b <= y + 1e-6 for x, y in have) for a, b in ranges)


def detect(path: str | Path, fps: float = FPS, ranges: list[tuple[float, float]] | None = None,
           use_cache: bool = True) -> dict:
    """Лица по всему файлу (или по отрезкам ranges) → {"width", "height", "duration", "fps", "samples"}.

    samples: [{"t": c, "faces": [...]}], лица по убыванию размера. Анализ, уже сделанный в этом
    процессе на более широких отрезках (export: объединение кусков всех версий), переиспользуется.
    """
    path = Path(path)
    memo_key = (str(path.resolve()), fps)
    if use_cache:
        for res in _MEMO.get(memo_key, []):
            if _covers(res, ranges):
                return res
    cdir = cache_dir() / "faces"
    keys = [_key(path, fps, None)] + ([_key(path, fps, ranges)] if ranges else [])
    if use_cache:
        for k in keys:  # полный анализ файла годится для любых отрезков
            f = cdir / f"{k}.json"
            if f.exists():
                res = json.loads(f.read_text(encoding="utf-8"))
                _MEMO.setdefault(memo_key, []).append(res)
                return res
    info = probe(path)
    height = min(DECODE_H, info.height) // 2 * 2
    width = max(2, round(height * info.width / info.height / 2) * 2)
    det = _Detector()
    spans = ranges or [(0.0, None)]
    samples = []
    with quiet_stderr(), ThreadPoolExecutor(3) as pool:
        try:
            for a, b in spans:
                frames = _frames(path, fps, a, None if b is None else b - a, height, width)
                futs = [(t, pool.submit(det.detect, img)) for t, img in frames]
                samples += [{"t": round(t, 3), "faces": fut.result()} for t, fut in futs]
        finally:
            pool.shutdown(wait=True)
            det.close()
    res = {"source": str(path), "width": info.width, "height": info.height,
           "duration": round(info.duration, 3), "fps": fps, "ranges": ranges, "samples": samples}
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / f"{keys[-1]}.json").write_text(json.dumps(res), encoding="utf-8")
    _MEMO.setdefault(memo_key, []).append(res)
    return res


# ---------- сводка для человека и Claude ----------

def usable(faces: list[dict], min_face: float = MIN_FACE, min_score: float = MIN_SCORE) -> list[dict]:
    return [f for f in faces if f["h"] >= min_face and f["score"] >= min_score]


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{int(t % 60):02d}"


def _runs(flags: list[bool], times: list[float], step: float, min_len: float) -> list[tuple[float, float]]:
    out, start = [], None
    for t, f in zip(times + [None], flags + [False]):
        if f and start is None:
            start = t
        elif not f and start is not None:
            end = (t if t is not None else times[-1] + step)
            if end - start >= min_len:
                out.append((round(start, 2), round(end, 2)))
            start = None
    return out


def position_word(x: float) -> str:
    if x < 0.25:
        return "у левого края"
    if x < 0.42:
        return "слева от центра"
    if x <= 0.58:
        return "по центру"
    if x <= 0.75:
        return "справа от центра"
    return "у правого края"


def size_word(h: float) -> str:
    if h >= 0.35:
        return "крупный план"
    if h >= 0.18:
        return "средний план"
    if h >= 0.08:
        return "общий план"
    return "мелко"


def summarize(res: dict, crop_aspect: float = 9 / 16) -> dict:
    """Сводка: сколько людей, где лицо, какого размера, когда пропадает, когда в кадре двое."""
    samples = res["samples"]
    if not samples:
        return {"verdict": "кадров нет", "people": 0}
    step = 1 / res["fps"]
    times = [s["t"] for s in samples]
    faces = [usable(s["faces"]) for s in samples]
    counts = [len(f) for f in faces]
    with_face = [f[0] for f in faces if f]
    W, H = res["width"], res["height"]
    vertical = H > W
    out: dict = {"duration": res["duration"], "frames_checked": len(samples), "fps": res["fps"],
                 "face_found_pct": round(100 * len(with_face) / len(samples))}
    if not with_face:
        out.update(people=0, verdict="лиц нет — похоже на запись экрана или кадр без человека "
                                     "(для 9:16 подойдёт --layout screen или --reframe center)")
        return out
    people = int(np.bincount(counts).argmax()) or 1
    x = float(np.median([f["x"] for f in with_face]))
    h = float(np.median([f["h"] for f in with_face]))
    eye = float(np.median([f["eye_y"] for f in with_face]))
    out.update(people=people, max_people=max(counts), x=round(x, 3), face_h=round(h, 3),
               eye_y=round(eye, 3), x_spread=round(float(np.percentile([f["x"] for f in with_face], 90)
                                                        - np.percentile([f["x"] for f in with_face], 10)), 3))
    out["gaps"] = [{"start": a, "end": b} for a, b in _runs([c == 0 for c in counts], times, step, 1.0)]
    out["multi"] = [{"start": a, "end": b} for a, b in _runs([c >= 2 for c in counts], times, step, 1.0)]
    # влезают ли двое в вертикальное окно на всю высоту
    crop_w = crop_aspect * H / W
    if out["multi"]:
        fit = []
        for f in faces:
            if len(f) >= 2:
                span = max(g["x"] + g["w"] / 2 for g in f) - min(g["x"] - g["w"] / 2 for g in f)
                fit.append(span * 1.2 <= crop_w)
        out["multi_fit_pct"] = round(100 * float(np.mean(fit)))

    who = {1: "одно лицо", 2: "два лица", 3: "три лица"}.get(people, f"{people} лиц")
    parts = [f"{who}, {position_word(x)}, высота лица — {round(h * 100)}% кадра ({size_word(h)})"]
    if out["x_spread"] > 0.15:
        parts.append(f"человек двигается по кадру (разброс {round(out['x_spread'] * 100)}% ширины)")
    for g in out["gaps"][:4]:
        parts.append(f"с {_mmss(g['start'])} лицо пропадает на {g['end'] - g['start']:.0f} с")
    if len(out["gaps"]) > 4:
        parts.append(f"ещё пропаданий: {len(out['gaps']) - 4}")
    for m in out["multi"][:3]:
        parts.append(f"с {_mmss(m['start'])} по {_mmss(m['end'])} в кадре двое и больше")
    if out["multi"]:
        parts.append("вдвоём влезают в 9:16" if out["multi_fit_pct"] >= 50 else
                     "вдвоём в 9:16 не влезают — кадр пойдёт за крупным")
    if vertical:
        parts.append("кадр уже вертикальный — кадрировать не нужно")
    elif h < 0.08:
        parts.append("лицо мелкое — в 9:16 будет видна фигура, а не лицо")
    out["verdict"] = "; ".join(parts)
    return out

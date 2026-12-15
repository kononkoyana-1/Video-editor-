"""Синтетические ролики для тестов формата: «камера» с лицом (астронавт из scikit-image, public domain —
только в тестах, в репозиторий не кладём) и «запись экрана» с печатающимся текстом.

Звук у обоих — одна и та же «речь» (всплески шума), у экрана — со сдвигом: проверка синхронизации.
"""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 48000


def astronaut(size: int, flip: bool = False) -> np.ndarray:
    import cv2
    from skimage import data
    img = cv2.resize(data.astronaut(), (size, size), interpolation=cv2.INTER_AREA)
    return img[:, ::-1].copy() if flip else img


def speech(dur: float, seed: int = 1) -> np.ndarray:
    """«Речь»: всплески полосового шума 0.15–0.6 с с паузами — огибающая как у голоса."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    env = np.zeros(n, np.float32)
    t = 0.2
    while t < dur:
        d = rng.uniform(0.15, 0.6)
        a, b = int(t * SR), int(min(t + d, dur) * SR)
        env[a:b] = rng.uniform(0.3, 1.0)
        t += d + rng.uniform(0.08, 0.5)
    noise = rng.standard_normal(n).astype(np.float32)
    noise = np.convolve(noise, np.ones(8) / 8, mode="same")
    k = int(0.01 * SR)
    env = np.convolve(env, np.ones(k) / k, mode="same")
    return 0.3 * noise * env


def _write_wav(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def _encode(path: Path, frames, W: int, H: int, fps: int, audio: np.ndarray | None) -> Path:
    path = Path(path)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-framerate", str(fps), "-i", "-"]
    if audio is not None:
        wav = path.with_suffix(".wav")
        _write_wav(wav, audio)
        cmd += ["-i", str(wav), "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return path


def camera_video(path, people, W: int = 640, H: int = 360, dur: float = 8.0, fps: int = 30,
                 face: float = 0.55, audio_seed: int | None = 1) -> Path:
    """people: функции t → (x, y) центра картинки в долях кадра или None (человека нет).

    face — размер картинки астронавта в долях высоты (лицо в ней ≈ 0.22 картинки).
    """
    size = int(face * H) // 2 * 2
    imgs = [astronaut(size, flip=i % 2 == 1) for i in range(len(people))]
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    base = (np.array([70, 95, 120], np.float32) * (0.8 + 0.4 * yy) * np.ones((1, W, 1))).astype(np.uint8)

    def frames():
        for k in range(int(dur * fps)):
            t = k / fps
            f = base.copy()
            for p, img in zip(people, imgs):
                pos = p(t)
                if pos is None:
                    continue
                x0 = int(pos[0] * W - size / 2)
                y0 = int(pos[1] * H - size / 2)
                xa, ya = max(x0, 0), max(y0, 0)
                xb, yb = min(x0 + size, W), min(y0 + size, H)
                if xb > xa and yb > ya:
                    f[ya:yb, xa:xb] = img[ya - y0:yb - y0, xa - x0:xb - x0]
            yield f

    audio = speech(dur, audio_seed) if audio_seed is not None else None
    return _encode(path, frames(), W, H, fps, audio)


def screen_video(path, W: int = 960, H: int = 540, dur: float = 8.0, fps: int = 30,
                 audio_seed: int | None = 1, audio_shift: float = 0.0) -> Path:
    """«Редактор»: строки текста печатаются по очереди в левой верхней части, потом — в правой нижней;
    на 60 % времени картинка целиком меняется (переключили окно). Звук сдвинут на audio_shift с
    (время на экране = время на камере + сдвиг)."""
    import cv2
    lines_a = ["def reframe(video):", "    faces = detect(video)", "    return smooth(faces)"]
    lines_b = ["$ vedit render plan.json", "  --reframe auto --zoom a:12", "OK: 0:42, 1080x1920"]
    switch = 0.6 * dur

    def frames():
        for k in range(int(dur * fps)):
            t = k / fps
            light = t < switch
            f = np.full((H, W, 3), 245 if light else 30, np.uint8)
            cv2.rectangle(f, (0, 0), (W, int(H * 0.06)), (200, 200, 205) if light else (60, 60, 70), -1)
            col = (20, 20, 20) if light else (230, 230, 230)
            lines, x0, y0, t0 = (lines_a, 0.05, 0.18, 0.3) if light else (lines_b, 0.45, 0.62, switch + 0.3)
            chars = max(0, int((t - t0) * 14))
            y = int(H * y0)
            for line in lines:
                shown = line[:chars]
                chars -= len(line)
                cv2.putText(f, shown, (int(W * x0), y), cv2.FONT_HERSHEY_SIMPLEX, H / 900, col, 1,
                            cv2.LINE_AA)
                y += int(H * 0.06)
                if chars <= 0:
                    break
            yield f

    audio = None
    if audio_seed is not None:
        a = speech(dur + abs(audio_shift) + 1, audio_seed)
        n = int(dur * SR)
        s = int(audio_shift * SR)
        audio = np.concatenate([np.zeros(max(s, 0), np.float32), a[max(-s, 0):]])[:n]
    return _encode(path, frames(), W, H, fps, audio)

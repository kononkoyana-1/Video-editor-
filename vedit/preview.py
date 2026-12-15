"""Предпросмотр кадрирования: исходный кадр с лицами (зелёные рамки) и окном 9:16 (жёлтое), рядом — что
попадёт в ролик. Окно — из той же траектории, что в render (сглаживание, мёртвая зона), а не по одному кадру."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .media import probe

THUMB_W = 480


def frame_preview(path: str | Path, out: str | Path, n: int = 4, width: int = 1080, height: int = 1920,
                  reframe: str = "auto") -> Path:
    import cv2
    from . import compose as cp
    from .faces import usable
    from .look import frame_times, grab_frames
    info = probe(path)
    fps = 10
    plan = {"sources": {"src": str(path)}, "clips": [{"src": "src", "start": 0.0, "end": info.duration}]}
    jobs = [("src", 0.0, info.duration, 0.0)]
    fp = cp.plan_format(plan, jobs, width, height, fps, reframe=reframe)
    from .faces import detect
    det = detect(path, cp.load_format()["reframe"]["fps"])
    times = frame_times(info.duration, n)
    thumbs = grab_frames(path, times, THUMB_W, exact=True)
    k = THUMB_W / info.width
    rows = []
    for t, img in zip(times, thumbs):
        img = (img * 255).astype(np.uint8).copy()
        th, tw = img.shape[:2]
        smp = min(det["samples"], key=lambda s: abs(s["t"] - t)) if det["samples"] else {"faces": []}
        for f in usable(smp["faces"]):
            x0, y0 = int((f["x"] - f["w"] / 2) * tw), int((f["y"] - f["h"] / 2) * th)
            cv2.rectangle(img, (x0, y0), (x0 + int(f["w"] * tw), y0 + int(f["h"] * th)), (60, 220, 60), 2)
        cx, cy, vw, vh = fp.clips[0].windows[0][min(int(t * fps), fp.clips[0].n - 1)] * k
        x0, y0 = cx - vw / 2, cy - vh / 2
        crop_h = th
        crop_w = max(2, round(crop_h * width / height))
        M = np.array([[crop_w / vw, 0, -x0 * crop_w / vw], [0, crop_h / vh, -y0 * crop_h / vh]])
        crop = cv2.warpAffine(img, M, (crop_w, crop_h), flags=cv2.INTER_LINEAR)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + vw) - 1, int(y0 + vh) - 1), (255, 210, 0), 2)
        cv2.putText(img, f"{int(t // 60)}:{t % 60:04.1f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2)
        rows.append(np.concatenate([img, np.full((th, 6, 3), 255, np.uint8), crop], axis=1))
    sep = np.full((6, rows[0].shape[1], 3), 255, np.uint8)
    grid = np.concatenate(sum(([r, sep] for r in rows), [])[:-1], axis=0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return Path(out)


def zones_sheet(files: list[str | Path], out: str | Path, n: int = 3, platforms: list[dict] | None = None,
                height: int = 480) -> Path:
    """Сетка: по строке на версию, по n кадров — с опасными зонами платформы (красным) и подписью.

    Платформа — из имени файла (reels.mp4, tiktok.mp4…) или по порядку из platforms.
    """
    import cv2
    from . import platforms as pf
    from .look import frame_times, grab_frames
    rows = []
    for k, path in enumerate(files):
        p = platforms[k] if platforms else pf.get(Path(path).stem.split("_")[0])
        info = probe(path)
        times = frame_times(info.duration, n)
        w = max(2, round(height * info.width / info.height))
        thumbs = grab_frames(path, times, w, exact=True)
        cells = []
        for t, img in zip(times, thumbs):
            img = (img * 255).astype(np.uint8).copy()
            th, tw = img.shape[:2]
            over = img.copy()
            for x0, y0, x1, y1 in pf.zone_rects(p, tw, th).values():
                cv2.rectangle(over, (int(x0), int(y0)), (int(x1), int(y1)), (230, 40, 40), -1)
            img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
            s = p["safe"]
            cv2.rectangle(img, (int(s["left"] * tw), int(s["top"] * th)),
                          (int((1 - s["right"]) * tw), int((1 - s["bottom"]) * th)), (255, 60, 60), 1)
            label = f"{p['name']} {int(t // 60)}:{t % 60:04.1f}"
            cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cells += [img, np.full((th, 6, 3), 255, np.uint8)]
        rows.append(np.concatenate(cells[:-1], axis=1))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    sep = np.full((6, width, 3), 255, np.uint8)
    grid = np.concatenate(sum(([r, sep] for r in rows), [])[:-1], axis=0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return Path(out)

"""Сведения о медиафайлах через ffprobe."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

COMMON_FPS = (24, 25, 30, 50, 60)


@dataclass
class MediaInfo:
    path: str
    duration: float
    width: int  # уже с учётом поворота (как увидит зритель)
    height: int
    fps: float
    has_audio: bool


def _rotation(stream: dict) -> int:
    rot = stream.get("tags", {}).get("rotate")
    if rot is not None:
        return int(float(rot)) % 360
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            return int(float(sd["rotation"])) % 360
    return 0


def snap_fps(raw: float) -> int:
    """Телефоны пишут VFR (29.97, 30.02…) — приводим к ближайшей стандартной частоте."""
    return min(COMMON_FPS, key=lambda f: abs(f - raw)) if raw > 0 else 30


def probe(path: str | Path, need_video: bool = True) -> MediaInfo:
    """need_video=False — годится и чистый звук (.wav, .m4a): размеры и fps тогда 0."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        check=True, capture_output=True, text=True,
    ).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        if need_video:
            raise ValueError(f"{path}: нет видеодорожки")
        return MediaInfo(path=str(path), duration=float(data["format"].get("duration") or 0),
                         width=0, height=0, fps=0.0,
                         has_audio=any(s.get("codec_type") == "audio" for s in streams))
    w, h = int(video["width"]), int(video["height"])
    if _rotation(video) in (90, 270):
        w, h = h, w
    rate = video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1"
    try:
        fps = float(Fraction(rate)) if rate != "0/0" else 30.0
    except (ValueError, ZeroDivisionError):
        fps = 30.0
    return MediaInfo(
        path=str(path),
        duration=float(data["format"].get("duration") or video.get("duration") or 0),
        width=w,
        height=h,
        fps=fps,
        has_audio=any(s.get("codec_type") == "audio" for s in streams),
    )

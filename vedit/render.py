"""Сборка ролика по плану.

Каждый кусок кодируется отдельно (точный рез, без утечки памяти на длинных видео),
затем куски склеиваются без перекодирования видео. Звук между этапами — PCM,
чтобы на стыках не было щелчков и рассинхрона от AAC.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .media import probe, snap_fps

FADE = 0.012  # микро-фейд звука на каждом стыке — убирает щелчки


def _even(x: int) -> int:
    return x - x % 2


def _run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("ffmpeg упал:\n" + " ".join(cmd) + "\n" + res.stderr[-2000:])


def clip_cmd(src: str, start: float, dur: float, width: int, height: int, fps: int,
             has_audio: bool, out: str) -> list[str]:
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,"
          f"fps={fps},format=yuv420p,setsar=1")
    fade_out = max(dur - FADE, 0)
    af = (f"aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo,"
          f"afade=t=in:d={FADE},afade=t=out:st={fade_out:.4f}:d={FADE},apad,atrim=0:{dur:.4f}")
    cmd = ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.4f}", "-t", f"{dur:.4f}", "-i", src]
    audio_in = "0:a:0"
    if not has_audio:
        cmd += ["-f", "lavfi", "-t", f"{dur:.4f}", "-i", "anullsrc=r=48000:cl=stereo"]
        audio_in = "1:a"
    cmd += [
        "-filter_complex", f"[0:v:0]{vf}[v];[{audio_in}]{af}[a]",
        "-map", "[v]", "-map", "[a]", "-t", f"{dur:.4f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", str(fps * 2),
        "-c:a", "pcm_s16le", out,
    ]
    return cmd


def render(plan: dict, out: str | Path, width: int | None = None, height: int | None = None,
           fps: int | None = None, workers: int | None = None) -> dict:
    sources = plan["sources"]
    infos = {tag: probe(path) for tag, path in sources.items()}
    if not plan["clips"]:
        raise ValueError("в плане нет ни одного куска")
    first = infos[plan["clips"][0]["src"]]
    width = _even(width or first.width)
    height = _even(height or first.height)
    fps = fps or snap_fps(first.fps)

    # Режем строго по сетке кадров — иначе звук и видео разъедутся на сотнях стыков.
    jobs = []
    for c in plan["clips"]:
        s = round(c["start"] * fps) / fps
        e = round(c["end"] * fps) / fps
        if e - s >= 1 / fps:
            jobs.append((c["src"], s, e - s))

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with tempfile.TemporaryDirectory(prefix="vedit_") as tmp:
        parts = [str(Path(tmp) / f"clip_{i:04d}.mkv") for i in range(len(jobs))]
        cmds = [clip_cmd(sources[tag], s, d, width, height, fps, infos[tag].has_audio, p)
                for (tag, s, d), p in zip(jobs, parts)]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(_run, cmds))

        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
        _run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
              "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)])

    result = probe(out)
    return {"output": str(out), "duration": round(result.duration, 2), "width": width,
            "height": height, "fps": fps, "clips": len(jobs)}

"""Сборка ролика по плану.

Каждый кусок кодируется отдельно (точный рез, без утечки памяти на длинных видео),
затем куски склеиваются без перекодирования видео. Звук между этапами — PCM,
чтобы на стыках не было щелчков и рассинхрона от AAC.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .media import probe, snap_fps

FADE = 0.012  # микро-фейд звука на каждом стыке — убирает щелчки


def _even(x: int) -> int:
    return x - x % 2


def _run(cmd: list[str], cwd: str | None = None) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError("ffmpeg упал:\n" + " ".join(cmd) + "\n" + res.stderr[-2000:])
    return res.stderr


def clip_cmd(src: str, start: float, dur: float, width: int, height: int, fps: int,
             has_audio: bool, out: str, look: str | None = None) -> list[str]:
    # Цвет (готовый фильтр из look.prepare_luts) — после уменьшения (меньше пикселей)
    # и до полей (чёрные поля не красим).
    look = f"{look}," if look else ""
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,{look}"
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


FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"


def output_params(plan: dict, width: int | None = None, height: int | None = None,
                  fps: int | None = None) -> tuple[int, int, int]:
    """Размер и fps результата: заданные явно или как у первого куска."""
    if not plan["clips"]:
        raise ValueError("в плане нет ни одного куска")
    if width and height and fps:
        return _even(width), _even(height), fps
    first = probe(plan["sources"][plan["clips"][0]["src"]])
    return _even(width or first.width), _even(height or first.height), fps or snap_fps(first.fps)


def timeline(plan: dict, fps: int) -> list[tuple[str, float, float, float]]:
    """Куски на сетке кадров: (тег, начало в исходнике, длительность, начало в результате).

    Режем строго по сетке кадров — иначе звук и видео разъедутся на сотнях стыков.
    Этой же функцией пользуются субтитры, чтобы попасть в слова до кадра.
    """
    out, pos = [], 0.0
    for c in plan["clips"]:
        s = round(c["start"] * fps) / fps
        e = round(c["end"] * fps) / fps
        if e - s >= 1 / fps:
            out.append((c["src"], s, e - s, pos))
            pos += e - s
    return out


def render(plan: dict, out: str | Path, width: int | None = None, height: int | None = None,
           fps: int | None = None, workers: int | None = None,
           subs: str | Path | None = None, audio: str = "voice",
           denoise: str | None = None, look: str | None = None,
           look_wb: float | None = None) -> dict:
    from . import audio as au
    from .look import prepare_luts

    # Свет и цвет: по умолчанию автокоррекция; для записи экрана (--audio screen) — не трогаем.
    look = look or ("off" if audio == "screen" else "auto")

    preset, target = au.load_preset(audio)
    level = denoise or preset.get("denoise") or "off"
    sources = plan["sources"]
    infos = {tag: probe(path) for tag, path in sources.items()}
    width, height, fps = output_params(plan, width, height, fps)
    jobs = timeline(plan, fps)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with tempfile.TemporaryDirectory(prefix="vedit_") as tmp:
        ranges: dict[str, list[tuple[float, float]]] = {}
        for tag, s, d, _ in jobs:
            ranges.setdefault(tag, []).append((s, s + d))
        luts, look_report = prepare_luts({t: sources[t] for t in ranges}, look, tmp, ranges,
                                         width=width, wb=look_wb)
        parts = [str(Path(tmp) / f"clip_{i:04d}.mkv") for i in range(len(jobs))]
        cmds = [clip_cmd(sources[tag], s, d, width, height, fps, infos[tag].has_audio, p,
                         luts.get(tag))
                for (tag, s, d, _), p in zip(jobs, parts)]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(_run, cmds))

        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
        concat = ["-f", "concat", "-safe", "0", "-i", str(listing)]

        # Звук: шумоподавление подстраивается под самый шумный из использованных исходников.
        floor = None
        if level != "off" or preset.get("leveler"):
            used = {tag for tag, *_ in jobs if infos[tag].has_audio}
            floors = [f for f in (au.noise_floor(sources[t]) for t in sorted(used)) if f is not None]
            floor = max(floors) if floors else None
        if level != "off" and au.DENOISE[level]["rnn_mix"]:
            shutil.copy(au.ensure_rnn_model(), Path(tmp) / au.RNN_FILE)
        chain = au.build_chain(preset, level, floor)
        lag = au.estimate_lag(concat, chain, cwd=tmp)
        chain = au.compensate(chain, lag)
        af, before, measured = au.prepare(concat, chain, target, cwd=tmp)
        if subs:
            # Субтитры вжигаются при склейке — видео перекодируется один раз.
            # Файлы под простыми именами во временной папке: пути с «:» и пробелами
            # ломают синтаксис фильтров ffmpeg.
            shutil.copy(subs, Path(tmp) / "subs.ass")
            (Path(tmp) / "fonts").symlink_to(FONTS_DIR, target_is_directory=True)
            vf = "subtitles=subs.ass:fontsdir=fonts"
            video = ["-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                     "-pix_fmt", "yuv420p"]
        else:
            video = ["-c:v", "copy"]
        log = _run(["ffmpeg", "-y", "-hide_banner", "-nostats", "-v", "info", *concat, *video, "-af", af,
              "-c:a", "aac", "-b:a", "192k", "-ar", str(au.SR), "-movflags", "+faststart",
              str(out.resolve())], cwd=tmp)

    result = probe(out)
    return {"output": str(out), "duration": round(result.duration, 2), "width": width,
            "height": height, "fps": fps, "clips": len(jobs), "subtitles": str(subs) if subs else None,
            "look": look_report,
            "audio": {"preset": audio, "denoise": level,
                      "noise_floor_dbfs": round(floor, 1) if floor is not None else None,
                      "latency_ms": round(lag * 1000, 1),
                      "loudnorm_mode": au.parse_loudnorm(log).get("normalization_type"),
                      "before": {"lufs": float(before["input_i"]), "peak_dbtp": float(before["input_tp"])},
                      "after": au.loudness(out)}}

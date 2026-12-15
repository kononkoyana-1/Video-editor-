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


def audio_filter(dur: float) -> str:
    fade_out = max(dur - FADE, 0)
    return (f"aresample=48000,aformat=sample_fmts=s16:channel_layouts=stereo,"
            f"afade=t=in:d={FADE},afade=t=out:st={fade_out:.4f}:d={FADE},apad,atrim=0:{dur:.4f}")


def clip_cmd(src: str, start: float, dur: float, width: int, height: int, fps: int,
             has_audio: bool, out: str, look: str | None = None, cover: bool = False) -> list[str]:
    # Цвет (готовый фильтр из look.prepare_luts) — после уменьшения (меньше пикселей)
    # и до полей (чёрные поля не красим). cover — кадр заполняется целиком, лишнее по краям
    # обрезается по центру (--reframe center); иначе — вписывается с полями.
    look = f"{look}," if look else ""
    if cover:
        # сначала обрезать, потом уменьшать: иначе 16:9 раздувается до 3413×1920 — втрое дольше
        geom = (f"crop='min(iw,ih*{width}/{height})':'min(ih,iw*{height}/{width})',"
                f"scale={width}:{height},{look}")
    else:
        geom = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,{look}"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color=black,")
    vf = f"{geom}fps={fps},format=yuv420p,setsar=1"
    af = audio_filter(dur)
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


def _format_report(fp, reframe: str, t_plan: float, t_clips: float, width: int, height: int) -> dict:
    if fp is None:
        return {"reframe": reframe, "pipeline": "ffmpeg", "clips_s": round(t_clips, 1)}
    rep = dict(fp.report)
    rep.update(pipeline="python", plan_s=round(t_plan, 1), clips_s=round(t_clips, 1),
               panels=[{"role": p.role, "view": p.view, "rect": [p.x, p.y, p.w, p.h], "shape": p.shape}
                       for p in fp.panels], subs_band=fp.subs_band)
    return rep


def render(plan: dict, out: str | Path, width: int | None = None, height: int | None = None,
           fps: int | None = None, workers: int | None = None,
           subs: str | Path | None = None, audio: str = "voice",
           denoise: str | None = None, look: str | None = None,
           look_wb: float | None = None, reframe: str | None = None, layout: str | None = None,
           screen: list[str] | None = None, camera: list[str] | None = None,
           sync: float | None = None, zooms: list[str] | None = None,
           zoom_style: str | None = None) -> dict:
    import time
    from . import audio as au
    from . import compose as cp
    from .look import prepare_luts

    # Свет и цвет: по умолчанию автокоррекция; для записи экрана (--audio screen) — не трогаем.
    # В раскладках экран узнаётся сам и не трогается, а камера правится.
    look = look or ("auto" if layout else "off" if audio == "screen" else "auto")
    reframe = reframe or "auto"

    preset, target = au.load_preset(audio)
    level = denoise or preset.get("denoise") or "off"
    sources = plan["sources"]
    infos = {tag: probe(path) for tag, path in sources.items()}
    width, height, fps = output_params(plan, width, height, fps)
    jobs = timeline(plan, fps)

    t_start = time.time()
    fp = None
    if cp.needs_pipe(plan, width, height, reframe, layout, zooms or []):
        fp = cp.plan_format(plan, jobs, width, height, fps, reframe=reframe, layout=layout,
                            screen=screen, camera=camera, sync=sync, zooms=zooms,
                            zoom_style=zoom_style)
    t_plan = time.time() - t_start

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with tempfile.TemporaryDirectory(prefix="vedit_") as tmp:
        ranges: dict[str, list[tuple[float, float]]] = {}
        for tag, s, d, _ in jobs:
            ranges.setdefault(tag, []).append((s, s + d))
        look_src = {t: sources[t] for t in ranges}
        widths = None
        if fp is not None:
            # Python-сборка: цвет — по кадру исходника целиком, до кадрирования
            for tag, (path, off) in fp.companions.items():
                key = f"pair:{Path(path).name}"
                look_src[key] = path
                ranges.setdefault(key, []).extend((s + off, s + off + d) for t, s, d, _ in jobs if t == tag)
            widths = {k: fp.sizes[p][0] for k, p in look_src.items()}
        luts, look_report = prepare_luts(look_src, look, tmp, ranges, width=width, wb=look_wb,
                                         widths=widths)
        parts = [str(Path(tmp) / f"clip_{i:04d}.mkv") for i in range(len(jobs))]
        if fp is not None:
            looks = {look_src[k]: f for k, f in luts.items()}
            log = str(Path(tmp) / "compose.log")
            tasks = [lambda i=i, tag=tag, d=d, p=p: cp.render_clip(
                         fp, i, sources[tag], infos[tag].has_audio, p, audio_filter(fp.clips[i].dur),
                         looks, log)
                     for i, ((tag, s, d, _), p) in enumerate(zip(jobs, parts))]
        else:
            def cover(tag: str) -> bool:
                i = infos[tag]
                return reframe == "center" and cp._source_view(i.width, i.height, width, height,
                                                               "center") == "center"
            cmds = [clip_cmd(sources[tag], s, d, width, height, fps, infos[tag].has_audio, p,
                             luts.get(tag), cover(tag))
                    for (tag, s, d, _), p in zip(jobs, parts)]
            tasks = [lambda c=c: _run(c) for c in cmds]
        t_clips = time.time()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda f: f(), tasks))
        t_clips = time.time() - t_clips

        listing = Path(tmp) / "list.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
        concat = ["-f", "concat", "-safe", "0", "-i", str(listing)]

        # Звук: шумоподавление подстраивается под самый шумный из использованных исходников.
        floor = snr = None
        if level != "off" or preset.get("leveler"):
            used = {tag for tag, *_ in jobs if infos[tag].has_audio}
            lvs = [x for x in (au.levels(sources[t]) for t in sorted(used)) if x is not None]
            if lvs:
                floor = max(f for f, _ in lvs)
                snr = min(sp - f for f, sp in lvs)  # самый шумный исходник решает
        if level != "off" and au.DENOISE[level]["rnn_mix"]:
            shutil.copy(au.ensure_rnn_model(), Path(tmp) / au.RNN_FILE)
        chain = au.build_chain(preset, level, floor, snr_db=snr)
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
            "format": _format_report(fp, reframe, t_plan, t_clips, width, height),
            "audio": {"preset": audio, "denoise": level,
                      "noise_floor_dbfs": round(floor, 1) if floor is not None else None,
                      "speech_over_noise_db": round(snr, 1) if snr is not None else None,
                      **({"noisy": "шумная запись: без экспандера пауз, порог выравнивателя — между фоном и речью"}
                         if snr is not None and snr < au.NOISY_SNR else {}),
                      "latency_ms": round(lag * 1000, 1),
                      "loudnorm_mode": au.parse_loudnorm(log).get("normalization_type"),
                      "before": {"lufs": float(before["input_i"]), "peak_dbtp": float(before["input_tp"])},
                      "after": au.loudness(out)}}

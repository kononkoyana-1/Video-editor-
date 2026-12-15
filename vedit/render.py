"""Сборка ролика по плану.

Три шага, которые переиспользует и пакетный экспорт (vedit/export.py):
1. **Куски** (`build_pieces`): каждый кусок кодируется отдельно (точный рез, без утечки памяти на
   длинных видео) — с цветом, кадрированием и зумами. Звук куска — PCM.
2. **Звук** (`process_audio`): склеенный звук всех кусков → обработка голоса → громкость (loudnorm в
   2 прохода) → один WAV. Звук между этапами — PCM, чтобы на стыках не было щелчков и рассинхрона от AAC.
3. **Склейка** (`finish`): куски склеиваются; видео перекодируется только если вжигаются субтитры
   (исходники второй раз не декодируются), звук — готовый WAV → AAC.
После склейки громкость готового файла перемеряется; промах больше 1 LU — звук пересобирается один раз.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .media import probe, snap_fps

FADE = 0.012  # микро-фейд звука на каждом стыке — убирает щелчки
LOUDNESS_TOLERANCE = 1.0  # LU: промах больше — звук пересобирается
FONTS_DIR = Path(__file__).resolve().parent.parent / "fonts"
DEFAULT_ENCODE = {"codec": "libx264", "profile": "high", "preset": "faster", "crf": 18,
                  "pix_fmt": "yuv420p", "faststart": True}
MUTE = "mute"  # --audio mute: беззвучная дорожка
SILENCE_DBTP = -90.0  # пик тише — считаем тишиной
DEFAULT_AUDIO_ENC = {"codec": "aac", "rate": 48000, "bitrate": "192k"}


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


def blur_fill(width: int, height: int, blur_scale: float = 0.04, darken: float = 0.45) -> str:
    """Кадр другой формы по центру, по бокам — он же, растянутый, размытый и затемнённый (не поля)."""
    sw, sh = max(4, round(width * blur_scale)), max(4, round(height * blur_scale))
    sw, sh = sw + sw % 2, sh + sh % 2
    return (f"split=2[bg0][fg0];"
            f"[bg0]scale={sw}:{sh}:force_original_aspect_ratio=increase:flags=area,crop={sw}:{sh},"
            f"gblur=sigma=1.5,colorchannelmixer=rr={darken}:gg={darken}:bb={darken},"
            f"scale={width}:{height}:flags=bilinear[bg1];"
            f"[fg0]scale={width}:{height}:force_original_aspect_ratio=decrease[fg1];"
            f"[bg1][fg1]overlay=(W-w)/2:(H-h)/2")


def clip_cmd(src: str, start: float, dur: float, width: int, height: int, fps: int,
             has_audio: bool, out: str, look: str | None = None, cover: bool = False,
             fill: str | None = None, look_first: bool = False) -> list[str]:
    """Кусок через ffmpeg (без слежения за лицом).

    cover — кадр заполняется целиком, лишнее по краям обрезается по центру (--reframe center);
    fill="blur" — вписан по центру на размытом фоне (16:9 из вертикального); иначе — с полями.
    Цвет (готовый фильтр из look.prepare_luts) — после уменьшения (меньше пикселей) и до полей;
    look_first — до всего, на кадре исходника (export: один фильтр на все формы кадра).
    """
    pre = f"{look}," if (look and look_first) else ""
    look = f"{look}," if (look and not look_first) else ""
    if cover:
        # сначала обрезать, потом уменьшать: иначе 16:9 раздувается до 3413×1920 — втрое дольше
        geom = (f"{pre}crop='min(iw,ih*{width}/{height})':'min(ih,iw*{height}/{width})',"
                f"scale={width}:{height},{look}")
    elif fill == "blur":
        geom = f"{pre}{look}{blur_fill(width, height)},"
    else:
        geom = (f"{pre}scale={width}:{height}:force_original_aspect_ratio=decrease,{look}"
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


def _format_report(fp, reframe: str, t_plan: float, t_clips: float, blur: list[str]) -> dict:
    if fp is None:
        rep = {"reframe": reframe, "pipeline": "ffmpeg", "clips_s": round(t_clips, 1)}
        if blur:
            rep["blur_fill"] = blur
        return rep
    rep = dict(fp.report)
    rep.update(pipeline="python", plan_s=round(t_plan, 1), clips_s=round(t_clips, 1),
               panels=[{"role": p.role, "view": p.view, "rect": [p.x, p.y, p.w, p.h], "shape": p.shape}
                       for p in fp.panels], subs_band=fp.subs_band)
    return rep


def ranges_of(jobs: list) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {}
    for tag, s, d, _ in jobs:
        out.setdefault(tag, []).append((s, s + d))
    return out


# ---------- 1. куски ----------

def build_pieces(plan: dict, jobs: list, infos: dict, width: int, height: int, fps: int, tmp: str, *,
                 look: str, look_wb: float | None = None, reframe: str = "auto",
                 layout: str | None = None, screen: list[str] | None = None,
                 camera: list[str] | None = None, sync: float | None = None,
                 zooms: list[str] | None = None, zoom_style: str | None = None,
                 luts: dict[str, str] | None = None, look_report: dict | None = None,
                 workers: int | None = None, prefix: str = "clip") -> tuple[list[str], dict, dict]:
    """Кодирует куски плана (видео + PCM). Возвращает (файлы кусков, отчёт цвета, отчёт формата).

    luts — готовые фильтры цвета по пути исходника (export: посчитаны один раз на все версии,
    применяются к кадру исходника до кадрирования); без них анализ цвета — здесь.
    """
    from . import compose as cp
    from .look import prepare_luts

    sources = plan["sources"]
    t0 = time.time()
    fp = None
    if cp.needs_pipe(plan, width, height, reframe, layout, zooms or []):
        fp = cp.plan_format(plan, jobs, width, height, fps, reframe=reframe, layout=layout,
                            screen=screen, camera=camera, sync=sync, zooms=zooms,
                            zoom_style=zoom_style)
    t_plan = time.time() - t0

    shared_luts = luts is not None
    if not shared_luts:
        ranges = ranges_of(jobs)
        look_src = {t: sources[t] for t in ranges}
        widths = None
        if fp is not None:
            # Python-сборка: цвет — по кадру исходника целиком, до кадрирования
            for tag, (path, off) in fp.companions.items():
                key = f"pair:{Path(path).name}"
                look_src[key] = path
                ranges.setdefault(key, []).extend((s + off, s + off + d) for t, s, d, _ in jobs if t == tag)
            widths = {k: fp.sizes[p][0] for k, p in look_src.items()}
        by_tag, look_report = prepare_luts(look_src, look, tmp, ranges, width=width, wb=look_wb,
                                           widths=widths)
        luts = {look_src[k]: f for k, f in by_tag.items()}

    parts = [str(Path(tmp) / f"{prefix}_{i:04d}.mkv") for i in range(len(jobs))]
    blur = []
    if fp is not None:
        log = str(Path(tmp) / f"{prefix}_compose.log")
        tasks = [lambda i=i, tag=tag, p=p: cp.render_clip(
                     fp, i, sources[tag], infos[tag].has_audio, p, audio_filter(fp.clips[i].dur),
                     luts, log)
                 for i, ((tag, s, d, _), p) in enumerate(zip(jobs, parts))]
    else:
        def view(tag: str) -> str:
            i = infos[tag]
            return cp._source_view(i.width, i.height, width, height, reframe)
        blur = sorted({tag for tag, *_ in jobs if view(tag) == "blur"})
        cmds = [clip_cmd(sources[tag], s, d, width, height, fps, infos[tag].has_audio, p,
                         luts.get(sources[tag]), cover=view(tag) == "center",
                         fill="blur" if view(tag) == "blur" else None, look_first=shared_luts)
                for (tag, s, d, _), p in zip(jobs, parts)]
        tasks = [lambda c=c: _run(c) for c in cmds]
    t_clips = time.time()
    workers = workers or max(1, (os.cpu_count() or 2) // 2)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda f: f(), tasks))
    t_clips = time.time() - t_clips
    return parts, look_report, _format_report(fp, reframe, t_plan, t_clips, blur)


def concat_args(parts: list[str], tmp: str, name: str = "list") -> list[str]:
    listing = Path(tmp) / f"{name}.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts), encoding="utf-8")
    return ["-f", "concat", "-safe", "0", "-i", str(listing)]


# ---------- 2. звук ----------

def source_levels(sources: dict[str, str], infos: dict, tags, cache: dict | None = None
                  ) -> tuple[float | None, float | None]:
    """(уровень фона, речь над фоном) по самому шумному из использованных исходников."""
    from . import audio as au
    cache = {} if cache is None else cache
    lvs = []
    for t in sorted(tags):
        if not infos[t].has_audio:
            continue
        path = sources[t]
        if path not in cache:
            cache[path] = au.levels(path)
        if cache[path] is not None:
            lvs.append(cache[path])
    if not lvs:
        return None, None
    return max(f for f, _ in lvs), min(sp - f for f, sp in lvs)  # самый шумный исходник решает


def process_audio(parts: list[str], jobs: list, sources: dict, infos: dict, tmp: str, *,
                  audio: str = "voice", denoise: str | None = None, target: dict | None = None,
                  levels_cache: dict | None = None, name: str = "audio") -> tuple[str, dict]:
    """Звук всех кусков → обработка → громкость (2 прохода loudnorm) → WAV. Возвращает (WAV, отчёт).

    audio="mute" — тишина той же длины (звук кладут на платформе): без обработки и громкости.
    """
    from . import audio as au

    if audio == MUTE:
        concat = concat_args(parts, tmp, f"{name}_list")
        wav = str(Path(tmp) / f"{name}.wav")
        _run(["ffmpeg", "-y", "-hide_banner", "-nostats", "-v", "error", *concat, "-vn", "-af", "volume=0",
              "-c:a", "pcm_s16le", "-ar", str(au.SR), "-ac", "2", wav], cwd=tmp)
        return wav, {"preset": MUTE, "mute": True,
                     "note": "звук выключен: тишина на всю длину, музыку кладут на платформе"}

    preset, loud = au.load_preset(audio)
    target = {**loud, **(target or {})}
    level = denoise or preset.get("denoise") or "off"
    concat = concat_args(parts, tmp, f"{name}_list")
    floor = snr = None
    if level != "off" or preset.get("leveler"):
        floor, snr = source_levels(sources, infos, {t for t, *_ in jobs}, levels_cache)
    if level != "off" and au.DENOISE[level]["rnn_mix"]:
        shutil.copy(au.ensure_rnn_model(), Path(tmp) / au.RNN_FILE)
    t0 = time.time()
    chain = au.build_chain(preset, level, floor, snr_db=snr)
    lag = au.estimate_lag(concat, chain, cwd=tmp)
    chain = au.compensate(chain, lag)
    af, before, measured = au.prepare(concat, chain, target, cwd=tmp)
    wav = str(Path(tmp) / f"{name}.wav")
    log = _run(["ffmpeg", "-y", "-hide_banner", "-nostats", "-v", "info", *concat, "-vn", "-af", af,
                "-c:a", "pcm_s24le", "-ar", str(au.SR), wav], cwd=tmp)
    rep = {"preset": audio, "denoise": level,
           "noise_floor_dbfs": round(floor, 1) if floor is not None else None,
           "speech_over_noise_db": round(snr, 1) if snr is not None else None,
           **({"noisy": "шумная запись: без экспандера пауз, порог выравнивателя — между фоном и речью"}
              if snr is not None and snr < au.NOISY_SNR else {}),
           "latency_ms": round(lag * 1000, 1),
           "loudnorm_mode": au.parse_loudnorm(log).get("normalization_type"),
           "target": {"I": target["I"], "TP": target["TP"]},
           "before": {"lufs": float(before["input_i"]), "peak_dbtp": float(before["input_tp"])},
           "time_s": round(time.time() - t0, 1)}
    return wav, rep


# ---------- 3. склейка ----------

def video_args(enc: dict | None, fps: int) -> list[str]:
    e = {**DEFAULT_ENCODE, **(enc or {})}
    out = ["-c:v", e["codec"], "-preset", str(e["preset"]), "-crf", str(e["crf"]), "-pix_fmt", e["pix_fmt"]]
    if e.get("profile"):
        out += ["-profile:v", str(e["profile"])]
    if e.get("maxrate"):
        out += ["-maxrate", str(e["maxrate"]), "-bufsize", str(e.get("bufsize") or e["maxrate"])]
    return out + ["-g", str(fps * 2)]


def finish(parts: list[str], wav: str, out: str | Path, tmp: str, fps: int, *, subs: str | Path | None = None,
           enc: dict | None = None, audio_enc: dict | None = None, name: str = "final") -> None:
    """Склейка кусков + готовый звук. Субтитры вжигаются здесь (видео перекодируется один раз);
    без субтитров видео копируется как есть."""
    a = {**DEFAULT_AUDIO_ENC, **(audio_enc or {})}
    concat = concat_args(parts, tmp, f"{name}_list")
    if subs:
        # Файлы под простыми именами во временной папке: пути с «:» и пробелами
        # ломают синтаксис фильтров ffmpeg.
        shutil.copy(subs, Path(tmp) / f"{name}.ass")
        fonts = Path(tmp) / "fonts"
        if not fonts.exists():
            fonts.symlink_to(FONTS_DIR, target_is_directory=True)
        video = ["-vf", f"subtitles={name}.ass:fontsdir=fonts", *video_args(enc, fps)]
    else:
        video = ["-c:v", "copy"]
    _run(["ffmpeg", "-y", "-hide_banner", "-nostats", "-v", "error", *concat, "-i", wav,
          "-map", "0:v:0", "-map", "1:a:0", *video, "-c:a", a["codec"], "-b:a", str(a["bitrate"]),
          "-ar", str(a["rate"]), "-shortest", "-movflags", "+faststart", str(Path(out).resolve())], cwd=tmp)


def remux_audio(out: str | Path, wav: str, tmp: str, audio_enc: dict | None = None) -> None:
    """Заменить звук в готовом файле (видео не перекодируется)."""
    a = {**DEFAULT_AUDIO_ENC, **(audio_enc or {})}
    out = Path(out)
    fixed = Path(tmp) / f"remux{out.suffix}"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
          "-c:v", "copy", "-c:a", a["codec"], "-b:a", str(a["bitrate"]), "-ar", str(a["rate"]),
          "-shortest", "-movflags", "+faststart", str(fixed)])
    shutil.move(str(fixed), str(out))


def check_loudness(out: str | Path, target: dict) -> tuple[dict, bool]:
    """Замер готового файла; True — в допуске (±1 LU, пик не выше цели + 0.5)."""
    from .audio import loudness
    m = loudness(out)
    ok = (abs(m["integrated_lufs"] - target["I"]) <= LOUDNESS_TOLERANCE
          and m["true_peak_dbtp"] <= target["TP"] + 0.5)
    return m, ok


def verify_audio(outs: list[Path], audio_rep: dict, redo, tmp: str, audio_enc: dict | None = None) -> None:
    """Перемерить готовые файлы; промах — пересобрать звук один раз (redo() → новый WAV) и заменить.

    Пишет в audio_rep: after (замер), при пересборке — retry (что было и что стало).
    Сбой ловился так: 1 рендер из 9 одного плана дал −15.94 LUFS вместо −14.01 (причина не найдена).
    """
    if audio_rep.get("mute"):
        from .audio import loudness
        peaks = {Path(o).name: loudness(o)["true_peak_dbtp"] for o in outs}
        peaks = {k: (None if v == float("-inf") else v) for k, v in peaks.items()}  # −inf — не JSON
        audio_rep["after"] = {"silent": all(p is None or p <= SILENCE_DBTP for p in peaks.values()),
                              "true_peak_dbtp": peaks}
        audio_rep["ok"] = audio_rep["after"]["silent"]
        return
    target = audio_rep["target"]
    checks = {str(o): check_loudness(o, target) for o in outs}
    bad = [o for o in outs if not checks[str(o)][1]]
    if bad:
        wav, rep2 = redo()
        for o in bad:
            remux_audio(o, wav, tmp, audio_enc)
        retry = {}
        for o in bad:
            was = checks[str(o)][0]
            checks[str(o)] = check_loudness(o, target)
            retry[Path(o).name] = {"was": was, "now": checks[str(o)][0], "ok": checks[str(o)][1]}
        audio_rep["retry"] = {"note": f"громкость мимо цели больше чем на {LOUDNESS_TOLERANCE:g} LU — "
                                      "звук пересобран один раз", "files": retry,
                              "loudnorm_mode": rep2.get("loudnorm_mode")}
    audio_rep["after"] = {Path(o).name: checks[str(o)][0] for o in outs} if len(outs) > 1 \
        else checks[str(outs[0])][0]
    audio_rep["ok"] = all(checks[str(o)][1] for o in outs)


# ---------- всё вместе ----------

def render(plan: dict, out: str | Path, width: int | None = None, height: int | None = None,
           fps: int | None = None, workers: int | None = None,
           subs: str | Path | None = None, audio: str = "voice",
           denoise: str | None = None, look: str | None = None,
           look_wb: float | None = None, reframe: str | None = None, layout: str | None = None,
           screen: list[str] | None = None, camera: list[str] | None = None,
           sync: float | None = None, zooms: list[str] | None = None,
           zoom_style: str | None = None) -> dict:
    # Свет и цвет: по умолчанию автокоррекция; для записи экрана (--audio screen) — не трогаем.
    # В раскладках экран узнаётся сам и не трогается, а камера правится.
    look = look or ("auto" if layout else "off" if audio == "screen" else "auto")
    reframe = reframe or "auto"
    sources = plan["sources"]
    infos = {tag: probe(path) for tag, path in sources.items()}
    width, height, fps = output_params(plan, width, height, fps)
    jobs = timeline(plan, fps)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="vedit_") as tmp:
        parts, look_report, fmt = build_pieces(
            plan, jobs, infos, width, height, fps, tmp, look=look, look_wb=look_wb, reframe=reframe,
            layout=layout, screen=screen, camera=camera, sync=sync, zooms=zooms,
            zoom_style=zoom_style, workers=workers)
        levels_cache: dict = {}

        def redo(name="audio"):
            return process_audio(parts, jobs, sources, infos, tmp, audio=audio, denoise=denoise,
                                 levels_cache=levels_cache, name=name)
        wav, audio_rep = redo()
        finish(parts, wav, out, tmp, fps, subs=subs)
        verify_audio([out], audio_rep, lambda: redo("audio_retry"), tmp)

    result = probe(out)
    return {"output": str(out), "duration": round(result.duration, 2), "width": width,
            "height": height, "fps": fps, "clips": len(jobs), "subtitles": str(subs) if subs else None,
            "time_s": round(time.time() - t0, 1), "look": look_report, "format": fmt, "audio": audio_rep}

"""vedit — командная строка. Каждая команда делает один шаг конвейера."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}


def _dump(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def cmd_probe(a) -> None:
    from .media import probe
    _dump([vars(probe(f)) for f in a.files])


def _transcript_path(video: Path, out_dir: Path | None) -> Path:
    base = out_dir or video.parent.parent / "work"
    return base / f"{video.stem}.json"


def cmd_transcribe(a) -> None:
    from .transcribe import choose_model, transcribe
    out_dir = Path(a.out_dir) if a.out_dir else None
    for f in a.files:
        video = Path(f)
        out = _transcript_path(video, out_dir)
        if out.exists() and not a.force and out.stat().st_mtime > video.stat().st_mtime:
            print(f"✓ {out} (уже есть; --force чтобы пересчитать)")
            continue
        model, why = choose_model(video, None if a.model == "auto" else a.model)
        print(f"… {video.name}: расшифровка, модель {model} — {why}", flush=True)
        t = transcribe(video.resolve(), out, model_name=model, verbatim=not a.no_verbatim)
        print(f"✓ {out}: слов {len(t['words'])}, {t['duration']:.1f} c")
        for d in t.get("dropped", []):
            print(f"  ✗ выброшено ({d['reason']}) {d['start']:.1f}–{d['end']:.1f}: {d['text']}")


def cmd_text(a) -> None:
    from .plan import load_fillers, render_text
    from .transcribe import load
    fillers = load_fillers(a.fillers)
    print("\n\n".join(render_text(load(p), fillers, a.max_gap) for p in a.transcripts))


def _platforms(spec):
    from .platforms import parse_list
    return parse_list(spec)


def cmd_length(a) -> None:
    from .plan import TEMPOS, length_report, load_fillers, parse_drops
    from .transcribe import load
    gaps = {f"--max-gap {g:g}": g for g in a.max_gap} if a.max_gap else TEMPOS
    rep = length_report([load(p) for p in a.transcripts], a.select or None, parse_drops(a.drop or []),
                        load_fillers(a.fillers), gaps, a.pad, _platforms(a.platform))
    line = rep.pop("line")
    _dump(rep)
    print(line)


def cmd_plan(a) -> None:
    from .plan import build_plan, load_fillers, parse_drops, target_report
    from .transcribe import load
    plan = build_plan(
        [load(p) for p in a.transcripts], selects=a.select or None,
        drops=parse_drops(a.drop or []), fillers=load_fillers(a.fillers),
        cut_always=not a.keep_fillers, max_gap=a.max_gap, pad=a.pad,
    )
    if not a.no_refine:
        from .plan import source_tag
        from .refine import load_envelope, refine_plan
        by_tag = {source_tag(t): t for t in (load(p) for p in a.transcripts)}
        envs = {tag: load_envelope(t["source"]) for tag, t in by_tag.items()}
        refine_plan(plan, by_tag, envs)
    plan["transcripts"] = {Path(t).stem: str(Path(t).resolve()) for t in a.transcripts}
    if a.target:
        plan["target"] = a.target
        plan["stats"]["target"] = target_report(plan["stats"]["duration_out"], a.target, a.max_gap)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    _dump({"plan": a.out, **plan["stats"]})
    if a.target:
        t = plan["stats"]["target"]
        print(f"Длительность {t['duration']:.1f} с против цели {a.target:g} с ({t['diff_pct']:+.0f} %)"
              + ("" if t["ok"] else f" — {t['hint']}"))


def cmd_subs(a) -> None:
    from .render import output_params
    from .subtitles import make_subs, parse_fixes
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    platform = None
    if a.platform:
        from .platforms import get
        platform = get(a.platform)
        a.width, a.height = a.width or platform["width"], a.height or platform["height"]
        a.fps = a.fps or platform.get("fps")
    width, height, fps = output_params(plan, a.width, a.height, a.fps)
    text, groups = make_subs(plan, a.out, a.style, width, height, fps, parse_fixes(a.fix or []),
                             layout=a.layout, platform=platform,
                             highlight=False if a.no_highlight else None)
    print(text)
    print(f"\n✓ {a.out}: групп {len(groups)}, кадр {width}×{height}, {fps} fps")


def cmd_render(a) -> None:
    from .render import render
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    _dump(render(plan, a.out, a.width, a.height, a.fps, subs=a.subs, audio=a.audio,
                 denoise=a.denoise, look=a.look, look_wb=a.look_wb, reframe=a.reframe,
                 layout=a.layout, screen=a.screen, camera=a.camera, sync=a.sync,
                 zooms=a.zoom, zoom_style=a.zoom_style))


def _load_plan(path: str) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    plan["_path"] = str(path)
    return plan


def cmd_export(a) -> None:
    from .export import export
    from .subtitles import parse_fixes
    plans = {"*": _load_plan(a.plan)}
    for item in a.plan_for or []:
        name, _, path = item.partition("=")
        from .platforms import get
        plans[get(name)["name"]] = _load_plan(path)
    plats = _platforms(a.platform)
    if not plats:
        sys.exit("--platform: укажите платформы, например reels,tiktok,shorts,youtube")
    rep = export(plans, plats, a.out_dir, work_dir=a.work_dir, subs=not a.no_subs, style=a.style,
                 fixes=parse_fixes(a.fix or []), highlight=False if a.no_highlight else None,
                 audio=a.audio, denoise=a.denoise, look=a.look, look_wb=a.look_wb, reframe=a.reframe,
                 layout=a.layout, screen=a.screen, camera=a.camera, sync=a.sync, zooms=a.zoom,
                 zoom_style=a.zoom_style, cover=not a.no_cover)
    table = rep.pop("table")
    _dump(rep)
    print(table)
    if any("error" in v for v in rep["versions"].values()):
        sys.exit(1)


def cmd_sheet(a) -> None:
    from .preview import zones_sheet
    plats = _platforms(a.platform) or None
    print(f"✓ {zones_sheet(a.files, a.out, a.frames, plats)}")


def cmd_frame(a) -> None:
    from .faces import detect, summarize
    from .compose import load_format
    cfg = load_format()
    out = {}
    for f in a.files:
        res = detect(f, cfg["reframe"]["fps"])
        s = summarize(res, a.width / a.height)
        if a.full:
            s["samples"] = res["samples"]
        out[f] = s
    if a.preview:
        from .preview import frame_preview
        frame_preview(a.files[0], a.preview, a.frames, a.width, a.height)
    _dump(out)
    for f, s in out.items():
        print(f"{Path(f).name}: {s['verdict']}")
    if a.preview:
        print(f"✓ {a.preview}")


def cmd_look(a) -> None:
    from .look import analyze, load_presets, plan_corrections, preview
    presets = load_presets()
    stats = {f: analyze(f, a.frames, presets=presets) for f in a.files}
    corr = plan_corrections(stats, cfg=presets["correction"], wb=a.look_wb)
    for f, s in stats.items():
        s["correction"] = corr[f]
        if not a.full:
            s.pop("per_frame")
    if a.preview:
        preview(a.files[0], a.preview, a.styles.split(","), presets=presets, wb=a.look_wb)
    _dump(stats)
    for f, s in stats.items():
        print(f"{Path(f).name}: {s['verdict']}")
    if len(stats) > 1:
        print("correction посчитана для этих файлов вместе, как для одного ролика: они выровнены между собой.")
    if a.preview:
        print(f"✓ {a.preview}")


def cmd_loudness(a) -> None:
    from .audio import loudness
    _dump({f: loudness(f) for f in a.files})


def cmd_anim(a) -> None:
    from . import anim
    try:
        scene = anim.load_scene(a.scene)
    except anim.SceneError as e:
        sys.exit(f"✗ {a.scene}: {e}")
    if a.anim_cmd == "check":
        n = sum(1 for _ in _walk_layers(scene.layers))
        print(f"✓ {a.scene}: {scene.size[0]}×{scene.size[1]}, {scene.fps} к/с, {scene.duration:g} с, слоёв {n}")
    elif a.anim_cmd == "sheet":
        times = anim.sheet(scene, a.out, a.t or None, a.n, a.cols, a.width)
        print(f"✓ {a.out}: кадры на {', '.join(f'{t:g}' for t in times)} с")
    elif a.anim_cmd == "render":
        import time
        t0 = time.time()
        out = anim.render(scene, a.out, log=a.log, crf=a.crf)
        print(f"✓ {out}: {scene.duration:g} с, {scene.frames} кадров за {time.time() - t0:.1f} с")


def _walk_layers(layers):
    for L in layers:
        yield L
        yield from _walk_layers(L.get("children", []))


def cmd_auto(a) -> None:
    """Быстрый черновик без участия Claude: всё по умолчанию."""
    project = Path(a.project)
    videos = sorted(p for p in (project / "inputs").iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        sys.exit(f"нет видео в {project / 'inputs'}")
    work = project / "work"
    cmd_transcribe(argparse.Namespace(files=[str(v) for v in videos], out_dir=str(work),
                                      model=a.model, force=False, no_verbatim=False))
    transcripts = [str(work / f"{v.stem}.json") for v in videos]
    plan_path = str(work / "edit_plan.json")
    cmd_plan(argparse.Namespace(transcripts=transcripts, out=plan_path, select=None, drop=None,
                                fillers=a.fillers, keep_fillers=False, max_gap=a.max_gap,
                                pad=a.pad, no_refine=False, target=None))
    subs_path = str(work / "subs.ass")
    cmd_subs(argparse.Namespace(plan=plan_path, out=subs_path, style=None, fix=None,
                                width=None, height=None, fps=None, layout=None, platform=None,
                                no_highlight=False))
    cmd_render(argparse.Namespace(plan=plan_path, out=str(project / "output" / "draft.mp4"),
                                  width=None, height=None, fps=None, subs=subs_path,
                                  audio="voice", denoise=None, look=None, look_wb=None,
                                  reframe=None, layout=None, screen=None, camera=None, sync=None,
                                  zoom=None, zoom_style=None))


def main(argv: list[str] | None = None) -> None:
    from .plan import DEFAULT_FILLERS, DEFAULT_MAX_GAP, DEFAULT_PAD

    p = argparse.ArgumentParser(prog="vedit", description="Автомонтаж видео")
    sub = p.add_subparsers(dest="cmd", required=True)

    def gap_args(sp):
        sp.add_argument("--max-gap", type=float, default=DEFAULT_MAX_GAP,
                        help=f"паузы длиннее (с) вырезаются, по умолчанию {DEFAULT_MAX_GAP}")
        sp.add_argument("--pad", type=float, default=DEFAULT_PAD,
                        help=f"воздух вокруг слов на стыке (с), по умолчанию {DEFAULT_PAD}")
        sp.add_argument("--fillers", default=str(DEFAULT_FILLERS), help="словарь паразитов")

    sp = sub.add_parser("probe", help="параметры видео")
    sp.add_argument("files", nargs="+")
    sp.set_defaults(fn=cmd_probe)

    sp = sub.add_parser("transcribe", help="расшифровка с таймкодами слов")
    sp.add_argument("files", nargs="+")
    sp.add_argument("--out-dir", help="куда класть .json (по умолчанию <проект>/work)")
    sp.add_argument("--model", default="auto",
                    help="auto (по умолчанию: шумная запись — medium, иначе small) | tiny|base|small|medium|large-v3")
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--no-verbatim", action="store_true", help="не просить Whisper писать паразитов")
    sp.set_defaults(fn=cmd_transcribe)

    sp = sub.add_parser("text", help="расшифровка в удобном для чтения виде")
    sp.add_argument("transcripts", nargs="+")
    gap_args(sp)
    sp.set_defaults(fn=cmd_text)

    sp = sub.add_parser("plan", help="план монтажа: что остаётся в ролике")
    sp.add_argument("transcripts", nargs="+")
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--select", action="append",
                    help="кусок исходника в нужном порядке: тег | тег:нач-кон (сек). Можно много раз")
    sp.add_argument("--drop", action="append", help="вырезать слова: тег:12 | тег:12-15, через запятую")
    sp.add_argument("--keep-fillers", action="store_true", help="не резать «э/эм» автоматически")
    sp.add_argument("--no-refine", action="store_true",
                    help="не уточнять границы кусков по громкости звука (только тайминги Whisper)")
    sp.add_argument("--target", type=float, help="целевая длительность, с: план напечатает итог против неё")
    gap_args(sp)
    sp.set_defaults(fn=cmd_plan)

    sp = sub.add_parser("length", help="сколько длится исходник, чистая речь и ролик при каждом темпе")
    sp.add_argument("transcripts", nargs="+")
    sp.add_argument("--select", action="append", help="как в plan: посчитать только эти куски")
    sp.add_argument("--drop", action="append", help="как в plan")
    sp.add_argument("--max-gap", type=float, action="append",
                    help="свой темп (можно несколько); по умолчанию — динамичный/обычный/спокойный")
    sp.add_argument("--pad", type=float, default=DEFAULT_PAD)
    sp.add_argument("--fillers", default=str(DEFAULT_FILLERS))
    sp.add_argument("--platform", action="append", help="платформы: лимиты и рекомендуемые длительности")
    sp.set_defaults(fn=cmd_length)

    def size_args(sp):
        sp.add_argument("--width", type=int)
        sp.add_argument("--height", type=int)
        sp.add_argument("--fps", type=int)

    sp = sub.add_parser("subs", help="субтитры по плану → .ass + текст для вычитки")
    sp.add_argument("plan")
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--style", help="reels | screen | youtube (по умолчанию — по форме кадра)")
    sp.add_argument("--fix", action="append",
                    help="исправить слово: тег:5=Текст | тег:5-7=Текст | тег:5= (скрыть)")
    sp.add_argument("--layout", help="та же раскладка, что в render (pip | pip-full | split | screen): "
                    "субтитры встанут в её полосу и не закроют голову и экран")
    sp.add_argument("--platform", help="reels | tiktok | shorts | youtube | vk_clips: стиль, размер и "
                    "безопасные зоны платформы (presets/platforms.yaml)")
    sp.add_argument("--no-highlight", action="store_true", help="без подсветки текущего слова")
    size_args(sp)
    sp.set_defaults(fn=cmd_subs)

    sp = sub.add_parser("render", help="собрать ролик по плану")
    sp.add_argument("plan")
    sp.add_argument("-o", "--out", required=True)
    sp.add_argument("--subs", help="вжечь субтитры из .ass (сделать: vedit subs)")
    sp.add_argument("--audio", default="voice", help="звук: voice | screen | raw (presets/audio.yaml)")
    sp.add_argument("--denoise", choices=["off", "light", "strong"],
                    help="шумоподавление (по умолчанию — из пресета)")
    sp.add_argument("--look", help="свет и цвет: auto | off | natural | warm | cool | contrast | soft "
                    "(presets/look.yaml). По умолчанию auto, с --audio screen — off")
    sp.add_argument("--look-wb", type=float, help="сила поправки баланса белого 0…1 (по умолчанию 0.65; "
                    "0 — не трогать: тёплый интерьер, закат, задуманная атмосфера)")
    sp.add_argument("--reframe", choices=["auto", "center", "off"],
                    help="горизонтальный исходник в вертикальный кадр: auto — за лицом (по умолчанию), "
                    "center — по центру, off — целиком с полями. Исходник той же формы не трогается")
    sp.add_argument("--layout", help="экран + камера: pip | pip-full | split | screen (presets/format.yaml)")
    sp.add_argument("--screen", action="append",
                    help="запись экрана к плану по камере: ФАЙЛ (для всех дублей) | тег=ФАЙЛ")
    sp.add_argument("--camera", action="append",
                    help="запись камеры к плану по экрану: ФАЙЛ | тег=ФАЙЛ")
    sp.add_argument("--sync", type=float,
                    help="сдвиг парного файла, с (время в нём = время в исходнике + сдвиг); "
                    "по умолчанию — по звуку")
    sp.add_argument("--zoom", action="append",
                    help="наезд на слово-акцент: тег:N | тег:N=стиль (punch | soft | snap), через запятую")
    sp.add_argument("--zoom-style", help="стиль зумов по умолчанию (presets/format.yaml → zoom)")
    size_args(sp)
    sp.set_defaults(fn=cmd_render)

    sp = sub.add_parser("export", help="версии под несколько платформ за одну сборку (общий анализ и звук)")
    sp.add_argument("plan", help="план по умолчанию")
    sp.add_argument("--platform", action="append", required=True,
                    help="reels,tiktok,shorts,youtube,vk_clips (через запятую или несколько раз)")
    sp.add_argument("--plan-for", action="append",
                    help="свой план для платформы: youtube=work/plan_long.json (другая длительность)")
    sp.add_argument("-o", "--out-dir", required=True, help="папка результата: <платформа>.mp4, .render.json, обложки")
    sp.add_argument("--work-dir", help="куда класть субтитры версий (по умолчанию <out>/../work/export)")
    sp.add_argument("--no-subs", action="store_true")
    sp.add_argument("--style", help="стиль субтитров для всех версий (по умолчанию — стиль платформы)")
    sp.add_argument("--fix", action="append", help="как в subs")
    sp.add_argument("--no-highlight", action="store_true")
    sp.add_argument("--no-cover", action="store_true", help="не сохранять обложки")
    sp.add_argument("--audio", default="voice")
    sp.add_argument("--denoise", choices=["off", "light", "strong"])
    sp.add_argument("--look")
    sp.add_argument("--look-wb", type=float)
    sp.add_argument("--reframe", choices=["auto", "center", "off"])
    sp.add_argument("--layout")
    sp.add_argument("--screen", action="append")
    sp.add_argument("--camera", action="append")
    sp.add_argument("--sync", type=float)
    sp.add_argument("--zoom", action="append")
    sp.add_argument("--zoom-style")
    sp.set_defaults(fn=cmd_export)

    sp = sub.add_parser("sheet", help="сетка кадров версий с опасными зонами платформ (проверка глазами)")
    sp.add_argument("files", nargs="+", help="готовые версии: <платформа>.mp4")
    sp.add_argument("-o", "--out", required=True, help="PNG")
    sp.add_argument("-n", "--frames", type=int, default=3)
    sp.add_argument("--platform", action="append", help="платформы по порядку файлов (иначе — из имени файла)")
    sp.set_defaults(fn=cmd_sheet)

    sp = sub.add_parser("frame", help="лица в кадре: сколько людей, где, какого размера, когда пропадают")
    sp.add_argument("files", nargs="+")
    sp.add_argument("--preview", help="PNG: кадры с найденными лицами и окном 9:16 (для первого файла)")
    sp.add_argument("-n", "--frames", type=int, default=4, help="сколько кадров в --preview")
    sp.add_argument("--full", action="store_true", help="все кадры анализа (5 в секунду)")
    sp.add_argument("--width", type=int, default=1080, help="кадр результата (для окна в --preview)")
    sp.add_argument("--height", type=int, default=1920)
    sp.set_defaults(fn=cmd_frame)

    sp = sub.add_parser("look", help="свет и цвет: экспозиция, пересвет, баланс белого")
    sp.add_argument("files", nargs="+")
    sp.add_argument("-n", "--frames", type=int, default=15, help="сколько кадров смотреть (10–20)")
    sp.add_argument("--preview", help="сохранить PNG «до / после» (для одного файла)")
    sp.add_argument("--styles", default="natural",
                    help="стили для --preview через запятую, например natural,warm,contrast")
    sp.add_argument("--full", action="store_true", help="показать замеры по каждому кадру")
    sp.add_argument("--look-wb", type=float, help="сила поправки баланса белого 0…1 (по умолчанию 0.65; "
                    "0 — не трогать: тёплый интерьер, закат, задуманная атмосфера)")
    sp.set_defaults(fn=cmd_look)

    sp = sub.add_parser("loudness", help="громкость файла: LUFS, истинный пик, разброс")
    sp.add_argument("files", nargs="+")
    sp.set_defaults(fn=cmd_loudness)

    sp = sub.add_parser("anim", help="анимация из описания сцены (scene.yaml): проверка, кадры, рендер")
    asub = sp.add_subparsers(dest="anim_cmd", required=True)
    ap = asub.add_parser("check", help="проверить сцену: поля, ключи, файлы, шрифты")
    ap.add_argument("scene")
    ap = asub.add_parser("sheet", help="сетка уменьшенных кадров для проверки глазами")
    ap.add_argument("scene")
    ap.add_argument("-o", "--out", required=True, help="куда сохранить .jpg")
    ap.add_argument("-t", type=float, nargs="*", help="моменты (с); по умолчанию — равномерно")
    ap.add_argument("-n", type=int, default=12, help="сколько кадров, если -t не задан")
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--width", type=int, default=200, help="ширина одного кадра в сетке, px")
    ap = asub.add_parser("render", help="сцена → .mp4 (без звука)")
    ap.add_argument("scene")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--log", help="лог ffmpeg в файл")
    ap.add_argument("--crf", type=int, default=18)
    sp.set_defaults(fn=cmd_anim)

    sp = sub.add_parser("auto", help="черновик проекта целиком, без решений Claude")
    sp.add_argument("project")
    sp.add_argument("--model", default="auto")
    gap_args(sp)
    sp.set_defaults(fn=cmd_auto)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

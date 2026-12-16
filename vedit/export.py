"""Пакетный экспорт: одна сборка → версии под несколько платформ (этап 6).

Что общее и считается один раз:
- анализ лиц (по объединению кусков всех версий) и анализ цвета → LUT на исходник;
- звук плана: обработка голоса и оба прохода loudnorm — один WAV на план (и цель громкости);
- куски одной формы кадра и одного плана (Reels, TikTok, Shorts, VK — все 1080×1920) кодируются
  один раз; у версий разные только субтитры (свои безопасные зоны) — они вжигаются при склейке,
  исходники второй раз не декодируются.
Разная длительность по платформам — разные планы (plan_for), анализ всё равно общий.
Ошибка одной версии не роняет остальные: она попадает в отчёт.
"""

from __future__ import annotations

import json
import tempfile
import time
import traceback
from pathlib import Path

from . import platforms as pf
from .media import probe
from .render import (build_pieces, finish, output_params, process_audio, ranges_of, timeline,
                     verify_audio)


def _union(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(ranges):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def check_version(out: Path, p: dict, style: dict | None, target: float | None,
                  face_fps: float = 2.0, subs_times: list[tuple[float, float]] | None = None) -> dict:
    """Проверки готовой версии: длительность против выбранной и лимита, субтитры и лицо в опасных
    зонах платформы, лицо под субтитрами. Лица ищутся на готовом файле (2 раза в секунду).
    subs_times — когда субтитры на экране: лицо под ними считается только в эти моменты
    (None — субтитры считаются видимыми всё время)."""
    from .faces import detect, usable
    info = probe(out)
    W, H = info.width, info.height
    rep: dict = {"duration": pf.duration_verdict(info.duration, p, target)}
    subs_box = None
    if style is not None:
        from .subtitles import subs_rect
        subs_box = subs_rect(style, W, H)
        hit = pf.zones_hit(subs_box, p, W, H)
        rep["subtitles"] = {"box": [round(x) for x in subs_box], "zones": hit,
                            "ok": not hit}
    res = detect(out, face_fps, use_cache=False)
    n = len(res["samples"])
    zone_t: dict[str, list[float]] = {}
    under_subs, faces_seen = [], 0
    for smp in res["samples"]:
        fs = usable(smp["faces"])
        if not fs:
            continue
        faces_seen += 1
        f = fs[0]
        box = ((f["x"] - f["w"] / 2) * W, (f["y"] - f["h"] / 2) * H,
               (f["x"] + f["w"] / 2) * W, (f["y"] + f["h"] / 2) * H)
        for z in pf.zones_hit(box, p, W, H, min_share=0.25):
            zone_t.setdefault(z, []).append(smp["t"])
        shown = subs_times is None or any(a <= smp["t"] <= b for a, b in subs_times)
        if subs_box is not None and shown and pf.overlap(box, subs_box) > 0.10:
            under_subs.append(smp["t"])
    face = {"samples": n, "with_face": faces_seen}
    if zone_t:
        face["zones"] = {z: {"share": round(len(ts) / max(faces_seen, 1), 2), "from": _mmss(ts[0])}
                         for z, ts in zone_t.items()}
    if under_subs:
        face["under_subtitles"] = {"share": round(len(under_subs) / max(faces_seen, 1), 2),
                                   "from": _mmss(under_subs[0])}
    face["ok"] = not under_subs and all(v["share"] < 0.2 for v in face.get("zones", {}).values())
    rep["face"] = face
    rep["_faces"] = res["samples"]
    return rep


def pick_cover(out: Path, samples: list[dict], p: dict, dest: Path) -> dict:
    """Обложка: кадр хука (первые cover.window с), где лицо самое крупное и уверенное.

    Открыты ли глаза, BlazeFace не видит — это стоит проверить глазами (см. ROADMAP).
    """
    from .faces import usable
    from .render import _run
    cfg = p.get("cover") or {}
    window, min_face = cfg.get("window", 3.0), cfg.get("min_face", 0.08)
    best, score = None, -1.0
    for smp in samples:
        if smp["t"] > window:
            continue
        fs = usable(smp["faces"])
        if fs and fs[0]["h"] >= min_face:
            s = fs[0]["h"] * fs[0]["score"]
            if s > score:
                best, score = smp, s
    t = best["t"] if best else min(1.0, window / 2)
    _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(out), "-frames:v", "1",
          "-q:v", "2", str(dest)])
    return {"file": str(dest), "at": round(t, 2),
            "why": "самое крупное лицо в хуке" if best else "лица в хуке не нашлось — кадр на 1 с"}


def export(plans: dict[str, dict], platform_list: list[dict], out_dir: str | Path, *,
           work_dir: str | Path | None = None, subs: bool = True, style: str | None = None,
           fixes: dict | None = None, highlight: bool | None = None, audio: str = "voice",
           denoise: str | None = None, look: str | None = None, look_wb: float | None = None,
           reframe: str | None = None, layout: str | None = None, screen: list[str] | None = None,
           camera: list[str] | None = None, sync: float | None = None, zooms: list[str] | None = None,
           zoom_style: str | None = None, workers: int | None = None, cover: bool = True) -> dict:
    """plans: {платформа: план} и/или {"*": план для остальных}. Возвращает общий отчёт."""
    from . import faces as fc
    from .compose import load_format, needs_pipe, parse_pairs
    from .look import prepare_luts
    from .subtitles import dialogue_times, make_subs, resolve_style

    t_all = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else out_dir.parent / "work" / "export"
    work.mkdir(parents=True, exist_ok=True)
    look = look or ("auto" if layout else "off" if audio == "screen" else "auto")
    reframe = reframe or "auto"
    times: dict = {}

    # ---- версии: платформа → план, размер, сетка кусков
    versions = []
    for p in platform_list:
        plan = plans.get(p["name"]) or plans.get("*")
        if plan is None:
            raise ValueError(f"нет плана для {p['name']} (и плана по умолчанию)")
        W, H = p["width"], p["height"]
        fps = p.get("fps") or output_params(plan)[2]
        versions.append({"p": p, "plan": plan, "W": W, "H": H, "fps": fps, "jobs": timeline(plan, fps)})
    plan_ids = {}
    for v in versions:
        plan_ids.setdefault(id(v["plan"]), len(plan_ids))
        v["plan_no"] = plan_ids[id(v["plan"])]

    sources: dict[str, str] = {}
    for v in versions:
        sources.update(v["plan"]["sources"])
    infos = {tag: probe(path) for tag, path in sources.items()}

    # ---- общий анализ: цвет (один LUT на исходник для всех форм кадра) и лица
    t0 = time.time()
    union: dict[str, list] = {}
    for v in versions:
        for tag, rr in ranges_of(v["jobs"]).items():
            union.setdefault(tag, []).extend(rr)
    union = {t: _union(r) for t, r in union.items()}
    look_src = {t: sources[t] for t in union}
    pairs = parse_pairs(screen or camera, sorted(union)) if (layout and (screen or camera)) else {}
    for tag, path in pairs.items():
        look_src[f"pair:{Path(path).name}"] = path
        union[f"pair:{Path(path).name}"] = union[tag]
    widths = {k: probe(p).width for k, p in look_src.items()}
    with tempfile.TemporaryDirectory(prefix="vedit_export_") as tmp:
        by_tag, look_report = prepare_luts(look_src, look, tmp, union, wb=look_wb, widths=widths)
        luts = {look_src[k]: f for k, f in by_tag.items()}
        times["look_s"] = round(time.time() - t0, 1)

        t0 = time.time()
        rc = load_format()["reframe"]
        need_faces = any(needs_pipe(v["plan"], v["W"], v["H"], reframe, layout, zooms or [])
                         for v in versions)
        if need_faces:
            for tag, rr in union.items():
                if tag in sources:
                    fc.detect(sources[tag], rc["fps"], fc.merge_ranges(rr))
        times["faces_s"] = round(time.time() - t0, 1)

        # ---- куски: один раз на (план, форма кадра, fps)
        groups: dict[tuple, dict] = {}
        for v in versions:
            key = (v["plan_no"], v["W"], v["H"], v["fps"])
            groups.setdefault(key, {"versions": [], "v": v})["versions"].append(v)
        for gi, (key, g) in enumerate(groups.items()):
            v = g["v"]
            t0 = time.time()
            try:
                g["parts"], _, g["format"] = build_pieces(
                    v["plan"], v["jobs"], infos, v["W"], v["H"], v["fps"], tmp, look=look,
                    look_wb=look_wb, reframe=reframe, layout=layout, screen=screen, camera=camera,
                    sync=sync, zooms=zooms, zoom_style=zoom_style, luts=luts, look_report=look_report,
                    workers=workers, prefix=f"g{gi}")
            except Exception as e:  # noqa: BLE001 — одна форма кадра упала, остальные собираем
                g["error"] = f"{type(e).__name__}: {e}"
                g["trace"] = traceback.format_exc()[-1500:]
            g["time_s"] = round(time.time() - t0, 1)
            for x in g["versions"]:
                x["group"] = g
        times["pieces_s"] = {f"{k[1]}x{k[2]}@{k[3]} план {k[0]}": g["time_s"] for k, g in groups.items()}

        # ---- звук: один раз на (план, цель громкости)
        levels_cache: dict = {}
        sounds: dict[tuple, dict] = {}
        for v in versions:
            lk = (v["plan_no"], v["p"]["loudness"]["I"], v["p"]["loudness"]["TP"])
            v["sound_key"] = lk
            if lk in sounds or "parts" not in v["group"]:
                continue
            ref = v
            t0 = time.time()

            def redo(name, ref=ref, lk=lk):
                return process_audio(ref["group"]["parts"], ref["jobs"], ref["plan"]["sources"], infos,
                                     tmp, audio=audio, denoise=denoise, target=ref["p"]["loudness"],
                                     levels_cache=levels_cache, name=name)
            try:
                wav, rep = redo(f"audio_{lk[0]}_{len(sounds)}")
                sounds[lk] = {"wav": wav, "rep": rep, "redo": redo}
            except Exception as e:  # noqa: BLE001
                sounds[lk] = {"error": f"{type(e).__name__}: {e}"}
            sounds[lk]["time_s"] = round(time.time() - t0, 1)
        times["audio_s"] = {f"план {k[0]}, {k[1]} LUFS": s["time_s"] for k, s in sounds.items()}

        # ---- версии: субтитры → склейка
        results: dict[str, dict] = {}
        for v in versions:
            p, name = v["p"], v["p"]["name"]
            out = out_dir / f"{name}.mp4"
            res: dict = {"platform": p["title"], "output": str(out), "width": v["W"], "height": v["H"],
                         "fps": v["fps"], "plan": v["plan"].get("_path"), "clips": len(v["jobs"])}
            results[name] = res
            t0 = time.time()
            try:
                if "error" in v["group"]:
                    raise RuntimeError(f"куски {v['W']}×{v['H']} не собрались: {v['group']['error']}")
                snd = sounds.get(v["sound_key"], {})
                if "error" in snd:
                    raise RuntimeError(f"звук не собрался: {snd['error']}")
                ass, sty = None, None
                if subs:
                    ass = work / f"{name}.ass"
                    make_subs(v["plan"], ass, style, v["W"], v["H"], v["fps"], fixes, layout=layout,
                              platform=p, highlight=highlight)
                    sty = resolve_style(style, v["W"], v["H"], layout, p, highlight)
                    res["subtitles"] = {"file": str(ass), "style": style or p["subs_style"],
                                        "margin_v": sty["margin_v"]}
                finish(v["group"]["parts"], snd["wav"], out, tmp, v["fps"], subs=ass, enc=p["video"],
                       audio_enc=p["audio"], name=f"final_{name}")
                res["format"] = v["group"]["format"]
                res["look"] = look_report
                res["encode_s"] = round(time.time() - t0, 1)
                v["ok"], v["style"], v["out"], v["ass"] = True, sty, out, ass
            except Exception as e:  # noqa: BLE001
                res["error"] = f"{type(e).__name__}: {e}"
                v["ok"] = False

        # ---- громкость готовых файлов (промах — звук пересобирается один раз на план)
        t0 = time.time()
        for lk, snd in sounds.items():
            if "error" in snd:
                continue
            vs = [v for v in versions if v.get("ok") and v["sound_key"] == lk]
            if not vs:
                continue
            rep = dict(snd["rep"])
            try:
                verify_audio([v["out"] for v in vs], rep, lambda snd=snd: snd["redo"]("audio_retry"), tmp,
                             vs[0]["p"]["audio"])
            except Exception as e:  # noqa: BLE001
                rep["verify_error"] = f"{type(e).__name__}: {e}"
            for v in vs:
                r = dict(rep)
                after = rep.get("after")
                if isinstance(after, dict) and v["out"].name in after:
                    r["after"] = after[v["out"].name]
                r["shared_with"] = [x["p"]["name"] for x in vs if x is not v]
                results[v["p"]["name"]]["audio"] = r
        times["loudness_check_s"] = round(time.time() - t0, 1)

    # ---- проверки и обложки (после временной папки: файлы уже в out_dir)
    t0 = time.time()
    for v in versions:
        if not v.get("ok"):
            continue
        res = results[v["p"]["name"]]
        try:
            chk = check_version(v["out"], v["p"], v["style"], v["plan"].get("target"),
                                subs_times=dialogue_times(v["ass"]) if v.get("ass") else None)
            samples = chk.pop("_faces")
            res["checks"] = chk
            if cover:
                res["cover"] = pick_cover(v["out"], samples, v["p"], out_dir / f"{v['p']['name']}_cover.jpg")
        except Exception as e:  # noqa: BLE001
            res["checks_error"] = f"{type(e).__name__}: {e}"
        (out_dir / f"{v['p']['name']}.render.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    times["checks_s"] = round(time.time() - t0, 1)
    times["total_s"] = round(time.time() - t_all, 1)

    summary = {"platforms": [v["p"]["name"] for v in versions], "time": times,
               "shared": {"plans": len(plan_ids), "piece_sets": len(groups), "sounds": len(sounds)},
               "versions": {n: _short(r) for n, r in results.items()}}
    summary["table"] = report_table(results)
    (out_dir / "export.json").write_text(json.dumps({**summary, "full": results}, ensure_ascii=False,
                                                    indent=1), encoding="utf-8")
    return summary


def _short(r: dict) -> dict:
    if "error" in r:
        return {"error": r["error"]}
    a = r.get("audio", {}).get("after", {})
    chk = r.get("checks", {})
    return {"output": r["output"], "duration": chk.get("duration"),
            "lufs": a.get("integrated_lufs"), "peak": a.get("true_peak_dbtp"),
            "audio_ok": r.get("audio", {}).get("ok"),
            "subtitles": chk.get("subtitles", {}).get("zones"), "face": {k: v for k, v in chk.get("face", {}).items()
                                                                        if k in ("zones", "under_subtitles", "ok")}}


def report_table(results: dict[str, dict]) -> str:
    """Короткая таблица для человека."""
    lines = []
    for name, r in results.items():
        if "error" in r:
            lines.append(f"✗ {name}: {r['error']}")
            continue
        chk, a = r.get("checks", {}), r.get("audio", {})
        d = chk.get("duration", {})
        after = a.get("after", {})
        parts = [f"{d.get('duration', 0):.1f} с"]
        if d.get("target"):
            parts[-1] += f" (цель {d['target']:g}, {d['vs_target_pct']:+.0f} %)"
        parts.append(f"лимит {d.get('limit')} с")
        if after:
            parts.append(f"{after.get('integrated_lufs'):.2f} LUFS / {after.get('true_peak_dbtp'):.2f} dBTP")
        if a.get("retry"):
            parts.append("звук пересобран")
        warn = list(d.get("notes", []))
        sub = chk.get("subtitles")
        if sub and sub["zones"]:
            warn.append(f"субтитры в зоне: {', '.join(sub['zones'])}")
        face = chk.get("face", {})
        for z, x in face.get("zones", {}).items():
            if x["share"] >= 0.2:
                warn.append(f"лицо в зоне «{z}» {x['share'] * 100:.0f} % времени (с {x['from']})")
        if face.get("under_subtitles"):
            u = face["under_subtitles"]
            warn.append(f"лицо под субтитрами {u['share'] * 100:.0f} % времени (с {u['from']})")
        mark = "✓" if not warn and a.get("ok", True) else "!"
        lines.append(f"{mark} {name}: " + " · ".join(parts) + (" — " + "; ".join(warn) if warn else ""))
    return "\n".join(lines)

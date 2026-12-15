"""Формат кадра: кадрирование 16:9 → 9:16 по лицу, раскладки «экран + камера», зумы на акцентах.

Как устроено (пресеты — presets/format.yaml):
1. **Раскладка** — набор панелей на кадре результата. Без --layout это одна панель на весь кадр
   (окно в исходнике идёт за лицом / стоит по центру / вписано с полями). pip / split / screen —
   панель экрана (окно едет за областью изменений) и панель камеры (окно за лицом, в круге или полосе).
2. **Анализ**: лица (vedit/faces.py, 5 раз в секунду) и изменения на экране (разница кадров,
   4 раза в секунду) — только по кускам из плана, с кэшем.
3. **Траектории** (vedit/track.py) считаются заранее по всем кускам: окно каждой панели на каждом
   кадре результата (центр и размер в пикселях исходника). Зум на акценте — множитель размера окна,
   на время наезда окно смещается на лицо.
4. **Сборка куска**: ffmpeg декодирует исходник (с цветом этапа 4 — до кадрирования) в сырые кадры,
   Python переносит окно в панель одним аффинным преобразованием (субпиксельно: медленная панорама
   не идёт «ступеньками»), накладывает круг/рамку и фон, второй ffmpeg кодирует кадр со звуком куска.

Цвет — до кадрирования: поправка и маска яркого экрана считаются по всему кадру исходника, поэтому
не «дышат», когда окно едет, и совпадают с анализом этапа 4.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from . import track as tr
from .media import probe

FORMAT = Path(__file__).resolve().parent.parent / "presets" / "format.yaml"
SAME_ASPECT = 0.06   # исходник с пропорцией в пределах 6 % от результата — не кадрируем
REFRAME_MODES = ("auto", "center", "off")


def load_format(path: str | Path = FORMAT) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def layout_names(cfg: dict | None = None) -> list[str]:
    return list((cfg or load_format())["layouts"])


# ---------- панели ----------

@dataclass
class Panel:
    x: int
    y: int
    w: int
    h: int
    source: str          # main — исходник из плана; companion — парный файл (экран или камера)
    view: str            # face | center | fit | activity
    role: str = "camera"  # что в панели: camera | screen
    shape: str = "rect"  # rect | circle | rounded
    border: int = 0
    face_size: float | None = None
    max_zoom: float = 1.0
    fill: bool = False   # экран заполняет панель целиком (обрезая края), без полей
    corner: str | None = None  # auto — круг в тот верхний угол, где меньше изменений на экране

    @property
    def aspect(self) -> float:
        return self.w / self.h


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def build_panels(layout: str | None, W: int, H: int, cfg: dict, view: str = "face",
                 main_role: str = "camera") -> tuple[list[Panel], dict]:
    """Панели раскладки в пикселях результата и её параметры (фон, полоса субтитров, зум)."""
    if layout is None:
        return [Panel(0, 0, W, H, "main", view, main_role)], {"background": "color", "zoom": 0,
                                                              "subs_band": None}
    if layout not in cfg["layouts"]:
        raise ValueError(f"--layout: {' | '.join(cfg['layouts'])}, а не «{layout}»")
    lay = cfg["layouts"][layout]
    panels = []
    for p in lay["panels"]:
        x, y, w, h = p["rect"]
        pw = _even(w * W)
        ph = _even(h * H) if h is not None else _even(pw / p.get("aspect", 1))
        role = p["source"]
        src = "main" if role == main_role else "companion"
        panels.append(Panel(round(x * W), round(y * H), pw, ph, src, p["view"], role,
                            p.get("shape", "rect"), round(p.get("border", 0) * W / 1080),
                            p.get("face_size"), p.get("max_zoom", 1.0), p.get("fill", False),
                            p.get("corner")))
    zoom = next((i for i, p in enumerate(panels) if p.role == lay.get("zoom")), 0)
    return panels, {"background": lay.get("background", "color"), "zoom": zoom,
                    "subs_band": lay.get("subs_band")}


def subs_margin(style: dict, band: list[float], W: int, H: int, lines: int = 1) -> float:
    """MarginV субтитров (доля высоты), чтобы строка встала по центру полосы band = [верх, низ]."""
    k = W / style["ref_width"]
    text_h = (style["size"] * 1.25 * lines + 2 * style["outline"]) * k
    mid = (band[0] + band[1]) / 2 * H
    return round(max(0.0, (H - (mid + text_h / 2)) / H), 4)


def subs_box(style: dict, margin_v: float, W: int, H: int, lines: int) -> tuple[float, float]:
    """Где по высоте окажутся субтитры (верх, низ) в пикселях."""
    k = W / style["ref_width"]
    bottom = H * (1 - margin_v)
    return bottom - (style["size"] * 1.25 * lines + 2 * style["outline"]) * k, bottom


# ---------- разбор аргументов ----------

def parse_zooms(items: list[str]) -> list[tuple[str, int, str | None]]:
    """['a:12', 'a:30=snap', 'b:3,b:9'] → [(тег, индекс слова, стиль или None)]."""
    out = []
    for item in items or []:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            ref, _, style = part.partition("=")
            tag, idx = ref.rsplit(":", 1)
            out.append((tag, int(idx.split("-")[0]), style or None))
    return out


def parse_pairs(items: list[str] | None, tags: list[str]) -> dict[str, str]:
    """--screen FILE (для всех дублей) или --screen тег=FILE (для одного) → {тег: файл}."""
    out: dict[str, str] = {}
    for item in items or []:
        if "=" in item and item.split("=", 1)[0] in tags:
            tag, path = item.split("=", 1)
            out[tag] = path
        else:
            out.update({t: item for t in tags if t not in out})
    return out


# ---------- синхронизация парного файла по звуку ----------

def sync_offset(main: str | Path, other: str | Path, max_lag: float = 120.0) -> tuple[float, float]:
    """Сдвиг other относительно main по огибающей звука: время в other = время в main + сдвиг.

    Возвращает (сдвиг, качество 0…1). Качество < 0.3 — звук не похож, сдвигу верить нельзя.
    """
    from .refine import HOP, load_envelope
    a, b = load_envelope(main), load_envelope(other)
    if a is None or b is None or len(a.db) < 50 or len(b.db) < 50:
        return 0.0, 0.0

    def norm(e):
        x = np.maximum(e.db, e.floor)  # тишина — одинаковый ноль, не шум
        x = x - x.mean()
        return x / (np.linalg.norm(x) + 1e-9)

    x, y = norm(a), norm(b)
    n = 1 << int(math.ceil(math.log2(len(x) + len(y))))
    corr = np.fft.irfft(np.fft.rfft(y, n) * np.conj(np.fft.rfft(x, n)), n)
    lags = np.concatenate([np.arange(0, len(y)), np.arange(-len(x) + 1, 0)])
    vals = np.concatenate([corr[:len(y)], corr[n - len(x) + 1:]])
    ok = np.abs(lags) * HOP <= max_lag
    i = int(np.argmax(np.where(ok, vals, -np.inf)))
    overlap = min(len(x), len(y)) / max(len(x), len(y))
    return round(float(lags[i] * HOP), 3), round(float(vals[i]) / max(overlap, 1e-3) ** 0.5, 3)


# ---------- изменения на экране ----------

def activity(path: str | Path, fps: float = 4.0, ranges: list[tuple[float, float]] | None = None,
             width: int = 320) -> dict:
    """Где на экране что-то меняется: по кадрам доля изменившихся пикселей и рамка изменений."""
    from .faces import cache_dir
    path = Path(path)
    st = path.stat()
    key = hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{fps}|{width}|{ranges}|act1"
                       .encode()).hexdigest()[:16]
    cfile = cache_dir() / "activity" / f"{key}.json"
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))
    info = probe(path)
    height = max(2, round(width * info.height / info.width / 2) * 2)
    samples = []
    for a, b in ranges or [(0.0, None)]:
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{a:.3f}"] + ([] if b is None else ["-t", f"{b - a:.3f}"])
        cmd += ["-i", str(path), "-an", "-vf", f"fps={fps},scale={width}:{height}:flags=area,format=gray",
                "-f", "rawvideo", "-"]
        raw = subprocess.run(cmd, check=True, capture_output=True).stdout
        frames = np.frombuffer(raw, np.uint8)[: len(raw) // (width * height) * width * height]
        frames = frames.reshape(-1, height, width)
        for k in range(len(frames)):
            frac, roi = tr.frame_change(frames[k - 1], frames[k]) if k else (0.0, None)
            samples.append({"t": round(a + k / fps, 3), "frac": round(frac, 5),
                            "roi": [round(v, 4) for v in roi] if roi else None})
    res = {"source": str(path), "width": info.width, "height": info.height, "fps": fps, "samples": samples}
    cfile.parent.mkdir(parents=True, exist_ok=True)
    cfile.write_text(json.dumps(res), encoding="utf-8")
    return res


# ---------- план формата ----------

@dataclass
class Clip:
    tag: str
    start: float
    dur: float
    pos: float
    n: int                                     # кадров
    windows: list[np.ndarray] = field(default_factory=list)  # по панели: (n, 4) cx, cy, vw, vh


@dataclass
class FormatPlan:
    W: int
    H: int
    fps: int
    panels: list[Panel]
    background: str
    subs_band: list | None
    companions: dict[str, tuple[str, float]]   # тег → (парный файл, сдвиг)
    clips: list[Clip]
    report: dict
    sizes: dict[str, tuple[int, int]]          # файл → размер исходника


def _source_view(src_w: int, src_h: int, W: int, H: int, reframe: str) -> str:
    """Какой вид окна для исходника без раскладки: face (за лицом), center, fit (как есть, с полями),
    blur (как есть, по бокам — размытый он же: горизонтальный кадр из более узкого исходника)."""
    same = abs((src_w / src_h) / (W / H) - 1) < SAME_ASPECT
    if same:
        return "fit"
    if W > H and src_w / src_h < W / H:
        return "blur"   # 16:9 из вертикального: вертикаль не режем в горизонталь
    if reframe == "off":
        return "fit"
    return "face" if reframe == "auto" else "center"


def needs_pipe(plan: dict, W: int, H: int, reframe: str, layout: str | None, zooms: list) -> bool:
    """Нужна ли сборка через Python (кадр едет / зумы / раскладка) или хватит ffmpeg."""
    if layout or zooms:
        return True
    if reframe != "auto":
        return False
    return any(_source_view(i.width, i.height, W, H, reframe) == "face"
               for i in (probe(p) for p in plan["sources"].values()))


def _face_base_zoom(samples: list[dict], panel: Panel, W: int, H: int, cfg: dict) -> float:
    """Постоянный зум окна для лица в этом исходнике (не «дышит»): по медиане размера и высоты глаз.

    face_size — желаемая высота лица в панели (круг PiP, полоса split); иначе — только чтобы
    поднять глаза к верхней трети, не больше max_base_zoom.
    """
    from .faces import usable
    faces = [usable(s["faces"])[0] for s in samples if usable(s["faces"])]
    if not faces:
        return 1.0
    bw, bh = tr.base_window(W, H, panel.aspect)
    fh = float(np.median([f["h"] for f in faces])) * H
    eye = float(np.median([f["eye_y"] for f in faces])) * H
    if panel.face_size:
        return float(np.clip(panel.face_size * bh / fh, 1.0, panel.max_zoom))
    need = bh / (1.5 * max(H - eye, 1.0))  # окно не ниже этого, иначе глаза не встанут на треть
    return float(np.clip(need, 1.0, cfg["reframe"]["max_base_zoom"]))


def _face_targets(samples, W, H, vw, eyes_cfg) -> tuple[np.ndarray, np.ndarray]:
    from .faces import usable
    times = np.array([s["t"] for s in samples], float)
    vals = np.full((len(samples), 3), np.nan)
    prev = None
    for i, s in enumerate(samples):
        subj = tr.subject_of(usable(s["faces"]), W, H, vw, prev)
        if subj is not None:
            vals[i] = subj
            prev = subj[0]
    return times, vals


def _neutral_subject(W, H, vh, eyes):
    """«Объект» для центра кадра: окно по центру, ограничение по макушке не действует."""
    se = H / 2 - vh * (0.5 - eyes)
    return np.array([W / 2, se, se])


def plan_format(plan: dict, jobs: list, W: int, H: int, fps: int, *, reframe: str = "auto",
                layout: str | None = None, screen: list[str] | None = None,
                camera: list[str] | None = None, sync: float | None = None,
                zooms: list[str] | None = None, zoom_style: str | None = None,
                transcripts: dict | None = None, cfg: dict | None = None) -> FormatPlan:
    """Всё, что нужно для сборки с кадрированием: панели, парные файлы, окна на каждом кадре."""
    import time
    from . import faces as fc
    cfg = cfg or load_format()
    rc, sc = cfg["reframe"], cfg["screen"]
    if reframe not in REFRAME_MODES:
        raise ValueError(f"--reframe: {' | '.join(REFRAME_MODES)}, а не «{reframe}»")
    sources = plan["sources"]
    tags = sorted({j[0] for j in jobs})
    report: dict = {"reframe": reframe, "layout": layout}

    # кто есть кто: исходник плана — камера или экран; парный файл — другое
    if layout and screen and camera:
        raise ValueError("укажите что-то одно: --screen (план — по камере) или --camera (план — по экрану)")
    main_role = "screen" if (camera or layout == "screen") else "camera"
    pairs = parse_pairs(screen or camera, tags)
    if layout in (None, "screen"):
        pairs = {}
    elif set(pairs) != set(tags):
        raise ValueError(f"--layout {layout}: нужен парный файл (--screen или --camera) для {sorted(set(tags) - set(pairs))}")
    companions: dict[str, tuple[str, float]] = {}
    for tag, path in pairs.items():
        if sync is not None:
            off, q = sync, None
        else:
            off, q = sync_offset(sources[tag], path)
            if q < 0.3:
                off = 0.0
        companions[tag] = (path, off)
        report.setdefault("sync", {})[tag] = {"file": path, "offset": off, "quality": q,
                                             "note": ("задан вручную" if q is None else
                                                      "по звуку" if q >= 0.3 else
                                                      "звук не совпал — считаем, что запись начата одновременно")}

    sizes = {}
    for p in set(sources.values()) | {c[0] for c in companions.values()}:
        i = probe(p)
        sizes[p] = (i.width, i.height)

    # панели; без раскладки вид зависит от исходника — считаем по первому (ниже — по каждому)
    panels, lay = build_panels(layout, W, H, cfg, "face", main_role)
    if layout is None and any(_source_view(*sizes[p], W, H, reframe) == "blur" for p in sources.values()):
        lay["background"] = "blur"  # 16:9 из вертикального: по бокам — размытый кадр, а не поля
    def file_of(panel: Panel, tag: str) -> tuple[str, float]:
        return (sources[tag], 0.0) if panel.source == "main" else companions[tag]

    def view_of(panel: Panel, path: str) -> str:
        if layout is None:
            v = _source_view(*sizes[path], W, H, reframe)
            return "fit" if v == "blur" else v
        return panel.view

    # зумы на акцентах
    zcfg = cfg["zoom"]
    events, zrep = [], []
    if zooms:
        if transcripts is None:
            from .transcribe import load
            if "transcripts" not in plan:
                raise ValueError("--zoom: в плане нет ссылок на расшифровки — пересоздайте его (vedit plan)")
            transcripts = {t: load(p) for t, p in plan["transcripts"].items()}
        for tag, idx, style in parse_zooms(zooms):
            name = style or zoom_style or zcfg["default"]
            if name not in zcfg["styles"]:
                raise ValueError(f"зум: стили {' | '.join(zcfg['styles'])}, а не «{name}»")
            word = next((w for w in transcripts.get(tag, {}).get("words", []) if w["i"] == idx), None)
            if word is None:
                zrep.append({"ref": f"{tag}:{idx}", "skipped": "нет такого слова"})
                continue
            at = next((pos + word["start"] - s for t, s, d, pos in jobs
                       if t == tag and s - 0.05 <= word["start"] < s + d), None)
            if at is None:
                zrep.append({"ref": f"{tag}:{idx}", "word": word["w"], "skipped": "слово вырезано из ролика"})
                continue
            events.append({"t": max(at, zcfg["styles"][name]["in"]), "ref": f"{tag}:{idx}",
                           "word": word["w"], "style": name, **zcfg["styles"][name]})
        events, late = tr.space_events(events, zcfg["min_interval"])
        zrep += [{"ref": e["ref"], "word": e["word"], "at": round(e["t"], 2), "style": e["style"]} for e in events]
        zrep += [{"ref": e["ref"], "word": e["word"], "skipped": f"ближе {zcfg['min_interval']} с к предыдущему"}
                 for e in late]
        report["zoom"] = zrep

    # анализ: только куски плана (со сдвигом для парного файла)
    t0 = time.time()
    ranges: dict[str, list] = {}
    for tag, s, d, _ in jobs:
        for p in panels:
            path, off = file_of(p, tag)
            ranges.setdefault(path, []).append((s + off, s + off + d))
    need_faces, need_act = set(), set()
    for tag, *_ in jobs:
        for i, p in enumerate(panels):
            path, _ = file_of(p, tag)
            v = view_of(p, path)
            if v == "face" or (events and i == lay["zoom"] and v != "activity"):
                need_faces.add(path)
            if v == "activity":
                need_act.add(path)
    face_data = {p: fc.detect(p, rc["fps"], fc.merge_ranges(ranges[p])) for p in sorted(need_faces)}
    t_faces = time.time() - t0
    act_data = {p: activity(p, sc["fps"], fc.merge_ranges(ranges[p])) for p in sorted(need_act)}
    report["analysis_s"] = {"faces": round(t_faces, 1), "screen": round(time.time() - t0 - t_faces, 1)}
    report["faces"] = {Path(p).name: fc.summarize(d, W / H)["verdict"] for p, d in face_data.items()}

    # окна по кадрам
    clips: list[Clip] = []
    states: dict[int, tuple] = {}   # панель → (тег, конец куска в исходнике, состояние пружины)
    for tag, s, d, pos in jobs:
        n = max(1, round(d * fps))
        clip = Clip(tag, s, d, pos, n)
        out_t = pos + np.arange(n) / fps
        zoom_mult, zoom_w = tr.accent_envelope(out_t, events) if events else (np.ones(n), np.zeros(n))
        for i, p in enumerate(panels):
            path, off = file_of(p, tag)
            sw, sh = sizes[path]
            v = view_of(p, path)
            src_t = s + off + np.arange(n) / fps
            bw, bh = tr.base_window(sw, sh, p.aspect)
            zm = zoom_mult if i == lay["zoom"] else np.ones(n)
            zw = zoom_w if i == lay["zoom"] else np.zeros(n)
            prev = states.get(i)
            state = None
            if prev and prev[0] == path and 0 <= s + off - prev[1] <= rc["join_gap"]:
                state = prev[2]  # тот же дубль, вырезана только пауза — продолжаем без скачка
            if v == "activity":
                smp = [x for x in act_data[path]["samples"] if s + off - 2 <= x["t"] <= s + off + d + 2]
                zfit = 1.0 if p.fill else tr.fit_zoom(sw, sh, p.aspect)
                tg = tr.activity_targets(smp, sw, sh, p.aspect, sc["max_zoom"], sc["margin"], zmin=zfit)
                m = tr.Motion(dead=(sc["dead_zone"] * bw, sc["dead_zone"] * bh, sc["zoom_dead"]),
                              groups=((0, 1), (2,)), settle=sc["settle"],
                              vmax=(sc["max_speed"] * bw, sc["max_speed"] * bh, 1.0),
                              amax=(sc["max_accel"] * bw, sc["max_accel"] * bh, 2.0),
                              lead=sc["lead"], hold=1e9, lost="stay")
                track, st = tr.follow([x["t"] for x in smp], tg, src_t,
                                      [sw / 2, sh / 2, math.log(zfit)], m, state)
                z = np.exp(track[:, 2]) * zm
                vw, vh = bw / z, bh / z
                cx, cy = tr.clamp_center(track[:, 0], vw, sw), tr.clamp_center(track[:, 1], vh, sh)
            else:
                smp = [x for x in face_data[path]["samples"]
                       if s + off - 2 <= x["t"] <= s + off + d + 2] if path in face_data else []
                z0 = _face_base_zoom(face_data[path]["samples"], p, sw, sh, cfg) \
                    if (v == "face" and path in face_data) else 1.0
                if v == "fit":
                    z0 = tr.fit_zoom(sw, sh, p.aspect)
                vw0, vh0 = bw / z0, bh / z0
                eyes, hr = rc["eyes"], rc["headroom"]
                neutral = _neutral_subject(sw, sh, vh0, eyes)
                st = None
                face_track = None
                if smp:
                    times, vals = _face_targets(smp, sw, sh, vw0, eyes)
                    home = neutral
                    found = vals[~np.isnan(vals).any(axis=1)]
                    if len(found) and v == "face":
                        home = np.median(found, axis=0)  # «центр» — обычное место человека
                    m = tr.Motion(dead=(rc["dead_zone"] * vw0, rc["dead_zone"] * vh0, rc["dead_zone"] * vh0),
                                  groups=((0,), (1, 2)), settle=rc["settle"],
                                  vmax=(rc["max_speed"] * vw0,) + (rc["max_speed"] * vh0,) * 2,
                                  amax=(rc["max_accel"] * vw0,) + (rc["max_accel"] * vh0,) * 2,
                                  lead=rc["lead"], hold=rc["lost_hold"], lost=rc["lost"])
                    face_track, st = tr.follow(times, vals, src_t, home, m,
                                               state if v == "face" else None)
                base = face_track if (v == "face" and face_track is not None) else np.tile(neutral, (n, 1))
                subj = base if face_track is None else base + zw[:, None] * (face_track - base)
                z = z0 * zm
                vw, vh = bw / z, bh / z
                cx, cy = tr.face_center(subj[:, 0], subj[:, 1], subj[:, 2], vw, vh, sw, sh, eyes, hr)
            states[i] = (path, s + off + d, st) if st is not None else None
            clip.windows.append(np.stack([cx, cy, vw, vh], axis=1).astype(np.float64))
        clips.append(clip)

    for p in panels:
        if p.corner == "auto":
            _choose_corner(p, panels, clips, act_data, file_of, W)
            report["camera_corner"] = "left" if p.x < W / 2 else "right"
    report["views"] = {Path(p).name: view_of(panels[0], p) for p in set(sources.values())} \
        if layout is None else {pp.role: pp.view for pp in panels}
    return FormatPlan(W, H, fps, panels, lay["background"], lay["subs_band"], companions, clips,
                      report, sizes)


def _choose_corner(cam: Panel, panels: list[Panel], clips: list, act_data: dict, file_of, W: int) -> None:
    """Круг с камерой поверх экрана — в тот верхний угол, где за ролик меньше всего изменений
    (печать, курсор). Угол один на весь ролик: круг не прыгает."""
    si = next((i for i, p in enumerate(panels) if p.view == "activity"), None)
    if si is None:
        return
    sp = panels[si]
    cands = {"left": cam.x if cam.x < W / 2 else W - cam.x - cam.w}
    cands["right"] = W - cands["left"] - cam.w
    score = dict.fromkeys(cands, 0.0)
    for clip in clips:
        path, off = file_of(sp, clip.tag)
        sw, sh = act_data[path]["width"], act_data[path]["height"]
        for smp in act_data[path]["samples"]:
            k = round((smp["t"] - clip.start - off) * clip.n / clip.dur) if clip.dur else -1
            if not smp["roi"] or not 0 <= k < clip.n:
                continue
            cx, cy, vw, vh = clip.windows[si][k]
            sc = sp.w / vw
            x0 = (smp["roi"][0] * sw - (cx - vw / 2)) * sc + sp.x
            x1 = (smp["roi"][2] * sw - (cx - vw / 2)) * sc + sp.x
            y0 = (smp["roi"][1] * sh - (cy - vh / 2)) * sc + sp.y
            y1 = (smp["roi"][3] * sh - (cy - vh / 2)) * sc + sp.y
            for name, x in cands.items():
                ix = max(0.0, min(x1, x + cam.w) - max(x0, x))
                iy = max(0.0, min(y1, cam.y + cam.h) - max(y0, cam.y))
                score[name] += ix * iy
    cam.x = int(cands[min(score, key=lambda n: (score[n], n != "left"))])


# ---------- сборка куска ----------

def _shape_alpha(panel: Panel) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Альфа картинки и альфа рамки (сглаженные края) для круга / скруглённого прямоугольника."""
    if panel.shape == "rect":
        return None, None
    h, w = panel.h, panel.w
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx, yy = xx + 0.5 - w / 2, yy + 0.5 - h / 2
    if panel.shape == "circle":
        d = np.sqrt(xx ** 2 + yy ** 2) - min(w, h) / 2
    else:  # rounded: скругление 12 % меньшей стороны
        r = 0.12 * min(w, h)
        qx, qy = np.abs(xx) - (w / 2 - r), np.abs(yy) - (h / 2 - r)
        d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - r
    outer = np.clip(0.5 - d, 0, 1)
    inner = np.clip(0.5 - (d + panel.border), 0, 1) if panel.border else outer
    return inner[..., None], (outer - inner)[..., None]


def _hex(color: str) -> np.ndarray:
    c = color.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


class _Reader:
    """Сырые RGB-кадры из ffmpeg: кусок исходника, fps результата, с цветом (фильтр look)."""

    def __init__(self, path: str, start: float, dur: float, fps: int, size: tuple[int, int],
                 scale: float, look: str | None, log):
        import cv2  # noqa: F401  (проверка, что OpenCV есть, до запуска ffmpeg)
        sw, sh = size
        self.w, self.h = _even(sw * scale), _even(sh * scale)
        self.pre_black = max(0, round(-start * fps))  # парный файл начат позже исходника
        start = max(0.0, start)
        chain = f"[0:v:0]fps={fps}" + (f",{look}" if look else "")
        if (self.w, self.h) != (sw, sh):
            chain += f",scale={self.w}:{self.h}:flags=area"
        chain += ",format=rgb24[v]"
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.4f}", "-t", f"{dur + 0.5:.4f}", "-i", path,
               "-filter_complex", chain, "-map", "[v]", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.size = self.w * self.h * 3
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
        self.last = np.zeros((self.h, self.w, 3), np.uint8)
        self.k = 0

    def read(self) -> np.ndarray:
        self.k += 1
        if self.k <= self.pre_black:
            return self.last
        raw = self.proc.stdout.read(self.size) if self.proc else b""
        if len(raw) == self.size:
            self.last = np.frombuffer(raw, np.uint8).reshape(self.h, self.w, 3)
        return self.last  # файл кончился раньше — держим последний кадр

    def close(self) -> None:
        if self.proc:
            self.proc.stdout.close()
            self.proc.kill()
            self.proc.wait()
            self.proc = None


def _warp(frame: np.ndarray, win: np.ndarray, src_w: int, panel: Panel, dst: np.ndarray) -> None:
    """Окно исходника (cx, cy, vw, vh в пикселях исходника) → панель dst, субпиксельно."""
    import cv2
    cx, cy, vw, vh = win
    k = frame.shape[1] / src_w                # декодированный кадр может быть уменьшен
    src_h = frame.shape[0] / k
    s = panel.w / vw / k                      # пикселей панели на пиксель кадра
    x0, y0 = (cx - vw / 2) * k, (cy - vh / 2) * k
    sx = sy = s
    if s < 0.75:                              # сильное уменьшение: сначала «area», иначе рябь на тексте
        fw, fh = max(2, round(frame.shape[1] * s * 1.25)), max(2, round(frame.shape[0] * s * 1.25))
        sx, sy = s * frame.shape[1] / fw, s * frame.shape[0] / fh
        frame = cv2.resize(frame, (fw, fh), interpolation=cv2.INTER_AREA)
    M = np.array([[sx, 0, -x0 * s], [0, sy, -y0 * s]], np.float64)
    inside = (cx - vw / 2 >= -0.5 and cy - vh / 2 >= -0.5 and
              cx + vw / 2 <= src_w + 0.5 and cy + vh / 2 <= src_h + 0.5)
    # окно внутри исходника — край просто продолжается (в 10 раз быстрее «прозрачного»);
    # окно шире исходника (поля) — вне исходника остаётся фон панели
    cv2.warpAffine(frame, M, (panel.w, panel.h), dst=dst, flags=cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE if inside else cv2.BORDER_TRANSPARENT)


def _background(frame: np.ndarray, W: int, H: int, cfg: dict) -> np.ndarray:
    """Размытый и затемнённый экран под панелями (заполнить кадр, «cover»)."""
    import cv2
    fh, fw = frame.shape[:2]
    a = W / H
    cw, ch = (fh * a, fh) if fw / fh > a else (fw, fw / a)
    x0, y0 = int((fw - cw) / 2), int((fh - ch) / 2)
    crop = frame[y0:y0 + int(ch), x0:x0 + int(cw)]
    sw, sh = max(4, round(W * cfg["blur_scale"])), max(4, round(H * cfg["blur_scale"]))
    small = cv2.GaussianBlur(cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA), (0, 0), 1.5)
    small = (small.astype(np.float32) * cfg["darken"]).astype(np.uint8)  # темнить маленький — быстрее
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def decode_scale(fp: FormatPlan, clip: Clip, path: str, idxs: list[int]) -> float:
    """Во сколько раз можно уменьшить исходник при декодировании, не теряя резкости в панели.

    Окно 4K-исходника в панели 1080 px — уменьшаем сразу в ffmpeg (меньше данных по трубе).
    """
    need = max(float(np.max(fp.panels[i].w / clip.windows[i][:, 2])) for i in idxs)
    return min(1.0, need * 1.1)


def render_clip(fp: FormatPlan, ci: int, main_path: str, has_audio: bool, out: str, af: str,
                looks: dict[str, str | None], log_path: str, cfg: dict | None = None) -> None:
    """Один кусок: декодировать → окна в панели → закодировать вместе со звуком куска."""
    cfg = cfg or load_format()
    clip = fp.clips[ci]
    W, H, fps = fp.W, fp.H, fp.fps
    files = {"main": (main_path, 0.0)}
    if clip.tag in fp.companions:
        files["companion"] = fp.companions[clip.tag]
    bg_color = _hex(cfg["background"]["color"])
    alphas = [_shape_alpha(p) for p in fp.panels]
    with open(log_path, "ab") as log:
        readers = {}
        for key, (path, off) in files.items():
            idxs = [i for i, p in enumerate(fp.panels) if p.source == key]
            if not idxs:
                continue
            readers[key] = _Reader(path, clip.start + off, clip.dur, fps, fp.sizes[path],
                                   decode_scale(fp, clip, path, idxs), looks.get(path), log)
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
               "-framerate", str(fps), "-i", "-"]
        if has_audio:
            cmd += ["-ss", f"{clip.start:.4f}", "-t", f"{clip.dur:.4f}", "-i", main_path]
            ain = "1:a:0"
        else:
            cmd += ["-f", "lavfi", "-t", f"{clip.dur:.4f}", "-i", "anullsrc=r=48000:cl=stereo"]
            ain = "1:a"
        cmd += ["-filter_complex", f"[0:v]format=yuv420p,setsar=1[v];[{ain}]{af}[a]",
                "-map", "[v]", "-map", "[a]", "-t", f"{clip.dur:.4f}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-g", str(fps * 2),
                "-c:a", "pcm_s16le", out]
        enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
        try:
            canvas = np.empty((H, W, 3), np.uint8)
            bg = np.empty_like(canvas)
            bg[:] = bg_color.astype(np.uint8)
            first = fp.panels[0]
            full = first.shape == "rect" and (first.x, first.y, first.w, first.h) == (0, 0, W, H)
            fsize = fp.sizes[files[first.source][0]]
            for k in range(clip.n):
                frames = {key: r.read() for key, r in readers.items()}
                cx, cy, vw, vh = clip.windows[0][k]
                # первая панель на весь кадр и окно внутри исходника — фон не виден, не рисуем
                if not (full and vw <= fsize[0] + 0.5 and vh <= fsize[1] + 0.5):
                    if fp.background == "blur":
                        screen = next((frames[p.source] for p in fp.panels if p.role == "screen"),
                                      frames["main"])
                        canvas[:] = _background(screen, W, H, cfg["background"])
                    else:
                        canvas[:] = bg
                for i, p in enumerate(fp.panels):
                    path = files[p.source][0]
                    region = canvas[p.y:p.y + p.h, p.x:p.x + p.w]
                    inner, ring = alphas[i]
                    if inner is None and region.flags.c_contiguous:
                        _warp(frames[p.source], clip.windows[i][k], fp.sizes[path][0], p, region)
                        continue
                    buf = np.ascontiguousarray(region) if inner is None else np.zeros((p.h, p.w, 3), np.uint8)
                    _warp(frames[p.source], clip.windows[i][k], fp.sizes[path][0], p, buf)
                    if inner is None:
                        region[:] = buf
                    else:
                        region[:] = (buf * inner + 255.0 * ring + region * (1 - inner - ring)).astype(np.uint8)
                enc.stdin.write(memoryview(canvas))
            enc.stdin.close()
            if enc.wait() != 0:
                raise RuntimeError(f"ffmpeg (кодирование куска {ci}) упал — см. {log_path}")
        finally:
            for r in readers.values():
                r.close()
            if enc.poll() is None:
                enc.kill()

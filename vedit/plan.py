"""План монтажа: из расшифровок → список кусков (clips), которые останутся в ролике.

Логика без ffmpeg и без модели — её легко тестировать и легко править Claude.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_FILLERS = Path(__file__).resolve().parent.parent / "presets" / "fillers_ru.yaml"
DEFAULT_MAX_GAP = 0.40  # паузы длиннее — вырезаются
DEFAULT_PAD = 0.10      # «воздух», оставляемый до и после слова на стыке
MIN_CLIP = 0.10

_PUNCT = re.compile(r"^[^\w]+|[^\w]+$")


def norm(word: str) -> str:
    """«Ну,» → «ну»; «Э-э...» → «э-э»; ё → е."""
    return _PUNCT.sub("", word.lower().replace("ё", "е"))


@dataclass
class Fillers:
    always: set[str]
    contextual: list[tuple[str, ...]]  # фразы как кортежи слов, длинные первыми


def load_fillers(path: str | Path = DEFAULT_FILLERS) -> Fillers:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    always = {norm(str(x)) for x in data.get("always", [])}
    ctx = [tuple(norm(t) for t in str(x).split()) for x in data.get("contextual", [])]
    ctx.sort(key=len, reverse=True)
    return Fillers(always=always, contextual=ctx)


def source_tag(transcript: dict) -> str:
    return Path(transcript["source"]).stem


def find_fillers(words: list[dict], fillers: Fillers) -> list[dict]:
    """Находит паразитов. kind=always — режем сами, kind=contextual — решает Claude."""
    found, i = [], 0
    normed = [norm(w["w"]) for w in words]
    while i < len(words):
        if normed[i] in fillers.always:
            found.append({"ids": [i], "kind": "always", "text": words[i]["w"]})
            i += 1
            continue
        for phrase in fillers.contextual:
            n = len(phrase)
            if tuple(normed[i:i + n]) == phrase:
                ids = list(range(i, i + n))
                found.append({"ids": ids, "kind": "contextual",
                              "text": " ".join(words[j]["w"] for j in ids)})
                i += n
                break
        else:
            i += 1
    return found


# ---------- текст для Claude ----------

def render_text(transcript: dict, fillers: Fillers, max_gap: float = DEFAULT_MAX_GAP) -> str:
    """Компактная расшифровка: {ну#12} — кандидат, [э#5] — вырежется сам, ⏸1.2 — пауза."""
    tag = source_tag(transcript)
    words = transcript["words"]
    marks: dict[int, tuple[str, list[int]]] = {}
    for f in find_fillers(words, fillers):
        marks[f["ids"][0]] = (f["kind"], f["ids"])

    lines = [f"# {tag}  ({Path(transcript['source']).name}, {transcript['duration']:.1f} c, слов: {len(words)})"]
    for seg in transcript["segments"]:
        a, b = seg["words"]
        parts, i = [], a
        if a > 0 and words[a]["start"] - words[a - 1]["end"] > max_gap:
            parts.append(f"⏸{words[a]['start'] - words[a - 1]['end']:.1f}")
        while i <= b:
            if i > a:
                gap = words[i]["start"] - words[i - 1]["end"]
                if gap > max_gap:
                    parts.append(f"⏸{gap:.1f}")
            if i in marks:
                kind, ids = marks[i]
                text = " ".join(words[j]["w"] for j in ids)
                ref = f"{ids[0]}" if len(ids) == 1 else f"{ids[0]}-{ids[-1]}"
                parts.append(f"[{text}#{ref}]" if kind == "always" else f"{{{text}#{ref}}}")
                i = ids[-1] + 1
            else:
                parts.append(words[i]["w"])
                i += 1
        lines.append(f"[{tag} {words[a]['start']:.2f}–{words[b]['end']:.2f}] " + " ".join(parts))
    return "\n".join(lines)


# ---------- разбор аргументов ----------

def parse_ids(spec: str) -> set[int]:
    """«12» или «12-15» → множество индексов слов."""
    if "-" in spec:
        a, b = spec.split("-", 1)
        return set(range(int(a), int(b) + 1))
    return {int(spec)}


def parse_drops(items: list[str]) -> dict[str, set[int]]:
    """['a:12', 'a:20-22', 'b:3'] → {'a': {12, 20, 21, 22}, 'b': {3}}."""
    out: dict[str, set[int]] = {}
    for item in items:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            tag, ids = part.rsplit(":", 1)
            out.setdefault(tag, set()).update(parse_ids(ids))
    return out


def parse_select(spec: str) -> tuple[str, float | None, float | None, bool]:
    """'a' | 'a:12.5-40' | 'a:12.5-' | 'a:-40' | 'a:12-40=keep' → (тег, начало, конец, keep).

    keep — кусок целиком, как в исходнике: паузы не вырезаются, границы не уточняются
    (реакция, глоток, показ товара — пауза и есть содержание).
    """
    spec, _, flag = spec.partition("=")
    if flag and flag.strip() != "keep":
        raise ValueError(f"--select {spec}={flag}: после «=» бывает только keep")
    keep = bool(flag)
    if ":" not in spec:
        if keep:
            raise ValueError(f"--select {spec}=keep: укажите отрезок, например {spec}:12-18=keep")
        return spec, None, None, False
    tag, rng = spec.rsplit(":", 1)
    a, b = rng.split("-", 1)
    lo, hi = (float(a) if a else None), (float(b) if b else None)
    if keep and (lo is None or hi is None):
        raise ValueError(f"--select {spec}=keep: нужны оба края отрезка")
    return tag, lo, hi, keep


# ---------- построение плана ----------

def _clips_for_range(words: list[dict], dropped: set[int], lo: float, hi: float,
                     max_gap: float, pad: float) -> tuple[list[list[float]], int]:
    """Возвращает (куски [start, end], число вырезанных длинных пауз)."""
    in_range = [w for w in words if lo <= (w["start"] + w["end"]) / 2 <= hi]
    clips: list[list[float]] = []
    pauses = 0
    cur: list[float] | None = None
    prev: dict | None = None
    d_start: float | None = None  # границы вырезанных слов после prev
    d_end: float | None = None

    for w in in_range:
        if w["i"] in dropped:
            d_start = w["start"] if d_start is None else d_start
            d_end = w["end"]
            continue
        if cur is None:
            start = w["start"] - pad
            if d_end is not None:
                start = max(start, d_end)
            cur = [max(start, lo, 0.0), w["end"]]
        else:
            gap = w["start"] - prev["end"]
            if d_start is not None:
                cur[1] = max(prev["end"], min(prev["end"] + pad, d_start))
                clips.append(cur)
                cur = [min(w["start"], max(w["start"] - pad, d_end)), w["end"]]
            elif gap > max_gap:
                p = min(pad, gap / 2)
                cur[1] = prev["end"] + p
                clips.append(cur)
                cur = [w["start"] - p, w["end"]]
                pauses += 1
            else:
                cur[1] = w["end"]
        prev, d_start, d_end = w, None, None

    if cur is not None:
        end = prev["end"] + pad
        if d_start is not None:
            end = min(end, d_start)
        cur[1] = min(max(end, prev["end"]), hi)
        clips.append(cur)

    merged: list[list[float]] = []
    for c in clips:
        if c[1] - c[0] < MIN_CLIP:
            continue
        if merged and c[0] <= merged[-1][1] + 1e-3:
            merged[-1][1] = max(merged[-1][1], c[1])
        else:
            merged.append(c)
    return merged, pauses


def build_plan(transcripts: list[dict], selects: list[str] | None = None,
               drops: dict[str, set[int]] | None = None, fillers: Fillers | None = None,
               cut_always: bool = True, max_gap: float = DEFAULT_MAX_GAP,
               pad: float = DEFAULT_PAD) -> dict:
    by_tag = {source_tag(t): t for t in transcripts}
    if len(by_tag) != len(transcripts):
        raise ValueError("у исходников совпадают имена файлов — переименуйте их")
    fillers = fillers or load_fillers()
    drops = {k: set(v) for k, v in (drops or {}).items()}
    unknown = set(drops) - set(by_tag)
    if unknown:
        raise ValueError(f"--drop: неизвестные исходники {sorted(unknown)}; есть {sorted(by_tag)}")

    removed_fillers = []
    for tag, t in by_tag.items():
        for f in find_fillers(t["words"], fillers):
            if (f["kind"] == "always" and cut_always) or set(f["ids"]) & drops.get(tag, set()):
                drops.setdefault(tag, set()).update(f["ids"])
                removed_fillers.append(f"{tag}:{f['text']}")

    order = selects or list(by_tag)
    clips, pauses, sel_stats = [], 0, []
    for spec in order:
        tag, lo, hi, keep = parse_select(spec)
        if tag not in by_tag:
            raise ValueError(f"--select: нет исходника «{tag}»; есть {sorted(by_tag)}")
        t = by_tag[tag]
        lo = 0.0 if lo is None else lo
        hi = t["duration"] if hi is None else min(hi, t["duration"])
        if keep:
            part, n = ([[lo, hi]] if hi - lo >= MIN_CLIP else []), 0
        else:
            part, n = _clips_for_range(t["words"], drops.get(tag, set()), lo, hi, max_gap, pad)
        clips += [{"src": tag, "start": round(a, 3), "end": round(b, 3), **({"keep": True} if keep else {})}
                  for a, b in part]
        pauses += n
        sel_stats.append({"select": spec, "seconds": round(sum(b - a for a, b in part), 2)})

    dur_in = sum(t["duration"] for t in transcripts)
    dur_out = sum(c["end"] - c["start"] for c in clips)
    return {
        "version": 1,
        "sources": {tag: t["source"] for tag, t in by_tag.items()},
        "settings": {"max_gap": max_gap, "pad": pad, "cut_always_fillers": cut_always},
        "clips": clips,
        "dropped": {tag: sorted(ids) for tag, ids in drops.items() if ids},  # субтитры их не показывают
        "stats": {
            "duration_in": round(dur_in, 2),
            "duration_out": round(dur_out, 2),
            "clips": len(clips),
            "seconds_cut": round(dur_in - dur_out, 2),
            "long_pauses_cut": pauses,
            "fillers_cut": removed_fillers,
            **({"selects": sel_stats} if selects else {}),
        },
    }


# ---------- длительность (vedit length, plan --target) ----------

TEMPOS = {"динамичный": 0.25, "обычный": 0.40, "спокойный": 0.60}  # --max-gap для темпа (скилл, шаг 3)
SPEECH_JOIN = 0.15  # паузы короче внутри «чистой речи» не считаются паузами


def speech_seconds(transcript: dict, fillers: Fillers) -> float:
    """Чистая речь: слова без «э/эм», паузы короче SPEECH_JOIN склеены, длинные — выброшены."""
    hidden = {i for f in find_fillers(transcript["words"], fillers) if f["kind"] == "always" for i in f["ids"]}
    total, cur = 0.0, None
    for w in transcript["words"]:
        if w["i"] in hidden:
            continue
        if cur and w["start"] - cur[1] <= SPEECH_JOIN:
            cur[1] = max(cur[1], w["end"])
            continue
        if cur:
            total += cur[1] - cur[0]
        cur = [w["start"], w["end"]]
    if cur:
        total += cur[1] - cur[0]
    return total


def length_report(transcripts: list[dict], selects: list[str] | None = None,
                  drops: dict[str, set[int]] | None = None, fillers: Fillers | None = None,
                  max_gaps: dict[str, float] | None = None, pad: float = DEFAULT_PAD,
                  platforms: list[dict] | None = None) -> dict:
    """Сколько длится исходник, чистая речь и ролик после вырезки пауз при каждом темпе.

    С --select — то же для выбранных кусков (и по каждому куску отдельно): так считаются варианты
    длительности «что войдёт». Границы по громкости здесь не уточняются (быстро, без звука):
    готовый план обычно короче на 0–5 %.
    """
    fillers = fillers or load_fillers()
    max_gaps = max_gaps or TEMPOS
    src = sum(t["duration"] for t in transcripts)
    speech = sum(speech_seconds(t, fillers) for t in transcripts)
    tempos = {}
    for name, gap in max_gaps.items():
        p = build_plan(transcripts, selects, drops, fillers, max_gap=gap, pad=pad)
        tempos[name] = {"max_gap": gap, "seconds": p["stats"]["duration_out"]}
        if selects:
            tempos[name]["selects"] = p["stats"]["selects"]
    out = {"source_seconds": round(src, 2), "speech_seconds": round(speech, 2), "tempos": tempos}
    if platforms:
        out["platforms"] = {p["name"]: {"title": p["title"], "limit": p.get("limit"), "sweet": p.get("sweet")}
                            for p in platforms}
    out["line"] = length_line(out)
    return out


def length_line(rep: dict) -> str:
    t = " · ".join(f"{k} {v['seconds']:.0f} с" for k, v in rep["tempos"].items())
    line = (f"Исходник {rep['source_seconds']:.0f} с · чистая речь {rep['speech_seconds']:.0f} с · "
            f"после вырезки пауз и паразитов: {t}")
    for p in (rep.get("platforms") or {}).values():
        sw = p["sweet"]
        line += f" · {p['title']}: до {p['limit']} с" + (f", лучше {sw[0]}–{sw[1]} с" if sw else "")
    return line


def target_report(duration: float, target: float, max_gap: float) -> dict:
    """plan --target: итог против цели; > 10 % мимо — подсказка, что делать."""
    duration, target = float(duration), float(target)  # после refine длительность — numpy
    diff = (duration - target) / target
    rep = {"target": target, "duration": round(duration, 2), "diff_seconds": round(duration - target, 2),
           "diff_pct": round(diff * 100, 1), "ok": abs(diff) <= 0.10}
    if diff > 0.10:
        rep["hint"] = ("длиннее цели: убери блок из --select (самый слабый пункт, историю, повтор)"
                       + (f" или ускорь темп (--max-gap {max(0.25, max_gap - 0.15):.2f})" if max_gap > 0.25 else ""))
    elif diff < -0.10:
        rep["hint"] = "короче цели: верни блок в --select или замедли темп (--max-gap больше)"
    return rep

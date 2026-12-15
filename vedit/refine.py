"""Уточнение границ по энергии звука и фильтр галлюцинаций Whisper.

Тайминги слов Whisper неточны: короткое слово перед паузой «растягивается» на всю паузу
(«и» длиной 2 с — тишина остаётся в клипе), а начало слова бывает позже реального
(«хранить» вместо «сохранить» на стыке). Здесь границы клипов сверяются с огибающей
громкости (окна 10 мс): тишина внутри и по краям клипа вырезается, а начало/конец клипа,
попавшие на середину звучания, сдвигаются к реальному началу/концу звука — но не дальше
середины соседнего слова (чтобы не вернуть вырезанного паразита).
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HOP = 0.01          # окно огибающей, с
SR = 16000
MAX_EXTEND = 0.25   # насколько можно сдвинуть границу наружу, к реальному началу/концу звука
BRIDGE = 0.08       # провалы короче — внутри слова (смычка «п», «т»), не тишина
MIN_VOICE = 0.03    # всплески короче — щелчок, не голос
MIN_SNR = 15.0      # дБ: речь (95-й перцентиль) над фоном меньше — шумно (бар, улица), границы
                    # по громкости ненадёжны: согласные тонут в фоне, уточнение режет слова


@dataclass
class Envelope:
    db: np.ndarray      # громкость окон, dBFS
    voiced: np.ndarray  # окно со звуком речи
    floor: float        # уровень фона, dBFS
    threshold: float
    snr: float = 99.0   # громкая речь над фоном, дБ

    @property
    def noisy(self) -> bool:
        return self.snr < MIN_SNR

    def idx(self, t: float) -> int:
        return int(min(max(round(t / HOP), 0), len(self.db)))

    def voiced_frac(self, a: float, b: float) -> float:
        i, j = self.idx(a), self.idx(b)
        return float(self.voiced[i:j].mean()) if j > i else 0.0


def _runs(mask: np.ndarray, value: bool) -> list[tuple[int, int]]:
    """Отрезки [начало, конец) подряд идущих value."""
    m = np.concatenate([[not value], mask == value, [not value]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def make_envelope(samples: np.ndarray, sr: int = SR) -> Envelope:
    hop = int(sr * HOP)
    n = len(samples) // hop
    if n == 0:
        return Envelope(np.zeros(0), np.zeros(0, bool), -90.0, -80.0)
    frames = samples[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-6)
    floor = float(np.percentile(db, 10))
    loud = float(np.percentile(db, 95))
    # порог — треть пути от фона до громкой речи, но не ближе 6 дБ к фону и не выше 15 дБ над ним
    thr = floor + min(max((loud - floor) / 3, 6.0), 15.0)
    voiced = db > thr
    for a, b in _runs(voiced, False):  # смычки внутри слов не считаем тишиной
        if 0 < a and b < n and (b - a) * HOP < BRIDGE:
            voiced[a:b] = True
    for a, b in _runs(voiced, True):   # щелчки не считаем голосом
        if (b - a) * HOP < MIN_VOICE:
            voiced[a:b] = False
    return Envelope(db, voiced, floor, thr, loud - floor)


def load_envelope(path: str | Path) -> Envelope | None:
    try:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(SR),
             "-af", "highpass=f=80", "-f", "s16le", "-"], check=True, capture_output=True).stdout
    except subprocess.CalledProcessError:
        return None  # нет звука
    return make_envelope(np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0)


# ---------- границы клипов ----------

def _neighbours(words: list[dict], start: float, end: float,
                dropped: set[int] | frozenset = frozenset()) -> tuple[float, float]:
    """Середины слов, соседних с клипом: дальше них границу двигать нельзя. Соседнее слово вырезано
    (--drop, паразит) — нельзя заходить в него вовсе: граница не дальше его края (живое видео: вырезанное
    «то» возвращалось, когда начало куска тянулось к началу звука)."""
    before = [w for w in words if (w["start"] + w["end"]) / 2 < start]
    after = [w for w in words if (w["start"] + w["end"]) / 2 > end]
    lo = max(((w["end"] if w["i"] in dropped else (w["start"] + w["end"]) / 2) for w in before[-1:]),
             default=0.0)
    hi = min(((w["start"] if w["i"] in dropped else (w["start"] + w["end"]) / 2) for w in after[:1]),
             default=float("inf"))
    return lo, hi


def refine_clip(start: float, end: float, env: Envelope, words: list[dict],
                pad: float, max_gap: float, dropped: set[int] | frozenset = frozenset()
                ) -> list[tuple[float, float]]:
    """Один клип → уточнённые куски (тишина внутри длиннее max_gap вырезается)."""
    lo_lim, hi_lim = _neighbours(words, start, end, dropped)
    i, j = env.idx(start), env.idx(end)
    if j <= i:
        return [(start, end)]
    v = env.voiced
    # начало попало на середину звучания → назад к реальному началу звука
    if i > 0 and v[i]:
        k = i
        while k > 0 and v[k - 1] and (i - k) * HOP < MAX_EXTEND:
            k -= 1
        if (i - k) * HOP < MAX_EXTEND:  # нашли начало звука (а не уперлись в предел)
            start = max(k * HOP - pad / 2, lo_lim, start - MAX_EXTEND)
    # конец попал на середину звучания → вперёд к реальному концу звука
    if j < len(v) and v[j - 1]:
        k = j
        while k < len(v) and v[k] and (k - j) * HOP < MAX_EXTEND:
            k += 1
        if (k - j) * HOP < MAX_EXTEND:
            end = min(k * HOP + pad / 2, hi_lim, end + MAX_EXTEND)
    i, j = env.idx(start), env.idx(end)
    speech = [(a, b) for a, b in _runs(v[i:j], True)]
    if not speech:
        return [(start, end)]  # голоса не нашли (тихая речь ниже порога) — не трогаем
    # куски речи, разделённые тишиной длиннее max_gap, — отдельные клипы
    groups = [list(speech[0])]
    for a, b in speech[1:]:
        if (a - groups[-1][1]) * HOP > max_gap:
            groups.append([a, b])
        else:
            groups[-1][1] = b
    out = []
    for a, b in groups:
        s = max(start, (i + a) * HOP - pad)
        e = min(end, (i + b) * HOP + pad)
        out.append((round(s, 3), round(e, 3)))
    return out


def refine_plan(plan: dict, transcripts: dict[str, dict], envelopes: dict[str, Envelope | None]) -> dict:
    """Уточняет clips плана на месте. В stats.refine — что изменилось."""
    pad = plan["settings"]["pad"]
    max_gap = plan["settings"]["max_gap"]
    before = sum(c["end"] - c["start"] for c in plan["clips"])
    out, splits, changed = [], 0, 0
    noisy = {tag: round(e.snr, 1) for tag, e in envelopes.items() if e is not None and len(e.db) and e.noisy}
    for c in plan["clips"]:
        env = envelopes.get(c["src"])
        if c.get("keep") or env is None or not len(env.db) or c["src"] in noisy:
            out.append(c)
            continue
        parts = refine_clip(c["start"], c["end"], env, transcripts[c["src"]]["words"], pad, max_gap,
                            set(plan.get("dropped", {}).get(c["src"], [])))
        splits += len(parts) - 1
        changed += parts != [(c["start"], c["end"])]
        for s, e in parts:
            if (out and out[-1]["src"] == c["src"] and not out[-1].get("keep")
                    and s <= out[-1]["end"] + 1e-3 and s >= out[-1]["start"]):
                out[-1]["end"] = max(out[-1]["end"], e)  # сомкнулись с предыдущим — склеиваем
            elif e - s >= 0.1:
                out.append({"src": c["src"], "start": s, "end": e})
    plan["clips"] = out
    after = sum(c["end"] - c["start"] for c in out)
    st = plan["stats"]
    st["duration_out"] = round(after, 2)
    st["seconds_cut"] = round(st["duration_in"] - after, 2)
    st["clips"] = len(out)
    st["refine"] = {"clips_changed": changed, "silences_cut": splits,
                    "seconds_delta": round(after - before, 2)}
    if noisy:
        st["refine"]["skipped_noisy"] = {t: f"речь над фоном {v} дБ (< {MIN_SNR:g}) — границы по Whisper"
                                         for t, v in noisy.items()}
    return plan


# ---------- галлюцинации Whisper ----------

# Фразы, которые Whisper «слышит» в тишине (наследие субтитров из обучающих данных).
HALLUCINATIONS = re.compile(
    r"редактор субтитров|корректор|субтитры (сделал|создавал|подготовил|делал)|"
    r"продолжение следует|подписывайтесь на (наш )?канал|ставьте лайк|"
    r"спасибо за (просмотр|внимание)|dimatorzok|синецкая|семкин|егорова", re.IGNORECASE)


def filter_hallucinations(words: list[dict], segs: list[dict], env: Envelope | None
                          ) -> tuple[list[dict], list[dict], list[dict]]:
    """Убирает выдуманное Whisper'ом. Возвращает (слова, сегменты, выброшенное с причиной).

    Сегмент выбрасывается, если в нём почти нет голоса (по огибающей), или это известная
    фраза-галлюцинация и голоса в нём меньше половины, или все его слова нулевой длины.
    Отдельное слово нулевой длины выбрасывается, если вокруг него тишина.
    """
    dropped, keep_ids = [], set()
    for seg in segs:
        a, b = seg["words"]
        ids = list(range(a, b + 1))
        ws = [words[k] for k in ids]
        voiced = env.voiced_frac(seg["start"], seg["end"]) if env is not None else 1.0
        zero = all(w["end"] - w["start"] <= 0.02 for w in ws)
        reason = None
        # в шуме (бар, улица) «тихо» по огибающей ещё не тишина: выбрасываем, только если и пик ниже порога
        quiet = env is not None and voiced < 0.1 and (
            not env.noisy or env.db[env.idx(seg["start"]):env.idx(seg["end"]) + 1].max(initial=-90) < env.threshold)
        if quiet:
            reason = "тишина"
        elif HALLUCINATIONS.search(seg["text"]) and voiced < 0.5:
            reason = "известная фраза-галлюцинация"
        elif zero:
            reason = "слова нулевой длины"
        if reason:
            dropped.append({"start": seg["start"], "end": seg["end"], "text": seg["text"], "reason": reason})
            continue
        for k, w in zip(ids, ws):
            if (w["end"] - w["start"] <= 0.02 and env is not None
                    and env.voiced_frac(w["start"] - 0.05, w["end"] + 0.05) == 0 and not env.noisy):
                dropped.append({"start": w["start"], "end": w["end"], "text": w["w"],
                                "reason": "слово нулевой длины в тишине"})
                continue
            keep_ids.add(k)
    # перенумерация: индексы слов — это адреса для --drop и --fix
    new_idx, out_words = {}, []
    for k, w in enumerate(words):
        if k in keep_ids:
            new_idx[k] = len(out_words)
            out_words.append({**w, "i": len(out_words)})
    out_segs = []
    for seg in segs:
        kept = [new_idx[k] for k in range(seg["words"][0], seg["words"][1] + 1) if k in new_idx]
        if kept:
            text = " ".join(out_words[k]["w"] for k in kept)
            out_segs.append({**seg, "text": text, "words": [kept[0], kept[-1]]})
    return out_words, out_segs, dropped

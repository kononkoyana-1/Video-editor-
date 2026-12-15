"""Обработка голоса: срез низов → шумоподавление → выравниватель фраз → эквалайзер → де-эссер →
компрессор → лимитер → громкость.

Всё считается на склеенном ролике (без скачков фона на стыках). Громкость — loudnorm в 2 прохода:
замер, затем точное применение в линейном режиме. Линейный режим важен: динамический режим
loudnorm работает как автоусиление и поднимает шум в паузах. Чтобы линейный режим был возможен,
перед loudnorm стоит лимитер, срезающий редкие пики. Тихие и громкие фразы выравнивает dynaudnorm
с порогом: паузы он не усиливает. Шумоподавление и порог подстраиваются под уровень шума исходников.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import yaml

PRESETS = Path(__file__).resolve().parent.parent / "presets" / "audio.yaml"
SR = 48000

# Модель RNNoise (оригинальная модель Xiph, BSD-3) из коллекции для ffmpeg arnndn.
RNN_URL = ("https://raw.githubusercontent.com/richardpl/arnndn-models/"
           "0fda24c46d78f0207d820bb970fbe85c1971b39c/std.rnnn")
RNN_SHA256 = "6b8943dc4a9b6b24425873992a44f29c0577503276456af46a8854774faeb294"
RNN_FILE = "std.rnnn"  # под этим именем модель кладётся рядом с ffmpeg (cwd) при рендере

# afftdn: порог шума nf = уровень шума в паузах + запас. Подобрано замерами на 3 уровнях шума:
# меньше запас — шум остаётся, больше — начинает страдать голос.
DENOISE = {
    "light": {"nr": 12, "nf_offset": 8, "rnn_mix": None, "gate_range": 10},
    "strong": {"nr": 20, "nf_offset": 12, "rnn_mix": 0.7, "gate_range": 15},  # + нейросеть для «рваного» шума
}
# Мягкий экспандер в паузах: выравниватель и компрессор поднимают тихие места вместе с фоном,
# экспандер приглушает паузы на gate_range дБ (не «рубит» до тишины — без эффекта «пропадающего звука»).
GATE_OVER_FLOOR = 10  # дБ над уровнем шума: ниже — пауза
NF_RANGE = (-75, -25)
LEVELER_THRESHOLD = 15  # дБ над уровнем шума: тише — пауза, её выравниватель не трогает
LIMIT_MARGIN = 1.0      # дБ запаса под целевым пиком: межсэмпловые пики и AAC
# Шумная запись (бар, улица): громкая речь над фоном меньше чем на столько дБ. Тогда пороги «фон + 10/15 дБ»
# оказываются выше самой речи — экспандер и выравниватель глушат фразы (на живом видео из бара — до −40 дБ).
# В шуме экспандер не ставится (паузы — это фон заведения, «качать» его нельзя), а порог выравнивателя —
# посередине между фоном и речью.
NOISY_SNR = 15


def load_preset(name: str, path: str | Path = PRESETS) -> tuple[dict, dict]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    loud = data.pop("loudness")
    if name not in data:
        raise ValueError(f"нет звукового пресета «{name}»; есть {sorted(data)}")
    return data[name], loud


def _lin(db: float) -> float:
    return 10 ** (db / 20)


def _pcm(args: list[str], af: str | None = None, cwd: str | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", *args, "-vn"] + (["-af", af] if af else []) + \
          ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    out = subprocess.run(cmd, check=True, capture_output=True, cwd=cwd).stdout
    return np.frombuffer(out, np.float32)


def levels(path: str | Path) -> tuple[float, float] | None:
    """(уровень фона, уровень громкой речи), dBFS: 10-й и 95-й процентили громкости 50-мс окон."""
    try:
        x = _pcm(["-i", str(path)], "highpass=f=80")
    except subprocess.CalledProcessError:
        return None  # нет звуковой дорожки
    win = SR // 20
    if len(x) < win * 10:
        return None
    frames = x[: len(x) // win * win].reshape(-1, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    return float(20 * np.log10(np.percentile(rms, 10))), float(20 * np.log10(np.percentile(rms, 95)))


def speech_level(paths: list[str], cwd: str | None = None) -> float | None:
    """Уровень громкой речи (95-й процентиль 50-мс окон), dBFS, по кускам одного исходника вместе."""
    xs = []
    for p in paths:
        try:
            xs.append(_pcm(["-i", str(p)], "highpass=f=80", cwd=cwd))
        except subprocess.CalledProcessError:
            continue
    x = np.concatenate(xs) if xs else np.zeros(0, np.float32)
    win = SR // 20
    if len(x) < win * 10:
        return None
    rms = np.sqrt(np.mean(x[: len(x) // win * win].reshape(-1, win) ** 2, axis=1) + 1e-12)
    return float(20 * np.log10(np.percentile(rms, 95)))


def match_gains(levels_db: dict[str, float | None], max_gain: float) -> dict[str, float]:
    """Поправки громкости исходников (дБ): речь каждого — к медиане, не больше ±max_gain.

    Влог из нескольких видео: телефон на горе и в шумном баре пишет речь с разницей до 10 дБ —
    без поправки громкость прыгает на каждой склейке, а общий loudnorm это не лечит.
    """
    known = {t: v for t, v in levels_db.items() if v is not None}
    if len(known) < 2:
        return {t: 0.0 for t in levels_db}
    ref = float(np.median(list(known.values())))
    return {t: (round(min(max(ref - known[t], -max_gain), max_gain), 1) if t in known else 0.0)
            for t in levels_db}


def noise_floor(path: str | Path) -> float | None:
    """Уровень фона, dBFS (паузы и вдохи)."""
    lv = levels(path)
    return lv[0] if lv else None


def denoise_filters(level: str, floor_db: float | None, model: str = RNN_FILE,
                    snr_db: float | None = None) -> list[str]:
    if level == "off":
        return []
    if level not in DENOISE:
        raise ValueError(f"шумоподавление: off | light | strong, а не «{level}»")
    cfg = DENOISE[level]
    out = []
    if floor_db is not None:
        nf = min(max(round(floor_db + cfg["nf_offset"]), NF_RANGE[0]), NF_RANGE[1])
        out.append(f"afftdn=nr={cfg['nr']}:nf={nf}")
    if cfg["rnn_mix"]:
        out.append(f"arnndn=m={model}:mix={cfg['rnn_mix']}")
    if floor_db is not None and cfg["gate_range"] and not (snr_db is not None and snr_db < NOISY_SNR):
        thr = _lin(floor_db + GATE_OVER_FLOOR)
        out.append(f"agate=threshold={thr:.6f}:range={_lin(-cfg['gate_range']):.4f}:ratio=2"
                   f":attack=10:release=250:knee=4")
    return out


def build_chain(preset: dict, denoise: str | None = None, floor_db: float | None = None,
                model: str = RNN_FILE, snr_db: float | None = None) -> str:
    """Цепочка фильтров до лимитера и громкости. Пустая строка — обработки нет.

    snr_db — громкая речь над фоном; меньше NOISY_SNR — шумная запись (см. NOISY_SNR).
    """
    f: list[str] = []
    if preset.get("highpass"):
        f.append(f"highpass=f={preset['highpass']}")
    f += denoise_filters(denoise or preset.get("denoise") or "off", floor_db, model, snr_db)
    lev = preset.get("leveler")
    if lev:
        over = LEVELER_THRESHOLD if snr_db is None or snr_db >= NOISY_SNR else snr_db / 2
        thr = _lin((floor_db if floor_db is not None else -60) + over)
        f.append(f"dynaudnorm=f=400:g={lev['window']}:p=0.9:m={_lin(lev['max_gain']):.2f}:t={thr:.6f}")
    for band in preset.get("eq") or []:
        f.append(f"equalizer=f={band['f']}:t=q:w={band['q']}:g={band['g']}")
    if preset.get("deesser"):
        f.append(f"deesser=i={preset['deesser']}")
    c = preset.get("compressor")
    if c:
        f.append(f"acompressor=threshold={_lin(c['threshold']):.5f}:ratio={c['ratio']}"
                 f":attack={c['attack']}:release={c['release']}:makeup={_lin(c.get('makeup', 0)):.4f}")
    return ",".join(f)


def compensate(chain: str, lag: float) -> str:
    """Шумоподавление запаздывает на десятки мс — сдвигаем звук обратно, чтобы губы совпали."""
    if lag <= 0 or not chain:
        return chain
    return f"{chain},atrim=start={lag:.4f},asetpts=PTS-STARTPTS,apad=pad_dur={lag:.4f}"


def estimate_lag(args: list[str], chain: str, cwd: str | None = None, seconds: int = 20) -> float:
    """Задержка цепочки, с: корреляция обработанного и исходного звука на первых секундах."""
    if not chain:
        return 0.0
    i = len(args) - 1 - args[::-1].index("-i")  # -t — входной параметр, ставим перед -i
    head = [*args[:i], "-t", str(seconds), *args[i:]]
    a = _pcm(head, "highpass=f=80", cwd)
    b = _pcm(head, chain, cwd)
    n = min(len(a), len(b))
    if n < SR or np.sqrt(np.mean(a[:n] ** 2)) < 1e-4:
        return 0.0
    size = 1 << (2 * n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(b[:n], size) * np.conj(np.fft.rfft(a[:n], size)), size)
    max_lag = int(0.2 * SR)
    lag = int(np.argmax(corr[: max_lag + 1]))
    return lag / SR


def gain_stage(gain: float, target: dict) -> str:
    """Подъём громкости + лимитер под целевым пиком.

    Порядок важен: сначала громкость, потом лимитер (наоборот — лимитер срежет слишком много).
    """
    ceiling = target["TP"] - LIMIT_MARGIN
    return f"volume={gain:.2f}dB,alimiter=limit={_lin(ceiling):.5f}:attack=5:release=50:level=0"


def loudnorm_filter(target: dict, measured: dict | None = None) -> str:
    base = f"loudnorm=I={target['I']}:TP={target['TP']}:LRA={target['LRA']}"
    if measured is None:
        return base + ":print_format=json"
    # Линейный режим требует, чтобы целевой LRA был не меньше замеренного. Фразы ровняет
    # выравниватель, поэтому LRA здесь только условие, а не цель.
    lra = min(50.0, max(float(target["LRA"]), float(measured["input_lra"]) + 1))
    base = f"loudnorm=I={target['I']}:TP={target['TP']}:LRA={lra:.1f}"
    return (base + f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}"
            f":measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}:linear=true:print_format=json")


def parse_loudnorm(stderr: str) -> dict:
    """Последний JSON-блок, который loudnorm печатает в stderr."""
    blocks = re.findall(r"\{[^{}]*\}", stderr)
    if not blocks:
        raise RuntimeError("loudnorm не напечатал замер:\n" + stderr[-1500:])
    return json.loads(blocks[-1])


def measure(args: list[str], chain: str, target: dict, cwd: str | None = None) -> dict:
    """Первый проход loudnorm: громкость звука после цепочки."""
    af = ",".join(x for x in (chain, loudnorm_filter(target)) if x)
    res = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *args, "-vn", "-af", af,
                          "-f", "null", "-"], capture_output=True, text=True, cwd=cwd)
    if res.returncode != 0:
        raise RuntimeError("ffmpeg упал при замере громкости:\n" + res.stderr[-1500:])
    return parse_loudnorm(res.stderr)


def prepare(args: list[str], chain: str, target: dict, cwd: str | None = None,
            max_rounds: int = 4) -> tuple[str, dict, dict]:
    """Замеры и итоговый фильтр. Возвращает (фильтр, замер до подъёма громкости, замер для loudnorm).

    Если после подъёма до цели пики вылезут — поднимаем громкость сами и ставим лимитер.
    Лимитер съедает часть громкости, поэтому подъём уточняется за несколько замеров, пока
    громкость не окажется в пределах 0.5 дБ от цели. Тогда loudnorm остаётся линейная доводка.
    """
    first = measure(args, chain, target, cwd)
    full, measured, gain = chain, first, 0.0
    ceiling = target["TP"] - LIMIT_MARGIN
    for _ in range(max_rounds):
        offset = target["I"] - float(measured["input_i"])
        if float(measured["input_tp"]) + offset <= ceiling or abs(offset) <= 0.5:
            break
        gain += offset
        full = ",".join(x for x in (chain, gain_stage(gain, target)) if x)
        measured = measure(args, full, target, cwd)
    return final_filter(full, target, measured), first, measured


def final_filter(chain: str, target: dict, measured: dict) -> str:
    """Второй проход: точная громкость; loudnorm отдаёт 192 кГц — возвращаем 48."""
    return ",".join(x for x in (chain, loudnorm_filter(target, measured), f"aresample={SR}") if x)


def loudness(path: str | Path) -> dict:
    """Замер готового файла: интегральная громкость (LUFS), истинный пик (dBTP), разброс (LU)."""
    m = measure(["-i", str(path)], "", {"I": -14, "TP": -1, "LRA": 11})
    return {"integrated_lufs": float(m["input_i"]), "true_peak_dbtp": float(m["input_tp"]),
            "lra_lu": float(m["input_lra"])}


def ensure_rnn_model(cache: str | Path | None = None) -> Path:
    """Скачивает модель RNNoise один раз в ~/.cache/vedit."""
    cache = Path(cache or os.environ.get("VEDIT_CACHE", Path.home() / ".cache" / "vedit"))
    path = cache / RNN_FILE
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == RNN_SHA256:
        return path
    data = urllib.request.urlopen(RNN_URL, timeout=60).read()
    if hashlib.sha256(data).hexdigest() != RNN_SHA256:
        raise RuntimeError("модель RNNoise скачалась повреждённой (контрольная сумма не совпала)")
    cache.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path

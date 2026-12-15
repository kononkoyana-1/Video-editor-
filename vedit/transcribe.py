"""Транскрипция с таймкодами каждого слова (faster-whisper, CPU)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .media import probe

# Hugging Face по умолчанию качает через Xet-хранилище; обычный HTTP надёжнее за прокси.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

# Whisper склонен «чистить» речь и выбрасывать «э», «эм», «ну».
# Подсказка в таком же стиле заставляет его писать речь дословно, с паразитами.
VERBATIM_PROMPT = "Ну, э-э, короче, вот. Эм, значит, мы, ну, как бы начнём. Мм, типа, в общем, да."

DEFAULT_MODEL = "small"   # чистая запись: быстро и достаточно точно
NOISY_MODEL = "medium"    # шумная (бар, улица): small путает слова, medium на CPU лишь ~1.2× дольше


def choose_model(path: str | Path, explicit: str | None = None) -> tuple[str, str]:
    """Модель Whisper и почему она. Явная (--model, VEDIT_WHISPER_MODEL) — всегда она.

    Иначе — по шуму: громкая речь над фоном меньше audio.NOISY_SNR дБ (тот же порог, что у обработки
    звука и уточнения границ) — medium, иначе small.
    """
    explicit = explicit or os.environ.get("VEDIT_WHISPER_MODEL")
    if explicit:
        return explicit, "задана явно"
    from .audio import NOISY_SNR, levels
    lv = levels(path)
    if lv is None:
        return DEFAULT_MODEL, "уровень шума не измерить (короткий файл или нет звука)"
    floor, speech = lv
    snr = speech - floor
    if snr < NOISY_SNR:
        return NOISY_MODEL, (f"шумная запись: речь над фоном {snr:.1f} дБ (< {NOISY_SNR}) — "
                             f"{NOISY_MODEL} точнее в шуме")
    return DEFAULT_MODEL, f"речь над фоном {snr:.1f} дБ (≥ {NOISY_SNR}) — {DEFAULT_MODEL} хватает"


def load_audio(path: str | Path, sr: int = 16000):
    """Звук → 16 кГц моно float32 через системный ffmpeg (не зависим от версии PyAV)."""
    import numpy as np

    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sr),
         "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def transcribe(video: str | Path, out: str | Path, model_name: str = DEFAULT_MODEL,
               language: str = "ru", verbatim: bool = True) -> dict:
    from faster_whisper import WhisperModel  # тяжёлый импорт — только когда нужен

    info = probe(video, need_video=False)  # годится и .wav
    if not info.has_audio:
        raise ValueError(f"{video}: нет звука — расшифровывать нечего")

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, meta = model.transcribe(
        load_audio(video),
        language=language,
        word_timestamps=True,
        initial_prompt=VERBATIM_PROMPT if verbatim else None,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
        condition_on_previous_text=False,  # меньше «галлюцинаций» на длинных записях
    )

    words, segs = [], []
    for seg in segments:
        seg_words = []
        for w in seg.words or []:
            text = w.word.strip()
            if not text:
                continue
            seg_words.append(len(words))
            words.append({
                "i": len(words),
                "w": text,
                "start": round(w.start, 3),
                "end": round(w.end, 3),
                "p": round(w.probability, 3),
            })
        if seg_words:
            segs.append({"start": round(seg.start, 3), "end": round(seg.end, 3),
                         "text": seg.text.strip(), "words": [seg_words[0], seg_words[-1]]})

    # Whisper выдумывает текст на тишине («Редактор субтитров…») — сверяем с громкостью
    from .refine import filter_hallucinations, load_envelope
    words, segs, dropped = filter_hallucinations(words, segs, load_envelope(video))

    result = {
        "source": str(video),
        "duration": info.duration,
        "language": meta.language,
        "model": model_name,
        "words": words,
        "segments": segs,
        "dropped": dropped,  # выброшено как галлюцинация — для проверки глазами
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

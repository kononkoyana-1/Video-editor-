import subprocess
import sys
import types

import numpy as np
import pytest

from vedit.plan import build_plan
from vedit.refine import (SR, Envelope, filter_hallucinations, load_envelope, make_envelope,
                          refine_clip, refine_plan)


def signal(spans, dur=8.0, seed=0):
    """Фон −60 дБ и «голос» (тон −20 дБ) в указанных интервалах."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 10 ** (-60 / 20), int(dur * SR)).astype(np.float32)
    t = np.arange(len(x)) / SR
    for a, b in spans:
        m = (t >= a) & (t < b)
        x[m] += 0.14 * np.sin(2 * np.pi * 200 * t[m])
    return x


def W(i, w, s, e):
    return {"i": i, "w": w, "start": s, "end": e, "p": 0.9}


def T(words, dur=8.0):
    return {"source": "/x/a.mp4", "duration": dur, "words": words,
            "segments": [{"start": words[0]["start"], "end": words[-1]["end"], "text": "",
                          "words": [0, len(words) - 1]}]}


def test_envelope_threshold_between_floor_and_speech():
    env = make_envelope(signal([(1, 2)]))
    assert -65 < env.floor < -55
    assert env.floor + 6 <= env.threshold <= env.floor + 15
    assert env.voiced_frac(1.1, 1.9) == 1.0 and env.voiced_frac(3, 4) == 0.0


def test_stretched_word_silence_cut():
    # «и» звучит 1.0–1.2, а Whisper растянул его до 3.0 — пауза 1.8 с внутри клипа
    env = make_envelope(signal([(0.5, 1.2), (3.0, 3.5)]))
    words = [W(0, "мы", 0.5, 0.9), W(1, "и", 0.95, 3.0), W(2, "дом", 3.0, 3.5)]
    plan = build_plan([T(words)], pad=0.1, max_gap=0.4)
    assert len(plan["clips"]) == 1  # по таймингам слов паузы нет
    refine_plan(plan, {"a": T(words)}, {"a": env})
    clips = [(c["start"], c["end"]) for c in plan["clips"]]
    assert len(clips) == 2
    assert clips[0][1] == pytest.approx(1.3, abs=0.03)
    assert clips[1][0] == pytest.approx(2.9, abs=0.03)
    assert plan["stats"]["refine"]["silences_cut"] == 1
    assert plan["stats"]["duration_out"] < 2.0


def test_word_onset_recovered():
    # реальное «со-хранить» звучит с 5.0, Whisper поставил начало на 5.2 (после вырезанной паузы)
    env = make_envelope(signal([(3.5, 4.0), (5.0, 5.6)]))
    words = [W(0, "надо", 3.5, 4.0), W(1, "сохранить", 5.2, 5.6)]
    out = refine_clip(5.1, 5.7, env, words, pad=0.1, max_gap=0.4)
    assert out[0][0] == pytest.approx(4.95, abs=0.03)
    # но не дальше середины предыдущего слова
    env2 = make_envelope(signal([(3.5, 5.6)]))
    out2 = refine_clip(5.1, 5.7, env2, [W(0, "э", 4.9, 5.05), W(1, "сохранить", 5.2, 5.6)], 0.1, 0.4)
    assert out2[0][0] >= 4.975 - 1e-6


def test_quiet_speech_untouched():
    env = make_envelope(signal([(1, 2)]))
    assert refine_clip(4.0, 5.0, env, [], 0.1, 0.4) == [(4.0, 5.0)]


def test_hallucinations_filtered_and_reindexed():
    env = make_envelope(signal([(0.5, 2.0), (3.0, 3.6)]))
    words = [W(0, "Привет", 0.5, 1.0), W(1, "всем", 1.1, 2.0),
             W(2, "Спасибо", 3.0, 3.3), W(3, "за", 3.3, 3.4), W(4, "просмотр", 3.4, 3.6),
             W(5, "Редактор", 5.0, 5.5), W(6, "субтитров", 5.5, 6.0), W(7, "А.Синецкая", 6.0, 6.0),
             W(8, "так", 2.5, 2.5)]
    segs = [{"start": 0.5, "end": 2.0, "text": "Привет всем", "words": [0, 1]},
            {"start": 3.0, "end": 3.6, "text": "Спасибо за просмотр", "words": [2, 4]},
            {"start": 5.0, "end": 6.0, "text": "Редактор субтитров А.Синецкая", "words": [5, 7]},
            {"start": 2.5, "end": 2.5, "text": "так", "words": [8, 8]}]
    w, s, dropped = filter_hallucinations(words, segs, env)
    assert [x["w"] for x in w] == ["Привет", "всем", "Спасибо", "за", "просмотр"]  # сказано вслух — оставили
    assert [x["i"] for x in w] == [0, 1, 2, 3, 4]
    assert [x["words"] for x in s] == [[0, 1], [2, 4]]
    assert {d["reason"] for d in dropped} == {"тишина"}
    # без огибающей фраза-галлюцинация с нулевыми словами всё равно уходит
    _, _, d2 = filter_hallucinations(words[7:8], [{"start": 6, "end": 6, "text": "x", "words": [0, 0]}], None)
    assert d2[0]["reason"] == "слова нулевой длины"


def test_known_phrase_dropped_when_mostly_silent():
    env = make_envelope(signal([(5.0, 5.3)]))  # короткий шорох внутри «фразы»
    words = [W(0, "Редактор", 5.0, 5.5), W(1, "субтитров", 5.5, 6.5)]
    segs = [{"start": 5.0, "end": 6.5, "text": "Редактор субтитров", "words": [0, 1]}]
    w, s, dropped = filter_hallucinations(words, segs, env)
    assert w == [] and dropped[0]["reason"] == "известная фраза-галлюцинация"


def noisy_signal(spans, dur=8.0, seed=0):
    """Бар: громкий фон (≈ −26 дБ) и голос всего на ~8 дБ громче."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.05, int(dur * SR)).astype(np.float32)
    t = np.arange(len(x)) / SR
    for a, b in spans:
        m = (t >= a) & (t < b)
        x[m] += 0.16 * np.sin(2 * np.pi * 200 * t[m])
    return x


def test_noisy_audio_keeps_whisper_bounds():
    # в шуме тихие согласные ниже порога: уточнение резало бы слова — пропускаем, отмечаем в stats
    env = make_envelope(noisy_signal([(0.5, 1.2), (3.0, 3.5)]))
    assert env.noisy and not make_envelope(signal([(1, 2)])).noisy
    words = [W(0, "мы", 0.5, 0.9), W(1, "и", 0.95, 3.0), W(2, "дом", 3.0, 3.5)]
    plan = build_plan([T(words)], pad=0.1, max_gap=0.4)
    clips = [dict(c) for c in plan["clips"]]
    refine_plan(plan, {"a": T(words)}, {"a": env})
    assert plan["clips"] == clips
    assert "a" in plan["stats"]["refine"]["skipped_noisy"]


def test_noisy_audio_loud_segment_not_called_silence():
    # реплика в шуме: доля «голоса» мала, но пик выше порога — это не тишина
    env = make_envelope(noisy_signal([(0.5, 2.0), (5.0, 5.1)]))
    words = [W(0, "Здрасте", 4.9, 5.6), W(1, "Субтитры", 7.0, 7.5)]
    segs = [{"start": 4.9, "end": 5.6, "text": "Здрасте", "words": [0, 0]},
            {"start": 7.0, "end": 7.5, "text": "Субтитры", "words": [1, 1]}]
    w, _, dropped = filter_hallucinations(words, segs, env)
    assert [x["w"] for x in w] == ["Здрасте"]
    assert [d["text"] for d in dropped] == ["Субтитры"]


def test_transcribe_accepts_wav(tmp_path, monkeypatch):
    wav = tmp_path / "voice.wav"
    signal([(0.5, 1.5)], dur=3).tofile(tmp_path / "raw.f32")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1",
                    "-i", str(tmp_path / "raw.f32"), str(wav)], check=True)
    assert load_envelope(wav).voiced_frac(0.6, 1.4) == 1.0

    Word = types.SimpleNamespace
    seg_ok = Word(start=0.5, end=1.5, text="Привет", words=[Word(word=" Привет", start=0.5, end=1.5, probability=0.9)])
    seg_bad = Word(start=2.0, end=2.9, text="Продолжение следует",
                   words=[Word(word=" Продолжение", start=2.0, end=2.5, probability=0.3),
                          Word(word=" следует", start=2.5, end=2.9, probability=0.3)])

    class FakeModel:
        def __init__(self, *a, **k):
            pass

        def transcribe(self, audio, **k):
            assert audio.dtype == np.float32 and len(audio) > 16000
            return iter([seg_ok, seg_bad]), Word(language="ru")

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from vedit.transcribe import transcribe
    t = transcribe(wav, tmp_path / "voice.json")
    assert [w["w"] for w in t["words"]] == ["Привет"]
    assert t["dropped"][0]["text"] == "Продолжение следует"


def test_envelope_none_without_audio(tmp_path):
    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=1", str(v)], check=True)
    assert load_envelope(v) is None
    assert isinstance(make_envelope(np.zeros(10, np.float32)), Envelope)


def test_boundary_does_not_reach_into_dropped_word():
    """Начало куска на звучании тянется назад к началу звука — но не внутрь вырезанного слова."""
    from vedit.refine import _neighbours
    words = [W(0, "то", 1.0, 1.4), W(1, "в", 1.45, 1.8)]
    assert _neighbours(words, 1.45, 1.8) == (1.2, float("inf"))
    assert _neighbours(words, 1.45, 1.8, {0}) == (1.4, float("inf"))

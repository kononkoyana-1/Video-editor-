"""Этап 6: пресеты платформ, длительность (vedit length, --target), keep-кусок, выбор модели Whisper,
зоны субтитров по платформе, пакетный экспорт (общий звук на все версии, ошибка одной версии)."""

import json
import math
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from vedit import platforms as pf
from vedit.plan import build_plan, length_report, parse_select, target_report

ALL = ["reels", "tiktok", "shorts", "youtube", "vk_clips"]


# ---------- пресеты ----------

def test_presets_complete_and_sane():
    allp = pf.load_all()
    assert set(ALL) <= set(allp)
    for name in ALL:
        p = allp[name]
        assert p["limit"] > 0 and p["loudness"] == {"I": -14, "TP": -1}
        assert p["video"]["codec"] == "libx264" and p["video"]["profile"] == "high"
        assert p["audio"]["rate"] == 48000 and p["video"]["faststart"]
        s = p["safe"]
        assert 0 <= s["top"] < 0.3 and 0 < s["bottom"] < 0.5 and s["left"] < 0.2 and s["right"] < 0.3
        assert s["top"] + s["bottom"] < 0.6          # остаётся место для кадра
        if p["sweet"]:
            assert p["sweet"][0] < p["sweet"][1] <= p["limit"]
    assert (allp["youtube"]["width"], allp["youtube"]["height"]) == (1920, 1080)
    assert all(pf.vertical(allp[n]) for n in ALL if n != "youtube")
    assert allp["youtube"]["audio"]["bitrate"] == "384k"       # своё поверх общих умолчаний
    assert allp["reels"]["audio"]["bitrate"] == "192k"
    # у Reels, TikTok и Shorts зоны разные
    assert len({tuple(allp[n]["safe"].values()) for n in ("reels", "tiktok", "shorts")}) == 3


def test_parse_list_aliases_and_errors():
    assert [p["name"] for p in pf.parse_list("reels, TikTok,yt vk reels")] == ["reels", "tiktok", "youtube", "vk_clips"]
    with pytest.raises(ValueError, match="нет платформы"):
        pf.get("myspace")


def test_duration_verdict():
    p = pf.get("shorts")
    assert pf.duration_verdict(35, p, 35)["ok"]
    v = pf.duration_verdict(200, p, 35)
    assert not v["ok"] and any("лимита" in n for n in v["notes"]) and v["vs_target_pct"] > 400
    assert "notes" in pf.duration_verdict(30, p, 40)            # на 25 % короче цели


# ---------- субтитры по платформе ----------

@pytest.mark.parametrize("name", ALL)
def test_platform_subtitles_outside_danger_zones(name):
    from vedit.subtitles import resolve_style, subs_rect
    p = pf.get(name)
    style = resolve_style(None, p["width"], p["height"], platform=p)
    box = subs_rect(style, p["width"], p["height"])
    assert pf.zones_hit(box, p, min_share=0.0) == []
    assert box[3] <= p["height"] * (1 - p["safe"]["bottom"]) + 1      # над нижней зоной
    assert style["margin_v"] == pytest.approx(p["safe"]["bottom"] + 0.02)


def test_platform_styles_differ_and_highlight_off():
    from vedit.subtitles import resolve_style
    r = resolve_style(None, 1080, 1920, platform=pf.get("reels"))
    t = resolve_style(None, 1080, 1920, platform=pf.get("tiktok"))
    y = resolve_style(None, 1920, 1080, platform=pf.get("youtube"))
    assert r["margin_v"] > t["margin_v"]                     # у Reels нижняя зона выше
    assert r["uppercase"] and not y["uppercase"]             # стиль платформы: reels / youtube
    assert resolve_style(None, 1080, 1920, platform=pf.get("reels"), highlight=False)["highlight"] is None


def test_ass_uses_side_margins():
    from vedit.subtitles import build_ass, resolve_style
    st = resolve_style(None, 1080, 1920, platform=pf.get("tiktok"))
    ass = build_ass([[{"text": "привет", "start": 0, "end": 1}]], st, 1080, 1920)
    line = next(l for l in ass.splitlines() if l.startswith("Style:")).split(",")
    assert int(line[-4]) == round(1080 * 0.06) and int(line[-3]) == round(1080 * 0.15)


# ---------- длительность ----------

def W(i, w, s, e):
    return {"i": i, "w": w, "start": s, "end": e, "p": 0.9}


def T(words, source="/x/a.mp4", duration=20.0):
    return {"source": source, "duration": duration, "words": words,
            "segments": [{"start": 0, "end": duration, "words": [0, len(words) - 1]}]}


def _talk():
    # 3 фразы по 4 слова; между фразами паузы 0.5 и 1.5 с; «э» посередине
    words, t, i = [], 0.5, 0
    for k, gap in enumerate([0.5, 1.5, 0.0]):
        for w in ["раз", "два", "э" if k == 1 else "три", "четыре"]:
            words.append(W(i, w, t, t + 0.3))
            t += 0.35
            i += 1
        t += gap
    return T(words)


def test_length_report_tempos_and_platforms():
    t = _talk()
    rep = length_report([t], platforms=pf.parse_list("reels,youtube"))
    secs = [v["seconds"] for v in rep["tempos"].values()]
    assert secs == sorted(secs)                                # динамичный ≤ обычный ≤ спокойный
    assert rep["speech_seconds"] < secs[0] < rep["source_seconds"]
    assert rep["speech_seconds"] == pytest.approx(11 * 0.3 + 8 * 0.05 + 0.0, abs=0.05)  # без «э»
    assert rep["platforms"]["reels"]["limit"] == 180 and rep["platforms"]["youtube"]["sweet"] is None
    assert "чистая речь" in rep["line"] and "Instagram Reels: до 180 с" in rep["line"]
    sel = length_report([t], selects=["a:0-2", "a:4-9"])
    assert len(sel["tempos"]["обычный"]["selects"]) == 2
    assert sel["tempos"]["обычный"]["seconds"] < rep["tempos"]["обычный"]["seconds"]


def test_target_report():
    assert target_report(36, 35, 0.4)["ok"]
    over = target_report(45, 35, 0.4)
    assert not over["ok"] and "--select" in over["hint"] and "--max-gap 0.25" in over["hint"]
    assert "короче" in target_report(25, 35, 0.4)["hint"]
    json.dumps(target_report(np.float64(45.0), 35, 0.4))      # после refine длительность — numpy


def test_cli_plan_target_and_length(tmp_path, capsys):
    from vedit.cli import main
    tp = tmp_path / "a.json"
    tp.write_text(json.dumps(_talk(), ensure_ascii=False), encoding="utf-8")
    main(["plan", str(tp), "-o", str(tmp_path / "p.json"), "--target", "3", "--no-refine"])
    out = capsys.readouterr().out
    assert "против цели 3 с" in out and "длиннее цели" in out
    assert json.loads((tmp_path / "p.json").read_text())["target"] == 3
    main(["length", str(tp), "--platform", "shorts"])
    assert "YouTube Shorts: до 180 с" in capsys.readouterr().out


# ---------- keep-кусок ----------

def test_select_keep_keeps_pauses_and_fillers():
    t = _talk()
    assert parse_select("a:1-5=keep") == ("a", 1.0, 5.0, True)
    with pytest.raises(ValueError):
        parse_select("a=keep")
    with pytest.raises(ValueError):
        parse_select("a:1-5=skip")
    cut = build_plan([t], selects=["a:2-6"])
    keep = build_plan([t], selects=["a:2-6=keep"])
    assert keep["clips"] == [{"src": "a", "start": 2.0, "end": 6.0, "keep": True}]
    assert cut["stats"]["duration_out"] < 4.0 - 1.0              # пауза 1.5 с вырезана
    mixed = build_plan([t], selects=["a:0-2", "a:2-6=keep"])
    assert mixed["clips"][-1].get("keep") and not mixed["clips"][0].get("keep")


def test_refine_leaves_keep_clip():
    from vedit.refine import Envelope, refine_plan
    t = _talk()
    plan = build_plan([t], selects=["a:2-6=keep"])
    env = Envelope(np.full(2000, -60.0), np.zeros(2000, bool), -60.0, -40.0)  # тишина: обычный кусок бы порезался
    refine_plan(plan, {"a": t}, {"a": env})
    assert plan["clips"] == [{"src": "a", "start": 2.0, "end": 6.0, "keep": True}]


# ---------- выбор модели Whisper ----------

def _wav(path, x, sr=48000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())


def test_choose_model_by_noise(tmp_path, monkeypatch):
    from synth import speech
    from vedit.transcribe import choose_model
    monkeypatch.delenv("VEDIT_WHISPER_MODEL", raising=False)
    rng = np.random.default_rng(0)
    s = speech(10.0)
    _wav(tmp_path / "clean.wav", s + 0.001 * rng.standard_normal(len(s)))
    _wav(tmp_path / "bar.wav", s + 0.08 * rng.standard_normal(len(s)))
    m, why = choose_model(tmp_path / "clean.wav")
    assert m == "small" and "хватает" in why
    m, why = choose_model(tmp_path / "bar.wav")
    assert m == "medium" and "шумная" in why
    assert choose_model(tmp_path / "bar.wav", "small") == ("small", "задана явно")
    monkeypatch.setenv("VEDIT_WHISPER_MODEL", "tiny")
    assert choose_model(tmp_path / "bar.wav")[0] == "tiny"


# ---------- формат ----------

def test_landscape_from_vertical_is_blur_fill():
    from vedit.compose import _source_view
    assert _source_view(1080, 1920, 1920, 1080, "auto") == "blur"    # 16:9 из 9:16 — не режем
    assert _source_view(1080, 1080, 1920, 1080, "off") == "blur"     # и из квадрата
    assert _source_view(1920, 1080, 1920, 1080, "auto") == "fit"     # 16:9 из 16:9 — как есть
    assert _source_view(1920, 1080, 1080, 1920, "auto") == "face"    # 9:16 из 16:9 — --reframe


def test_profile_gets_room_behind_head():
    from vedit.track import face_extent, subject_of
    front = {"x": 0.5, "y": 0.4, "w": 0.1, "h": 0.2, "eye_y": 0.35, "turn": 0.0}
    right = dict(front, turn=0.3)       # смотрит вправо — затылок слева
    assert face_extent(front) == pytest.approx((0.45, 0.55))
    assert face_extent(right)[0] == pytest.approx(0.45 - 0.06) and face_extent(right)[1] == pytest.approx(0.55)
    assert face_extent(dict(front, turn=-0.3))[1] == pytest.approx(0.61)
    # двое: анфас помещаются, тот же кадр с профилем у края — уже нет (берём крупного)
    a = {"x": 0.35, "y": 0.4, "w": 0.1, "h": 0.2, "eye_y": 0.35, "turn": 0.0}
    b = {"x": 0.62, "y": 0.4, "w": 0.1, "h": 0.19, "eye_y": 0.35, "turn": 0.0}
    vw = 0.47 * 1000
    both = subject_of([a, b], 1000, 1000, vw)
    assert both[0] == pytest.approx(485, abs=1)
    one = subject_of([dict(a, turn=0.4), b], 1000, 1000, vw)
    assert one[0] == pytest.approx(350, abs=1)


def test_faces_memo_covers_subranges():
    from vedit.faces import _covers
    res = {"ranges": [(0.0, 10.0), (20.0, 30.0)]}
    assert _covers(res, [(1.0, 5.0), (21.0, 29.0)])
    assert not _covers(res, [(9.0, 12.0)])
    assert _covers({"ranges": None}, [(0, 100)]) and not _covers(res, None)


# ---------- громкость: перемер и пересборка ----------

def test_verify_audio_redoes_once(monkeypatch, tmp_path):
    from vedit import render as rd
    calls = {"redo": 0, "remux": 0, "check": 0}

    def check(out, target):
        calls["check"] += 1
        lufs = -15.94 if calls["check"] == 1 else -14.01
        return {"integrated_lufs": lufs, "true_peak_dbtp": -1.5, "lra_lu": 4}, abs(lufs + 14) <= 1

    def redo():
        calls["redo"] += 1
        return "new.wav", {"loudnorm_mode": "linear"}
    monkeypatch.setattr(rd, "check_loudness", check)
    monkeypatch.setattr(rd, "remux_audio", lambda *a, **k: calls.__setitem__("remux", calls["remux"] + 1))
    rep = {"target": {"I": -14, "TP": -1}}
    rd.verify_audio([tmp_path / "a.mp4"], rep, redo, str(tmp_path))
    assert calls == {"redo": 1, "remux": 1, "check": 2}
    assert rep["ok"] and rep["retry"]["files"]["a.mp4"]["was"]["integrated_lufs"] == -15.94
    rep2 = {"target": {"I": -14, "TP": -1}}
    monkeypatch.setattr(rd, "check_loudness", lambda o, t: ({"integrated_lufs": -14.0, "true_peak_dbtp": -1.2}, True))
    rd.verify_audio([tmp_path / "a.mp4"], rep2, redo, str(tmp_path))
    assert calls["redo"] == 1 and "retry" not in rep2



def test_verify_audio_silent_source_no_retry(monkeypatch, tmp_path):
    """Беззвучный план: −inf LUFS — не промах, звук не пересобирается."""
    from vedit import audio as au
    from vedit import render as rd
    monkeypatch.setattr(au, "loudness", lambda o: {"integrated_lufs": float("-inf"),
                                                   "true_peak_dbtp": float("-inf"), "lra_lu": 0})
    rep = {"target": {"I": -14, "TP": -1}, "silent": "нет звука"}
    rd.verify_audio([tmp_path / "a.mp4"], rep, lambda: pytest.fail("redo"), str(tmp_path))
    assert rep["ok"] and "retry" not in rep
    monkeypatch.setattr(au, "loudness", lambda o: {"integrated_lufs": -20.0, "true_peak_dbtp": -1, "lra_lu": 0})
    rd.verify_audio([tmp_path / "a.mp4"], rep, lambda: pytest.fail("redo"), str(tmp_path))
    assert not rep["ok"]


# ---------- пакетный экспорт ----------

def _small(name, **kw):
    p = pf.get(name)
    if pf.vertical(p):
        p.update(width=270, height=480, fps=15)
    else:
        p.update(width=480, height=270, fps=15)
    p["video"] = {**p["video"], "preset": "ultrafast"}
    p.update(kw)
    return p


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    pytest.importorskip("cv2")
    from synth import camera_video
    d = tmp_path_factory.mktemp("exp")
    cam = camera_video(d / "cam.mp4", [lambda t: (0.45, 0.45)], W=640, H=360, dur=6.0, face=0.6)
    words = [W(i, w, 0.3 + i * 0.45, 0.6 + i * 0.45) for i, w in
             enumerate("раз два три четыре пять шесть семь восемь девять десять".split())]
    t = T(words, source=str(cam), duration=6.0)
    (d / "cam.json").write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    plan = {"sources": {"cam": str(cam)}, "transcripts": {"cam": str(d / "cam.json")},
            "clips": [{"src": "cam", "start": 0.2, "end": 2.4}, {"src": "cam", "start": 2.9, "end": 4.8}],
            "target": 4.0}
    return d, plan


def test_export_shares_sound_and_pieces(project, monkeypatch):
    from vedit import render as rd
    from vedit.export import export
    d, plan = project
    calls = {"audio": 0, "pieces": 0}
    real_audio, real_pieces = rd.process_audio, rd.build_pieces

    def audio(*a, **k):
        calls["audio"] += 1
        return real_audio(*a, **k)

    def pieces(*a, **k):
        calls["pieces"] += 1
        return real_pieces(*a, **k)
    import vedit.export as ex
    monkeypatch.setattr(ex, "process_audio", audio)
    monkeypatch.setattr(ex, "build_pieces", pieces)
    plats = [_small(n) for n in ("reels", "tiktok", "shorts", "youtube")]
    rep = export({"*": plan}, plats, d / "out", audio="raw", look="off", reframe="center", cover=True)
    assert calls == {"audio": 1, "pieces": 2}                   # 9:16 одним набором, 16:9 — вторым
    assert rep["shared"] == {"plans": 1, "piece_sets": 2, "sounds": 1}
    full = json.loads((d / "out" / "export.json").read_text())["full"]
    lufs = [full[n]["audio"]["after"]["integrated_lufs"] for n in ("reels", "tiktok", "shorts", "youtube")]
    assert max(lufs) - min(lufs) < 0.3 and all(abs(x + 14) <= 1 for x in lufs)
    assert set(full["reels"]["audio"]["shared_with"]) == {"tiktok", "shorts", "youtube"}
    for n in ("reels", "tiktok", "shorts", "youtube"):
        r = json.loads((d / "out" / f"{n}.render.json").read_text())
        assert r["checks"]["subtitles"]["zones"] == []
        assert r["checks"]["duration"]["target"] == 4.0
        assert Path(r["cover"]["file"]).exists()
    # у версий разные субтитры: у Reels выше, чем у TikTok
    assert full["reels"]["subtitles"]["margin_v"] > full["tiktok"]["subtitles"]["margin_v"]
    from vedit.media import probe
    assert (probe(d / "out" / "youtube.mp4").width, probe(d / "out" / "reels.mp4").height) == (480, 480)


def test_export_one_platform_fails_others_survive(project, monkeypatch):
    import vedit.export as ex
    from vedit.render import finish as real_finish
    d, plan = project

    def finish(parts, wav, out, *a, **k):
        if Path(out).stem == "tiktok":
            raise RuntimeError("сломалось нарочно")
        return real_finish(parts, wav, out, *a, **k)
    monkeypatch.setattr(ex, "finish", finish)
    rep = ex.export({"*": plan}, [_small("reels"), _small("tiktok")], d / "out2", audio="raw",
                    look="off", reframe="center", cover=False)
    assert "сломалось нарочно" in rep["versions"]["tiktok"]["error"]
    assert "error" not in rep["versions"]["reels"] and (d / "out2" / "reels.mp4").exists()
    assert "✗ tiktok" in rep["table"]


def test_export_separate_plan_per_platform(project):
    from vedit.export import export
    from vedit.media import probe
    d, plan = project
    short = {**plan, "clips": plan["clips"][:1], "target": 2.0}
    rep = export({"*": plan, "shorts": short}, [_small("reels"), _small("shorts")], d / "out3",
                 audio="raw", look="off", reframe="center", cover=False, subs=False)
    assert rep["shared"]["plans"] == 2 and rep["shared"]["sounds"] == 2
    assert probe(d / "out3" / "shorts.mp4").duration < probe(d / "out3" / "reels.mp4").duration - 1


def test_render_silent_source_stays_silent(tmp_path):
    """Анимация без звука: дорожка остаётся тишиной, а не шумом, поднятым до −14 LUFS."""
    import subprocess

    from vedit import audio as au
    from vedit import render as rd
    src = tmp_path / "anim.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=128x128:r=30:d=2",
                    "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "2", "-shortest",
                    "-c:v", "libx264", "-c:a", "aac", str(src)], check=True)
    plan = {"sources": {"a": str(src)}, "clips": [{"src": "a", "start": 0, "end": 1}, {"src": "a", "start": 1, "end": 2}]}
    rep = rd.render(plan, tmp_path / "out.mp4", audio="raw", look="off", reframe="off")
    assert rep["audio"]["silent"] and rep["audio"]["ok"] and "retry" not in rep["audio"]
    assert au.loudness(tmp_path / "out.mp4")["integrated_lufs"] <= au.SILENT_LUFS

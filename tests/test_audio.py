import pytest

import vedit.audio as au

TARGET = {"I": -14, "TP": -1.5, "LRA": 11}


def test_voice_chain_order():
    preset, _ = au.load_preset("voice")
    chain = au.build_chain(preset, "light", floor_db=-50)
    names = [f.split("=")[0] for f in chain.split(",")]
    assert names == ["highpass", "afftdn", "agate", "dynaudnorm", "equalizer", "equalizer",
                     "deesser", "acompressor"]
    assert "afftdn=nr=12:nf=-42" in chain  # уровень шума −50 + запас 8


def test_noisy_recording_no_gate_and_leveler_below_speech():
    # бар: фон −21 дБ, речь всего на 9 дБ громче — пороги «фон + 10/15» глушили бы саму речь
    preset, _ = au.load_preset("voice")
    clean = au.build_chain(preset, "strong", floor_db=-50, snr_db=30)
    assert "agate" in clean
    noisy = au.build_chain(preset, "strong", floor_db=-21, snr_db=9)
    assert "agate" not in noisy and "arnndn" in noisy
    t = float(noisy.split("dynaudnorm=")[1].split(":t=")[1].split(",")[0])
    assert t == pytest.approx(au._lin(-21 + 4.5), rel=1e-3)   # между фоном и речью (−12)
    assert au.build_chain(preset, "strong", floor_db=-50) == au.build_chain(preset, "strong", -50, snr_db=None)


def test_levels_floor_and_speech(tmp_path):
    import subprocess
    import numpy as np
    sr = 48000
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, sr * 4).astype(np.float32)           # фон ≈ −40 дБ
    t = np.arange(sr) / sr
    x[sr:2 * sr] += 0.3 * np.sin(2 * np.pi * 200 * t)             # «речь» ≈ −13 дБ, четверть записи
    raw = tmp_path / "x.f32"
    x.tofile(raw)
    wav = tmp_path / "x.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", str(raw),
                    str(wav)], check=True)
    floor, speech = au.levels(wav)
    assert -42 < floor < -38 and -15 < speech < -11
    assert au.noise_floor(wav) == pytest.approx(floor)


def test_raw_chain_empty_and_denoise_override():
    raw, _ = au.load_preset("raw")
    assert au.build_chain(raw) == ""
    assert "afftdn" in au.build_chain(raw, "light", floor_db=-60)


def test_strong_adds_rnn_and_clamps_noise_floor():
    f = au.denoise_filters("strong", floor_db=-100)
    assert f[0] == "afftdn=nr=20:nf=-75"  # зажато в допустимый диапазон
    assert f[1].startswith("arnndn=m=std.rnnn:mix=0.7")
    assert au.denoise_filters("off", -50) == []
    assert au.denoise_filters("light", None) == []  # уровень шума неизвестен — не гадаем


def test_compensate_latency():
    assert au.compensate("highpass=f=80", 0) == "highpass=f=80"
    assert au.compensate("x", 0.025) == "x,atrim=start=0.0250,asetpts=PTS-STARTPTS,apad=pad_dur=0.0250"


STDERR = """[Parsed_loudnorm_1 @ 0x1]
{
	"input_i" : "-21.99",
	"input_tp" : "-6.80",
	"input_lra" : "14.20",
	"input_thresh" : "-33.97",
	"output_i" : "-15.66",
	"normalization_type" : "linear",
	"target_offset" : "2.02"
}
"""


def test_parse_loudnorm():
    m = au.parse_loudnorm("мусор {не json}\n" + STDERR)
    assert m["input_i"] == "-21.99" and m["normalization_type"] == "linear"


def test_loudnorm_second_pass_is_linear_and_lra_not_below_measured():
    f = au.loudnorm_filter(TARGET, au.parse_loudnorm(STDERR))
    assert "linear=true" in f and "measured_I=-21.99" in f
    assert "LRA=15.2" in f  # 14.2 + 1, иначе loudnorm уйдёт в динамический режим


def test_prepare_iterates_gain_until_target(monkeypatch):
    """Лимитер «съедает» 30% подъёма — подъём уточняется, пока громкость не у цели."""
    calls = []

    def fake_measure(args, chain, target, cwd=None):
        calls.append(chain)
        gain = 0.0
        if "volume=" in chain:
            gain = float(chain.split("volume=")[1].split("dB")[0]) * 0.7
        return {"input_i": f"{-20 + gain:.2f}", "input_tp": "-1.0" if not gain else "-2.5",
                "input_lra": "6", "input_thresh": "-30", "target_offset": "0"}

    monkeypatch.setattr(au, "measure", fake_measure)
    af, first, measured = au.prepare(["-i", "x"], "highpass=f=80", TARGET)
    assert float(first["input_i"]) == -20
    assert abs(float(measured["input_i"]) + 14) <= 0.5
    assert "alimiter" in af and af.endswith("aresample=48000")
    assert 2 < len(calls) <= 5


def test_prepare_without_limiter_when_peaks_fit(monkeypatch):
    monkeypatch.setattr(au, "measure", lambda *a, **k: {
        "input_i": "-18", "input_tp": "-9", "input_lra": "5", "input_thresh": "-28", "target_offset": "0"})
    af, _, _ = au.prepare(["-i", "x"], "", TARGET)
    assert "alimiter" not in af and af.startswith("loudnorm=")


def test_mute_gives_silence_of_full_length(tmp_path):
    """--audio mute: тишина той же длины, что куски, без обработки; проверка — файл беззвучный."""
    import subprocess
    from vedit import render as rd

    parts = []
    for i, dur in enumerate((1.0, 1.5)):
        p = tmp_path / f"p{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=gray:s=64x64:r=30:d={dur}",
                        "-f", "lavfi", "-i", f"sine=f=440:d={dur}", "-c:v", "libx264", "-c:a", "aac",
                        "-shortest", str(p)], check=True)
        parts.append(str(p))
    wav, rep = rd.process_audio(parts, [], {}, {}, str(tmp_path), audio="mute")
    assert rep["mute"] and rep["preset"] == "mute"
    out = tmp_path / "out.mp4"
    rd.finish(parts, wav, out, str(tmp_path), 30)
    assert abs(rd.probe(out).duration - 2.5) < 0.1
    rd.verify_audio([out], rep, lambda: pytest.fail("тишину не пересобирают"), str(tmp_path))
    assert rep["ok"] and rep["after"]["silent"]

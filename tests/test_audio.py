import vedit.audio as au

TARGET = {"I": -14, "TP": -1.5, "LRA": 11}


def test_voice_chain_order():
    preset, _ = au.load_preset("voice")
    chain = au.build_chain(preset, "light", floor_db=-50)
    names = [f.split("=")[0] for f in chain.split(",")]
    assert names == ["highpass", "afftdn", "agate", "dynaudnorm", "equalizer", "equalizer",
                     "deesser", "acompressor"]
    assert "afftdn=nr=12:nf=-42" in chain  # уровень шума −50 + запас 8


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

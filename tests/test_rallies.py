import numpy as np

from vedit.rallies import SR, choose, find_hits, group_rallies, motion_series, score_rallies


def hall(times, dur=30.0, seed=0):
    """Шум зала (−40 дБ) и щелчки ракетки (5 мс, −10 дБ) в указанные моменты."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 0.01, int(dur * SR)).astype(np.float32)
    for t in times:
        a = int(t * SR)
        n = int(0.005 * SR)
        x[a:a + n] += rng.normal(0, 0.3, n) * np.exp(-np.arange(n) / (n / 3))
    return x


RALLY1 = [2.0, 3.1, 4.0, 5.2, 6.1]          # ритм ~1 с
RALLY2 = [12.0, 13.0, 14.1, 15.0]
STRAY = [22.0]                               # одиночный стук — не розыгрыш


def test_find_hits_catches_clicks_not_noise():
    hits = find_hits(hall(RALLY1 + RALLY2 + STRAY))
    got = [h["t"] for h in hits]
    assert len(got) == len(RALLY1 + RALLY2 + STRAY)
    for want, t in zip(RALLY1 + RALLY2 + STRAY, got):
        assert abs(t - want) < 0.02
    assert find_hits(hall([])) == []


def test_group_rallies_split_by_gap_pad_and_min_hits():
    hits = [{"t": t, "db": 20} for t in RALLY1 + RALLY2 + STRAY]
    r = group_rallies(hits, duration=30.0)
    assert [x["hits"] for x in r] == [5, 4]                      # одиночный стук отброшен
    assert r[0]["start"] == 1.0 and r[0]["end"] == round(6.1 + 1.2, 3)
    # промежуток 2.6 с — уже новый розыгрыш (живая запись: игрок поднимал волан)
    r2 = group_rallies([{"t": t, "db": 20} for t in [1, 2, 3, 5.6, 6.6, 7.6]], duration=30.0)
    assert len(r2) == 2
    assert r2[0]["end"] <= r2[1]["start"]                        # поля не перекрываются


def test_motion_and_score_prefer_active_rally():
    frames = np.zeros((300, 20, 20), np.uint8)
    frames[100:200:2] = 255                                      # 10–20 с: всё мигает
    m = motion_series(frames)
    assert m[150] > 0.9 and m[50] == 0
    m = m + 0.01
    r = score_rallies([{"start": 0.0, "end": 8.0, "hits": 6}, {"start": 10.0, "end": 18.0, "hits": 5}], m)
    assert r[1]["score"] > r[0]["score"]


def test_choose_best_to_target_in_shooting_order():
    rs = [{"src": "a", "order": 0, "start": 0, "end": 10, "score": 5},
          {"src": "a", "order": 0, "start": 20, "end": 32, "score": 9},
          {"src": "b", "order": 1, "start": 0, "end": 15, "score": 12},
          {"src": "b", "order": 1, "start": 30, "end": 75, "score": 20}]   # 45 с — не влезает в 35
    p = choose(rs, 35)
    assert [(x["src"], x["start"]) for x in p] == [("a", 0), ("a", 20), ("b", 0)]
    assert sum(x["end"] - x["start"] for x in p) <= 35 * 1.1

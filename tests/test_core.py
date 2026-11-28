import numpy as np
import pandas as pd

from kronosdash.backtest import summarize
from kronosdash.data import future_timestamps, parse_klines
from kronosdash.metrics import crps_ensemble, direction_hit, in_interval, random_walk_paths
from kronosdash.paper import PaperAccount, replay


def test_parse_klines():
    raw = [[1_700_000_000_000, "1", "2", "0.5", "1.5", "10", 0, "15", 3, "0", "0", "0"]]
    df = parse_klines(raw)
    assert list(df.columns) == ["timestamps", "open", "high", "low", "close", "volume", "amount"]
    assert df.loc[0, "close"] == 1.5 and df.loc[0, "amount"] == 15.0
    assert df.loc[0, "timestamps"] == pd.Timestamp("2023-11-14 22:13:20")


def test_future_timestamps():
    ts = future_timestamps(pd.Timestamp("2026-01-01 23:00"), "1h", 2)
    assert list(ts) == [pd.Timestamp("2026-01-02 00:00"), pd.Timestamp("2026-01-02 01:00")]


def test_crps_point_forecast_equals_abs_error():
    assert crps_ensemble(np.array([5.0, 5.0, 5.0]), 7.0) == 2.0


def test_crps_matches_bruteforce():
    rng = np.random.default_rng(1)
    x = rng.normal(size=50)
    brute = np.mean(np.abs(x - 0.3)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))
    assert np.isclose(crps_ensemble(x, 0.3), brute)


def test_direction_and_interval():
    assert direction_hit(1, 2) == 1.0
    assert direction_hit(-1, 2) == 0.0
    assert direction_hit(0, 2) is None
    assert in_interval(1, 3, 2) == 1.0 and in_interval(1, 3, 4) == 0.0


def test_random_walk_shape_and_no_drift():
    close = np.exp(np.cumsum(np.full(200, 0.01)))  # trend fortissimo
    rw = random_walk_paths(close, 5, 10, np.random.default_rng(0))
    assert rw.shape == (10, 5)
    assert np.allclose(rw, close[-1])  # drift rimosso + rendimenti identici => piatto


def test_summarize_buy_and_hold_and_strategy():
    rows = [
        dict(origin="a", step=24, last=100.0, actual=110.0, kronos_prob_up=0.9),
        dict(origin="b", step=24, last=110.0, actual=99.0, kronos_prob_up=0.5),
    ]
    for r in rows:
        r.update(ape_kronos=1, ape_naive=1, hit_kronos=1, hit_momentum=0, cov_kronos=1, cov_rw=1,
                 width_kronos=1, width_rw=1, crps_kronos=1, crps_rw=1)
    s = summarize(pd.DataFrame(rows), 24, 0.1, 0.0)
    assert np.isclose(s["strategy"]["buy_and_hold_pct"], -1.0)
    assert s["strategy"]["trades"] == 1 and s["strategy"]["long"] == 1
    assert np.isclose(s["strategy"]["return_pct"], 10.0)


def test_paper_long_then_flat_with_fees():
    acc = PaperAccount(start_cash=1000, cash=1000, threshold=0.1, fee=0.001)
    assert acc.decide("t0", 100.0, 0.9) == 1
    assert np.isclose(acc.equity(110.0), 999 * 1.1)
    assert acc.decide("t1", 110.0, 0.5) == 0
    assert np.isclose(acc.cash, 999 * 1.1 * 0.999)
    st = acc.stats(110.0)
    assert st["closed_trades"] == 1 and st["win_rate"] == 1.0


def test_paper_short_profits_when_price_falls():
    acc = PaperAccount(start_cash=1000, cash=1000, fee=0.0)
    acc.decide("t0", 100.0, 0.1)
    assert np.isclose(acc.equity(90.0), 1100.0)


def test_paper_holding_same_side_pays_no_extra_fee():
    acc = PaperAccount(start_cash=1000, cash=1000, fee=0.01)
    acc.decide("t0", 100.0, 0.9)
    acc.decide("t1", 100.0, 0.9)
    assert len(acc.trades) == 1


def test_paper_flip_long_to_short():
    acc = PaperAccount(start_cash=1000, cash=1000, fee=0.0)
    acc.decide("t0", 100.0, 0.9)
    acc.decide("t1", 120.0, 0.1)
    assert [t.action for t in acc.trades] == ["long 1.00", "short 1.00"]
    assert np.isclose(acc.equity(108.0), 1200 * 1.1)


def test_paper_save_load_roundtrip(tmp_path):
    acc = PaperAccount(start_cash=1000, cash=1000, fee=0.0)
    acc.decide("t0", 100.0, 0.9)
    acc.save(tmp_path / "a.json")
    back = PaperAccount.load(tmp_path / "a.json")
    assert back.position == 1 and back.trades[0].price == 100.0
    assert back.equity_curve == acc.equity_curve


def test_replay_marks_final_price():
    acc = replay([{"time": "a", "price": 100.0, "prob_up": 0.9},
                  {"time": "b", "price": 80.0, "prob_up": None}], fee=0.0)
    assert np.isclose(acc.equity_curve[-1][1], 8000.0)


def test_paper_fractional_rebalance_charges_only_delta():
    acc = PaperAccount(start_cash=1000, cash=1000, fee=0.01)
    acc.rebalance("t0", 100.0, 0.5)
    assert np.isclose(acc.cash, 1000 - 5)            # 1% su 0.5 × 1000
    assert np.isclose(acc.equity(120.0), 995 * 1.1)  # mezzo esposto: +10%
    acc.rebalance("t1", 120.0, 0.6)
    assert np.isclose(acc.cash, 995 * 1.1 * (1 - 0.001))
    assert len(acc.trades) == 2


def test_targets():
    from kronosdash.paper import target_direction, target_voltarget
    assert target_direction(0.65) == 1 and target_direction(0.35) == -1 and target_direction(0.5) == 0
    assert np.isclose(target_voltarget(0.02 ** 2, 0.01), 0.5)
    assert target_voltarget(1e-8, 0.01) == 2.0


def test_json_safe_replaces_nan():
    import json
    from kronosdash.server import json_safe
    out = json_safe({"a": float("nan"), "b": [1.0, float("inf"), {"c": 2}], "d": "x"})
    assert out == {"a": None, "b": [1.0, None, {"c": 2}], "d": "x"}
    json.dumps(out, allow_nan=False)

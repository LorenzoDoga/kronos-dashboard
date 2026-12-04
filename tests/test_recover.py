from types import SimpleNamespace

import pandas as pd

from kronosdash.paper import PaperAccount
from kronosdash.recover import attempted, has_gaps, missed_times, rebuild_curve
from kronosdash.server import STRATEGIES


def _prices(start, n, step=1.0):
    idx = pd.date_range(start, periods=n, freq="h").astype(str)
    return pd.Series([100.0 + i * step for i in range(n)], index=idx)


def test_rebuild_curve_matches_live_marks_and_fills_gaps():
    px = _prices("2026-12-01 20:00", 10)
    acc = PaperAccount()
    acc.mark("2026-12-01 20:00:00", px.iloc[0])
    acc.rebalance("2026-12-01 23:00:00", px["2026-12-01 23:00:00"], 0.5)
    acc.mark("2026-12-02 00:00:00", px["2026-12-02 00:00:00"])
    acc.mark("2026-12-02 05:00:00", px["2026-12-02 05:00:00"])  # buco 01–04
    assert has_gaps(acc.equity_curve)
    new = dict(rebuild_curve(acc, px))
    for t, v in acc.equity_curve:
        assert abs(new[t] - v) < 1e-9
    assert len(new) == 10 and not has_gaps(list(new.items()))
    assert new["2026-12-01 21:00:00"] == acc.start_cash


def test_missed_times_lists_only_skipped_decisions(tmp_path):
    for n in STRATEGIES:
        a = PaperAccount(); a.last_decision = "2026-12-01 23:00:00"
        a.save(tmp_path / f"paper_BTCUSDT_{n}.json")
    eng = SimpleNamespace(state_dir=tmp_path)
    # ultima candela chiusa: 4 dicembre 10:00 → saltate le decisioni del 2 e del 3
    got = missed_times(eng, "BTCUSDT", pd.Timestamp("2026-12-04 10:00"))
    assert [str(t) for t in got] == ["2026-12-02 23:00:00", "2026-12-03 23:00:00"]
    # la decisione delle 23:00 appena chiusa la prende il ciclo live, non il recupero
    assert missed_times(eng, "BTCUSDT", pd.Timestamp("2026-12-02 23:00")) == []


def test_attempted_is_per_time_and_symbol(tmp_path):
    (tmp_path / "recovered.jsonl").write_text(
        '{"time": "2026-12-01 23:00:00", "symbols": ["BTCUSDT", "ETHUSDT"]}\n')
    assert attempted(tmp_path, "2026-12-01 23:00:00", "ETHUSDT")
    assert not attempted(tmp_path, "2026-12-01 23:00:00", "SOLUSDT")
    assert not attempted(tmp_path, "2026-12-02 23:00:00", "BTCUSDT")

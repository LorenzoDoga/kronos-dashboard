import numpy as np
import pandas as pd

from kronosdash.analysis import (crps_fair, deflated_sharpe, diebold_mariano, max_drawdown, pit, qlike,
                                 scale_paths, scale_paths_steps, sharpe, wilson)
from kronosdash.experiment import origin_indices


def test_crps_fair_matches_bruteforce():
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    n = len(x)
    brute = np.mean(np.abs(x - 0.2)) - np.sum(np.abs(x[:, None] - x[None, :])) / (2 * n * (n - 1))
    assert np.isclose(crps_fair(x, 0.2), brute)


def test_crps_fair_unbiased_for_small_ensembles():
    # per y ~ N(0,1) e previsione N(0,1) il CRPS atteso è 1/sqrt(pi) qualunque sia n
    rng = np.random.default_rng(1)
    vals = [crps_fair(rng.normal(size=5), rng.normal()) for _ in range(20000)]
    assert abs(np.mean(vals) - 1 / np.sqrt(np.pi)) < 0.01


def test_pit_and_wilson():
    assert pit(np.array([1, 2, 3, 4]), 2.5) == 0.5
    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and np.isclose(lo + hi, 1.0)


def test_diebold_mariano_sign():
    rng = np.random.default_rng(2)
    a = rng.normal(1.0, 0.1, 500)
    b = a + 0.2 + rng.normal(0, 0.05, 500)
    stat, p = diebold_mariano(a, b)
    assert stat < 0 and p < 1e-6


def test_qlike_zero_when_exact():
    assert np.allclose(qlike(np.array([1.0, 2.0]), np.array([1.0, 2.0])), 0)
    assert qlike(np.array([1.0]), np.array([2.0]))[0] > 0


def test_scale_paths_keeps_median_and_scales_spread():
    lp = np.array([[0.0, -1.0], [1.0, 0.0], [2.0, 1.0]])
    s = scale_paths(lp, 2.0)
    assert np.allclose(np.median(s, axis=0), np.median(lp, axis=0))
    assert np.allclose(s[:, 0], [-1, 1, 3])
    s2 = scale_paths_steps(lp, np.array([1.0, 0.5]))
    assert np.allclose(s2[:, 1], [-0.5, 0, 0.5])


def test_sharpe_drawdown_dsr():
    r = np.array([0.01, -0.02, 0.01, 0.0])
    assert np.isclose(max_drawdown(r), np.exp(-0.02) - 1)
    rng = np.random.default_rng(3)
    good = rng.normal(0.003, 0.01, 365)
    assert sharpe(good) > 2
    trials = np.array([sharpe(rng.normal(0, 0.01, 365)) for _ in range(20)])
    assert 0.5 < deflated_sharpe(good, trials) <= 1
    assert deflated_sharpe(rng.normal(0, 0.01, 365), trials) < 0.9


def test_origin_indices_no_leakage():
    ts = pd.date_range("2025-09-01", "2026-03-01", freq="h")
    df = pd.DataFrame({"timestamps": ts})
    val, test = origin_indices(df, "val"), origin_indices(df, "test")
    assert all(df.timestamps[i].hour == 23 for i in val + test)
    # l'ultimo giorno previsto in validazione precede la prima origine di test
    assert df.timestamps[val[-1] + 24] < df.timestamps[test[0]]
    assert min(val) >= 511


def test_config_tag_model_suffix():
    from kronosdash.experiment import config_tag
    assert config_tag("val", 1.0, 0.9, 30) == "val_T1_p0.9_n30"
    assert config_tag("test", 1.0, 0.9, 30, "base") == "test_T1_p0.9_n30_base"


def _combo_data(n=200, seed=0):
    import pandas as pd
    rng = np.random.default_rng(seed)
    vg, vk = np.exp(rng.normal(-7, .5, n)), np.exp(rng.normal(-7, .5, n))
    rv = np.exp(-1.0 + 0.5 * np.log(vg) + 0.3 * np.log(vk) + rng.normal(0, .1, n))
    t = pd.date_range("2026-01-01 23:00", periods=n, freq="D")
    return pd.DataFrame({"symbol": "X", "time": t, "rv": rv, "kronos": vk, "garch": vg})


def test_fit_combo_recovers_coefficients():
    from kronosdash.walkforward import fit_combo
    beta, s2 = fit_combo(_combo_data(2000))
    assert np.allclose(beta, [-1.0, 0.5, 0.3], atol=0.1)
    assert 0.005 < s2 < 0.02


def test_walk_forward_has_no_lookahead():
    """Cambiare gli esiti futuri non deve cambiare le previsioni passate."""
    from kronosdash.walkforward import walk_forward
    d = _combo_data(120)
    hist, test = d.iloc[:60], d.iloc[60:].assign(r24=0.0).reset_index(drop=True)
    a = walk_forward(test, hist)
    test2 = test.copy()
    test2.loc[test2.index >= 30, "rv"] *= 50
    b = walk_forward(test2, hist)
    assert np.allclose(a["v2"].iloc[:31], b["v2"].iloc[:31])
    assert not np.allclose(a["v2"].iloc[32:], b["v2"].iloc[32:])

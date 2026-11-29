"""Backtest walk-forward della strategia v2 (vedi docs/preregistrazione_v2.md).

Ogni giorno di test la combinazione log RV ~ log GARCH + log Kronos-base viene stimata
solo sulle osservazioni con esito già noto, poi usata per dimensionare una posizione long
a volatilità obiettivo. Nessun parametro guarda il futuro.

    python -m kronosdash.walkforward
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import (ANN, FEE, OUT_DIR, SLIPPAGE, STRATS, build, deflated_sharpe, diebold_mariano,
                       funding_between, garch_forecast, load_funding, max_drawdown, qlike, sharpe)
from .experiment import HORIZON, SYMBOLS
from .paper import target_voltarget

CAP = 2.0
MIN_OBS = 30


# ------------------------------------------------------------------ dati
def val_observations(val_tag: str, symbols=SYMBOLS, seed: int = 1) -> pd.DataFrame:
    """Osservazioni di validazione (vK, vG, RV) usate come storia iniziale."""
    rng = np.random.default_rng(seed)
    val = build(val_tag, symbols, with_baselines=False)
    rows = []
    for sym, recs in val.items():
        for r in recs:
            _, vg = garch_forecast(r["hist"], rng)
            rows.append({"symbol": sym, "time": r["time"], "rv": r["rv"],
                         "kronos": float(np.var(r["kronos"][:, -1], ddof=1)), "garch": vg})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ combinazione
def fit_combo(hist: pd.DataFrame) -> tuple[np.ndarray, float]:
    """OLS di log RV su [1, log vG, log vK]; ritorna (coefficienti, varianza dei residui)."""
    X = np.column_stack([np.ones(len(hist)), np.log(hist["garch"]), np.log(hist["kronos"])])
    y = np.log(hist["rv"].to_numpy())
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, float(resid @ resid / (len(y) - X.shape[1]))


def predict_combo(beta: np.ndarray, s2: float, vg: float, vk: float) -> float:
    return float(np.exp(beta[0] + beta[1] * np.log(vg) + beta[2] * np.log(vk) + s2 / 2))


def walk_forward(test: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Aggiunge a `test` la previsione v2 calcolata giorno per giorno con i soli dati passati."""
    test = test.sort_values(["time", "symbol"]).reset_index(drop=True)
    out = []
    for day, g in test.groupby("time", sort=True):
        known = pd.concat([history, test[test["time"] < day][history.columns]], ignore_index=True)
        if len(known) < MIN_OBS:
            raise RuntimeError("storia insufficiente")
        beta, s2 = fit_combo(known)
        for _, r in g.iterrows():
            out.append({**r.to_dict(), "v2": predict_combo(beta, s2, r["garch"], r["kronos"]),
                        "b0": beta[0], "b_garch": beta[1], "b_kronos": beta[2], "n_train": len(known)})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ strategia
def v2_returns(wf: pd.DataFrame, target_vol: float) -> pd.DataFrame:
    rows = []
    for sym, g in wf.groupby("symbol"):
        fund = load_funding(sym)
        prev = 0.0
        for _, r in g.sort_values("time").iterrows():
            t0 = pd.Timestamp(r["time"]) + pd.Timedelta(hours=1)
            fsum = funding_between(fund, t0, t0 + pd.Timedelta(hours=HORIZON))
            p = target_voltarget(r["v2"], target_vol, CAP)
            cost = abs(p - prev) * (FEE + SLIPPAGE)
            rows.append({"symbol": sym, "time": r["time"], "pos": p, "v2": p * r["r24"] - p * fsum - cost})
            prev = p
    return pd.DataFrame(rows)


def stats_block(r: np.ndarray, trials: np.ndarray) -> dict:
    return {"total_return_pct": float(np.expm1(r.sum()) * 100),
            "ann_vol_pct": float(r.std(ddof=1) * np.sqrt(ANN) * 100),
            "sharpe": sharpe(r), "max_dd_pct": max_drawdown(r) * 100,
            "dsr": deflated_sharpe(r, trials)}


def mean_diff_test(d: np.ndarray, lag: int = 5) -> tuple[float, float]:
    """t-test sulla media di una differenza di rendimenti giornalieri, varianza Newey-West."""
    from scipy import stats
    d = np.asarray(d, dtype=float)
    n, m = len(d), d.mean()
    e = d - m
    gamma = [e @ e / n] + [e[k:] @ e[:-k] / n for k in range(1, lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    t = m / np.sqrt(var / n)
    return float(t), float(2 * stats.norm.sf(abs(t)))


# ------------------------------------------------------------------ esecuzione
def run(tag: str, val_tag: str, out_name: str = "walkforward_v2", src_name: str | None = None) -> dict:
    """`src_name`: cartella dell'analisi di test da cui leggere vol_eval e strategie (default: il tag)."""
    src = OUT_DIR / (src_name or tag)
    symbols = json.loads((src / "summary.json").read_text()).get("symbols", SYMBOLS)
    paper_summary = json.loads((src / "summary.json").read_text())
    target_vol = paper_summary["target_daily_vol"]
    vf = pd.read_csv(src / "vol_eval.csv", parse_dates=["time"])
    base_sr = pd.read_csv(src / "strategy_returns.csv", parse_dates=["time"])

    # la simulazione GARCH non è perfettamente ripetibile: la storia iniziale si calcola una volta e si salva
    cache = OUT_DIR / out_name / "val_history.csv"
    if cache.exists():
        hist = pd.read_csv(cache, parse_dates=["time"])
    else:
        print("storia iniziale: GARCH sulle origini di validazione…", flush=True)
        hist = val_observations(val_tag, symbols)
        cache.parent.mkdir(parents=True, exist_ok=True)
        hist.to_csv(cache, index=False)
    print("walk-forward sulle origini di test…", flush=True)
    wf = walk_forward(vf[["symbol", "time", "rv", "r24", "kronos", "garch", "ewma", "hist7d"]], hist)

    # previsione: QLIKE e Diebold-Mariano (ipotesi primaria)
    q = {m: qlike(wf["rv"], wf[m]) for m in ("v2", "garch", "kronos", "ewma", "hist7d")}
    # le perdite vanno allineate per giorno: media sugli asset, poi DM sulla serie giornaliera
    qd = pd.DataFrame({m: v for m, v in q.items()}).assign(time=wf["time"].to_numpy()).groupby("time").mean()
    forecast = {
        "qlike": {m: float(np.mean(v)) for m, v in q.items()},
        "dm_v2_vs_garch": diebold_mariano(qd["v2"].to_numpy(), qd["garch"].to_numpy()),
        "dm_v2_vs_kronos": diebold_mariano(qd["v2"].to_numpy(), qd["kronos"].to_numpy()),
        "dm_v2_vs_hist7d": diebold_mariano(qd["v2"].to_numpy(), qd["hist7d"].to_numpy()),
        "coef_first": wf.iloc[0][["b0", "b_garch", "b_kronos", "n_train"]].to_dict(),
        "coef_last": wf.iloc[-1][["b0", "b_garch", "b_kronos", "n_train"]].to_dict(),
    }

    # economia (ipotesi secondaria)
    r2 = v2_returns(wf, target_vol)
    sr = base_sr.merge(r2[["symbol", "time", "v2"]], on=["symbol", "time"], how="inner")
    assert len(sr) == len(base_sr) == len(r2)
    port = sr.groupby("time")[STRATS + ["v2"]].mean()
    trials = np.array([sharpe(sr[sr["symbol"] == s][k]) for s in sr["symbol"].unique() for k in STRATS]
                      + [sharpe(port["v2"])])
    cols = ["v2", "voltarget_garch", "voltarget_kronos", "buy_hold"]
    econ = {"PORTF": {k: stats_block(port[k].to_numpy(), trials) for k in cols}}
    for s in sorted(sr["symbol"].unique()):
        g = sr[sr["symbol"] == s]
        econ[s] = {k: stats_block(g[k].to_numpy(), trials) for k in cols}
    econ["n_trials"] = len(trials)
    econ["v2_minus_vtgarch"] = mean_diff_test((port["v2"] - port["voltarget_garch"]).to_numpy())
    econ["v2_minus_buyhold"] = mean_diff_test((port["v2"] - port["buy_hold"]).to_numpy())
    econ["avg_position"] = {s: float(r2[r2["symbol"] == s]["pos"].mean()) for s in sorted(r2["symbol"].unique())}

    out = OUT_DIR / out_name
    out.mkdir(parents=True, exist_ok=True)
    summary = {"tag": tag, "val_tag": val_tag, "target_daily_vol": target_vol, "n_test_obs": len(wf),
               "n_history_obs": len(hist), "symbols": list(symbols), "forecast": forecast, "economics": econ}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    wf.to_csv(out / "walkforward.csv", index=False)
    # storia completa con esito noto: punto di partenza della combinazione nel forward test live
    pd.concat([hist, wf[hist.columns]], ignore_index=True).to_csv(out / "training.csv", index=False)
    port.to_csv(out / "portfolio_returns.csv")
    figure(port, wf, out)
    print(f"salvato in {out}")
    return summary


def figure(port: pd.DataFrame, wf: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    lab = {"v2": "v2: combined vol-target", "voltarget_garch": "Vol-target (GARCH)",
           "voltarget_kronos": "Vol-target (Kronos-base)", "buy_hold": "Buy & hold"}
    for k, l in lab.items():
        ax[0].plot(port.index, np.exp(port[k].cumsum()), label=l, lw=2 if k == "v2" else 1.2)
    ax[0].set_title("Walk-forward, equal-weighted portfolio (net)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    c = wf.groupby("time")[["b_garch", "b_kronos"]].first()
    ax[1].plot(c.index, c["b_garch"], label="weight on log GARCH")
    ax[1].plot(c.index, c["b_kronos"], label="weight on log Kronos-base")
    ax[1].set_title("Combination weights, re-estimated daily"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
    for a in ax:
        a.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_walkforward.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="test_T1_p0.9_n30_base")
    ap.add_argument("--val-tag", default="val_T1_p0.9_n30_base")
    ap.add_argument("--src", default=None, help="cartella dell'analisi di test (default: il tag)")
    ap.add_argument("--out", default="walkforward_v2")
    a = ap.parse_args()
    s = run(a.tag, a.val_tag, a.out, a.src)
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()

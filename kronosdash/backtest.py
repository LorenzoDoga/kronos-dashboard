"""Backtest walk-forward di Kronos contro baseline semplici.

Per ogni "origine" nel passato, il modello vede solo le candele fino a quel
momento e prevede le successive `horizon`. Le finestre di test non si
sovrappongono, così ogni valutazione è indipendente.

Esempio:
    python -m kronosdash.backtest --symbol BTCUSDT --interval 1h --origins 60 --samples 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_or_fetch
from .forecast import forecast, load_predictor
from .metrics import crps_ensemble, direction_hit, in_interval, random_walk_paths
from .paper import replay

CHECK_STEPS = (1, 6, 12, 24)


def run(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    horizon: int = 24,
    origins: int = 60,
    samples: int = 30,
    context: int = 512,
    size: str = "small",
    threshold: float = 0.1,
    fee: float = 0.001,
    seed: int = 0,
    out_dir: str = "results",
    refresh: bool = False,
) -> dict:
    total = context + origins * horizon
    df = load_or_fetch(symbol, interval, total, refresh=refresh)
    if len(df) < total:
        raise SystemExit(f"Dati insufficienti: {len(df)} < {total}")
    steps = [s for s in CHECK_STEPS if s <= horizon] or [horizon]

    predictor = load_predictor(size)
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for k in range(origins):
        cut = context + k * horizon  # indice della prima candela "futura"
        hist = df.iloc[cut - context:cut]
        future = df.iloc[cut:cut + horizon]
        last = float(hist["close"].iloc[-1])

        fc = forecast(hist, horizon=horizon, n_samples=samples, interval=interval, predictor=predictor)
        kp = fc.close_paths
        rw = random_walk_paths(hist["close"].to_numpy(), horizon, samples, rng)

        for s in steps:
            y = float(future["close"].iloc[s - 1])
            k_med = float(np.median(kp[:, s - 1]))
            mom = last - float(hist["close"].iloc[-1 - s])  # momentum: ultimo movimento di pari durata
            rows.append({
                "origin": str(hist["timestamps"].iloc[-1]),
                "step": s,
                "last": last,
                "actual": y,
                "kronos_median": k_med,
                "kronos_prob_up": float((kp[:, s - 1] > last).mean()),
                # errore % del punto centrale
                "ape_kronos": abs(k_med - y) / y * 100,
                "ape_naive": abs(last - y) / y * 100,
                # direzione
                "hit_kronos": direction_hit(k_med - last, y - last),
                "hit_momentum": direction_hit(mom, y - last),
                # intervallo 80%
                "cov_kronos": in_interval(*np.quantile(kp[:, s - 1], [0.1, 0.9]), y),
                "cov_rw": in_interval(*np.quantile(rw[:, s - 1], [0.1, 0.9]), y),
                "width_kronos": float(np.subtract(*np.quantile(kp[:, s - 1], [0.9, 0.1])) / last * 100),
                "width_rw": float(np.subtract(*np.quantile(rw[:, s - 1], [0.9, 0.1])) / last * 100),
                # CRPS normalizzato sul prezzo (in %)
                "crps_kronos": crps_ensemble(kp[:, s - 1], y) / last * 100,
                "crps_rw": crps_ensemble(rw[:, s - 1], y) / last * 100,
            })
        elapsed = time.time() - t0
        print(f"[{k + 1}/{origins}] {hist['timestamps'].iloc[-1]}  close={last:,.0f}  "
              f"P(up@{horizon})={fc.prob_up():.2f}  ({elapsed / (k + 1):.1f}s/origine)", flush=True)

    res = pd.DataFrame(rows)
    summary = summarize(res, horizon, threshold, fee)
    summary["config"] = dict(symbol=symbol, interval=interval, horizon=horizon, origins=origins,
                             samples=samples, context=context, model=f"Kronos-{size}",
                             threshold=threshold, fee=fee, seed=seed,
                             period=[res["origin"].iloc[0], res["origin"].iloc[-1]])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{symbol}_{interval}_h{horizon}_n{origins}"
    res.to_csv(out / f"backtest_{tag}.csv", index=False)
    (out / f"backtest_{tag}.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    return summary


def summarize(res: pd.DataFrame, horizon: int, threshold: float, fee: float) -> dict:
    by_step = {}
    for s, g in res.groupby("step"):
        by_step[int(s)] = {
            "n": int(len(g)),
            "mape_kronos": g["ape_kronos"].mean(),
            "mape_naive": g["ape_naive"].mean(),
            "hit_kronos": g["hit_kronos"].dropna().mean(),
            "hit_momentum": g["hit_momentum"].dropna().mean(),
            "coverage80_kronos": g["cov_kronos"].mean(),
            "coverage80_rw": g["cov_rw"].mean(),
            "width80_kronos": g["width_kronos"].mean(),
            "width80_rw": g["width_rw"].mean(),
            "crps_kronos": g["crps_kronos"].mean(),
            "crps_rw": g["crps_rw"].mean(),
        }
    # Strategia simulata: stesso motore del paper trading live (kronosdash.paper)
    last_step = res[res["step"] == res["step"].max()].sort_values("origin")
    rows = [{"time": r["origin"], "price": r["last"], "prob_up": r["kronos_prob_up"]} for _, r in last_step.iterrows()]
    rows.append({"time": "end", "price": float(last_step["actual"].iloc[-1]), "prob_up": None})
    acc = replay(rows, threshold, fee)
    st = acc.stats(rows[-1]["price"])
    opens = [t.action for t in acc.trades if t.action.startswith("open")]
    strategy = {
        "trades": st["closed_trades"],
        "long": sum("long" in a for a in opens),
        "short": sum("short" in a for a in opens),
        "return_pct": st["return_pct"],
        "buy_and_hold_pct": float((rows[-1]["price"] / rows[0]["price"] - 1) * 100),
        "win_rate": st["win_rate"],
        "max_drawdown_pct": st["max_drawdown_pct"],
        "fees_paid": st["fees_paid"],
    }
    clean = lambda d: {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()}
    return {"by_step": {k: clean(v) for k, v in by_step.items()}, "strategy": strategy}


def print_summary(summary: dict) -> None:
    pct = lambda v: "  n/a " if v is None else f"{v * 100:5.1f}%"
    print("\n=== Risultati (più basso = meglio per errore e CRPS) ===")
    print(f"{'passo':>5} | {'MAPE K':>7} {'naive':>7} | {'dir K':>6} {'mom.':>6} | "
          f"{'cop80 K':>7} {'RW':>6} | {'CRPS K':>7} {'RW':>7}")
    for s, m in summary["by_step"].items():
        print(f"{s:>5} | {m['mape_kronos']:6.2f}% {m['mape_naive']:6.2f}% | "
              f"{pct(m['hit_kronos'])} {pct(m['hit_momentum'])} | "
              f"{pct(m['coverage80_kronos'])}  {pct(m['coverage80_rw'])} | "
              f"{m['crps_kronos']:6.3f}% {m['crps_rw']:6.3f}%")
    st = summary["strategy"]
    print(f"\nStrategia simulata: {st['trades']} trade chiusi ({st['long']} aperture long, {st['short']} short), "
          f"rendimento {st['return_pct']:+.2f}% vs buy&hold {st['buy_and_hold_pct']:+.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="1h")
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--origins", type=int, default=60)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--size", default="small", choices=["mini", "small", "base"])
    ap.add_argument("--threshold", type=float, default=0.1, help="entra se P(up) >= 0.5+t o <= 0.5-t")
    ap.add_argument("--fee", type=float, default=0.001, help="commissione per lato (0.001 = 0.1%%)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refresh", action="store_true", help="riscarica i dati ignorando la cache")
    a = ap.parse_args()
    run(**{k: v for k, v in vars(a).items()})


if __name__ == "__main__":
    main()

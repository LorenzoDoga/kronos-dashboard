"""Recupero di una decisione giornaliera saltata nel forward test (es. Mac in stop).

La decisione viene ricalcolata con la stessa logica del server, ma dando al modello solo le
candele fino all'ora della decisione: nessun dato successivo entra nella previsione.
Regole per restare onesti (vedi README):
  - un solo tentativo per decisione, con seme fisso; il tentativo viene registrato in
    state/recovered.jsonl *prima* di far girare il modello e non può essere ripetuto;
  - si recupera solo una decisione successiva all'ultima presa dal vivo;
  - la curva del capitale viene poi ricostruita ora per ora con i prezzi Binance,
    il che colma anche le ore mancanti (calcolo esatto, nessun modello).

    python -m kronosdash.recover --time "2026-12-01 23:00:00"
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import server
from .data import fetch_klines
from .paper import PaperAccount

STATE = server.ROOT / "state"
LOG = STATE / "recovered.jsonl"


def _attempts() -> list[dict]:
    return [json.loads(l) for l in LOG.read_text().splitlines() if l] if LOG.exists() else []


def recover_decision(t: pd.Timestamp, seed: int, symbols: list[str]) -> None:
    import torch

    ts = str(t)
    if any(a["time"] == ts for a in _attempts()):
        raise SystemExit(f"{ts}: già tentato una volta, non si ripete")
    for sym in symbols:
        for name in server.STRATEGIES:
            acc = PaperAccount.load(STATE / f"paper_{sym}_{name}.json")
            if acc.last_decision is not None and acc.last_decision >= ts:
                raise SystemExit(f"{sym}/{name}: esiste già una decisione alle {acc.last_decision}")

    backup = STATE / "legacy" / f"pre_recover_{t:%Y%m%d_%H}"
    backup.mkdir(parents=True, exist_ok=True)
    for p in STATE.glob("*.json*"):
        shutil.copy2(p, backup / p.name)

    with LOG.open("a") as f:  # il tentativo è registrato prima di vedere il risultato
        f.write(json.dumps({"time": ts, "seed": seed, "symbols": symbols,
                            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")

    end_ms = int((t + pd.Timedelta(hours=1)).timestamp() * 1000) - 1

    def truncated(symbol, interval="1h", total=512, **kw):
        df = fetch_klines(symbol, interval, total + 5, end_ms=end_ms)
        df = df[df["timestamps"] <= t].tail(total).reset_index(drop=True)
        assert df["timestamps"].iloc[-1] == t, "manca la candela della decisione"
        return df

    server.fetch_klines = truncated  # il ciclo del server vede solo il passato
    eng = server.Engine(symbols, 24, 100, "base", 0.1, 0.001, STATE)
    eng.predictor = server.load_predictor("base")
    for sym in symbols:
        torch.manual_seed(seed); np.random.seed(seed)
        eng.cycle_symbol(sym)


def rebuild_curves(symbols: list[str]) -> None:
    """Ricalcola la curva oraria del capitale di ogni conto dalle sue decisioni e dai prezzi Binance."""
    for sym in symbols:
        px = fetch_klines(sym, "1h", 24 * 30)
        px = px.set_index(px["timestamps"].astype(str))["close"]
        for name in server.STRATEGIES:
            path = STATE / f"paper_{sym}_{name}.json"
            acc = PaperAccount.load(path)
            if not acc.equity_curve:
                continue
            start = min(acc.equity_curve[0][0], acc.decisions[0][0] if acc.decisions else acc.equity_curve[0][0])
            decs = sorted(acc.decisions)
            # capitale subito dopo ogni decisione = valore registrato all'ora della decisione
            old = dict(acc.equity_curve)
            curve, k = [], -1
            for h in px.index[px.index >= start]:
                while k + 1 < len(decs) and decs[k + 1][0] <= h:
                    k += 1
                if k < 0:
                    curve.append((h, acc.start_cash)); continue
                td, eq_before, pos = decs[k]
                cash = old.get(td, eq_before)
                entry = float(px[td])
                curve.append((h, cash * (1 + pos * (float(px[h]) / entry - 1)) if pos else cash))
            acc.equity_curve = curve
            acc.decisions = decs
            acc.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--time", required=True, help="ora della decisione saltata, es. '2026-12-01 23:00:00'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    a = ap.parse_args()
    t = pd.Timestamp(a.time)
    if t.hour != server.DECISION_HOUR:
        raise SystemExit("le decisioni sono solo alle 23:00 UTC")
    recover_decision(t, a.seed, a.symbols)
    rebuild_curves(a.symbols)
    print("fatto")


if __name__ == "__main__":
    main()

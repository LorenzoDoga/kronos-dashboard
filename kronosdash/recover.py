"""Recupero delle decisioni giornaliere saltate e delle ore mancanti nel forward test.

Il server lo fa da solo a ogni ciclo (Mac in stop, wifi assente); lo script resta utile a mano.

Regole per restare onesti (vedi README):
  - la decisione saltata viene ricalcolata con la stessa logica del server dando al modello solo
    le candele fino all'ora della decisione: nessun dato successivo entra nella previsione;
  - un solo tentativo per decisione e asset, con seme fisso: il tentativo viene registrato in
    state/recovered.jsonl dopo aver scaricato i dati e *prima* di far girare il modello, e non si ripete;
  - la curva del capitale viene ricostruita ora per ora con i prezzi Binance (calcolo esatto).

    python -m kronosdash.recover --time "2026-12-01 23:00:00"
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import fetch_klines
from .paper import PaperAccount

SEED = 0
MAX_DAYS = 14  # oltre, il buco va guardato a mano


def _log(state_dir: Path) -> Path:
    return state_dir / "recovered.jsonl"


def attempted(state_dir: Path, ts: str, sym: str) -> bool:
    p = _log(state_dir)
    if not p.exists():
        return False
    for line in p.read_text().splitlines():
        a = json.loads(line) if line else {}
        if a.get("time") == ts and sym in a.get("symbols", [a.get("symbol")]):
            return True
    return False


def klines_until(sym: str, t: pd.Timestamp, total: int = 1100) -> pd.DataFrame:
    end_ms = int((t + pd.Timedelta(hours=1)).timestamp() * 1000) - 1
    df = fetch_klines(sym, "1h", total + 5, end_ms=end_ms)
    df = df[df["timestamps"] <= t].tail(total).reset_index(drop=True)
    if df.empty or df["timestamps"].iloc[-1] != t:
        raise RuntimeError(f"{sym}: manca la candela delle {t}")
    return df


def missed_times(engine, sym: str, now_last: pd.Timestamp) -> list[pd.Timestamp]:
    """Ore di decisione (23:00 UTC) saltate dopo l'ultima decisione presa e prima dell'ultima candela chiusa."""
    from .server import DECISION_HOUR, STRATEGIES
    last = [PaperAccount.load(engine.state_dir / f"paper_{sym}_{n}.json").last_decision for n in STRATEGIES]
    last = [x for x in last if x]
    if not last:
        return []
    t = pd.Timestamp(min(last)).normalize() + pd.Timedelta(days=1, hours=DECISION_HOUR)
    out = []
    while t < now_last:
        out.append(t)
        t += pd.Timedelta(days=1)
    return out


def recover_one(engine, sym: str, t: pd.Timestamp, seed: int = SEED, auto: bool = True) -> bool:
    import torch

    ts = str(t)
    if attempted(engine.state_dir, ts, sym):
        return False
    df = klines_until(sym, t)  # se la rete manca fallisce qui, prima di consumare il tentativo
    backup = engine.state_dir / "legacy" / f"pre_recover_{t:%Y%m%d_%H}"
    backup.mkdir(parents=True, exist_ok=True)
    for p in engine.state_dir.glob(f"*{sym}*.json*"):
        shutil.copy2(p, backup / p.name)
    with _log(engine.state_dir).open("a") as f:
        f.write(json.dumps({"time": ts, "symbols": [sym], "seed": seed, "auto": auto,
                            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}) + "\n")
    torch.manual_seed(seed); np.random.seed(seed)
    engine.cycle_symbol(sym, asof=t, df=df)
    return True


def recover_missed(engine, sym: str) -> None:
    """Chiamata dal server prima del ciclo live: recupera le decisioni saltate di `sym`."""
    now_last = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)).floor("h") - pd.Timedelta(hours=1)
    todo = missed_times(engine, sym, now_last)
    if len(todo) > MAX_DAYS:
        engine.say(f"{sym}: {len(todo)} decisioni saltate, troppe per il recupero automatico")
        return
    for t in todo:
        recover_one(engine, sym, t)


# ------------------------------------------------------------------ curve del capitale
def has_gaps(curve: list) -> bool:
    t = pd.to_datetime([c[0] for c in curve])
    return len(t) > 1 and bool((t[1:] - t[:-1] > pd.Timedelta(hours=1)).any())


def rebuild_curve(acc: PaperAccount, px: pd.Series) -> list[tuple[str, float]]:
    """Curva oraria ricostruita dalle decisioni del conto e dai prezzi di chiusura (indice = ora come stringa)."""
    decs = sorted(acc.decisions)
    start = min([acc.equity_curve[0][0]] + ([decs[0][0]] if decs else []))
    old = dict(acc.equity_curve)  # capitale subito dopo ogni decisione = valore registrato a quell'ora
    curve, k = [], -1
    for h in px.index[px.index >= start]:
        while k + 1 < len(decs) and decs[k + 1][0] <= h:
            k += 1
        if k < 0:
            curve.append((h, acc.start_cash)); continue
        td, eq_before, pos = decs[k]
        cash = old.get(td, eq_before)
        curve.append((h, cash * (1 + pos * (float(px[h]) / float(px[td]) - 1)) if pos else cash))
    return curve


def rebuild_curves(state_dir: Path, symbols: list[str], only_if_gaps: bool = False) -> int:
    from .server import STRATEGIES
    fixed = 0
    for sym in symbols:
        accs = {n: PaperAccount.load(state_dir / f"paper_{sym}_{n}.json") for n in STRATEGIES}
        accs = {n: a for n, a in accs.items() if a.equity_curve}
        if not accs or (only_if_gaps and not any(has_gaps(a.equity_curve) for a in accs.values())):
            continue
        start = min(a.equity_curve[0][0] for a in accs.values())
        hours = int((pd.Timestamp.utcnow().tz_localize(None) - pd.Timestamp(start)) / pd.Timedelta(hours=1)) + 48
        px = fetch_klines(sym, "1h", hours)
        px = px.set_index(px["timestamps"].astype(str))["close"]
        if start not in px.index:
            raise RuntimeError(f"{sym}: prezzi non disponibili dal {start}")
        for n, a in accs.items():
            a.equity_curve = rebuild_curve(a, px)
            a.decisions = sorted(a.decisions)
            a.save(state_dir / f"paper_{sym}_{n}.json")
        fixed += 1
    return fixed


def rebuild_if_gaps(engine) -> None:
    n = rebuild_curves(engine.state_dir, engine.symbols, only_if_gaps=True)
    if n:
        engine.say(f"ore mancanti ricostruite con i prezzi reali per {n} asset")


def main() -> None:
    from . import server
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--time", default=None, help="ora della decisione saltata, es. '2026-12-01 23:00:00'")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    a = ap.parse_args()
    if a.time:
        t = pd.Timestamp(a.time)
        if t.hour != server.DECISION_HOUR:
            raise SystemExit("le decisioni sono solo alle 23:00 UTC")
        eng = server.Engine(a.symbols, 24, 100, "base", 0.1, 0.001, server.ROOT / "state")
        eng.predictor = server.load_predictor("base")
        for sym in a.symbols:
            if not recover_one(eng, sym, t, a.seed, auto=False):
                print(f"{sym} {t}: già tentato, non si ripete")
    rebuild_curves(server.ROOT / "state", a.symbols)
    print("fatto")


if __name__ == "__main__":
    main()

"""Esperimento esteso: genera e salva gli scenari Kronos per molte origini e asset.

Le origini sono le candele delle 23:00 UTC: il modello vede le 512 ore fino a
mezzanotte e prevede le 24 candele del giorno successivo (00:00–23:00 UTC).
Gli scenari grezzi vengono salvati in `results/raw/` (npz) e riusati da
`kronosdash.analysis` senza ricalcolare nulla. L'esecuzione riprende da dove
si era interrotta.

Protocollo (fissato prima di guardare il periodo di test):
  validazione  2025-10-22 → 2026-01-31, un'origine ogni 2 giorni, 3 configurazioni
  test         2026-02-01 → fine dati,  un'origine al giorno, configurazione scelta
  criterio     CRPS medio (normalizzato sul prezzo) su tutti i passi e gli asset

Esempi:
    python -m kronosdash.experiment --split val  --T 1.0 --top-p 0.9
    python -m kronosdash.experiment --split test --T 1.0 --top-p 1.0
    python -m kronosdash.experiment --split val  --model base
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import fetch_klines, future_timestamps
from .forecast import FEATURES, load_predictor

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SPLITS = {
    "val": ("2025-10-22", "2026-01-31", 2),
    "test": ("2026-02-01", "2100-01-01", 1),
}
CONTEXT, HORIZON = 512, 24
DATA_DIR = Path("data")
RAW_DIR = Path("results/raw")


def load_full(symbol: str, refresh: bool = False) -> pd.DataFrame:
    path = DATA_DIR / f"{symbol}_1h_full.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["timestamps"])
    df = fetch_klines(symbol, "1h", 24 * 400 + CONTEXT)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def origin_indices(df: pd.DataFrame, split: str) -> list[int]:
    """Indici delle candele delle 23:00 nel periodo, con contesto e futuro completi."""
    start, end, every = SPLITS[split]
    ts = df["timestamps"]
    ok = (ts.dt.hour == 23) & (ts >= pd.Timestamp(start)) & (ts < pd.Timestamp(end) + pd.Timedelta(days=1))
    idx = [i for i in np.flatnonzero(ok.to_numpy()) if i >= CONTEXT - 1 and i + HORIZON < len(df)]
    return idx[::every]


def config_tag(split: str, T: float, top_p: float, samples: int, model: str = "small") -> str:
    suffix = "" if model == "small" else f"_{model}"
    return f"{split}_T{T:g}_p{top_p:g}_n{samples}{suffix}"


def run(split: str, T: float, top_p: float, samples: int, symbols=SYMBOLS, origins_per_batch: int = 4,
        model: str = "small", pause: float = 0.0) -> None:
    pred = load_predictor(model)
    tag = config_tag(split, T, top_p, samples, model)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for sym in symbols:
        out = RAW_DIR / f"{tag}_{sym}.npz"
        df = load_full(sym)
        idx = origin_indices(df, split)
        done: dict[int, np.ndarray] = {}
        if out.exists():
            z = np.load(out)
            done = {int(i): p for i, p in zip(z["index"], z["paths"])}
        todo = [i for i in idx if i not in done]
        print(f"{sym} {tag}: {len(idx)} origini, {len(todo)} da calcolare", flush=True)
        t0 = time.time()
        for b in range(0, len(todo), origins_per_batch):
            chunk = todo[b:b + origins_per_batch]
            xs, xts, yts = [], [], []
            for i in chunk:
                h = df.iloc[i - CONTEXT + 1:i + 1].reset_index(drop=True)
                xs.append(h[FEATURES]); xts.append(h["timestamps"])
                yts.append(future_timestamps(h["timestamps"].iloc[-1], "1h", HORIZON))
            res = pred.predict_batch(xs * samples, xts * samples, yts * samples, pred_len=HORIZON,
                                     T=T, top_p=top_p, sample_count=1, verbose=False)
            close = np.array([r["close"].to_numpy() for r in res], dtype=np.float32)  # (samples*len(chunk), H)
            close = close.reshape(samples, len(chunk), HORIZON).transpose(1, 0, 2)
            for i, p in zip(chunk, close):
                done[i] = p
            keys = sorted(done)
            np.savez_compressed(out, index=np.array(keys), paths=np.stack([done[k] for k in keys]),
                                T=T, top_p=top_p, samples=samples)
            n = b + len(chunk)
            rate = (time.time() - t0) / n
            print(f"  {sym} {n}/{len(todo)}  {rate:.1f}s/origine  ETA {rate * (len(todo) - n) / 60:.0f} min", flush=True)
            if pause:
                time.sleep(pause)  # lascia respirare la GPU se il computer è in uso


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=list(SPLITS), required=True)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--model", choices=["mini", "small", "base"], default="small")
    ap.add_argument("--batch", type=int, default=4, help="origini per chiamata al modello")
    ap.add_argument("--pause", type=float, default=0.0, help="secondi di pausa tra un blocco e l'altro")
    a = ap.parse_args()
    run(a.split, a.T, a.top_p, a.samples, a.symbols, origins_per_batch=a.batch, model=a.model, pause=a.pause)


if __name__ == "__main__":
    main()

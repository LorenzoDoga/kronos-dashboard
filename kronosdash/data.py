"""Download di candele (klines) dall'API pubblica di Binance.

Nessuna chiave API richiesta. Usa l'endpoint `data-api.binance.vision`,
pensato da Binance proprio per i dati di mercato pubblici.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://data-api.binance.vision/api/v3/klines"
MAX_LIMIT = 1000  # massimo consentito da Binance per singola richiesta

INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
    "1d": 86_400_000,
}

COLUMNS = ["timestamps", "open", "high", "low", "close", "volume", "amount"]


def parse_klines(raw: list[list]) -> pd.DataFrame:
    """Converte la risposta grezza di Binance nel formato atteso da Kronos.

    Formato Binance: [open_time, open, high, low, close, volume, close_time,
    quote_volume, trades, taker_base, taker_quote, ignore].
    `amount` = volume in valuta di quotazione (es. USDT).
    """
    if not raw:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(
        {
            "timestamps": pd.to_datetime([r[0] for r in raw], unit="ms", utc=True).tz_localize(None),
            "open": [float(r[1]) for r in raw],
            "high": [float(r[2]) for r in raw],
            "low": [float(r[3]) for r in raw],
            "close": [float(r[4]) for r in raw],
            "volume": [float(r[5]) for r in raw],
            "amount": [float(r[7]) for r in raw],
        }
    )
    return df


def fetch_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1h",
    total: int = 512,
    end_ms: int | None = None,
    drop_unclosed: bool = True,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    """Scarica le ultime `total` candele (paginando a ritroso se servono > 1000).

    Con `drop_unclosed=True` scarta la candela ancora in corso, che non è
    un dato definitivo e falserebbe previsioni e backtest.
    """
    if interval not in INTERVAL_MS:
        raise ValueError(f"Intervallo non supportato: {interval}")
    sess = session or requests.Session()
    step = INTERVAL_MS[interval]
    now_ms = int(time.time() * 1000)
    end = end_ms if end_ms is not None else now_ms

    # +1 per compensare l'eventuale candela non chiusa scartata
    remaining = total + (1 if drop_unclosed else 0)
    chunks: list[pd.DataFrame] = []
    while remaining > 0:
        limit = min(MAX_LIMIT, remaining)
        params = {"symbol": symbol.upper(), "interval": interval, "limit": limit, "endTime": end}
        resp = sess.get(BASE_URL, params=params, timeout=20)
        resp.raise_for_status()
        raw = resp.json()
        if not raw:
            break
        chunk = parse_klines(raw)
        chunks.append(chunk)
        remaining -= len(chunk)
        end = int(raw[0][0]) - 1  # prima candela ricevuta - 1ms
        if len(raw) < limit:
            break  # inizio dello storico disponibile

    if not chunks:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(chunks[::-1], ignore_index=True)
    df = df.drop_duplicates("timestamps").sort_values("timestamps").reset_index(drop=True)

    if drop_unclosed and len(df):
        last_open_ms = int(df["timestamps"].iloc[-1].timestamp() * 1000)
        if last_open_ms + step > now_ms:
            df = df.iloc[:-1]
    return df.tail(total).reset_index(drop=True)


def load_or_fetch(
    symbol: str, interval: str, total: int, cache_dir: str | Path = "data", refresh: bool = False
) -> pd.DataFrame:
    """Come `fetch_klines`, ma salva/riusa un CSV locale (utile per backtest ripetibili)."""
    path = Path(cache_dir) / f"{symbol.upper()}_{interval}_{total}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["timestamps"])
    df = fetch_klines(symbol, interval, total)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def future_timestamps(last: pd.Timestamp, interval: str, n: int) -> pd.Series:
    """Timestamp delle prossime `n` candele dopo `last`."""
    step = pd.Timedelta(int(INTERVAL_MS[interval]), unit="ms")
    return pd.Series([pd.Timestamp(last) + step * (i + 1) for i in range(n)])


FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"


def fetch_funding(symbol: str, start: str, end: str, session: requests.Session | None = None) -> pd.DataFrame:
    """Storico dei funding rate del perpetual Binance (colonne: time, rate)."""
    sess = session or requests.Session()
    t0 = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    t1 = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000)
    rows: list[dict] = []
    while t0 < t1:
        resp = sess.get(FUNDING_URL, params={"symbol": symbol.upper(), "startTime": t0, "endTime": t1, "limit": 1000},
                        timeout=20)
        resp.raise_for_status()
        raw = resp.json()
        if not raw:
            break
        rows += [{"time": pd.to_datetime(r["fundingTime"], unit="ms").floor("s"), "rate": float(r["fundingRate"])}
                 for r in raw]
        t0 = raw[-1]["fundingTime"] + 1
        if len(raw) < 1000:
            break
    return pd.DataFrame(rows).drop_duplicates("time").sort_values("time").reset_index(drop=True)

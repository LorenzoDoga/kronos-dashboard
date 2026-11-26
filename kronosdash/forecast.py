"""Previsioni probabilistiche con Kronos.

`KronosPredictor.predict()` fa la media dei campioni interni, perdendo
l'incertezza. Qui invece generiamo N scenari indipendenti (passando lo stesso
input N volte a `predict_batch` con sample_count=1) e ne calcoliamo i quantili.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

VENDOR = Path(__file__).resolve().parent.parent / "vendor" / "Kronos"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}
FEATURES = ["open", "high", "low", "close", "volume", "amount"]


@dataclass
class Forecast:
    timestamps: pd.Series        # timestamp delle candele future
    paths: np.ndarray            # (n_samples, horizon, 6) scenari OHLCV+amount
    last_close: float            # ultimo close osservato

    @property
    def close_paths(self) -> np.ndarray:
        return self.paths[:, :, FEATURES.index("close")]

    def quantiles(self, qs=(0.1, 0.5, 0.9)) -> pd.DataFrame:
        q = np.quantile(self.close_paths, qs, axis=0)
        return pd.DataFrame({f"p{int(x * 100)}": q[i] for i, x in enumerate(qs)}, index=self.timestamps)

    def prob_up(self, step: int = -1) -> float:
        """Quota di scenari in cui il close al passo `step` supera l'ultimo close."""
        return float((self.close_paths[:, step] > self.last_close).mean())


@lru_cache(maxsize=3)
def load_predictor(size: str = "small", device: str | None = None):
    from model import Kronos, KronosPredictor, KronosTokenizer  # dal repo vendor

    model_id, tok_id, ctx = MODELS[size]
    tokenizer = KronosTokenizer.from_pretrained(tok_id)
    model = Kronos.from_pretrained(model_id)
    model.eval()
    return KronosPredictor(model, tokenizer, device=device, max_context=ctx)


def forecast(
    history: pd.DataFrame,
    horizon: int = 24,
    n_samples: int = 30,
    interval: str = "1h",
    size: str = "small",
    temperature: float = 1.0,
    top_p: float = 0.9,
    predictor=None,
    batch_size: int = 32,
) -> Forecast:
    """Genera `n_samples` scenari per le prossime `horizon` candele."""
    from .data import future_timestamps

    pred = predictor or load_predictor(size)
    hist = history.tail(pred.max_context).reset_index(drop=True)
    x_df = hist[FEATURES]
    x_ts = hist["timestamps"]
    y_ts = future_timestamps(x_ts.iloc[-1], interval, horizon)

    out: list[np.ndarray] = []
    left = n_samples
    while left > 0:
        b = min(batch_size, left)
        res = pred.predict_batch(
            [x_df] * b, [x_ts] * b, [y_ts] * b,
            pred_len=horizon, T=temperature, top_p=top_p, sample_count=1, verbose=False,
        )
        out.extend(r[FEATURES].to_numpy() for r in res)
        left -= b
    return Forecast(timestamps=y_ts, paths=np.stack(out), last_close=float(hist["close"].iloc[-1]))

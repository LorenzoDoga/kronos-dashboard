"""Metriche di valutazione (funzioni pure, testabili senza modello)."""
from __future__ import annotations

import numpy as np


def crps_ensemble(samples: np.ndarray, y: float) -> float:
    """CRPS di un ensemble: E|X - y| - 0.5 * E|X - X'|. Più basso = meglio.

    Premia previsioni sia accurate sia ben calibrate (né troppo strette né troppo larghe).
    """
    x = np.asarray(samples, dtype=float)
    term1 = np.mean(np.abs(x - y))
    xs = np.sort(x)
    n = len(xs)
    # E|X-X'| in O(n log n): 2/n^2 * sum_i (2i - n - 1) x_(i)
    term2 = 2.0 / n**2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * xs)
    return float(term1 - 0.5 * term2)


def direction_hit(pred_change: float, actual_change: float) -> float | None:
    """1 se il segno coincide, 0 se no, None se uno dei due è esattamente zero."""
    if pred_change == 0 or actual_change == 0:
        return None
    return float(np.sign(pred_change) == np.sign(actual_change))


def in_interval(lo: float, hi: float, y: float) -> float:
    return float(lo <= y <= hi)


def random_walk_paths(history_close: np.ndarray, horizon: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Baseline: random walk che ricampiona i rendimenti logaritmici storici (bootstrap).

    È il benchmark "il futuro somiglia alla volatilità del passato, senza direzione".
    Ritorna (n, horizon) prezzi di close.
    """
    logret = np.diff(np.log(history_close))
    logret = logret - logret.mean()  # nessun drift: solo volatilità
    draws = rng.choice(logret, size=(n, horizon), replace=True)
    return history_close[-1] * np.exp(np.cumsum(draws, axis=1))


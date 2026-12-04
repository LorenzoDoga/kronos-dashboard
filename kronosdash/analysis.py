"""Analisi degli scenari salvati da `kronosdash.experiment`.

Tutto avviene nello spazio dei rendimenti logaritmici rispetto all'ultimo close
(y = log(P_{t+h} / P_t)), così le metriche sono confrontabili tra asset diversi.

Metodi confrontati
  kronos      scenari Kronos-small (configurazione scelta in validazione)
  kronos_cal  stessi scenari con dispersione ricalibrata (fattore k_h stimato SOLO in validazione)
  rw          random walk: bootstrap dei rendimenti orari delle ultime 512 ore, senza drift
  garch       GARCH(1,1) t-Student a media zero, stimato sulle ultime 1000 ore

Uso:
    python -m kronosdash.analysis select            # sceglie la configurazione sui dati di validazione
    python -m kronosdash.analysis test --tag test_T1_p1_n30 --val-tag val_T1_p1_n30
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .experiment import HORIZON, RAW_DIR, SYMBOLS, load_full
from .paper import target_voltarget

OUT_DIR = Path("results/analysis")
N_BASE = 1000          # scenari per le baseline (economiche)
RW_WINDOW = 512
GARCH_WINDOW = 1000
LEVELS = (0.5, 0.8, 0.9)
K_GRID = np.round(np.arange(0.5, 4.01, 0.05), 2)

# costi per le strategie (perpetual futures Binance, livello base)
FEE = 0.0005           # taker per lato
SLIPPAGE = 0.0001      # per lato
ANN = 365              # rendimenti giornalieri, crypto 7 giorni su 7


# =============================================================== metriche base
def crps_fair(samples: np.ndarray, y: float) -> float:
    """CRPS 'fair' di un ensemble (Ferro 2014): non penalizza ensemble piccoli.

    E|X-y| - 1/(2 n (n-1)) * sum_{i,j} |x_i - x_j|
    """
    x = np.sort(np.asarray(samples, dtype=float))
    n = len(x)
    t1 = np.mean(np.abs(x - y))
    s = np.sum((2 * np.arange(1, n + 1) - n - 1) * x)  # = 1/2 sum_{i,j}|xi-xj|
    return float(t1 - s / (n * (n - 1)))


def pit(samples: np.ndarray, y: float) -> float:
    """Probability Integral Transform: quota di scenari sotto il valore reale."""
    x = np.asarray(samples)
    return float((np.sum(x < y) + 0.5 * np.sum(x == y)) / len(x))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 1) -> tuple[float, float]:
    """DM test con varianza Newey-West. Statistica < 0 => A ha perdita minore di B."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return (np.nan, np.nan)
    dm = d - d.mean()
    v = np.sum(dm * dm) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        v += 2 * w * np.sum(dm[k:] * dm[:-k]) / n
    stat = d.mean() / np.sqrt(v / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    r = np.asarray(rv) / np.asarray(f)
    return r - np.log(r) - 1


def mincer_zarnowitz_r2(rv: np.ndarray, f: np.ndarray) -> float:
    x, y = np.log(f), np.log(rv)
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2)


def sharpe(r: np.ndarray) -> float:
    r = np.asarray(r)
    return float(r.mean() / r.std(ddof=1) * np.sqrt(ANN)) if r.std(ddof=1) > 0 else np.nan


def max_drawdown(r: np.ndarray) -> float:
    eq = np.exp(np.cumsum(r))
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def deflated_sharpe(r: np.ndarray, sr_trials: np.ndarray) -> float:
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014), su rendimenti per periodo.

    Probabilità che lo Sharpe osservato superi quello atteso dal migliore di N
    tentativi casuali, correggendo per asimmetria e curtosi.
    """
    r = np.asarray(r)
    T, N = len(r), len(sr_trials)
    sr = r.mean() / r.std(ddof=1)
    trials = np.asarray(sr_trials) / np.sqrt(ANN)  # in unità per-periodo
    var_sr = np.var(trials, ddof=1) if N > 1 else 0.0
    g = 0.5772156649
    sr0 = np.sqrt(var_sr) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * np.e))) if N > 1 else 0.0
    sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
    den = np.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr * sr))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(T - 1) / den))


# =============================================================== baseline
def rw_logpaths(hourly_logret: np.ndarray, rng: np.random.Generator, n: int = N_BASE) -> np.ndarray:
    r = hourly_logret[-RW_WINDOW:]
    r = r - r.mean()
    return np.cumsum(rng.choice(r, size=(n, HORIZON), replace=True), axis=1)


def garch_forecast(hourly_logret: np.ndarray, rng: np.random.Generator, n: int = N_BASE):
    """Ritorna (log-path simulati (n, H), varianza prevista del rendimento a 24h).

    La varianza a 24h è quella analitica (esatta e ripetibile). Fino al 4 dicembre 2026 veniva presa
    dalla media delle simulazioni, che con code t pesanti (nu ≈ 2,5–3) era molto rumorosa e,
    in arch 9, non ripetibile perché `random_state` viene ignorato. Le simulazioni (usate per il
    CRPS di GARCH) ora usano shock t standardizzati generati da `rng`, quindi sono ripetibili.
    """
    from arch import arch_model

    r = hourly_logret[-GARCH_WINDOW:] * 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        nu = float(res.params["nu"])
        seed = int(rng.integers(2**31))

        def shocks(size):
            g = np.random.default_rng(seed)
            return g.standard_t(nu, size) * np.sqrt((nu - 2) / nu)

        sim = res.forecast(horizon=HORIZON, method="simulation", simulations=n, reindex=False, rng=shocks)
        exact = res.forecast(horizon=HORIZON, reindex=False)
    sims = sim.simulations.values[0] / 100          # (n, H) rendimenti orari
    var24 = float(exact.variance.values[0].sum()) / 1e4
    return np.cumsum(sims, axis=1), var24


def load_funding(symbol: str) -> pd.Series:
    p = Path("data") / f"{symbol}_funding.csv"
    if not p.exists():
        return pd.Series(dtype=float)
    f = pd.read_csv(p, parse_dates=["time"])
    return f.set_index("time")["rate"]


# =============================================================== costruzione dataset
def build(tag: str, symbols=SYMBOLS, seed: int = 0, with_baselines: bool = True) -> dict:
    """Carica scenari e calcola, per ogni origine, i log-path di tutti i metodi."""
    rng = np.random.default_rng(seed)
    out = {}
    for sym in symbols:
        z = np.load(RAW_DIR / f"{tag}_{sym}.npz")
        df = load_full(sym)
        close = df["close"].to_numpy()
        logret = np.diff(np.log(close), prepend=np.nan)
        recs = []
        for i, paths in zip(z["index"], z["paths"]):
            last = close[i]
            y = np.log(close[i + 1:i + 1 + HORIZON] / last)
            rec = {
                "time": df["timestamps"].iloc[i],
                "last": last,
                "y": y,
                "kronos": np.log(paths.astype(float) / last),
                "rv": float(np.sum(logret[i + 1:i + 1 + HORIZON] ** 2)),
                "hist": logret[max(1, i - GARCH_WINDOW + 1):i + 1],
            }
            if with_baselines:
                rec["rw"] = rw_logpaths(rec["hist"], rng)
                rec["garch"], rec["garch_var"] = garch_forecast(rec["hist"], rng)
            recs.append(rec)
        out[sym] = recs
    return out


def scale_paths(lp: np.ndarray, k: float) -> np.ndarray:
    """Allarga/stringe gli scenari attorno alla mediana di ogni passo."""
    med = np.median(lp, axis=0, keepdims=True)
    return med + k * (lp - med)


# =============================================================== selezione (validazione)
def mean_crps(data: dict, method: str = "kronos", k: np.ndarray | None = None) -> float:
    vals = []
    for recs in data.values():
        for r in recs:
            lp = r[method] if k is None else scale_paths_steps(r[method], k)
            vals += [crps_fair(lp[:, h], r["y"][h]) for h in range(HORIZON)]
    return float(np.mean(vals))


def scale_paths_steps(lp: np.ndarray, k: np.ndarray) -> np.ndarray:
    med = np.median(lp, axis=0, keepdims=True)
    return med + np.asarray(k)[None, :] * (lp - med)


def fit_scale(data: dict, method: str = "kronos") -> np.ndarray:
    """Fattore di dispersione k_h per passo che minimizza il CRPS (solo in validazione)."""
    ks = np.ones(HORIZON)
    for h in range(HORIZON):
        pairs = [(r[method][:, h], r["y"][h]) for recs in data.values() for r in recs]
        best = min(K_GRID, key=lambda k: np.mean([crps_fair(scale_paths(x[:, None], k)[:, 0], y) for x, y in pairs]))
        ks[h] = best
    # leggera regolarizzazione: media mobile su 3 passi
    return np.convolve(np.pad(ks, 1, mode="edge"), np.ones(3) / 3, mode="valid")


def select(val_tags: list[str]) -> dict:
    scores = {}
    for t in val_tags:
        data = build(t, with_baselines=False)
        scores[t] = mean_crps(data)
        print(f"{t}: CRPS medio = {scores[t] * 1e4:.2f} bp")
    best = min(scores, key=scores.get)
    print(f"scelta: {best}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "selection.json").write_text(json.dumps(
        {"scores_bp": {k: v * 1e4 for k, v in scores.items()}, "selected": best}, indent=2))
    return {"scores": scores, "selected": best}


# =============================================================== valutazione (test)
METHODS = ["kronos", "kronos_cal", "rw", "garch"]
LABELS = {"kronos": "Kronos (raw)", "kronos_cal": "Kronos (recalibrated)", "rw": "Random walk", "garch": "GARCH(1,1)-t",
          "hist24": "Realised 24h", "hist7d": "Realised 7d", "ewma": "EWMA", "naive": "No change"}


def evaluate(test: dict, k: np.ndarray) -> dict:
    rows = []
    for sym, recs in test.items():
        for j, r in enumerate(recs):
            r["kronos_cal"] = scale_paths_steps(r["kronos"], k)
            for h in range(HORIZON):
                y = r["y"][h]
                row = {"symbol": sym, "origin": j, "time": r["time"], "h": h + 1, "y": y}
                for m in METHODS:
                    x = r[m][:, h]
                    row[f"crps_{m}"] = crps_fair(x, y)
                    row[f"pit_{m}"] = pit(x, y)
                    for lv in LEVELS:
                        lo, hi = np.quantile(x, [(1 - lv) / 2, (1 + lv) / 2])
                        row[f"cov{int(lv * 100)}_{m}"] = float(lo <= y <= hi)
                        row[f"w{int(lv * 100)}_{m}"] = float(hi - lo)
                med = float(np.median(r["kronos"][:, h]))
                row["ae_kronos"] = abs(med - y)
                row["ae_naive"] = abs(y)
                row["prob_up"] = float((r["kronos"][:, h] > 0).mean())
                row["hit_kronos"] = float(np.sign(med) == np.sign(y)) if med != 0 and y != 0 else np.nan
                mom = np.sum(r["hist"][-(h + 1):])
                row["hit_momentum"] = float(np.sign(mom) == np.sign(y)) if mom != 0 and y != 0 else np.nan
                row["hit_up"] = float(y > 0) if y != 0 else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def summarize_forecasts(ev: pd.DataFrame) -> dict:
    out = {"by_h": {}, "dm": {}, "pooled": {}}
    for h, g in ev.groupby("h"):
        d = {"n": int(len(g))}
        for m in METHODS:
            d[f"crps_{m}"] = g[f"crps_{m}"].mean() * 1e4
            for lv in LEVELS:
                d[f"cov{int(lv * 100)}_{m}"] = g[f"cov{int(lv * 100)}_{m}"].mean()
        d["mae_kronos"] = g["ae_kronos"].mean() * 1e4
        d["mae_naive"] = g["ae_naive"].mean() * 1e4
        for c in ["hit_kronos", "hit_momentum", "hit_up"]:
            s = g[c].dropna()
            d[c] = s.mean()
            d[c + "_ci"] = wilson(int(s.sum()), len(s))
        out["by_h"][int(h)] = d
    # DM a h = 1, 6, 12, 24 per asset e aggregato (media cross-asset per origine)
    for h in (1, 6, 12, 24):
        g = ev[ev["h"] == h]
        res = {}
        for sym in ["ALL"] + sorted(g["symbol"].unique()):
            gg = g if sym == "ALL" else g[g["symbol"] == sym]
            if sym == "ALL":
                gg = gg.groupby("origin")[[f"crps_{m}" for m in METHODS] + ["ae_kronos", "ae_naive"]].mean()
            res[sym] = {
                "kronos_cal_vs_garch": diebold_mariano(gg["crps_kronos_cal"].to_numpy(), gg["crps_garch"].to_numpy()),
                "kronos_cal_vs_rw": diebold_mariano(gg["crps_kronos_cal"].to_numpy(), gg["crps_rw"].to_numpy()),
                "kronos_vs_garch": diebold_mariano(gg["crps_kronos"].to_numpy(), gg["crps_garch"].to_numpy()),
                "kronos_mae_vs_naive": diebold_mariano(gg["ae_kronos"].to_numpy(), gg["ae_naive"].to_numpy()),
            }
        out["dm"][h] = res
    for m in METHODS:
        out["pooled"][f"crps_{m}"] = ev[f"crps_{m}"].mean() * 1e4
        out["pooled"][f"cov80_{m}"] = ev[f"cov80_{m}"].mean()
    return out


# =============================================================== volatilità
def vol_forecasts(test: dict) -> pd.DataFrame:
    rows = []
    for sym, recs in test.items():
        for j, r in enumerate(recs):
            hr = r["hist"]
            lam = 0.97
            wts = lam ** np.arange(len(hr) - 1, -1, -1)
            ewma = np.sum(wts * hr * hr) / np.sum(wts) * HORIZON
            rows.append({
                "symbol": sym, "origin": j, "time": r["time"], "rv": r["rv"],
                "r24": r["y"][-1],
                "kronos": float(np.var(r["kronos"][:, -1], ddof=1)),
                "kronos_cal": float(np.var(r["kronos_cal"][:, -1], ddof=1)),
                "garch": r["garch_var"],
                "ewma": float(ewma),
                "hist24": float(np.sum(hr[-24:] ** 2)),
                "hist7d": float(np.mean(hr[-168:] ** 2) * HORIZON),
            })
    return pd.DataFrame(rows)


VOL_METHODS = ["kronos", "kronos_cal", "garch", "ewma", "hist24", "hist7d"]


def summarize_vol(vf: pd.DataFrame) -> dict:
    out = {}
    for sym in ["ALL"] + sorted(vf["symbol"].unique()):
        g = vf if sym == "ALL" else vf[vf["symbol"] == sym]
        d = {}
        for m in VOL_METHODS:
            d[m] = {
                "qlike": float(qlike(g["rv"], g[m]).mean()),
                "mz_r2": mincer_zarnowitz_r2(g["rv"].to_numpy(), g[m].to_numpy()),
                "spearman": float(stats.spearmanr(g[m], g["rv"]).correlation),
                "bias_ratio": float(g[m].mean() / g["rv"].mean()),
            }
        d["dm_kronos_vs_garch"] = diebold_mariano(qlike(g["rv"], g["kronos"]), qlike(g["rv"], g["garch"]))
        # Kronos aggiunge informazione a GARCH? regressione log RV ~ log GARCH + log Kronos
        X = np.column_stack([np.ones(len(g)), np.log(g["garch"]), np.log(g["kronos"])])
        yv = np.log(g["rv"].to_numpy())
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        resid = yv - X @ beta
        s2 = resid @ resid / (len(yv) - 3)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
        d["encompassing"] = {"beta_garch": beta[1], "beta_kronos": beta[2], "t_kronos": beta[2] / se[2]}
        out[sym] = d
    return out


# =============================================================== strategie
def funding_between(fund: pd.Series, t0: pd.Timestamp, t1: pd.Timestamp) -> float:
    if fund.empty:
        return 0.0
    return float(fund[(fund.index > t0) & (fund.index <= t1)].sum())


def strategies(test: dict, vf: pd.DataFrame, target_vol: float, threshold: float = 0.1) -> pd.DataFrame:
    """Rendimenti giornalieri netti (log) di ogni strategia, per asset.

    Posizioni aperte alla chiusura delle 23:00 (= apertura 00:00) e tenute 24h.
    Long paga il funding se positivo, short lo incassa. Costi su ogni variazione di posizione.
    """
    rows = []
    for sym, recs in test.items():
        fund = load_funding(sym)
        v = vf[vf["symbol"] == sym].set_index("origin")
        prev = {}
        for j, r in enumerate(recs):
            t0 = r["time"] + pd.Timedelta(hours=1)
            t1 = t0 + pd.Timedelta(hours=HORIZON)
            ret = r["y"][-1]
            fsum = funding_between(fund, t0, t1)
            pu = float((r["kronos"][:, -1] > 0).mean())
            mom = np.sum(r["hist"][-HORIZON:])
            pos = {
                "buy_hold": 1.0,
                "kronos_dir": 1.0 if pu >= 0.5 + threshold else (-1.0 if pu <= 0.5 - threshold else 0.0),
                "momentum": float(np.sign(mom)),
            }
            for name, col in (("kronos", "kronos_cal"), ("garch", "garch"), ("hist7d", "hist7d")):
                pos[f"voltarget_{name}"] = target_voltarget(float(v.loc[j, col]), target_vol)
            row = {"symbol": sym, "time": r["time"]}
            for name, p in pos.items():
                cost = abs(p - prev.get(name, 0.0)) * (FEE + SLIPPAGE)
                row[name] = p * ret - p * fsum - cost
                prev[name] = p
            rows.append(row)
    return pd.DataFrame(rows)


STRATS = ["buy_hold", "momentum", "kronos_dir", "voltarget_kronos", "voltarget_garch", "voltarget_hist7d"]


def summarize_strategies(sr: pd.DataFrame) -> dict:
    out = {}
    all_sr = [sharpe(sr[sr["symbol"] == s][k]) for s in sr["symbol"].unique() for k in STRATS]
    for sym in sorted(sr["symbol"].unique()) + ["PORTF"]:
        g = sr[sr["symbol"] == sym] if sym != "PORTF" else sr.groupby("time")[STRATS].mean()
        out[sym] = {}
        for k in STRATS:
            r = g[k].to_numpy()
            out[sym][k] = {
                "total_return_pct": float(np.expm1(r.sum()) * 100),
                "ann_vol_pct": float(r.std(ddof=1) * np.sqrt(ANN) * 100),
                "sharpe": sharpe(r),
                "max_dd_pct": max_drawdown(r) * 100,
                "dsr": deflated_sharpe(r, np.array(all_sr)),
            }
    out["n_trials"] = len(all_sr)
    return out


# =============================================================== figure
def figures(ev: pd.DataFrame, vf: pd.DataFrame, sr: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})
    col = {"kronos": "#0f9d8a", "kronos_cal": "#1f4e79", "rw": "#999999", "garch": "#d0632b",
           "ewma": "#8c6bb1", "hist24": "#bbbbbb", "hist7d": "#666666"}
    g = ev.groupby("h")

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for m in METHODS:
        ax.plot(g[f"crps_{m}"].mean() * 1e4, label=LABELS[m], color=col[m], lw=1.8)
    ax.set_xlabel("horizon (hours)"); ax.set_ylabel("CRPS (bp of log return)")
    ax.legend(frameon=False); fig.savefig(out / "fig_crps.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for m in METHODS:
        ax.plot(g[f"cov80_{m}"].mean() * 100, label=LABELS[m], color=col[m], lw=1.8)
    ax.axhline(80, color="k", ls="--", lw=0.8)
    ax.set_xlabel("horizon (hours)"); ax.set_ylabel("empirical coverage of 80% interval (%)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, loc="lower right"); fig.savefig(out / "fig_coverage.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.4), sharey=True)
    e24 = ev[ev["h"] == 24]
    for ax, m in zip(axs, ["kronos", "kronos_cal", "garch"]):
        ax.hist(e24[f"pit_{m}"], bins=10, range=(0, 1), color=col[m], alpha=0.85, density=True)
        ax.axhline(1, color="k", ls="--", lw=0.8); ax.set_title(LABELS[m]); ax.set_xlabel("PIT")
    axs[0].set_ylabel("density"); fig.savefig(out / "fig_pit.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for ax, m in zip(axs, ["kronos", "garch"]):
        ax.scatter(np.log(vf[m]), np.log(vf["rv"]), s=4, alpha=0.35, color=col[m])
        lim = [np.log(vf[["rv", m]]).min().min(), np.log(vf[["rv", m]]).max().max()]
        ax.plot(lim, lim, "k--", lw=0.8); ax.set_title(LABELS[m])
        ax.set_xlabel("log forecast variance")
    axs[0].set_ylabel("log realised 24h variance"); fig.savefig(out / "fig_vol.png"); plt.close(fig)

    port = sr.groupby("time")[STRATS].mean()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    names = {"buy_hold": "Buy & hold", "momentum": "Momentum", "kronos_dir": "Kronos directional",
             "voltarget_kronos": "Vol-target Kronos", "voltarget_garch": "Vol-target GARCH",
             "voltarget_hist7d": "Vol-target realised 7d"}
    cols = ["#999999", "#8c6bb1", "#0f9d8a", "#1f4e79", "#d0632b", "#666666"]
    for k, c in zip(STRATS, cols):
        ax.plot(port.index, np.exp(port[k].cumsum()), label=names[k], color=c, lw=1.4)
    ax.axhline(1, color="k", lw=0.5); ax.set_ylabel("growth of 1 (equal-weight portfolio)")
    ax.legend(frameon=False, fontsize=7, ncol=2); fig.autofmt_xdate(); fig.savefig(out / "fig_equity.png"); plt.close(fig)


# =============================================================== main
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def run_test(tag: str, val_tag: str, symbols=SYMBOLS, out_name: str | None = None) -> dict:
    out = OUT_DIR / (out_name or tag)
    out.mkdir(parents=True, exist_ok=True)
    print("validazione: stimo il fattore di calibrazione e la volatilità obiettivo…", flush=True)
    val = build(val_tag, symbols, with_baselines=False)
    k = fit_scale(val)
    target_vol = float(np.median([np.sqrt(r["rv"]) for recs in val.values() for r in recs]))
    print("test: costruisco baseline GARCH e random walk…", flush=True)
    test = build(tag, symbols)
    ev = evaluate(test, k)
    vf = vol_forecasts(test)
    sr = strategies(test, vf, target_vol)
    summary = {
        "tag": tag, "val_tag": val_tag, "symbols": list(symbols),
        "period": [str(min(r["time"] for recs in test.values() for r in recs)),
                   str(max(r["time"] for recs in test.values() for r in recs))],
        "n_origins": {s: len(v) for s, v in test.items()},
        "calibration_k": k.tolist(), "target_daily_vol": target_vol,
        "forecast": summarize_forecasts(ev),
        "volatility": summarize_vol(vf),
        "strategies": summarize_strategies(sr),
    }
    (out / "summary.json").write_text(json.dumps(_jsonable(summary), indent=2, default=str))
    ev.to_csv(out / "forecast_eval.csv.gz", index=False)
    vf.to_csv(out / "vol_eval.csv", index=False)
    sr.to_csv(out / "strategy_returns.csv", index=False)
    figures(ev, vf, sr, out)
    print(f"salvato in {out}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--tags", nargs="+", default=None)
    t = sub.add_parser("test")
    t.add_argument("--tag", required=True)
    t.add_argument("--val-tag", required=True)
    t.add_argument("--symbols", nargs="+", default=SYMBOLS)
    t.add_argument("--out", default=None, help="cartella in results/analysis (default: il tag)")
    a = ap.parse_args()
    if a.cmd == "select":
        tags = a.tags or sorted({p.name.rsplit("_", 1)[0] for p in RAW_DIR.glob("val_*.npz")})
        select(tags)
    else:
        run_test(a.tag, a.val_tag, a.symbols, a.out)


if __name__ == "__main__":
    main()

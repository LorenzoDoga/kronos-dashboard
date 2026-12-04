"""Server della dashboard: previsioni orarie su più asset e forward test delle strategie.

Usa la configurazione di campionamento scelta in validazione e il fattore di
calibrazione degli intervalli stimato nel paper (results/analysis/). Le
strategie decidono una volta al giorno sulla candela delle 23:00 UTC, con lo
stesso protocollo dell'esperimento, così il forward test live è confrontabile.

Avvio:
    python run_server.py --symbols BTCUSDT ETHUSDT SOLUSDT --port 8000
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import fetch_klines
from .forecast import MODELS, forecast, load_predictor
from .paper import PaperAccount, target_direction, target_voltarget

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"
RESULTS = ROOT / "results"
STRATEGIES = {
    "kronos_dir": "Kronos direzionale",
    "voltarget_kronos": "Vol-target Kronos",
    "voltarget_garch": "Vol-target GARCH",
    "v2_combo": "v2 combinato",
    "buy_hold": "Buy & hold",
}
DECISION_HOUR = 23


def load_research(size: str = "base") -> dict:
    """Configurazione e risultati del paper per il modello in uso, se l'esperimento è già stato eseguito."""
    cfg = {"T": 1.0, "top_p": 0.9, "k": [1.0] * 24, "k_centered": None, "target_vol": 0.025, "summary": None,
           "source": "default"}
    sel = RESULTS / "analysis" / "selection.json"
    if sel.exists():
        tag = json.loads(sel.read_text())["selected"]
        m = re.match(r"val_T([\d.]+)_p([\d.]+)_n\d+", tag)
        if m:
            cfg["T"], cfg["top_p"] = float(m.group(1)), float(m.group(2))
            cfg["source"] = tag
    suffix = "" if size == "small" else f"_{size}"
    summaries = sorted(p for p in (RESULTS / "analysis").glob("test_*/summary.json")
                       if re.fullmatch(rf"test_T[\d.]+_p[\d.]+_n\d+{suffix}", p.parent.name))
    if summaries:
        s = json.loads(summaries[-1].read_text())
        cfg["k"], cfg["target_vol"], cfg["summary"] = s["calibration_k"], s["target_daily_vol"], s
        ex = summaries[-1].parent / "exploratory.json"
        if ex.exists():
            cfg["k_centered"] = json.loads(ex.read_text())["k_centered"]
    return cfg


class ComboV2:
    """Strategia v2 (docs/preregistrazione_v2.md): log RV ~ log GARCH + log Kronos, finestra espansiva.

    Parte dalle osservazioni del backtest walk-forward e aggiunge ogni giorno quelle live
    appena il loro esito a 24h è noto.
    """

    def __init__(self, state_dir: Path):
        self.path = state_dir / "v2_live.jsonl"
        tr = RESULTS / "analysis" / "walkforward_v2" / "training.csv"
        self.base = pd.read_csv(tr) if tr.exists() else None

    def record(self, sym: str, t: str, vk: float, vg: float) -> None:
        rows = self._rows()
        if any(r["symbol"] == sym and r["time"] == t for r in rows):
            return
        with self.path.open("a") as f:
            f.write(json.dumps({"symbol": sym, "time": t, "kronos": vk, "garch": vg, "rv": None}) + "\n")

    def _rows(self) -> list[dict]:
        return [json.loads(l) for l in self.path.read_text().splitlines() if l] if self.path.exists() else []

    def update_realized(self, sym: str, df: pd.DataFrame) -> None:
        """Completa la RV a 24h delle osservazioni live di `sym` il cui esito è ormai noto."""
        rows, changed = self._rows(), False
        ts = df["timestamps"].astype(str).tolist()
        lr = np.diff(np.log(df["close"].to_numpy()), prepend=np.nan)
        for r in rows:
            if r["symbol"] != sym or r["rv"] is not None or r["time"] not in ts:
                continue
            i = ts.index(r["time"])
            if i + 24 < len(ts):
                r["rv"] = float(np.sum(lr[i + 1:i + 25] ** 2)); changed = True
        if changed:
            self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def predict(self, vk: float, vg: float) -> float | None:
        from .walkforward import fit_combo, predict_combo
        if self.base is None:
            return None
        live = pd.DataFrame([r for r in self._rows() if r["rv"] is not None], columns=["symbol", "time", "rv", "kronos", "garch"])
        hist = pd.concat([self.base[["rv", "kronos", "garch"]], live[["rv", "kronos", "garch"]]], ignore_index=True)
        beta, s2 = fit_combo(hist.astype(float))
        return predict_combo(beta, s2, vg, vk)


def research_view(s: dict | None) -> dict | None:
    """Estratto compatto dei risultati per il pannello della dashboard."""
    if not s:
        return None
    f24 = s["forecast"]["by_h"]["24"]
    vol = s["volatility"]["ALL"]
    port = s["strategies"]["PORTF"]
    dm = s["forecast"]["dm"]["24"]["ALL"]
    return {
        "period": s["period"], "n_origins": s["n_origins"],
        "crps24": {m: f24[f"crps_{m}"] for m in ("kronos", "kronos_cal", "rw", "garch")},
        "cov80_24": {m: f24[f"cov80_{m}"] for m in ("kronos", "kronos_cal", "rw", "garch")},
        "hit24": {"kronos": f24["hit_kronos"], "kronos_ci": f24["hit_kronos_ci"],
                  "momentum": f24["hit_momentum"], "up": f24["hit_up"]},
        "dm24": dm,
        "vol": {m: vol[m] for m in ("kronos_cal", "garch", "ewma", "hist24", "hist7d")},
        "vol_dm": vol["dm_kronos_vs_garch"],
        "strategies": {k: port[k] for k in ("buy_hold", "momentum", "kronos_dir", "voltarget_kronos", "voltarget_garch")},
        "n_trials": s["strategies"]["n_trials"],
    }


class Engine:
    def __init__(self, symbols: list[str], horizon: int, samples: int, size: str,
                 threshold: float, fee: float, state_dir: Path):
        self.symbols = [s.upper() for s in symbols]
        self.horizon, self.samples, self.size = horizon, samples, size
        self.threshold, self.fee = threshold, fee
        self.state_dir = state_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.log: deque[str] = deque(maxlen=60)
        self.states: dict[str, dict] = {}
        self.predictor = None
        self.research = load_research(size)
        self.v2 = ComboV2(state_dir)

    def say(self, msg: str) -> None:
        line = f"{datetime.now(timezone.utc):%H:%M:%S}  {msg}"
        print(line, flush=True)
        with self.lock:
            self.log.append(line)

    # ----------------------------------------------------- verifica live
    def checks_path(self, sym: str) -> Path:
        return self.state_dir / f"forecasts_{sym}_1h.jsonl"

    def record_forecast(self, sym: str, origin: str, target: str, last: float, q: np.ndarray, prob_up: float) -> None:
        path = self.checks_path(sym)
        seen = {json.loads(l)["origin"] for l in path.read_text().splitlines() if l} if path.exists() else set()
        if origin not in seen:
            with path.open("a") as f:
                f.write(json.dumps({"origin": origin, "target": target, "last": last, "prob_up": prob_up,
                                    "p10": float(q[0]), "p50": float(q[1]), "p90": float(q[2])}) + "\n")

    def evaluate_forecasts(self, sym: str, candles: pd.DataFrame) -> dict:
        path = self.checks_path(sym)
        if not path.exists():
            return {"n": 0, "pending": 0, "recent": []}
        closes = dict(zip(candles["timestamps"].astype(str), candles["close"]))
        done, pending = [], 0
        for line in path.read_text().splitlines():
            r = json.loads(line)
            y = closes.get(r["target"])
            if y is None:
                pending += pd.Timestamp(r["target"]) > candles["timestamps"].iloc[-1]
                continue
            r.update(actual=y, hit=(r["p50"] > r["last"]) == (y > r["last"]), covered=r["p10"] <= y <= r["p90"])
            done.append(r)
        n = len(done)
        return {"n": n, "pending": int(pending),
                "hit_rate": sum(d["hit"] for d in done) / n if n else None,
                "coverage80": sum(d["covered"] for d in done) / n if n else None,
                "recent": done[-8:][::-1]}

    # ------------------------------------------------------------ ciclo
    def cycle_symbol(self, sym: str, asof: pd.Timestamp | None = None, df: pd.DataFrame | None = None) -> None:
        """Un ciclo per `sym`. Con `asof` (recupero) usa solo le candele fino a quell'ora
        e non aggiorna lo stato mostrato dalla dashboard."""
        from .analysis import garch_forecast, scale_paths_steps

        t0 = time.time()
        if df is None:
            df = fetch_klines(sym, "1h", 1100)
        last_ts, last = df["timestamps"].iloc[-1], float(df["close"].iloc[-1])
        if asof is not None:
            assert last_ts == asof, "le candele devono finire all'ora della decisione recuperata"
        R = self.research
        fc = forecast(df, horizon=self.horizon, n_samples=self.samples, interval="1h",
                      temperature=R["T"], top_p=R["top_p"], predictor=self.predictor)
        logp = np.log(fc.close_paths / last)
        cal = scale_paths_steps(logp, np.asarray(R["k"][:self.horizon]))
        cal_prices = last * np.exp(cal)
        prob_up = fc.prob_up()

        hourly = np.diff(np.log(df["close"].to_numpy()))
        _, var_garch = garch_forecast(hourly, np.random.default_rng(0))
        wts = 0.97 ** np.arange(len(hourly) - 1, -1, -1)
        var = {
            "kronos_cal": float(np.var(cal[:, -1], ddof=1)),
            "kronos_raw": float(np.var(logp[:, -1], ddof=1)),
            **({"kronos_centered": float(np.var(R["k_centered"][self.horizon - 1] * (logp[:, -1] - np.median(logp[:, -1])), ddof=1))}
               if R["k_centered"] else {}),
            "garch": var_garch,
            "ewma": float(np.sum(wts * hourly ** 2) / wts.sum() * self.horizon),
            "hist24": float(np.sum(hourly[-24:] ** 2)),
        }
        self.v2.update_realized(sym, df)
        v2var = self.v2.predict(var["kronos_raw"], var_garch)
        if v2var is not None:
            var["v2"] = v2var

        q = np.quantile(cal_prices, [0.1, 0.25, 0.5, 0.75, 0.9], axis=0)
        qraw = np.quantile(fc.close_paths, [0.1, 0.9], axis=0)
        self.record_forecast(sym, str(last_ts), str(fc.timestamps.iloc[-1]), last, q[[0, 2, 4], -1], prob_up)

        # strategie: decisione giornaliera sulla candela delle 23:00 UTC
        targets = {
            "kronos_dir": target_direction(prob_up, self.threshold),
            "voltarget_kronos": target_voltarget(var["kronos_cal"], R["target_vol"]),
            "voltarget_garch": target_voltarget(var["garch"], R["target_vol"]),
            "v2_combo": target_voltarget(var.get("v2", var["garch"]), R["target_vol"]),
            "buy_hold": 1.0,
        }
        info = {"kronos_dir": prob_up, "voltarget_kronos": var["kronos_cal"] ** 0.5,
                "voltarget_garch": var["garch"] ** 0.5, "v2_combo": var.get("v2", float("nan")) ** 0.5,
                "buy_hold": float("nan")}
        accounts = {}
        decided = False
        for name in STRATEGIES:
            path = self.state_dir / f"paper_{sym}_{name}.json"
            acc = PaperAccount.load(path, threshold=self.threshold, fee=self.fee)
            due = acc.last_decision is None or acc.last_decision < str(last_ts)
            if asof is not None:
                due = acc.last_decision is not None and acc.last_decision < str(last_ts)
            if last_ts.hour == DECISION_HOUR and due:
                if name == "v2_combo":
                    self.v2.record(sym, str(last_ts), var["kronos_raw"], var_garch)
                acc.rebalance(str(last_ts), last, targets[name], info[name])
                decided = True
            else:
                acc.mark(str(last_ts), last)
            acc.save(path)
            accounts[name] = acc
        if asof is not None:
            self.say(f"{sym}: decisione del {last_ts} RECUPERATA → " + ", ".join(
                f"{n}={accounts[n].position:+.2f}" for n in STRATEGIES))
            return
        if decided:
            self.say(f"{sym}: decisioni giornaliere → " + ", ".join(
                f"{n}={accounts[n].position:+.2f}" for n in STRATEGIES))

        finals = cal_prices[:, -1]
        hist, edges = np.histogram(finals, bins=16)
        n_params = sum(p.numel() for p in self.predictor.model.parameters())
        show = df.tail(24 * 7)
        next_dec = last_ts.normalize() + pd.Timedelta(hours=DECISION_HOUR)
        if next_dec <= last_ts:
            next_dec += pd.Timedelta(days=1)
        state = {
            "status": "ok", "symbol": sym, "interval": "1h", "exchange": "Binance",
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "next_update": next_run().isoformat(timespec="seconds"),
            "model": {"name": f"Kronos-{self.size}", "repo": MODELS[self.size][0],
                      "params_m": round(n_params / 1e6, 1), "context": self.predictor.max_context,
                      "horizon": self.horizon, "samples": self.samples, "device": str(self.predictor.device),
                      "T": R["T"], "top_p": R["top_p"], "calibrated": R["summary"] is not None,
                      "k24": R["k"][self.horizon - 1]},
            "candles": [[str(t), o, h, l, c, v] for t, o, h, l, c, v in
                        show[["timestamps", "open", "high", "low", "close", "volume"]].itertuples(index=False)],
            "forecast": {
                "timestamps": [str(t) for t in fc.timestamps],
                **{k: np.round(q[i], 2).tolist() for i, k in enumerate(["p10", "p25", "p50", "p75", "p90"])},
                "raw_p10": np.round(qraw[0], 2).tolist(), "raw_p90": np.round(qraw[1], 2).tolist(),
                "paths": np.round(cal_prices[:min(24, self.samples)], 2).tolist(),
                "prob_up": prob_up, "last_close": last,
                "hist": {"counts": hist.tolist(), "edges": np.round(edges, 2).tolist()},
            },
            "vol": {k: v ** 0.5 for k, v in var.items()},
            "strategies": {
                "names": STRATEGIES, "threshold": self.threshold, "fee": self.fee,
                "target_vol": R["target_vol"], "next_decision": str(next_dec),
                "accounts": {n: {"stats": a.stats(last), "equity_curve": a.equity_curve[-24 * 60:],
                                 "trades": [t.__dict__ for t in a.trades[-6:]][::-1],
                                 "start": a.decisions[0][0] if a.decisions else None}
                             for n, a in accounts.items()},
            },
            "live_checks": self.evaluate_forecasts(sym, df),
        }
        with self.lock:
            self.states[sym] = state
        self.say(f"{sym}: {self.samples} scenari in {time.time() - t0:.1f}s · P(rialzo)={prob_up:.0%} · "
                 f"σ24h Kronos {var['kronos_cal'] ** .5:.2%} / GARCH {var['garch'] ** .5:.2%}")

    def cycle(self) -> None:
        if self.predictor is None:
            self.say(f"carico Kronos-{self.size}…")
            self.predictor = load_predictor(self.size)
            R = self.research
            self.say(f"modello pronto su {self.predictor.device} · T={R['T']} top_p={R['top_p']} · "
                     f"calibrazione: {'sì (k24=%.2f)' % R['k'][-1] if R['summary'] else 'no'}")
        from .recover import recover_missed, rebuild_if_gaps
        for sym in self.symbols:
            try:
                recover_missed(self, sym)
                self.cycle_symbol(sym)
            except Exception as e:  # noqa: BLE001 — un asset in errore non blocca gli altri
                self.say(f"{sym}: errore {e!r}")
        try:
            rebuild_if_gaps(self)
        except Exception as e:  # noqa: BLE001
            self.say(f"ricostruzione curve: errore {e!r}")

    def loop(self) -> None:
        while True:
            self.cycle()
            wait = (next_run() - datetime.now(timezone.utc)).total_seconds()
            self.say(f"prossimo aggiornamento tra {wait / 60:.0f} min")
            time.sleep(max(30, wait))

    def snapshot(self, sym: str | None) -> dict:
        with self.lock:
            sym = (sym or self.symbols[0]).upper()
            st = self.states.get(sym, {"status": "starting", "symbol": sym})
            return {**st, "symbols": self.symbols, "log": list(self.log),
                    "research": research_view(self.research["summary"]),
                    "research_source": self.research["source"]}


def json_safe(o):
    """NaN e infinito non sono JSON validi: diventano null."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    return o


def next_run() -> datetime:
    """20 secondi dopo la chiusura della prossima candela oraria."""
    now = datetime.now(timezone.utc)
    return now.replace(minute=0, second=20, microsecond=0) + timedelta(hours=1)


def create_app(engine: Engine):
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse, Response

    app = FastAPI(title="kronos-dashboard")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state(symbol: str | None = None):
        return JSONResponse(json_safe(engine.snapshot(symbol)))

    @app.get("/paper.pdf")
    def paper():
        p = ROOT / "paper" / "paper.pdf"
        return FileResponse(p) if p.exists() else Response(status_code=404)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--size", default="base", choices=list(MODELS))
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    import uvicorn

    engine = Engine(a.symbols, a.horizon, a.samples, a.size, a.threshold, a.fee, ROOT / "state")
    threading.Thread(target=engine.loop, daemon=True).start()
    uvicorn.run(create_app(engine), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

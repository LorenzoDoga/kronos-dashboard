"""Server della dashboard: aggiorna la previsione ogni ora e gestisce il paper trading.

Avvio:
    python -m kronosdash.server --symbol BTCUSDT --port 8000
poi apri http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import INTERVAL_MS, fetch_klines
from .forecast import MODELS, forecast, load_predictor
from .paper import PaperAccount, replay

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"


class Engine:
    def __init__(self, symbol: str, interval: str, horizon: int, samples: int, size: str,
                 threshold: float, fee: float, state_dir: Path, results_dir: Path):
        self.symbol, self.interval, self.horizon = symbol.upper(), interval, horizon
        self.samples, self.size, self.threshold, self.fee = samples, size, threshold, fee
        self.state_dir, self.results_dir = state_dir, results_dir
        state_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.log: deque[str] = deque(maxlen=40)
        self.state: dict = {"status": "starting"}
        self.predictor = None
        self.account_path = state_dir / f"paper_{self.symbol}_{interval}.json"
        self.checks_path = state_dir / f"forecasts_{self.symbol}_{interval}.jsonl"

    # ---------------------------------------------------------------- log
    def say(self, msg: str) -> None:
        line = f"{datetime.now(timezone.utc):%H:%M:%S}  {msg}"
        print(line, flush=True)
        with self.lock:
            self.log.append(line)

    # ----------------------------------------------------------- backtest
    def load_backtest(self) -> dict | None:
        tag = f"{self.symbol}_{self.interval}_h{self.horizon}"
        files = sorted(self.results_dir.glob(f"backtest_{tag}_n*.json"))
        if not files:
            return None
        summary = json.loads(files[-1].read_text())
        csv = files[-1].with_suffix(".csv")
        out = {"summary": summary, "replay": None}
        if csv.exists():
            res = pd.read_csv(csv)
            last = res[res["step"] == res["step"].max()].sort_values("origin")
            rows = [{"time": r.origin, "price": r["last"], "prob_up": r.kronos_prob_up} for _, r in last.iterrows()]
            end_t = pd.Timestamp(last["origin"].iloc[-1]) + pd.Timedelta(
                int(INTERVAL_MS[self.interval]) * self.horizon, unit="ms")
            rows.append({"time": str(end_t), "price": float(last["actual"].iloc[-1]), "prob_up": None})
            acc = replay(rows, self.threshold, self.fee)
            first, final = rows[0]["price"], rows[-1]["price"]
            out["replay"] = {
                "stats": acc.stats(final),
                "buy_and_hold_pct": (final / first - 1) * 100,
                "equity_curve": acc.equity_curve,
                "benchmark_curve": [(r["time"], 10_000 * r["price"] / first) for r in rows],
                "trades": len(acc.trades),
            }
        return out

    # --------------------------------------------------- verifica live
    def record_forecast(self, origin: str, last: float, fc) -> None:
        q = np.quantile(fc.close_paths[:, -1], [0.1, 0.5, 0.9])
        rec = {"origin": origin, "target": str(fc.timestamps.iloc[-1]), "last": last,
               "prob_up": fc.prob_up(), "p10": q[0], "p50": q[1], "p90": q[2]}
        seen = set()
        if self.checks_path.exists():
            seen = {json.loads(l)["origin"] for l in self.checks_path.read_text().splitlines() if l}
        if origin not in seen:
            with self.checks_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def evaluate_forecasts(self, candles: pd.DataFrame) -> dict:
        if not self.checks_path.exists():
            return {"n": 0, "pending": 0, "recent": []}
        closes = dict(zip(candles["timestamps"].astype(str), candles["close"]))
        done, pending = [], 0
        for line in self.checks_path.read_text().splitlines():
            r = json.loads(line)
            y = closes.get(r["target"])
            if y is None:
                pending += pd.Timestamp(r["target"]) > candles["timestamps"].iloc[-1]
                continue
            r["actual"] = y
            r["hit"] = (r["p50"] > r["last"]) == (y > r["last"])
            r["covered"] = r["p10"] <= y <= r["p90"]
            done.append(r)
        n = len(done)
        return {
            "n": n, "pending": int(pending),
            "hit_rate": sum(d["hit"] for d in done) / n if n else None,
            "coverage80": sum(d["covered"] for d in done) / n if n else None,
            "recent": done[-8:][::-1],
        }

    # ------------------------------------------------------------ ciclo
    def cycle(self) -> None:
        t0 = time.time()
        if self.predictor is None:
            self.say(f"carico Kronos-{self.size} da Hugging Face…")
            self.predictor = load_predictor(self.size)
            self.say(f"modello pronto su {self.predictor.device}")
        ctx = self.predictor.max_context
        df = fetch_klines(self.symbol, self.interval, max(ctx, 24 * 30))
        self.say(f"GET klines {self.symbol} {self.interval} → {len(df)} candele chiuse")
        last_ts, last = df["timestamps"].iloc[-1], float(df["close"].iloc[-1])
        fc = forecast(df, horizon=self.horizon, n_samples=self.samples, interval=self.interval,
                      predictor=self.predictor)
        self.say(f"{self.samples} scenari × {self.horizon} candele in {time.time() - t0:.1f}s · "
                 f"P(rialzo)={fc.prob_up():.0%}")
        self.record_forecast(str(last_ts), last, fc)

        # paper trading live: una decisione ogni `horizon` candele, come nel backtest
        acc = PaperAccount.load(self.account_path, threshold=self.threshold, fee=self.fee)
        due = acc.last_decision is None or (
            last_ts - pd.Timestamp(acc.last_decision)) >= pd.Timedelta(
            int(INTERVAL_MS[self.interval]) * self.horizon, unit="ms")
        if due:
            before = acc.position
            pos = acc.decide(str(last_ts), last, fc.prob_up())
            names = {1: "LONG", -1: "SHORT", 0: "FLAT"}
            self.say(f"paper: decisione {names[before]} → {names[pos]} @ {last:,.2f}")
        else:
            acc.mark(str(last_ts), last)
        acc.save(self.account_path)

        q = fc.quantiles((0.1, 0.25, 0.5, 0.75, 0.9))
        finals = fc.close_paths[:, -1]
        hist, edges = np.histogram(finals, bins=16)
        n_params = sum(p.numel() for p in self.predictor.model.parameters())
        show = df.tail(24 * 7)
        state = {
            "status": "ok",
            "symbol": self.symbol, "interval": self.interval, "exchange": "Binance",
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "next_update": next_run().isoformat(timespec="seconds"),
            "model": {"name": f"Kronos-{self.size}", "repo": MODELS[self.size][0],
                      "params_m": round(n_params / 1e6, 1), "context": ctx,
                      "horizon": self.horizon, "samples": self.samples,
                      "device": str(self.predictor.device)},
            "candles": [[str(t), o, h, l, c, v] for t, o, h, l, c, v in
                        show[["timestamps", "open", "high", "low", "close", "volume"]].itertuples(index=False)],
            "forecast": {
                "timestamps": [str(t) for t in q.index],
                **{c: q[c].round(2).tolist() for c in q.columns},
                "paths": fc.close_paths[:min(24, self.samples)].round(2).tolist(),
                "prob_up": fc.prob_up(),
                "last_close": last,
                "hist": {"counts": hist.tolist(), "edges": edges.round(2).tolist()},
            },
            "paper": {"stats": acc.stats(last), "equity_curve": acc.equity_curve[-500:],
                      "trades": [t.__dict__ for t in acc.trades[-12:]][::-1],
                      "threshold": self.threshold, "fee": self.fee,
                      "start": acc.equity_curve[0][0] if acc.equity_curve else None},
            "live_checks": self.evaluate_forecasts(df),
            "backtest": self.load_backtest(),
        }
        with self.lock:
            self.state = state

    def loop(self) -> None:
        while True:
            try:
                self.cycle()
            except Exception as e:  # noqa: BLE001 — il server deve sopravvivere a errori di rete
                self.say(f"errore: {e!r} — riprovo al prossimo giro")
                with self.lock:
                    self.state.setdefault("status", "error")
            wait = (next_run() - datetime.now(timezone.utc)).total_seconds()
            self.say(f"prossimo aggiornamento tra {wait / 60:.0f} min")
            time.sleep(max(30, wait))

    def snapshot(self) -> dict:
        with self.lock:
            return {**self.state, "log": list(self.log)}


def next_run() -> datetime:
    """20 secondi dopo la chiusura della prossima candela oraria."""
    now = datetime.now(timezone.utc)
    return now.replace(minute=0, second=20, microsecond=0) + timedelta(hours=1)


def create_app(engine: Engine):
    from fastapi import FastAPI
    from fastapi.responses import FileResponse, JSONResponse

    app = FastAPI(title="kronos-dashboard")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def state():
        return JSONResponse(engine.snapshot())

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--interval", default="1h", choices=["1h"])
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--size", default="small", choices=list(MODELS))
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()

    import uvicorn

    engine = Engine(a.symbol, a.interval, a.horizon, a.samples, a.size, a.threshold, a.fee,
                    ROOT / "state", ROOT / "results")
    threading.Thread(target=engine.loop, daemon=True).start()
    uvicorn.run(create_app(engine), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

"""Paper trading: conto simulato con soldi finti, regole fisse e commissioni.

Regola (identica al backtest, così i due numeri sono confrontabili):
una decisione ogni `rebalance` candele, sull'orizzonte di previsione.
  P(rialzo) >= 0.5 + threshold  -> long
  P(rialzo) <= 0.5 - threshold  -> short
  altrimenti                     -> flat
Commissione `fee` per lato su ogni variazione di posizione.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Trade:
    time: str
    action: str        # "open long" / "close short" / ...
    price: float
    prob_up: float
    fee_paid: float


@dataclass
class PaperAccount:
    start_cash: float = 10_000.0
    threshold: float = 0.1
    fee: float = 0.001
    cash: float = 10_000.0      # equity realizzata
    position: int = 0           # -1 short, 0 flat, 1 long
    entry_price: float = 0.0
    entry_equity: float = 0.0   # capitale impegnato all'apertura
    last_decision: str | None = None
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[tuple[str, float]] = field(default_factory=list)

    # --- valutazione --------------------------------------------------
    def equity(self, price: float) -> float:
        if self.position == 0:
            return self.cash
        return self.entry_equity * (1 + self.position * (price / self.entry_price - 1))

    def target(self, prob_up: float) -> int:
        if prob_up >= 0.5 + self.threshold:
            return 1
        if prob_up <= 0.5 - self.threshold:
            return -1
        return 0

    # --- operazioni ---------------------------------------------------
    def _close(self, time: str, price: float, prob_up: float) -> None:
        eq = self.equity(price)
        fee = eq * self.fee
        self.cash = eq - fee
        side = "long" if self.position == 1 else "short"
        self.trades.append(Trade(time, f"close {side}", price, prob_up, fee))
        self.position, self.entry_price, self.entry_equity = 0, 0.0, 0.0

    def _open(self, time: str, price: float, prob_up: float, pos: int) -> None:
        fee = self.cash * self.fee
        self.cash -= fee
        self.position, self.entry_price, self.entry_equity = pos, price, self.cash
        self.trades.append(Trade(time, f"open {'long' if pos == 1 else 'short'}", price, prob_up, fee))

    def decide(self, time: str, price: float, prob_up: float) -> int:
        """Porta la posizione al target. Ritorna la nuova posizione."""
        tgt = self.target(prob_up)
        if tgt != self.position:
            if self.position != 0:
                self._close(time, price, prob_up)
            if tgt != 0:
                self._open(time, price, prob_up, tgt)
        self.last_decision = time
        self.mark(time, price)
        return self.position

    def mark(self, time: str, price: float) -> None:
        """Registra l'equity corrente (mark-to-market)."""
        if self.equity_curve and self.equity_curve[-1][0] == time:
            self.equity_curve[-1] = (time, self.equity(price))
        else:
            self.equity_curve.append((time, self.equity(price)))

    # --- statistiche --------------------------------------------------
    def stats(self, price: float) -> dict:
        closes = [t for t in self.trades if t.action.startswith("close")]
        opens = [t for t in self.trades if t.action.startswith("open")]
        wins = 0
        for o, c in zip(opens, closes):
            side = 1 if "long" in o.action else -1
            wins += side * (c.price - o.price) > 0
        eq = self.equity(price)
        peak, mdd = self.start_cash, 0.0
        for _, v in self.equity_curve:
            peak = max(peak, v)
            mdd = min(mdd, v / peak - 1)
        return {
            "equity": eq,
            "return_pct": (eq / self.start_cash - 1) * 100,
            "position": self.position,
            "entry_price": self.entry_price or None,
            "closed_trades": len(closes),
            "win_rate": wins / len(closes) if closes else None,
            "fees_paid": sum(t.fee_paid for t in self.trades),
            "max_drawdown_pct": mdd * 100,
        }

    # --- persistenza --------------------------------------------------
    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=1))
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path, **defaults) -> "PaperAccount":
        p = Path(path)
        if not p.exists():
            cash = defaults.get("start_cash", 10_000.0)
            return cls(cash=cash, **defaults)
        d = json.loads(p.read_text())
        d["trades"] = [Trade(**t) for t in d.get("trades", [])]
        d["equity_curve"] = [tuple(x) for x in d.get("equity_curve", [])]
        return cls(**d)


def replay(rows: list[dict], threshold: float = 0.1, fee: float = 0.001, start_cash: float = 10_000.0) -> PaperAccount:
    """Rigioca le decisioni sullo storico del backtest.

    `rows`: dict con time, price (close all'origine), prob_up, ordinati nel tempo,
    più un'ultima riga con prob_up=None per chiudere la valutazione.
    """
    acc = PaperAccount(start_cash=start_cash, cash=start_cash, threshold=threshold, fee=fee)
    for r in rows:
        if r.get("prob_up") is None:
            acc.mark(r["time"], r["price"])
        else:
            acc.decide(r["time"], r["price"], r["prob_up"])
    return acc

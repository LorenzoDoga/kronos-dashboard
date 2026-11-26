"""Paper trading: conto simulato con soldi finti, regole fisse e commissioni.

La posizione è un numero reale: 1 = tutto long, -1 = tutto short, 0 = fermo,
0.6 = 60% del capitale long (usato dalle strategie a volatilità target).
A ogni decisione il conto viene ribilanciato al nuovo peso e paga
`fee` sulla sola variazione di esposizione (|nuovo peso - vecchio| × capitale).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Trade:
    time: str
    action: str        # es. "long 1.00", "short 1.00", "flat", "long 0.63"
    price: float
    prob_up: float     # informazione che ha guidato la decisione (P(rialzo) o altro)
    fee_paid: float


def describe(pos: float) -> str:
    if abs(pos) < 1e-9:
        return "flat"
    return f"{'long' if pos > 0 else 'short'} {abs(pos):.2f}"


def target_direction(prob_up: float, threshold: float = 0.1) -> float:
    """Long se P(rialzo) >= 0.5+t, short se <= 0.5-t, altrimenti fermo."""
    if prob_up >= 0.5 + threshold:
        return 1.0
    if prob_up <= 0.5 - threshold:
        return -1.0
    return 0.0


def target_voltarget(var24: float, target_vol: float, cap: float = 2.0) -> float:
    """Long con peso = volatilità obiettivo / volatilità prevista (max `cap`)."""
    if var24 <= 0:
        return cap
    return float(min(cap, target_vol / var24 ** 0.5))


@dataclass
class PaperAccount:
    start_cash: float = 10_000.0
    threshold: float = 0.1
    fee: float = 0.001
    cash: float = 10_000.0      # capitale all'ultimo ribilanciamento (al netto delle commissioni)
    position: float = 0.0
    entry_price: float = 0.0    # prezzo dell'ultimo ribilanciamento
    last_decision: str | None = None
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[tuple[str, float]] = field(default_factory=list)
    decisions: list[tuple[str, float, float]] = field(default_factory=list)  # (time, equity, nuova posizione)

    # --- valutazione --------------------------------------------------
    def equity(self, price: float) -> float:
        if self.position == 0 or self.entry_price == 0:
            return self.cash
        return self.cash * (1 + self.position * (price / self.entry_price - 1))

    def target(self, prob_up: float) -> float:
        return target_direction(prob_up, self.threshold)

    # --- operazioni ---------------------------------------------------
    def rebalance(self, time: str, price: float, target: float, info: float = float("nan")) -> float:
        """Porta la posizione a `target`. Ritorna la nuova posizione."""
        eq = self.equity(price)
        self.decisions.append((time, eq, float(target)))
        if abs(target - self.position) > 1e-9:
            fee = abs(target - self.position) * eq * self.fee
            self.cash = eq - fee
            self.position = float(target)
            self.entry_price = price
            self.trades.append(Trade(time, describe(target), price, info, fee))
        else:
            # nessuna variazione: congelo il P&L maturato come nuova base
            self.cash, self.entry_price = eq, price
        self.last_decision = time
        self.mark(time, price)
        return self.position

    def decide(self, time: str, price: float, prob_up: float) -> float:
        """Strategia direzionale: rebalance verso long/short/flat in base a P(rialzo)."""
        return self.rebalance(time, price, self.target(prob_up), prob_up)

    def mark(self, time: str, price: float) -> None:
        """Registra l'equity corrente (mark-to-market)."""
        if self.equity_curve and self.equity_curve[-1][0] == time:
            self.equity_curve[-1] = (time, self.equity(price))
        else:
            self.equity_curve.append((time, self.equity(price)))

    # --- statistiche --------------------------------------------------
    def stats(self, price: float) -> dict:
        # un "periodo" = intervallo tra due decisioni (o fino a ora) con posizione != 0
        periods = []
        for (t0, e0, p0), nxt in zip(self.decisions, self.decisions[1:] + [None]):
            if abs(p0) < 1e-9:
                continue
            e1 = nxt[1] if nxt is not None else self.equity(price)
            if nxt is not None:
                periods.append(e1 > e0)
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
            "closed_trades": len(periods),
            "win_rate": sum(periods) / len(periods) if periods else None,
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
            return cls(cash=defaults.get("start_cash", 10_000.0), **defaults)
        d = json.loads(p.read_text())
        d.pop("entry_equity", None)  # campo della versione precedente
        d["trades"] = [Trade(**t) for t in d.get("trades", [])]
        d["equity_curve"] = [tuple(x) for x in d.get("equity_curve", [])]
        d["decisions"] = [tuple(x) for x in d.get("decisions", [])]
        d["position"] = float(d.get("position", 0))
        return cls(**d)


def replay(rows: list[dict], threshold: float = 0.1, fee: float = 0.001, start_cash: float = 10_000.0) -> PaperAccount:
    """Rigioca le decisioni direzionali sullo storico del backtest.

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

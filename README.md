# kronos-dashboard

Previsioni probabilistiche di candele crypto con [Kronos](https://github.com/shiyu-coder/Kronos)
(foundation model open source per serie OHLCV), una **dashboard live** con **paper trading**
e, soprattutto, un **backtest onesto** che misura quanto ci prende davvero rispetto a baseline banali.

![dashboard](docs/screenshot.jpg)

> ⚠️ Progetto di studio. **Non è un consiglio finanziario** e non è uno strumento di trading.

## Cosa fa

- Scarica candele dall'API pubblica di Binance (`data-api.binance.vision`), **senza account né chiavi**.
- Genera **N scenari indipendenti** con Kronos per le prossime candele, invece della sola media,
  e ne ricava mediana, intervallo p10–p90 e probabilità di rialzo.
- Esegue un **backtest walk-forward**: in ogni punto del passato il modello vede solo i dati
  disponibili in quel momento; le finestre di test non si sovrappongono.
- Confronta Kronos con:
  - **naive**: "il prezzo resta uguale" (per l'errore puntuale),
  - **momentum**: "continua come nelle ultime h ore" (per la direzione),
  - **random walk bootstrap**: rendimenti storici ricampionati senza drift (per intervalli e CRPS).

## Installazione

```bash
git clone https://github.com/LorenzoDoga/kronos-dashboard.git && cd kronos-dashboard
./setup.sh
```

Funziona su CPU, CUDA e Apple Silicon (MPS). Kronos-small pesa circa 100 MB e viene scaricato da Hugging Face al primo avvio.

## Uso

### Dashboard live + paper trading

```bash
.venv/bin/python run_server.py --symbol BTCUSDT --port 8000
# apri http://localhost:8000
```

A ogni candela oraria chiusa il server scarica i dati, genera 100 scenari per le prossime 24 ore
e aggiorna la pagina. Il **paper trading** parte con 10.000 $ finti e prende una decisione ogni
24 ore con la stessa regola del backtest. Ogni previsione viene salvata e, passate 24 ore,
confrontata con il prezzo reale (pannello *Verifica live*). Lo stato sta in `state/` e
sopravvive ai riavvii; il server deve restare acceso perché lo storico cresca.

### Backtest

```bash
# backtest: 60 finestre da 24 candele orarie su BTCUSDT, 30 scenari ciascuna
.venv/bin/python -m kronosdash.backtest --symbol BTCUSDT --interval 1h --origins 60 --samples 30

# test unitari (niente rete, niente modello)
.venv/bin/python -m pytest -q
```

```python
from kronosdash.data import fetch_klines
from kronosdash.forecast import forecast

f = forecast(fetch_klines("BTCUSDT", "1h", 512), horizon=24, n_samples=50)
print(f.quantiles())          # p10 / p50 / p90 per ogni ora futura
print(f.prob_up())            # quota di scenari sopra l'ultimo close a +24h
```

## Metriche

| Metrica | Significato | Meglio |
|---|---|---|
| MAPE | errore % della mediana rispetto al prezzo reale | basso, e sotto il naive |
| Direzione | % di volte in cui il segno del movimento è giusto | sopra 50% e sopra il momentum |
| Copertura 80% | % di volte in cui il prezzo reale cade in p10–p90 | vicino a 80% |
| CRPS | accuratezza **e** calibrazione dell'intera distribuzione | basso, e sotto il random walk |

La **strategia simulata** va long se P(rialzo) ≥ 60%, short se ≤ 40%, altrimenti resta flat,
con 0,1% di commissione per lato. Serve solo come controllo di plausibilità, non come sistema.

## Risultati

Backtest su **BTCUSDT 1h**, 60 finestre da 24 ore non sovrapposte
(27/09/2026 → 26/11/2026), Kronos-small, 30 scenari per finestra:

| Orizzonte | Errore Kronos | Naive | Direzione Kronos | Momentum | Copertura 80% Kronos | Random walk | CRPS Kronos | Random walk |
|---|---|---|---|---|---|---|---|---|
| +1h  | 0,45% | **0,39%** | 45,8% | 49,2% | 56,7% | 55,0% | 0,361 | **0,333** |
| +6h  | 1,05% | **0,98%** | 45,0% | 56,7% | 46,7% | **73,3%** | 0,831 | **0,755** |
| +12h | 1,28% | **1,15%** | 38,3% | 60,0% | 46,7% | **75,0%** | 1,025 | **0,909** |
| +24h | 1,85% | **1,48%** | 41,7% | 43,3% | 38,3% | **70,0%** | 1,430 | **1,122** |

Strategia simulata: **−24,8%** (17 trade chiusi, win 47%, 321 $ di commissioni)
contro **−28,3%** del buy & hold.

**Conclusione onesta:** in questo periodo Kronos-small non batte nessuna baseline. La sua
mediana sbaglia più del semplice "il prezzo resta uguale", la direzione è sotto il 50% e gli
intervalli sono troppo stretti: il modello è troppo sicuro di sé. La strategia ha perso un po'
meno del buy & hold solo perché è stata spesso short in un mercato in calo, non perché prevedesse bene.

Limiti: un solo asset, un solo periodo di circa 2 mesi, 60 finestre (l'incertezza statistica
è ampia) e nessuna ottimizzazione di temperatura e top-p. Rilanciare il backtest su altri
periodi e asset è il modo giusto per farsi un'idea, non scegliere il periodo che viene meglio.

## Struttura

```
run_server.py           avvio della dashboard
static/index.html       interfaccia (HTML + canvas, nessuna dipendenza)
kronosdash/server.py    aggiornamento orario, API /api/state
kronosdash/paper.py     conto simulato (usato sia live sia nel backtest)
kronosdash/data.py      download e cache delle candele Binance
kronosdash/forecast.py  scenari multipli con Kronos
kronosdash/metrics.py   CRPS, direzione, copertura, baseline (funzioni pure)
kronosdash/backtest.py  walk-forward + riepilogo
tests/                  test unitari
```

## Crediti

- Kronos: Yu Shi et al., *Kronos: A Foundation Model for the Language of Financial Markets*,
  [github.com/shiyu-coder/Kronos](https://github.com/shiyu-coder/Kronos), licenza MIT.
- Dati: Binance public market data API.
- Codice scritto con [Claude Code](https://claude.com/claude-code).

## Licenza

MIT

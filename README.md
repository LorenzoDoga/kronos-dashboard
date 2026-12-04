# kronos-dashboard

[![tests](https://github.com/LorenzoDoga/kronos-dashboard/actions/workflows/tests.yml/badge.svg)](https://github.com/LorenzoDoga/kronos-dashboard/actions/workflows/tests.yml)

**I foundation model finanziari prevedono davvero le crypto?** Questo progetto mette alla prova
[Kronos](https://github.com/shiyu-coder/Kronos), un modello open source pre-addestrato su oltre
12 miliardi di candele, con un esperimento out-of-sample rigoroso su BTC, ETH e SOL. Include:

- 📄 **Paper accademico** (in inglese): [`paper/paper.pdf`](paper/paper.pdf)
- 📊 **Dashboard live** con previsioni orarie, intervalli calibrati, volatilità e forward test di 5 strategie
- 🔬 **Codice riproducibile**: dati, scenari grezzi, analisi, figure e tabelle del paper si rigenerano con pochi comandi

![dashboard](docs/screenshot.jpg)

> ⚠️ Progetto di ricerca. **Non è un consiglio finanziario** e non è uno strumento di trading.

## Risultati in breve

891 previsioni giornaliere out-of-sample (297 giorni × 3 asset, febbraio → novembre 2026). Tutte le
scelte (configurazione, calibrazione, regole delle strategie, costi) sono state fissate su un periodo di
validazione precedente, **prima** di guardare il test.

| | Risultato |
|---|---|
| **Distribuzione prevista** | Kronos è **significativamente peggiore** di GARCH(1,1) e del random walk a tutti gli orizzonti da 1 a 24h (CRPS 227 vs 151 bp a 24h, Diebold-Mariano p < 0,001) |
| **Calibrazione** | Molto troppo sicuro di sé: l'intervallo all'80% contiene il prezzo reale solo il **44%** delle volte |
| **Direzione** | Giusta il **47,8%** delle volte (IC 95%: 44,5–51,0%), indistinguibile dal caso |
| **Volatilità** | Da solo peggiore di GARCH, ma **aggiunge informazione significativa** a GARCH (test di encompassing, t = 5,9) |
| **Strategie** | Nessuna sopravvive a commissioni, funding e correzione per tentativi multipli (Deflated Sharpe ≤ 0,25) |
| **Scoperta principale** *(esplorativa)* | L'errore viene soprattutto da un **trend inventato**: togliendolo e ricalibrando la scala, Kronos si avvicina a GARCH ed è statisticamente equivalente a 6–12h |
| **Modello più grande** *(Kronos-base, 4× parametri)* | Il prezzo **non migliora**, anzi a 24h peggiora (CRPS 288 vs 227 bp, p < 0,001). La **volatilità migliora molto** (R² Mincer-Zarnowitz da 0,10 a 0,22; encompassing t = 8,9): ricentrato, batte GARCH a 12h (p = 0,006) |

<p>
<img src="docs/fig_crps.png" width="48%" alt="CRPS per orizzonte">
<img src="docs/fig_coverage.png" width="48%" alt="Copertura degli intervalli">
</p>

**Conclusione:** questi modelli vanno usati come strumenti probabilistici e di volatilità, ben
calibrati, non come "previsori di prezzo". Ingrandire il modello migliora la volatilità, non la direzione.

## Strategia v2: backtest walk-forward

Una strategia di volatility targeting che **combina** le previsioni di volatilità di Kronos-base e
GARCH, con pesi ristimati ogni giorno usando solo i dati passati. Le regole sono state
[pre-registrate](docs/preregistrazione_v2.md) e salvate su GitHub **prima** di eseguire il backtest.

| Feb → nov 2026, portafoglio BTC/ETH/SOL, al netto dei costi | v2 | Vol-target GARCH | Buy & hold |
|---|---|---|---|
| Errore sulla volatilità (QLIKE, più basso è meglio) | **0,434** | 0,498 | — |
| Rendimento netto | **−12,6%** | −17,7% | −26,7% |
| Sharpe annualizzato | **−0,32** | −0,54 | −0,71 |

- **Volatilità:** v2 sbaglia in media il 13% in meno di GARCH, ma la differenza **non è
  statisticamente significativa** (Diebold-Mariano p = 0,10) ed è pari alla semplice volatilità
  degli ultimi 7 giorni.
- **Rendimenti:** v2 perde meno di GARCH e del buy & hold, ma solo perché è una strategia sempre long
  in un mercato in calo che riduce l'esposizione nei momenti agitati; la differenza non è significativa
  (p = 0,47) e il Deflated Sharpe su 19 tentativi è 0,12.
- **Pesi:** all'inizio la combinazione si affida soprattutto a Kronos, poi sposta il peso verso GARCH.

![walk-forward](docs/fig_walkforward.png)

**Verdetto onesto:** l'idea è sensata ma non dimostrata. v2 gira ora nel forward test live insieme
alle altre strategie: è lì che si vedrà se regge su dati che nessuno ha ancora visto.

```bash
python -m kronosdash.walkforward      # rigenera il backtest in pochi secondi
```

## Replica su 5 criptovalute nuove

Stesse regole e stesso periodo, applicati senza modifiche a XRP, BNB, DOGE, ADA e AVAX, monete mai
analizzate prima. Le regole e le ipotesi sono state [pre-registrate](docs/preregistrazione_v2_replica.md)
prima di scaricare i dati. 297 giorni di test per moneta, 1.485 previsioni in tutto.

| Feb → nov 2026, portafoglio delle 5 monete, al netto dei costi | v2 | Vol-target GARCH | Vol-target Kronos | Buy & hold |
|---|---|---|---|---|
| Errore sulla volatilità (QLIKE, più basso è meglio) | **0,348** | 0,392 | 0,716 (calibrato) | — |
| Rendimento netto | −36,1% | −37,9% | **−7,5%** | −40,8% |
| Sharpe annualizzato | −0,97 | −1,19 | **−0,22** | −1,12 |

- **Ipotesi primaria confermata.** v2 prevede la volatilità meglio di GARCH: QLIKE più bassa dell'11%,
  Diebold-Mariano **p = 0,003**. Batte anche la volatilità degli ultimi 7 giorni (p = 0,03).
  Su BTC/ETH/SOL lo stesso vantaggio non era significativo; qui, su dati davvero nuovi, lo è.
- **Ipotesi economica non confermata.** Il portafoglio v2 perde il 36%, come GARCH e il buy & hold.
  La differenza da vol-target GARCH non è significativa (p = 0,74), così come quella dal buy & hold
  (p = 0,32). Il Deflated Sharpe su 31 tentativi è 0,03. Prevedere meglio la volatilità non basta a
  guadagnare in un mercato che scende del 40%.
- **Replica del paper.** Le conclusioni principali reggono:
  - Kronos da solo sbaglia più di GARCH e del random walk sulla distribuzione dei prezzi.
    A 24 ore il CRPS è 340 bp contro 170, e l'intervallo all'80% copre solo il 41% dei casi.
  - Sulla direzione a 24 ore indovina il 50,7% (IC 48–53%), cioè il caso.
  - La sua volatilità contiene informazione che GARCH non ha: nel test di encompassing t = 8,1.
- **Da notare con cautela.** Il vol-target Kronos perde molto meno degli altri (−7,5%), soprattutto perché
  la sua previsione calibrata sovrastima la volatilità di circa 3 volte. Così tiene posizioni molto più
  piccole, e in un mercato in calo perde meno. Non era
  un'ipotesi pre-registrata.

```bash
python -m kronosdash.analysis test --tag test_T1_p0.9_n30_base --val-tag val_T1_p0.9_n30_base \
  --symbols XRPUSDT BNBUSDT DOGEUSDT ADAUSDT AVAXUSDT --out replica_base
python -m kronosdash.walkforward --src replica_base --out walkforward_v2_replica
```

## Correzione di GARCH (4 dicembre 2026)

La varianza prevista da GARCH(1,1)-t, il termine di confronto principale, veniva calcolata come media di
simulazioni casuali. Con code t molto pesanti (ν ≈ 2,5–3) quel numero era rumoroso: con gli stessi dati
ETH dava valori tra il 4,2% e il 7,9%. In più, con arch 9, non era ripetibile. Ora si usa la **varianza
analitica**, esatta e identica a ogni esecuzione. È la stessa quantità prevista dalle regole
pre-registrate, solo misurata senza errore.

Tutte le analisi sono state rifatte e **nessuna conclusione cambia**: stessi segni, stessi test
significativi e non significativi. GARCH esatto è un po' più distorto verso l'alto (QLIKE 0,498 contro
0,465–0,475), perché la media simulata, per caso, lo sottostimava. I risultati di prima restano in
`results/analysis/_prima_della_correzione_garch/`. Nel forward test live la correzione vale dalle
decisioni del 4 dicembre 2026.

## Installazione

```bash
git clone https://github.com/LorenzoDoga/kronos-dashboard.git && cd kronos-dashboard
./setup.sh
```

Funziona su CPU, CUDA e Apple Silicon (MPS). Al primo avvio scarica da Hugging Face Kronos-base (circa 400 MB),
il modello Kronos più grande pubblicato. Per un computer meno potente: `run_server.py --size small`.
Dati da API pubbliche Binance: **nessun account né chiave API**.

## Uso

### Dashboard live

```bash
.venv/bin/python run_server.py            # poi apri http://localhost:8000
```

A ogni candela oraria chiusa genera 100 scenari con Kronos-base per BTC, ETH e SOL e mostra:
- previsione a 24h con intervalli **calibrati** (e grezzi tratteggiati, per confronto);
- volatilità prevista: Kronos (grezzo, calibrato, ricentrato) contro GARCH, EWMA e storica;
- **forward test live** di 5 strategie (inclusa v2) con 10.000 $ finti ciascuna, con lo stesso protocollo del paper
  (decisione ogni giorno alle 23:00 UTC);
- verifica delle previsioni passate contro i prezzi reali;
- riepilogo dei risultati della ricerca.

Lo stato è salvato in `state/` e sopravvive ai riavvii.

**Decisioni saltate.** Se il Mac è spento o in stop alle 23:00 UTC, la decisione del giorno salta.
Al primo ciclo con la connessione la dashboard la recupera **da sola** (fino a 14 giorni) e ricostruisce
le ore mancanti. A mano si può fare con `python -m kronosdash.recover --time "AAAA-MM-GG 23:00:00"`. Lo script dà al
modello solo le candele fino a quell'ora, usa un seme fisso e ricostruisce la curva del capitale ora per
ora con i prezzi reali. È consentito **un solo tentativo** per decisione: viene registrato in
`state/recovered.jsonl` prima di far girare il modello, così il bilancio si può fare con e senza i
giorni recuperati. Recuperate finora: 1° dicembre 2026.

### Riprodurre il paper

```bash
# 1. scenari Kronos: validazione (3 configurazioni) e test (configurazione scelta)
python -m kronosdash.experiment --split val  --T 1.0 --top-p 0.9
python -m kronosdash.experiment --split val  --T 1.0 --top-p 1.0
python -m kronosdash.experiment --split val  --T 1.3 --top-p 1.0
python -m kronosdash.analysis select                       # sceglie la configurazione
python -m kronosdash.experiment --split test --T 1.0 --top-p 0.9
# confronto di dimensione: stesso protocollo con Kronos-base
python -m kronosdash.experiment --split val  --model base
python -m kronosdash.experiment --split test --model base

# 2. analisi, figure e PDF
for m in "" _base; do
  python -m kronosdash.analysis test --tag test_T1_p0.9_n30$m --val-tag val_T1_p0.9_n30$m
  python -m kronosdash.exploratory   --tag test_T1_p0.9_n30$m --val-tag val_T1_p0.9_n30$m
done
python paper/build.py --tag test_T1_p0.9_n30 --base-tag test_T1_p0.9_n30_base
cd paper && tectonic paper.tex
```

Il calcolo degli scenari richiede circa 2 ore per Kronos-small e 9 ore per Kronos-base su un Mac con chip Apple. Gli scenari grezzi usati nel
paper sono già in `results/raw/`, quindi il passo 2 si può rieseguire in pochi secondi.

```bash
python -m pytest -q        # test unitari (niente rete, niente modello)
```

## Metodo

- **Protocollo:** origini alle 23:00 UTC, contesto di 512 ore, previsione delle 24 candele del giorno dopo.
  Validazione da ottobre 2025 a gennaio 2026; test da febbraio a novembre 2026, senza sovrapposizioni.
- **Baseline:** GARCH(1,1) con distribuzione t ristimato ogni giorno; random walk bootstrap; "prezzo invariato"; momentum.
- **Metriche:** CRPS "fair" (Ferro 2014), copertura degli intervalli, PIT, test di Diebold-Mariano con
  varianza Newey-West, intervalli di Wilson.
- **Volatilità:** QLIKE, regressioni di Mincer-Zarnowitz, test di encompassing contro GARCH.
- **Strategie:** commissioni (5 bp), slippage (1 bp) e **funding reale** dei perpetual Binance;
  Deflated Sharpe Ratio (Bailey & López de Prado 2014).

## Struttura

```
paper/                   paper LaTeX, tabelle generate, figure, PDF
kronosdash/experiment.py scenari Kronos per validazione e test (con ripresa automatica)
kronosdash/analysis.py   baseline, metriche, test statistici, volatilità, strategie, figure
kronosdash/exploratory.py scomposizione posizione/scala (analisi esplorativa)
kronosdash/walkforward.py backtest walk-forward della strategia v2
kronosdash/server.py     server della dashboard e forward test
kronosdash/recover.py    recupero di una decisione giornaliera saltata (un solo tentativo)
kronosdash/paper.py      conto di paper trading (posizioni frazionarie, commissioni)
kronosdash/forecast.py   scenari multipli con Kronos
kronosdash/data.py       download e cache delle candele Binance
kronosdash/backtest.py   primo backtest esplorativo (2 mesi, solo BTC)
static/index.html        interfaccia (HTML + canvas, nessuna dipendenza esterna)
results/                 scenari grezzi, risultati e riepiloghi JSON
tests/                   test unitari (eseguiti in CI a ogni push)
```

## Crediti

- Kronos: Yu Shi et al., *Kronos: A Foundation Model for the Language of Financial Markets*,
  [arXiv:2508.02739](https://arxiv.org/abs/2508.02739), licenza MIT.
- Dati: Binance public market data API.
- Codice scritto con [Claude Code](https://claude.com/claude-code).

## Licenza

MIT

# Pre-registrazione: strategia v2 (vol-target combinato Kronos-base + GARCH)

Scritta e salvata su GitHub **prima** di eseguire il backtest walk-forward. La data del commit
che aggiunge questo file fa da timestamp. Le regole qui sotto non verranno modificate dopo aver
visto i risultati; qualsiasi variante successiva sarà una nuova versione (v3, …), conteggiata
come tentativo aggiuntivo.

## Motivazione

Il paper mostra che Kronos non prevede la direzione, ma che la sua previsione di volatilità
contiene informazione che GARCH non ha (test di encompassing, t = 8,7 con Kronos-base).
v2 verifica se **combinare** le due previsioni, con pesi stimati solo sul passato, migliora la
previsione di volatilità e una semplice strategia di volatility targeting.

## Regole

Per ogni asset (BTC, ETH, SOL) e ogni giorno *t* (decisione alla chiusura della candela delle 23:00 UTC):

1. **Previsioni di base.** `vK` = varianza del log-rendimento a 24h dei 30 scenari grezzi di
   Kronos-base (T = 1, top-p = 0,9); `vG` = varianza a 24h di GARCH(1,1)-t stimato sulle ultime 1000 ore.
2. **Combinazione.** Regressione OLS, unica per i tre asset:
   `log RV = a + b·log vG + c·log vK + errore`,
   stimata su **tutte le osservazioni con esito già noto al giorno t** (finestra espansiva):
   le origini di validazione (ott 2025 – gen 2026, una ogni 2 giorni) e le origini di test
   precedenti a *t*. Previsione: `v2 = exp(a + b·log vG + c·log vK + s²/2)`, con `s²` varianza
   dei residui.
3. **Posizione.** Solo long, peso `min(2, σ* / √v2)`, con `σ*` = volatilità giornaliera obiettivo
   già fissata in validazione nel paper (mediana della volatilità realizzata in validazione).
4. **Costi.** Come nel paper: commissione 5 bp + slippage 1 bp per lato su ogni variazione di
   posizione, funding reale dei perpetual Binance.

Nessun altro parametro. Nessuna componente direzionale.

## Periodo e confronti

- Walk-forward sulle 297 origini di test per asset (1 feb – 24 nov 2026); ogni giorno usa solo dati precedenti.
- **Ipotesi primaria (previsione):** la QLIKE di `v2` è minore di quella di GARCH
  (test di Diebold-Mariano con varianza Newey-West).
- **Ipotesi secondaria (economica):** lo Sharpe di v2 supera quello del vol-target GARCH e del buy & hold,
  con Deflated Sharpe calcolato su **19 tentativi** (le 18 strategie×asset del paper + v2).
- Il risultato verrà riportato qualunque esso sia.

## Limiti dichiarati in anticipo

- Il periodo di test è già stato analizzato nel paper: la scelta *di cosa provare* è influenzata da
  quei risultati. Il walk-forward rende pulita la stima dei parametri, non la scelta dell'idea.
  La prova definitiva è il **forward test live** che parte dopo questo backtest.
- Nella dashboard live `vK` usa 100 scenari invece di 30 (stima meno rumorosa, stessa grandezza).

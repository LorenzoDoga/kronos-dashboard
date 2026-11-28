# Pre-registrazione: replica di v2 su criptovalute nuove

Scritta e salvata su GitHub **prima** di scaricare i dati delle nuove monete. La data del commit fa da
timestamp. Le regole della strategia v2 sono quelle di [preregistrazione_v2.md](preregistrazione_v2.md)
e **non vengono modificate**: questa è una replica, non una nuova versione.

## Perché

Il backtest walk-forward di v2 su BTC, ETH e SOL è pulito nella stima dei parametri, ma quel periodo era
già stato analizzato. Applicare le stesse regole, senza cambiarle, ad asset mai analizzati e nello stesso
periodo successivo all'uscita di Kronos dà un test davvero fuori campione, sia per il modello sia per chi
ha progettato la strategia.

## Dati

- **Asset:** XRPUSDT, BNBUSDT, DOGEUSDT, ADAUSDT, AVAXUSDT (scelti prima di guardarne i dati, tra le
  criptovalute più liquide su Binance escluse quelle già usate). Un asset senza dati completi viene
  escluso e lo si dichiara; non viene sostituito.
- **Periodo e protocollo:** identici al paper. Candele orarie Binance nella stessa finestra dei dati
  originali (fino al 26 novembre 2026). Validazione dal 22 ottobre 2025 al 31 gennaio 2026, un'origine
  ogni 2 giorni; test dal 1° febbraio 2026 alla fine dei dati, un'origine al giorno. Origini alle
  23:00 UTC, contesto di 512 ore, orizzonte di 24 ore.
- **Modello:** Kronos-base, T = 1, top-p = 0,9, 30 scenari per origine.

## Regole (invariate rispetto a v2)

- Regressione `log RV = a + b·log vG + c·log vK`, unica per i 5 nuovi asset, finestra espansiva:
  origini di validazione dei 5 asset più origini di test con esito già noto.
- Posizione solo long `min(2, σ*/√v2)`. `σ*` si calcola **con la stessa procedura** del paper:
  mediana della volatilità giornaliera realizzata nella validazione, qui dei 5 nuovi asset.
- Costi: 5 bp di commissione + 1 bp di slippage per lato, funding reale dei perpetual Binance.

## Ipotesi e criteri (fissati ora)

1. **Primaria (previsione):** la QLIKE di v2 è minore di quella di GARCH(1,1)-t (Diebold-Mariano
   con varianza Newey-West, sulla perdita media giornaliera dei 5 asset). Conferma se p < 0,05.
2. **Secondaria (economica):** lo Sharpe del portafoglio equipesato v2 supera quello del vol-target
   GARCH e del buy & hold; differenza testata con t-test Newey-West; Deflated Sharpe sui tentativi
   (strategie × asset della replica più v2).
3. **Replica del paper:** si ricalcolano anche CRPS, copertura e direzione di Kronos-base contro
   GARCH e random walk, per verificare se le conclusioni principali valgono su altri asset.

Tutti i risultati vengono riportati qualunque essi siano, insieme a quelli originali.

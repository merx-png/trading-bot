# Trading bot (paper)

Bot di trading automatico con agente LLM open-weight. Gira gratis su GitHub Actions, non sul tuo computer.
**Questa versione opera solo su un conto paper (simulato) di Alpaca, con prezzi reali.** Il codice rifiuta di
partire su un conto reale.

Dashboard: **https://merx-png.github.io/trading-bot/** (attiva dopo il passo 4 della messa in funzione).

> Non è una consulenza finanziaria. La maggior parte dei sistemi automatici perde soldi. Prima di pensare al
> denaro vero servono mesi di risultati in paper (vedi "Quando passare al reale").

## Come funziona

```
dati reali ──> strategie testate ──> agente LLM ──> risk manager ──> ordini paper ──> diario + dashboard
(Alpaca, EIA,   (backtest e           (approva o      (limiti fissi,
 CFTC COT)       verifica fuori        scarta,         ha l'ultima
                 campione)             spiega)         parola)
```

| Blocco | File | Cosa fa |
|---|---|---|
| Dati | `bot/data.py` | Prezzi giornalieri e da 15 minuti (Alpaca, feed IEX gratuito), scorte settimanali USA di greggio (EIA), posizioni dei fondi sul WTI (CFTC COT) |
| Strategie | `bot/strategies.py` | 3 strategie da 1-5 giorni, 2 di settimane, 1 in giornata. Solo acquisti (long) |
| Backtest | `bot/backtest.py` | Simula con costi, conta lo stop se nella stessa barra si toccano stop e obiettivo, verifica sull'ultimo 30% dei dati |
| Agente | `bot/agent.py` | Qwen3-4B (licenza Apache-2.0) su CPU con llama.cpp. Approva o scarta i segnali e scrive il perché. Non calcola prezzi e non può inventare operazioni |
| Rischio | `bot/risk.py` | 1% di rischio per operazione, max 5 posizioni, max 20% del conto per posizione, stop a -3% in un giorno |
| Esecuzione | `bot/broker.py` | Ordini con stop e obiettivo già inseriti sul broker. Per le crypto lo stop lo controlla il bot |
| Regia | `bot/main.py` | Sceglie la routine in base all'orario di Wall Street |

### Da dove viene la "competenza" dell'agente

Il modello non viene addestrato (fine-tuning). Con 4 miliardi di parametri, un addestramento su dati di
mercato non dà vantaggi dimostrati e tende a imparare il rumore invece delle regolarità. La competenza sta
in tre posti: strategie note e verificate sui dati, regole di rischio fisse, e un agente che fa da secondo
parere, scarta i segnali in contrasto con il contesto (mercato, scorte di petrolio, posizioni dei fondi) e
spiega ogni scelta nel diario. Se in futuro i dati del diario mostrano dove l'agente sbaglia, si potrà
istruirlo meglio partendo da quegli errori.

### Strategie

| Nome in dashboard | Nome nel codice | Orizzonte | Idea |
|---|---|---|---|
| Rottura dei massimi | `trend_breakout` | 1-5 giorni | Il prezzo supera il massimo degli ultimi 20 giorni dentro un trend rialzista (sopra la media a 100 giorni) |
| Rimbalzo (RSI 2) | `rsi2_reversion` | 1-5 giorni | Forte ribasso di breve dentro un trend rialzista di lungo: si compra il rimbalzo |
| Scorte petrolio EIA | `eia_inventory` | 1-5 giorni | Le scorte USA di greggio calano più del solito: rialzo atteso su USO e XLE |
| Trend di settimane | `trend_weekly` | 1-12 settimane | Il prezzo supera il massimo di 55 giorni con la media a 50 sopra quella a 200. Si esce quando scende sotto il minimo degli ultimi 20 giorni |
| Rotazione sui più forti | `momentum_rotation` | 1-16 settimane | Ogni venerdì tiene i 3 mercati con il rendimento migliore degli ultimi 6 mesi, se sopra la media a 200. Solo azioni/ETF; le crypto entrano solo nella classifica |
| Rottura dell'apertura | `orb_intraday` | in giornata | Il prezzo supera il range dei primi 30 minuti, sopra il prezzo medio del giorno. Chiusa sempre prima della fine della seduta |

Ogni domenica il backtest rivaluta le strategie. Una strategia opera solo se, sui dati che il test non ha
usato per scegliere i mercati ("fuori campione"), ha almeno 15 operazioni, profit factor ≥ 1,1 (guadagni
totali ÷ perdite totali: sopra 1 vuol dire in utile) e guadagno medio positivo. I mercati con risultato
negativo vengono esclusi. Dopo 4-8 settimane, la classifica in dashboard mostra quale mercato rende meglio a
parità di rischio: lì decidi tu su cosa concentrarti.

### Il tuo esempio del petrolio (serbatoi e ombre)

La stima delle scorte dalle ombre dei serbatoi a tetto flottante serve ad anticipare il dato ufficiale che
l'EIA pubblica ogni mercoledì. Il bot oggi usa direttamente quel dato ufficiale (strategia "Scorte petrolio
EIA"), gratis. Le immagini satellitari gratuite (Sentinel-2, 10 metri per pixel) sono troppo grossolane per
misurare le ombre dei tetti: servono immagini sotto il metro, vendute da fornitori commerciali, che vendono
anche le stime già pronte, a prezzi da clienti istituzionali. Ha senso aggiungerle solo se la strategia sulle
scorte EIA si dimostra redditizia in paper: a quel punto il dato satellitare darebbe un anticipo di qualche
giorno sullo stesso segnale.

### Giornata tipo (ora di New York)

| Quando | Routine | Cosa succede |
|---|---|---|
| 09:35 circa | `open` | Segnali da 1-5 giorni, revisione dell'agente, ingressi, scelta dei mercati intraday del giorno |
| ogni 15 min | `check` | Limite di perdita, stop crypto, ingressi intraday fino alle 12:00, registra le uscite da stop/obiettivo. Dalle 15:15 chiude l'intraday rimasto aperto |
| 15:30 circa | `close` | Chiude l'intraday, uscite a tempo o a segnale, revisione serale dell'agente, salva il valore del conto |
| borsa chiusa | `offhours` | Ogni 15 minuti, anche nel weekend: stop sulle crypto |

L'LLM gira solo in `open` e `close` (1-3 minuti su CPU), così il resto è veloce.

## Messa in funzione (una volta sola)

Il bot parte appena il codice è nella repo. Finché non completi il passo 3, ogni esecuzione in **Actions**
finisce con un avviso "Secret mancante" e non fa nulla: è normale.

1. **Conto paper Alpaca.**
   - Crea un account su [alpaca.markets](https://alpaca.markets) e accedi alla dashboard.
   - In alto a sinistra apri il selettore del conto e scegli **Paper Trading**. Controlla che il saldo sia
     100.000 $ (è il valore di partenza usato dalla dashboard: se è diverso, cambia `starting_equity` in
     `config.yaml`).
   - Nel riquadro **API Keys** premi **Generate New Keys**.
   - Copia subito i due valori: il primo (**Key** o **API Key ID**) e il secondo (**Secret** o **Secret Key**).
     Il secondo si vede una sola volta.
2. **Chiave EIA (gratuita, facoltativa).** Registrati su [eia.gov/opendata](https://www.eia.gov/opendata/):
   la chiave arriva per email. Senza chiave la strategia sulle scorte di petrolio resta spenta, il resto funziona.
3. **Secrets su GitHub.** Nella repo: **Settings → Secrets and variables → Actions → New repository secret**.
   Creane uno alla volta:

   | Nome (esatto) | Valore |
   |---|---|
   | `ALPACA_API_KEY` | il primo valore di Alpaca (Key / API Key ID) |
   | `ALPACA_SECRET_KEY` | il secondo valore di Alpaca (Secret / Secret Key) |
   | `EIA_API_KEY` | la chiave EIA (se ce l'hai) |

   Le chiavi non compaiono mai nel codice né nei log, anche se la repo è pubblica.
4. **Dashboard.** **Settings → Pages → Build and deployment**: Source **Deploy from a branch**, Branch **main**,
   cartella **/docs** → **Save**. Dopo un paio di minuti è online su
   https://merx-png.github.io/trading-bot/
5. **Primo backtest.** **Actions → Validazione strategie (backtest) → Run workflow → Run workflow.** Dura
   pochi minuti. Da adesso il bot gira da solo ogni 15 minuti; le prime operazioni arrivano all'apertura di
   Wall Street (15:30 ora italiana, salvo le settimane di cambio dell'ora).
6. **Controlla che funzioni.**
   - In **Actions**, ogni esecuzione deve avere la spunta verde.
   - Sulla dashboard, accanto al titolo, deve comparire **Bot attivo** e l'ora dell'ultimo aggiornamento.
   - Se un'esecuzione è rossa: aprila, apri il passo **Esegui il bot** (o quello rosso) e leggi le ultime righe.

### Problemi tipici

| Cosa vedi | Causa probabile | Cosa fare |
|---|---|---|
| Avviso `Secret ALPACA_API_KEY mancante o vuoto` | Secret non creato o con nome diverso | Ricontrolla i nomi del passo 3, lettera per lettera |
| `unauthorized` / `forbidden` da Alpaca | Chiavi copiate male o di un conto reale (il bot usa solo conti paper) | Rigenera le chiavi in modalità **Paper Trading** e aggiorna i due Secrets |
| Passo **Salva stato** rosso con `403` | Il bot non ha il permesso di scrivere nella repo | **Settings → Actions → General → Workflow permissions → Read and write permissions → Save** |
| Dashboard non trovata (404) | Pages non attivo | Ripeti il passo 4 e aspetta qualche minuto |
| Dashboard: "Nessun aggiornamento da X ore" | Esecuzioni ferme o in errore | Guarda **Actions**. GitHub sospende i job programmati dopo 60 giorni senza attività nella repo: in quel caso premi **Enable workflow** |

## Fermare il bot (kill switch)

Due modi equivalenti. Entrambi fanno chiudere tutte le posizioni e bloccano nuove operazioni,
**alla prossima esecuzione**, cioè entro circa 15 minuti. Le azioni si vendono solo a borsa aperta: a borsa
chiusa vengono chiuse subito le crypto, le azioni all'apertura successiva.

- **Variabile:** **Settings → Secrets and variables → Actions →** scheda **Variables → New repository variable**,
  nome `BOT_DISABLED`, valore `true`. Per riattivarlo: cancellala o metti `false`.
- **File:** **Code → Add file → Create new file**, nome `KILL_SWITCH`, lascia vuoto, **Commit changes**.
  Per riattivarlo: cancella il file.

Per farlo agire subito: dopo averlo attivato, **Actions → Trading (paper) → Run workflow**, lascia **auto**
nella tendina e premi il pulsante verde **Run workflow**.

Per spegnere il bot del tutto: prima attiva il kill switch e lancia un'esecuzione, poi
**Actions → Trading (paper) → ⋯ → Disable workflow**. Spegnere senza kill switch lascia aperte le
posizioni, e le crypto restano senza stop.

## Modificare le regole

Tutto in `config.yaml`: rischio, mercati, parametri delle strategie, soglie del backtest, modello LLM.
Dopo ogni modifica i test girano da soli (**Actions → Test**): se diventano rossi, la modifica ha rotto qualcosa.

## Limiti da conoscere

- Alpaca copre azioni/ETF USA e crypto: il petrolio si tratta tramite ETF (USO, XLE), non con i futures.
- Per le azioni stop e obiettivo stanno sul broker. Per le crypto li controlla il bot ogni 15 minuti: con
  movimenti molto rapidi la perdita può superare l'1% previsto.
- Se sul conto compare una posizione che il bot non conosce (es. aperta a mano), il bot la chiude per
  sicurezza. Non operare a mano su questo conto paper.
- Le operazioni di settimane hanno pochi casi nella storia (circa 20 in 3 anni per strategia): i loro risultati
  passati sono indicativi, non affidabili.
- GitHub Actions può avviare i job con qualche minuto di ritardo. Per questo l'intraday lavora su barre da
  15 minuti e viene chiuso dalle 15:15. Se un ritardo fa saltare tutti i controlli del pomeriggio, la
  posizione intraday viene chiusa all'apertura del giorno dopo e il diario lo segnala.
- Se l'LLM non si carica, il bot non si ferma: decidono strategie e risk manager da soli
  (`fallback: approve_all` in `config.yaml`; con `skip_all` invece non apre nulla). La dashboard lo segnala.
- La repo è pubblica: codice, diario e risultati sono visibili a chiunque. Le chiavi no.
- Il bot salva diario e dashboard nella repo: in **Code** vedrai molti commit "bot: …". È il suo modo di
  ricordare cosa ha fatto tra un'esecuzione e l'altra.
- Il paper trading non simula del tutto slippage (differenza tra prezzo atteso ed eseguito) e liquidità reali: i risultati veri saranno peggiori.
- Un LLM da 4 miliardi di parametri non "prevede" il mercato. Qui fa da filtro e spiega le scelte;
  il vantaggio, se c'è, viene da dati, statistica e controllo del rischio.

## Quando passare al reale (proposta)

Non prima di tutte queste condizioni, verificate sulla dashboard:
- almeno 3 mesi e 100 operazioni chiuse in paper;
- profit factor ≥ 1,2 e calo massimo entro il 10%;
- risultati in paper coerenti con il backtest;
- nessun errore non gestito nel diario nell'ultimo mese.

Il passaggio richiede una modifica esplicita al codice (oggi bloccato) e un conto reale aperto da te.

## Prossime fasi

- **Immagini satellitari dei serbatoi**: vedi "Il tuo esempio del petrolio". Nuova fonte in `bot/data.py`
  e nuova strategia, solo se la strategia sulle scorte EIA funziona.
- Più mercati (futures, Europa) con un broker diverso, se i risultati lo giustificano.

## Simulazione storica

`sim/simulate.py` fa girare le regole del bot mese per mese sugli ultimi 3 anni di prezzi reali (Yahoo Finance),
con un conto valutato ogni giorno a prezzi di mercato. Gira su GitHub (**Actions → Simulazione storica**) e
salva i risultati in `sim/results/` (`variants.json` confronta più impostazioni di rischio).

## Per chi sviluppa (facoltativo)

Test senza rete e senza chiavi: `pip install -r requirements.txt && python -m pytest -q tests`.

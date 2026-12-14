# Risultati

[English](../en/RESULTS.md) · **Italiano**

## LightPFN 2.0

La valutazione locale di LightPFN 2.0 usa il primo split ufficiale di ogni task di TabArena (51 task)
e il sottoinsieme `core2k lite` di BeyondArena (142 task). I modelli usano le impostazioni GPU
predefinite del pacchetto.
[Articolo e protocollo di valutazione](../../paper/LightPFN2_paper.pdf)

### Run ufficiali di TabArena e BeyondArena

I maintainer di TabArena hanno rieseguito LightPFN 2 (2.0.0) con la pipeline ufficiale su tutti gli 816 split di
TabArena-v0.1 e tutti i 2.000 split di BeyondArena `core2k`: **1.619 Elo, 21° su 117** su TabArena e **1.214 Elo,
16° su 50** su BeyondArena ([autogluon/tabarena#779](https://github.com/autogluon/tabarena/pull/779)). Diversi
default di inferenza sono stati scelti o verificati sulle suite Lite qui sotto: otto membri, il regressore senza
boosting dei residui, il contesto GPU di base di 200.000 righe e il budget adattivo oltre quella dimensione, e la
selezione a 500 feature. I pesi della rete sono stati scelti solo sui dati di sviluppo.

### TabArena-Lite

Abbiamo eseguito LightPFN 2 su una RTX PRO 6000 e combinato i risultati con quelli già disponibili nello
snapshot di TabArena-Lite per gli stessi split (dicembre 2026). LightPFN 2 è **20º su 115** configurazioni di
singoli metodi per Elo. Il confronto esclude i sistemi che combinano più metodi. Abbiamo misurato LightPFN con
una cache di compilazione dei kernel già popolata. Per i concorrenti valgono l'hardware e le condizioni delle
misure originali. I benchmark Lite sono stati usati per scegliere le impostazioni di inferenza.

| Task | Elo (intervallo bootstrap al 95%) |
|---|---:|
| Tutti i task | 1.613 (+78 / -77) |
| Classificazione | 1.629 (+95 / -102) |
| Regressione | 1.724 (+174 / -148) |

Su tutti i task, il benchmark riporta per LightPFN 2 **0,54 s ogni 1.000 righe di addestramento** e **0,06 s
ogni 1.000 righe di test**. La procedura di addestramento del benchmark include bagging e refit. Nessuna voce
con Elo superiore ha un tempo di addestramento, di predizione o totale più breve: LightPFN 2 è sui fronti di
Pareto tra Elo e tempi di addestramento, predizione e totale, sia complessivamente sia nelle viste di
classificazione e regressione.

Nella stessa classifica Lite, LightPFN 2.0 guadagna **200 punti Elo** rispetto a LightPFN 1.5 (1.413). Con tuning ed ensemble, CatBoost
ottiene 1.383, LightGBM 1.385 e XGBoost 1.348. CatBoost con le impostazioni predefinite ottiene 1.338.
CatBoost con tuning ed ensemble riporta 2.839 s di addestramento ogni 1.000 righe di addestramento, incluso il tuning su CPU.

Causilo 1.5, Kumo Tabular e LimiX-2 guidano il confronto su tutti i task, con punteggi Elo da 2.058 a 2.143.

### BeyondArena-Lite

Nei 142 task del sottoinsieme `core2k lite` di BeyondArena, LightPFN 2 ottiene **1.228 punti Elo (+32 / -30, intervallo
bootstrap al 95%)** ed è **15º su 49** configurazioni di singoli metodi. Ha il tempo di predizione riportato più
basso del confronto, **0,22 s ogni 1.000 righe di test**.

### Tabelle grandi

Classificazione binaria su dati sintetici con una RTX PRO 6000 (96 GB), 20.000 righe di test e una misura di
fit e predizione per configurazione. Il runner precarica i pesi di LightPFN.

| Tabella di addestramento | Fit e predizione, un estimatore con l'intera tabella in contesto | Fit e predizione, impostazioni predefinite (8 estimatori, contesto adattivo) |
|---|---:|---:|
| 10 milioni di righe × 20 feature | 26 s | 14 s |
| 10 milioni di righe × 500 feature | 13 min (aumento di picco della memoria GPU di 61 GiB) | 3,6 min |

In un confronto separato sulla stessa GPU, abbiamo misurato un fit e la predizione delle probabilità per ogni
configurazione su tabelle binarie sintetiche con 20 feature e 1.000 righe di test. Ogni modello usava un solo
membro dell'ensemble, con i limiti configurabili su righe, contesto e colonne disattivati ove possibile. Per
FirePFN abbiamo usato `feature_selection="none"` e `max_context_rows=None`. Il limite standard era di 20 minuti
per punto dei concorrenti. La serie estesa di FirePFN aveva un limite più lungo.

| Modello | 1M righe: fit e predizione | Tabella più grande completata |
|---|---:|---:|
| **LightPFN 2** | **3,7 s** | 20M righe (**10M in 25 s**) |
| FirePFN | 41 s | 50M righe (10M in 4,7 min) |
| TabICLv2 | 93 s | 2,1M righe |
| Kumo Tabular S | 109 s | 1M righe |
| Kumo Tabular | 365 s | 1M righe |
| Causilo 1.5 | 414 s | 1M righe (memoria esaurita a 2,1M) |
| LimiX-2 | Timeout a 20 min | 524k righe |

Sulla tabella con 1.048.576 righe di addestramento, l'AUC sulle 1.000 righe di test era 0,903 per Kumo Tabular,
0,904 per Causilo 1.5 e 0,895 per LightPFN 2.
A 20M righe LightPFN 2 non sta più in memoria GPU in un solo passaggio e usa un percorso più lento a basso uso di memoria
(706 s). A quella dimensione FirePFN è più veloce (614 s) e completa anche 50M righe (27 min). LightPFN 2 è
stato provato fino a 20M righe.

### Limiti

Le misure sulle tabelle grandi qui sopra usano dati sintetici, con una sola esecuzione per
configurazione. Il curriculum di addestramento arriva a 500 feature. Su tabelle più larghe, la
selezione univariata predefinita può scartare feature utili solo in interazione. I contesti lunghi
usano un ordinamento stratificato che dipende dal seed. Su BeyondArena-Lite, TabPFN-3.5-fast ha
un Elo più alto e tempi dichiarati di addestramento e totali più brevi. L'articolo riporta il
disegno dei test, le misure di scalabilità in regressione e i confronti con l'attenzione densa.

## Storico

### TabArena, classifica ufficiale della 1.5.1

Classifica dell'11 novembre 2026 ([Space di TabArena](https://huggingface.co/spaces/TabArena/leaderboard),
commit dei dati `e0723ee`). I maintainer di TabArena hanno eseguito **lightpfn 1.5.1** su tutti gli 816 split di
TabArena-v0.1 con il protocollo ufficiale (bagging a otto fold con refit, validazione `8x1`) nella
configurazione di default: quattro stimatori in classificazione o due membri in regressione, nessuno spazio di
ricerca, RTX PRO 6000. Hanno segnato il risultato come verificato; nulla è imputato
([PR #719](https://github.com/autogluon/tabarena/pull/719)). Viste con i modelli imputati esclusi:

| Vista (LightPFN 1.5.1) | Dataset | Posizione | Elo (IC 95%) | Train / predict (s per 1.000 righe) | CatBoost default |
|---|---:|---:|---:|---:|---:|
| **Tutti i task, tutti gli split** | 51 | **31° su 99** | **1447 (+53 / -61)** | 0,23 / 0,019 | 43°, 1383 |
| Tutti i task, Lite (primo split) | 51 | 30° su 99 | 1433 (+54 / -58) | 0,24 / 0,019 | 45°, 1358 |
| **Classificazione, tutti gli split** | 38 | **28° su 103** | **1468 (+63 / -62)** | 0,24 / 0,019 | 41°, 1388 |
| Binaria, tutti gli split | 30 | 29° su 103 | 1451 (+67 / -62) | 0,19 / 0,014 | 36°, 1408 |
| Multiclasse, tutti gli split | 8 | 25° su 103 | 1559 (+146 / -98) | 0,37 / 0,024 | 59°, 1326 |
| **Regressione, tutti gli split** | 13 | **47° su 101** | **1431 (+129 / -99)** | 0,16 / 0,024 | 51°, 1410 |
| Tutti i task, dataset piccoli | | 27° su 99 | 1462 (+73 / -60) | 0,29 / 0,024 | 49°, 1323 |
| Tutti i task, dataset medi | | 49° su 99 | 1446 (+116 / -116) | 0,08 / 0,015 | 32°, 1584 |

L'Elo è calcolato tra i metodi di ciascuna vista, quindi i valori non sono confrontabili tra righe diverse. Con i
modelli imputati inclusi (la vista di default della pagina) LightPFN 1.5.1 è 31° su 110 con Elo 1426 (+49 / -55).

Metodi selezionati, tutti i task, tutti gli split. I tempi sono le mediane di TabArena in secondi per 1.000
righe; le voci ottimizzate includono il tempo di ricerca.

| Posizione | Metodo | Elo | IC 95% | Train | Predict |
|---:|---|---:|---:|---:|---:|
| 1 | Kumo-Tabular (default) | 2024 | +159 / -106 | 2,39 | 0,253 |
| 2 | LimiX-2 (default) | 2001 | +141 / -90 | 30,94 | 9,028 |
| 7 | TabPFN-3.5 (default) | 1903 | +104 / -67 | 1,84 | 0,473 |
| 9 | Kumo-Tabular-Small (default) | 1826 | +80 / -58 | 0,80 | 0,092 |
| 20 | TabICLv2 (default) | 1592 | +60 / -54 | 0,75 | 0,139 |
| 23 | TabDPT-1.3 (default) | 1547 | +61 / -42 | 0,57 | 0,176 |
| 26 | RealMLP (tuned + ensembled) | 1506 | +42 / -42 | 2950,72 | 11,975 |
| 30 | TabM (tuned + ensembled) | 1451 | +43 / -37 | 2450,13 | 2,247 |
| **31** | **LightPFN 1.5.1 (default)** | **1447** | **+53 / -61** | **0,23** | **0,019** |
| 33 | LightGBM (tuned + ensembled) | 1434 | +28 / -29 | 417,05 | 2,639 |
| 35 | CatBoost (tuned + ensembled) | 1424 | +31 / -35 | 1346,21 | 0,344 |
| 36 | CatBoost (tuned) | 1412 | +31 / -33 | 1346,21 | 0,038 |
| 43 | CatBoost (default) | 1383 | +42 / -38 | 5,88 | 0,025 |
| 44 | XGBoost (tuned + ensembled) | 1378 | +28 / -31 | 693,49 | 1,689 |
| 68 | XGBoost (default) | 1214 | +33 / -39 | 1,94 | 0,123 |
| 75 | LightGBM (default) | 1189 | +37 / -35 | 1,96 | 0,142 |
| 92 | RandomForest (default) | 1000 | +48 / -59 | 0,43 | 0,054 |

Sui 51 dataset e in classificazione la stima puntuale dell'Elo di LightPFN 1.5.1 è sopra tutti i metodi ad
alberi, anche quelli ottimizzati e in ensemble. Il suo intervallo si sovrappone a quelli delle voci di gradient
boosting ottimizzate e di CatBoost default, quindi rispetto a loro non è una vittoria netta; XGBoost e LightGBM
default sono più di 200 punti sotto, con intervalli separati. In regressione, il primo supporto di LightPFN in
classifica, è sopra CatBoost default (1410) con intervalli sovrapposti e sotto le voci di gradient boosting
ottimizzate (da 1442 a 1522); i modelli fondazionali più grandi sono molto avanti (Kumo-Tabular-Small 2130,
TabICLv2 1712). Come per la 1.1, il punto debole sono i dataset medi (49° su 99, dove
CatBoost default è 32°).

LightPFN 1.5.1 è sul fronte di Pareto tra Elo e tempo di addestramento in tutte le viste della tabella sopra, e
tra Elo e tempo di predizione in tutte tranne i dataset medi: su tutti i task solo KNN si addestra più in fretta
e solo EBM predice più in fretta, entrambi con un Elo molto più basso. In regressione il suo tempo di
addestramento è il più basso di tutte le 101 voci. TabArena ha misurato LightPFN su GPU e i metodi ad alberi su
CPU, quindi l'asse dei tempi confronta le configurazioni come sono state eseguite, non gli algoritmi a parità di
hardware. Sullo stesso hardware i maintainer hanno misurato la 1.5.0 a 0,290 s in train e 0,019 s in predict per
1.000 righe su tutti i task, e la 1.5.1 a 0,235 e 0,019, con lo stesso Elo.

<div align="center">
  <h1>LightPFN 2</h1>

  <p>
    <a href="https://pypi.org/project/LightPFN/"><img alt="PyPI" src="https://img.shields.io/pypi/v/lightpfn?style=for-the-badge&color=black&label=PyPI" /></a>
    <a href="https://pypi.org/project/LightPFN/"><img alt="Download totali da PyPI" src="https://img.shields.io/pepy/dt/lightpfn?style=for-the-badge&label=downloads&labelColor=black&color=brightgreen" /></a>
    <a href="https://huggingface.co/ueuegio/LightPFN"><img alt="Pesi su Hugging Face" src="https://img.shields.io/badge/Pesi-Hugging_Face-black?style=for-the-badge&logo=huggingface&logoColor=white" /></a>
    <a href="https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf"><img alt="Articolo (PDF)" src="https://img.shields.io/badge/Paper-PDF-darkred?style=for-the-badge" /></a>
  </p>

  <img src="https://raw.githubusercontent.com/GioOtto/LightPFN/main/docs/assets/banner.png" width="100%" alt="LightPFN" />

  <p><strong>Modelli fondazionali tabellari per classificazione (27,5 milioni di parametri) e regressione (27,7 milioni).</strong></p>
  <p>Preaddestrati solo su dati sintetici. Estimatori scikit-learn progettati per l'inferenza su GPU.</p>

  <p>
    <a href="https://github.com/GioOtto/LightPFN/blob/main/docs/it/GUIDA.md">Guida all'uso</a> &nbsp;&nbsp;
    <a href="https://github.com/GioOtto/LightPFN/blob/main/docs/it/RISULTATI.md">Risultati</a> &nbsp;&nbsp;
    <a href="https://github.com/GioOtto/LightPFN/blob/main/docs/it/ADDESTRAMENTO.md">Addestramento</a>
  </p>
  <p><a href="https://github.com/GioOtto/LightPFN/blob/main/README.md">English</a> &nbsp; <strong>Italiano</strong></p>
</div>

LightPFN è un transformer preaddestrato su tabelle sintetiche per l'apprendimento in contesto. `fit()` prepara
la tabella di addestramento come contesto. L'estimatore usa il contesto per predire senza aggiornare i pesi.
Il preaddestramento avviene senza distillazione e senza usare pesi o output di altri modelli fondazionali tabellari.

- **Classificazione.** `LightPFNClassifier` supporta nativamente da 2 a 10 classi. Per un numero maggiore di classi,
  `fit()` costruisce gerarchie di classi. Usa `predict()` per le etichette e `predict_proba()` per le probabilità.
- **Regressione.** `LightPFNRegressor` restituisce la media predittiva con `predict()` e i quantili con
  `predict_quantiles()`.

## Installazione

```bash
pip install lightpfn
```

LightPFN richiede Python 3.10 o successivo e PyTorch 2.6 o successivo. Per l'inferenza su GPU, installa una build di PyTorch con supporto CUDA o ROCm per la tua GPU.

Per impostazione predefinita, la prima chiamata a `fit()` carica il checkpoint
dell'estimatore da Hugging Face alla revisione fissata nel pacchetto (`9bada8372358f06ff6db9a4e283f59c6928929ba`) e lo scarica se manca nella cache.

## Esempio rapido

```python
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

from lightpfn import LightPFNClassifier, LightPFNRegressor

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)
clf = LightPFNClassifier().fit(X_train, y_train)
proba = clf.predict_proba(X_test)

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
reg = LightPFNRegressor().fit(X_train, y_train)
mean = reg.predict(X_test)
quantiles = reg.predict_quantiles(X_test)
```

Entrambi gli estimatori accettano array NumPy e DataFrame pandas. Gestiscono direttamente i valori mancanti
nelle feature e le colonne pandas di tipo category, string, object e booleano. Con `fit(cat="auto")` riconoscono
come categoriche anche le colonne numeriche con pochi valori interi distinti. Gli estimatori funzionano con
`Pipeline`, `GridSearchCV`, `clone` e `cross_val_score` di scikit-learn.

## Parametri

| Parametro | Significato |
|---|---|
| `device` | `"auto"` per impostazione predefinita. Seleziona il dispositivo di inferenza. |
| `n_estimators` | Numero di membri dell'ensemble. Il valore predefinito è `8`. |
| `max_context` | `"auto"` adatta la dimensione del contesto. `None` disattiva il sottocampionamento delle righe. Un intero positivo limita le righe di addestramento per membro e, in classificazione, deve essere almeno pari al numero di classi. |
| `random_state` | Seme casuale per rendere riproducibili il campionamento e la costruzione dell'ensemble. |

**Opzioni avanzate.** Sulle tabelle larghe, `max_features=500` seleziona le colonne usando solo i dati di
addestramento. `max_features=None` disattiva la selezione. Nel classificatore `multiclass="decomp"` (predefinito)
integra le predizioni multiclasse native con predizioni binarie, mentre `"native"` usa solo quelle native
entro l'intervallo di classi supportato nativamente. `cache_context` controlla il riuso dei contesti tra le
predizioni. `precision` seleziona la precisione numerica. Le opzioni di caricamento dei pesi controllano
l'origine del checkpoint, la revisione e la cache locale. [Guida all'uso](https://github.com/GioOtto/LightPFN/blob/main/docs/it/GUIDA.md)

## Dispositivi

LightPFN 2.0 è progettato per GPU tramite CUDA o ROCm in PyTorch. Entrambi usano `"cuda"` o `"cuda:<indice>"`. Per
l'inferenza su CPU si usa `"cpu"`. Per impostazione predefinita, `"auto"` cerca prima CUDA o ROCm, poi Vulkan, infine
la CPU. `LIGHTPFN_DEVICE` prevale su `"auto"`. I checkpoint 2.0 richiedono PyTorch. Se la selezione automatica
trova Vulkan per questi checkpoint, ripiega sulla CPU con un avviso. [Compatibilità con Vulkan](https://github.com/GioOtto/LightPFN/blob/main/docs/it/VULKAN.md)

## Risultati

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

<p align="center"><img src="https://raw.githubusercontent.com/GioOtto/LightPFN/main/docs/assets/scaling.png" width="560" alt="Tempo di fit e predizione in funzione delle righe di training per LightPFN 2 e sei altri modelli fondazionali tabellari" /></p>

Figura 1 dell'[articolo](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf). Il pannello (a) mostra il tempo di fit e predizione con un membro per modello
e, per LightPFN 2, anche con otto membri e i limiti su righe e colonne disattivati. Il pannello (b) mostra il tempo
di ogni concorrente diviso per quello di LightPFN 2 con un membro sulla stessa tabella. Le croci segnano il primo
punto non completato mostrato per ciascun concorrente.

## Come funziona

L'encoder della tabella incorpora le celle, le raffina lungo colonne e righe e comprime ogni riga in un
vettore. In ciascuno dei dieci blocchi softmax, 32 token appresi e fino a `K` righe etichettate dell'hub
eseguono l'attenzione sull'intero contesto. Le altre righe di contesto e le righe di test eseguono
l'attenzione sull'hub. Un ordinamento stratificato determinato dal seed bilancia la copertura delle classi o
dei quantili del target, e la finestra dell'hub ruota tra i blocchi. Un blocco centrale di attenzione lineare
riassume il contesto e i token appresi. Ogni riga di test legge il riepilogo indipendentemente. I blocchi
softmax usano attenzione densa sul contesto fino a `K` righe. A `K` fisso, oltre tale soglia il costo delle
interazioni nel contesto cresce linearmente. In un confronto con un solo seed e 5 milioni di parametri, gli
intervalli appaiati al 95% delle differenze tra il modello ibrido e l'attenzione densa includevano zero per
l'AUROC su 55 task di classificazione OpenML-CC18 e per il CRPS su 15 task di regressione a contesto lungo. [Articolo](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf)

## Citazione

```bibtex
@misc{ottoboni2026lightpfn2,
  title  = {{LightPFN} 2: Hub-and-Spoke In-Context Learning for Tables with Millions of Rows},
  author = {Ottoboni, Giorgio},
  year   = {2026},
  url    = {https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf}
}

@techreport{ottoboni2026lightpfn15,
  title  = {{LightPFN} 1.5: Native categoricals, quantile regression, and fast portable inference under 5 million parameters},
  author = {Ottoboni, Giorgio},
  year   = {2026},
  url    = {https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN15_report.pdf}
}
```

## Licenza

Codice e pesi usano la licenza [Apache 2.0](https://github.com/GioOtto/LightPFN/blob/main/LICENSE), con l'avviso di
attribuzione in [NOTICE](https://github.com/GioOtto/LightPFN/blob/main/NOTICE), come per LightPFN 1.x. Le
dipendenze mantengono le proprie licenze
([THIRD_PARTY_LICENSES](https://github.com/GioOtto/LightPFN/blob/main/docs/THIRD_PARTY_LICENSES.md)).
Per mantenere i pesi e il comportamento di inferenza della 1.5.1, installa `lightpfn==1.5.1`.

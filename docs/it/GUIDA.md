# Guida all'uso

[English](../en/GUIDE.md) · **Italiano**

LightPFN offre un classificatore e un regressore a quantili con l'interfaccia di scikit-learn. Entrambi
usano una rete preaddestrata. `fit()` prepara il contesto con i target e la predizione usa quel contesto
senza aggiornare i pesi.

## Installazione e pesi

```bash
pip install lightpfn
```

LightPFN richiede Python 3.10 o successivo e PyTorch 2.6 o successivo. Per l'inferenza su GPU, installa una
build di PyTorch con supporto CUDA o ROCm per la tua GPU.

Il pacchetto pubblicato carica i pesi dal [repository Hugging Face](https://huggingface.co/ueuegio/LightPFN)
alla revisione `9bada8372358f06ff6db9a4e283f59c6928929ba`. Il primo fit carica `config.json` e `model.safetensors` da
`classifier/` o `regressor/`, a seconda dell'estimatore, scaricandoli se necessario. Usa `revision` per
selezionare un'altra revisione. Un `repo_id` personalizzato richiede una `revision` esplicita.
`cache_dir` sceglie la directory della cache e `local_files_only=True` limita il caricamento da
Hugging Face ai file già in cache.

Passa `checkpoint` per una directory safetensors locale, un file safetensors affiancato da
`config.json` o un checkpoint PyTorch compatibile (caricato con `weights_only=True`). Passa `model`
per una rete in memoria. I due argomenti si escludono a vicenda. Se ometti sia `repo_id` sia
`revision`, `LIGHTPFN_WEIGHTS_DIR` può indicare una directory locale con le sottodirectory
`classifier/` e `regressor/`.

## API e valori predefiniti

```text
LightPFNClassifier(
    device="auto", n_estimators=8, max_context="auto", random_state=0,
    cache_context=True, multiclass="decomp", *, max_features=500, model=None,
    checkpoint=None, precision="auto", n_threads=None, chunk_rows=2048,
    chunk_cells="auto", batch_cells="auto", fold=True, seed=None, repo_id=None,
    revision=None, cache_dir=None, local_files_only=False,
)
LightPFNRegressor(
    device="auto", n_estimators=8, max_context="auto", random_state=0,
    cache_context=True, *, max_features=500, model=None, checkpoint=None,
    precision="auto", n_threads=None, query_rows=4096, chunk_cells="auto",
    batch_cells="auto", fold="auto", log_skew=1.0, repo_id=None,
    revision=None, cache_dir=None, local_files_only=False,
)
```

| Parametro | Effetto |
|---|---|
| `n_estimators` | Intero positivo. I membri variano l'ordine delle feature, i codici categorici e altre rappresentazioni dell'input. La classificazione combina le probabilità con una media geometrica normalizzata. La regressione calcola la media dei quantili nelle unità originali del target. |
| `random_state` | Seme per riprodurre il campionamento del contesto e la costruzione dell'ensemble. Nel classificatore `seed` è un alias di compatibilità da passare per nome quando `random_state` vale `0` o `None`. |
| `cache_context` | `True` conserva i contesti codificati per riusarli. `False` rinvia la codifica del contesto a ogni chiamata di predizione. |
| `fold` | Usa una forma equivalente della rete in inferenza per ridurre i passaggi in memoria. Nel regressore, `"auto"` la abilita su CUDA e ROCm. |
| `n_threads` | Se specificato, imposta il numero di thread di PyTorch. |
| `chunk_rows`, `query_rows` | Controllano i blocchi di righe da predire, rispettivamente in classificazione e regressione. |
| `chunk_cells`, `batch_cells` | Definiscono i budget di esecuzione per i blocchi di celle e i gruppi di estimatori. |

## Input e output

Chiama `fit(X, y, cat="auto")` con un array NumPy o un DataFrame pandas e passa le stesse colonne
nello stesso ordine in predizione. Sono ammessi valori mancanti nelle feature. Le colonne DataFrame
di tipo category, string, object e booleano usano un vocabolario definito al fit. Per le colonne categoriche
pandas, il vocabolario contiene i livelli dichiarati, compresi quelli inutilizzati. I valori mancanti e quelli
fuori dal vocabolario sono codificati come NaN. Con l'adattatore categorico, `cat="auto"` riconosce
anche le colonne numeriche i cui valori presenti sono interi con da 2 a 20 livelli distinti.
Passa una maschera booleana per specificare il ruolo di ogni colonna. `cat=None` disattiva il
rilevamento numerico. Con un DataFrame e `cat=None`, il classificatore usa comunque i tipi categorici,
mentre il regressore tratta i codici risultanti come numerici.

### Classificazione

`predict(X)` restituisce le etichette. `predict_proba(X)` restituisce una colonna per classe,
nell'ordine di `classes_`. La testa supporta nativamente da 2 a 10 classi. Da 3 a 10 classi,
`multiclass="decomp"` combina le probabilità native con le probabilità binarie uno contro tutti
e uno contro uno, opportunamente accoppiate. Se il numero di coppie supera il limite, seleziona
le più confuse tramite una stima leave-one-out sui soli dati di addestramento. Su GPU raggruppa i
problemi binari compatibili. Usa `multiclass="native"` per usare solo la testa nativa entro questo
intervallo. Oltre 10 classi, entrambe le impostazioni usano tre gerarchie di classi bilanciate.

### Regressione

`predict(X)` stima la media predittiva integrando la funzione quantile stimata con code costanti.
`predict_quantiles(X, quantiles=None)` restituisce 999 quantili per riga ai livelli da 0,001 a 0,999. Passa
una sequenza unidimensionale di livelli in `[0, 1]` per interpolare questi quantili. I livelli sotto 0,001 e
sopra 0,999 restituiscono l'estremo più vicino. L'ensemble alterna il target originale e quello con segno
invertito. Per target strettamente positivi con asimmetria campionaria corretta almeno pari a `log_skew`
(predefinito `1.0`), usa anche il logaritmo e il suo opposto. `log_skew=None` disattiva le trasformazioni
logaritmiche.
Se provieni da build di sviluppo con boosting sui residui, rimuovi gli argomenti sperimentali
`boost`. La release usa l'ensemble di quantili descritto qui.

## Contesto e memoria

| `max_context` | Righe di addestramento per membro |
|---|---|
| `"auto"` su CUDA o ROCm | Usa tutte le righe fino a 200.000. Oltre quella soglia, il budget dipende dalla larghezza dopo la selezione e dalla memoria totale della GPU. |
| `"auto"` su CPU o per checkpoint compatibili con Vulkan | Limita la classificazione a 20.000 righe e la regressione a 50.000 righe. |
| `None` | Disattiva il sottocampionamento delle righe di contesto. I classificatori ausiliari usano le righe pertinenti al loro sottoproblema. |
| Intero positivo | Imposta un limite esplicito di righe per membro. In classificazione deve essere almeno pari al numero di classi. |

Con meno di 28 GiB di memoria GPU, il budget automatico resta a 200.000 righe. Da 28 GiB consente
25 milioni di celle per membro, che salgono a 50 milioni da 56 GiB. Il budget di celle, diviso per
il numero di colonne rimaste, dà un budget di righe compreso tra 200.000 e 500.000. Con più membri
vale anche il limite dato dal maggiore fra 200.000 e il 75% delle righe fornite, arrotondato per
difetto. Quando sottocampionano, i membri usano campioni complementari stratificati per classe o
per quantile del target.

`max_features=500` applica una selezione univariata sui soli dati di addestramento dopo aver filtrato le
colonne inattive. Una colonna con valori sia finiti sia mancanti resta ammissibile. `max_features=None`
disattiva la selezione. Il regressore mantiene tutte le colonne di input. Il classificatore continua a
filtrare quelle inattive e, su tabelle larghe, può assegnare meno feature ad alcuni membri. Usa
`n_estimators=1, max_context=None, max_features=None` per un solo membro, con sottocampionamento delle righe e
selezione delle colonne disattivati. In classificazione, entro l'intervallo di classi supportato nativamente,
aggiungi `multiclass="native"` per usare solo la testa nativa.

L'implementazione su GPU può condividere tabelle e statistiche già trasferite, elaborare contesti
grandi a blocchi ed eseguire l'attenzione in streaming con buffer intermedi più piccoli. Se una
predizione da contesti in cache esaurisce la memoria su CUDA o ROCm, può riprovare con blocchi di
predizione più piccoli. Con `max_context="auto"`, i percorsi GPU compatibili possono riprovare anche
con meno righe di addestramento, emettendo un avviso quando riducono il contesto. Un limite esplicito
mantiene la dimensione scelta, quindi il fit può fallire se la memoria disponibile non basta.

## Dispositivi e precisione

Usa `device="cuda"` o `"cuda:<indice>"` per CUDA o ROCm, oppure `"cpu"` per l'inferenza su CPU.
La velocità su CPU è fuori dagli obiettivi di prestazione di questi pesi. `device="auto"` usa CUDA
o ROCm quando disponibili, poi cerca Vulkan e infine usa la CPU. Per i checkpoint predefiniti
`hybrid_ha`, se la scelta automatica trova Vulkan, ripiega sulla CPU con un avviso. La selezione
esplicita di Vulkan richiede un checkpoint compatibile. [Compatibilità con Vulkan](VULKAN.md)

`precision="auto"` usa fp16 nei percorsi CUDA/ROCm compatibili per contesti di almeno 2.048 celle
e fp32 negli altri casi. Usa `precision="fp32"` per imporre la precisione piena. La scelta esplicita
di `"fp16"` richiede un dispositivo CUDA/ROCm per il fit. I percorsi ottimizzati per CUDA su NVIDIA
possono usare Triton quando disponibile, con ripiego su PyTorch. Triton compila ogni variante di
kernel al primo utilizzo e la conserva nella sua cache su disco, quindi i primi fit su una macchina o
un container nuovi sono più lenti. `lightpfn.warmup()` (oppure `lightpfn.warmup("cuda:1")`) compila
subito, su tabelle sintetiche, le varianti usate dalle configurazioni predefinite e non modifica gli stati
globali dei generatori casuali; sui dispositivi senza Triton termina subito.

| Variabile d'ambiente | Effetto |
|---|---|
| `LIGHTPFN_DEVICE` | Sostituisce la selezione automatica con il dispositivo indicato. |
| `LIGHTPFN_WEIGHTS_DIR` | Carica le sottodirectory locali degli estimatori quando ometti entrambe le opzioni per l'origine su Hugging Face. |
| `LIGHTPFN_VULKAN_ADAPTER` | Seleziona un adattatore Vulkan per indice o parte del nome. Un indice esplicito nel dispositivo ha la precedenza. |
| `LIGHTPFN_ICL_ANCHORS` | Imposta la dimensione dell'hub in inferenza per i pesi hub-and-spoke. |
| `LIGHTPFN_FUSE_DISABLE` | Elenco separato da virgole di percorsi da disabilitare. `triton` disattiva Triton e `cellbudget` ripristina il budget di base automatico di righe su GPU. |

## Dalla 1.x alla 2.0

Sono cambiati i pesi predefiniti, l'ensemble e la preelaborazione, quindi cambiano le predizioni.
Installa `lightpfn==1.5.1` per mantenere il comportamento precedente. Con il pacchetto 1.5 puoi anche
selezionare esplicitamente i vecchi pesi passando `revision="00a2536cfd76dbac121e63b1da99b580c2be67c3"`
a uno dei due estimatori.

Durante la migrazione, passa gli argomenti per nome. Nella 2.0 i parametri posizionali comuni iniziano
con `device`, `n_estimators`, `max_context`, `random_state` e `cache_context`. Passa `model` e
`checkpoint` per nome. Le firme sopra riportano l'ordine completo.

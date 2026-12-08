# Addestramento

[English](../en/TRAINING.md) · **Italiano**

LightPFN 2 ha un classificatore da 27,5 milioni di parametri e un regressore da 27,7 milioni.
Tutti gli esempi di preaddestramento e fine-tuning sono sintetici. L'addestramento avviene senza
tabelle reali, distillazione, pesi o output di altri modelli fondazionali tabellari. I dataset
reali tenuti da parte servono a valutare e selezionare i checkpoint. [Articolo](../../paper/LightPFN2_paper.pdf)

## Prior sintetici

La classificazione parte da un prior a grafi causali strutturali e da un prior a regole. Dopo S1,
le componenti a grafo aggiungono feature correlate, accorpamento e riassegnazione delle classi e
feature categoriche ad alta cardinalità. La regressione usa tabelle sintetiche generate con il
prior Kumo, integrando il codice Apache-2.0 per il prior di NVIDIA in `structured-data-models`.
Per entrambi i task, i valori mancanti vengono introdotti al caricamento. I due fine-tuning per
tabelle larghe aggiungono tabelle a grafo con da 101 a 500 feature.

## Curriculum di classificazione

| Fase | Inizializzazione | Righe totali per tabella | Feature massime | Passi fino al checkpoint selezionato |
|---|---|---:|---:|---:|
| S1 | Casuale | Da 256 a 2.048 | 100 | 540.000 |
| S2M-B | EMA di S1 | Da 256 a 60.000 | 100 | 70.000 |
| S2L | EMA di S2M-B | Da 256 a 60.000 | 100 | 30.000 |
| FT cls | Media in parti uguali delle EMA di S2M-B e S2L | Da 256 a 60.000 | 500 | 6.000 |

S1 usa task a grafo brevi e task a regole. S2M-B aggiunge task a grafo medi e lunghi, e S2L aumenta
il peso di quelli lunghi. Il fine-tuning su tabelle larghe usa anche task Kumo medi. Il
classificatore finale (`sp6000`) usa una media dei pesi pari al 25% dell'EMA di S2M-B, al 25%
dell'EMA di S2L e al 50% dell'EMA del fine-tuning. EMA indica la media mobile esponenziale dei
pesi del modello.

## Curriculum di regressione

| Fase | Inizializzazione | Righe totali per tabella | Feature massime | Passi fino al checkpoint selezionato |
|---|---|---:|---:|---:|
| S3A | Corpo di S1 con una nuova testa, poi ripartenza da un'EMA precedente di S3A | Da 256 a 2.048 | 100 | 100.000 dalla ripartenza |
| S3M | EMA di S3A dopo la ripartenza | Da 256 a 60.000 | 100 | 75.000 |
| FT reg | EMA di S3M | Da 256 a 60.000 | 500 | 10.000 |

S3A usa task Kumo brevi e S3M combina task Kumo brevi, medi e lunghi. Il regressore finale è l'EMA
del fine-tuning su tabelle larghe (`ft_reg_w`). Righe e larghezze in entrambe le tabelle sono i
limiti dei generatori prima di applicare il budget di celle del trainer.

## Ottimizzazione e codice sorgente

L'addestramento usa Muon per le matrici di pesi compatibili e AdamW per gli altri parametri, con
autocast bfloat16, microbatch limitati per numero di celle e una EMA dei pesi. La classificazione
minimizza l'entropia incrociata e la regressione la pinball loss sui quantili, entrambe sulle righe
di predizione del task sintetico. L'articolo riporta le miscele dei prior, i tassi di apprendimento
e i criteri di selezione dei checkpoint.

Il repository GitHub include il trainer (`lightpfn/train.py`) e i generatori sintetici (`lightpfn/prior/`).
L'articolo documenta il curriculum della 2.0, incluso il prior NVIDIA `structured-data-models`. Per riprodurre
i checkpoint pubblicati servono anche l'adattatore Kumo e le ricette delle singole fasi usati per quelle
esecuzioni. Il wheel e la distribuzione sorgente su PyPI contengono il pacchetto di inferenza.

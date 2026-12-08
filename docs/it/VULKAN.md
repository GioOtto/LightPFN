# Backend Vulkan

[English](../en/VULKAN.md) · **Italiano**

## Compatibilità dei checkpoint

Vulkan supporta l'ICL densa (`icl_mode="dense"`), compresi l'adattatore categorico, la classificazione
e la regressione a quantili per i checkpoint compatibili. Entrambi i checkpoint LightPFN 2.0 usano
`icl_mode="hybrid_ha"` e richiedono PyTorch su CUDA, ROCm o CPU.

Se `device="auto"` seleziona Vulkan per un checkpoint ibrido, l'estimatore avvisa e ripiega sulla
CPU. La scelta esplicita di `device="vulkan"` o `"vulkan:<indice>"` su un adattatore disponibile genera
`NotImplementedError`. Anche impostare `LIGHTPFN_DEVICE` su un dispositivo Vulkan rende esplicita la
scelta.

## Uso dei pesi compatibili

Vulkan esegue l'inferenza tramite wgpu su Linux e Windows, con una GPU e un driver compatibili.
I kernel di calcolo sono scritti in WGSL e compilati in SPIR-V, senza richiedere CUDA, ROCm o
l'SDK Vulkan. Passa checkpoint densi compatibili con `checkpoint`, oppure installa il pacchetto
1.5.1 con i suoi checkpoint densi predefiniti. [Guida alla migrazione](GUIDA.md#dalla-1x-alla-20)

```bash
pip install "lightpfn[vulkan]"
python -c "import lightpfn.vulkan as v; print(v.adapters())"
```

```python
from lightpfn import LightPFNClassifier, LightPFNRegressor

clf = LightPFNClassifier(device="vulkan", checkpoint="path/to/dense/classifier")
reg = LightPFNRegressor(device="vulkan", checkpoint="path/to/dense/regressor")
clf.fit(X_train, y_class)
reg.fit(X_train, y_reg)
quantiles = reg.predict_quantiles(X_test)
```

## Scelta dell'adattatore

`device="vulkan"` cerca nell'ordine una GPU discreta, integrata o virtuale. Passa un indice da
`lightpfn.vulkan.adapters()` come `"vulkan:<indice>"` per scegliere direttamente l'adattatore.
Senza un indice esplicito, `LIGHTPFN_VULKAN_ADAPTER` seleziona per indice o parte del nome,
ignorando maiuscole e minuscole. Imposta la variabile d'ambiente su `llvmpipe` per usare il
driver CPU di Mesa nei test.

## Esecuzione e memoria

Vulkan usa fp32. Gli embedding di cella, le proiezioni delle statistiche categoriche, gli stadi
di colonna e di riga, l'ICL densa e l'attenzione del decoder vengono eseguiti sulla GPU. Le
statistiche di input e il calcolo finale dei quantili di regressione usano la CPU. Durante
l'inferenza, i contesti codificati e i buffer di lavoro usano buffer sulla GPU.

Con un checkpoint compatibile, se il contesto supera un limite dei buffer Vulkan, la scelta
automatica può ripiegare sulla CPU con un avviso. La scelta esplicita di Vulkan genera
`MemoryError`. Un `max_context` più piccolo può ridurre l'uso dei buffer. Ripeti il fit per
passare da Vulkan a un dispositivo PyTorch o viceversa.

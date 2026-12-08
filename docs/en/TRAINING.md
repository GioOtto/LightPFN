# Training

**English** · [Italiano](../it/ADDESTRAMENTO.md)

LightPFN 2 has a 27.5M-parameter classifier and a 27.7M-parameter regressor. All pretraining and
fine-tuning examples are synthetic. Training uses no real tables, distillation, or weights or
outputs from other tabular foundation models. Held-out real datasets are used to evaluate and
select checkpoints. [Paper](../../paper/LightPFN2_paper.pdf)

## Synthetic priors

Classification starts with a structural causal graph prior and a rule-based prior. After S1, the
graph components add correlated features, target coarsening and relabelling, and high-cardinality
categorical features. Regression uses synthetic tables from the Kumo prior, integrating the
Apache-2.0 prior code from NVIDIA's `structured-data-models`. For both tasks, missing values are
injected when tasks are loaded. The two wide-table fine-tunes add graph tables with 101 to 500 features.

## Classification curriculum

| Stage | Initialization | Total rows per table | Maximum features | Steps to the selected checkpoint |
|---|---|---:|---:|---:|
| S1 | Random | 256 to 2,048 | 100 | 540,000 |
| S2M-B | S1 EMA | 256 to 60,000 | 100 | 70,000 |
| S2L | S2M-B EMA | 256 to 60,000 | 100 | 30,000 |
| FT cls | Equal average of S2M-B and S2L EMAs | 256 to 60,000 | 500 | 6,000 |

S1 uses short graph and rule tasks. S2M-B adds medium and long graph tasks, and S2L increases the
weight of long tasks. The wide fine-tune also draws medium Kumo tasks. The final classifier
(`sp6000`) is a weight average of 25% S2M-B EMA, 25% S2L EMA and 50% fine-tune EMA. EMA denotes
the exponential moving average of the model weights.

## Regression curriculum

| Stage | Initialization | Total rows per table | Maximum features | Steps to the selected checkpoint |
|---|---|---:|---:|---:|
| S3A | S1 trunk with a new head, then a restart from an earlier S3A EMA | 256 to 2,048 | 100 | 100,000 after restart |
| S3M | S3A restart EMA | 256 to 60,000 | 100 | 75,000 |
| FT reg | S3M EMA | 256 to 60,000 | 500 | 10,000 |

S3A uses short Kumo tasks, and S3M mixes short, medium and long Kumo tasks. The final regressor
is the EMA from the wide fine-tune (`ft_reg_w`). The rows and widths in both tables are generator
limits before the trainer's cell budget.

## Optimization and source code

Training uses Muon for eligible weight matrices and AdamW for the remaining parameters, with
bfloat16 autocast, cell-bounded microbatches and an EMA of the weights. Classification minimizes
cross-entropy and regression minimizes quantile pinball loss, both on the synthetic task's query
rows. The paper gives the prior mixtures, learning rates and checkpoint selection criteria.

The GitHub repository includes the trainer (`lightpfn/train.py`) and synthetic generators (`lightpfn/prior/`).
The paper documents the 2.0 curriculum, including the NVIDIA `structured-data-models` prior. Reproducing the
released checkpoints also requires the Kumo adapter and stage recipes used for those runs. The PyPI wheel and
source distribution contain the inference package.

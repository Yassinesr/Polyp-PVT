# Binary attention screen — 2026-12-11
Exploratory single seed; reused source validation, 162 images. No benchmark evaluation.

## Root cause evidence
Pinned PraNet-V2 ca08522ae77cbda6c5056609e7951b502dbb08f2 and original binary host instantiate one output channel with channel-wise softmax, hence a constant 1 and 2x foreground refinement multiplier. Original A6, hard, persistent checkpoints had zero downstream response in all 36 tested interventions. This proves a missing prediction dependency, not a cause of poor generalization. Raw and normalized masks at .5 were identical for all three old checkpoints. Fixed mining quotas frequently selected already-correct pixels in trained snapshots; train fit improved without validation gain.

## Controlled correction
Same A6 three-view supervised flips, no extra mining. Binary gate sigmoid(FG-BG); global control uses spatial average of gate; spatial uses location-dependent gate. No added parameters. Best source soft-Dice checkpoint selection, 29 epochs.
Researcher reported best soft validation Dice A6 .9167, global .9137, spatial .9172. Hard Dice diagnostic below is a different metric.
Checkpoint SHA256 prefixes A6 8ed874497228, global 717f0adfdd0a, spatial 6b96b9773b20.
| Metric (%) | A6 | Global | Spatial |
|---|---:|---:|---:|
| Clean upright Dice | 91.74 | 91.45 | 91.77 |
| Worst orientation Dice | 90.04 | 88.98 | 89.64 |
| Mean fusion Dice | 91.49 | 91.14 | 91.75 |
| Shared FN | 4.06 | 5.38 | 5.03 |
| Recoverable FN | 1.97 | 1.90 | 2.11 |
| Shared error fraction | 74.63 | 66.06 | 69.49 |
| Pixel oracle gain (pp) | 2.31 | 2.93 | 2.46 |
| Small n=10 clean | 79.14 | 77.93 | 79.20 |
| Small n=10 native512 | 72.05 | 71.52 | 81.52 |
| Low contrast n=24 clean | 90.61 | 90.22 | 89.95 |
| All native512 | 89.41 | 89.29 | 89.96 |

## Decision
Performance gate FAIL: spatial +.03pp versus A6, +.32pp versus global, shared FN +.97pp versus A6 (rounded). The supplied manually generated summary omits the dependency intervention results; inspect recorded attention_mode and attention_dependency in the individual probe JSONs before asserting runtime restoration. Restoring the intended connection is not sufficient evidence of improved segmentation. Spatial vs global compares spatially varying vs averaged gates, not exactly matched realized gains throughout independently trained networks. Do not select new hyperparameters or resolution based on reused validation; tiny small-lesion subgroup is exploratory. No further training is justified for this specific repair as a proposed performance contribution. Preserve A6 as the reference. Next use existing per-image outputs to inspect paired effects, and distinguish localized decoder/head fusion failures from missing feature information with an independent development protocol before proposing another mechanism. No new training executed by assistant.

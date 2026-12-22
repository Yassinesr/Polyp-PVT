# The corrected orientation index on PolypGen: a label-free warning of failed masks

[DEC-34](../decisions/DEC-34.md): rule and analysis committed (251def997) before any row. PolypGen single frames, 1,411 images, six centres; seeds 4-6. Neither these images nor these checkpoints had been probed when the correction was found ([EXP-30](../experiments/EXP-30.md)). Rows: `evidence/tables/bias_probe_polypgen.tsv`, `evidence/tables/bias_probe_polypgen_fct.tsv`. Output: `evidence/runs/index_test_polypgen.txt` (`_tools/index_test.py`), `evidence/runs/index_test_checks.txt` (`_tools/index_test_checks.py`). Dice is the probe's own at 352 px, not the official evaluator's.

Corrected index: mean mask change under the left-right and upside-down flips; 1 when the upright mask is empty.

## Verdict

"The corrected orientation index passes: on PolypGen it flags failed masks (Dice below 0.5) with AUROC 0.906 (Polyp-PVT), 0.943 (PraNet-V2) and 0.875 (ASGNet), against the preset 0.75. It warns better than a 4-pixel shift on all three networks, but not better than the network's own confidence: the difference on Polyp-PVT (+0.006 [-0.007, +0.020]) does not exclude 0."

## AUROC for Dice < 0.5 (mean of seeds 4-6, 95% interval over images)

```
network            failures/seed  corrected index        uncorrected  4-px shift  confidence  empty only
Polyp-PVT          154-160        0.906 [0.885, 0.925]   0.904        0.861       0.900       0.505
PraNet-V2          225-238        0.943 [0.932, 0.954]   0.771        0.916       0.934       0.672
ASGNet             150-171        0.875 [0.849, 0.897]   0.875        0.830       0.857       0.503
Polyp-PVT FCT      147-154        0.894 [0.872, 0.914]   0.894        0.856       0.888       0.510
PraNet-V2 FCT      187-199        0.927 [0.910, 0.942]   0.723        0.909       0.925       0.660

corrected index minus   4-px shift                 confidence
Polyp-PVT               +0.044 [+0.028, +0.062]    +0.006 [-0.007, +0.020]
PraNet-V2               +0.027 [+0.017, +0.037]    +0.008 [+0.001, +0.016]
ASGNet                  +0.045 [+0.029, +0.062]    +0.018 [+0.003, +0.034]
```

The shift and confidence carry the same empty-mask correction. "Better than the shift" is supported by the rule of DEC-34; "better than confidence" is not.

## Reading

- **In use:** of the tenth of masks with the highest index, 60% (Polyp-PVT), 88% (PraNet-V2) and 57% (ASGNet) had failed, against 11%, 17% and 12% overall.
- **Within centres** (post hoc): AUROC 0.76-0.99 in every centre and vanilla network, so the pooled value is not only a difference between centres.
- **The correction matters for PraNet-V2 only:** it finds nothing on 59-107 images per seed; the transformers on 0-4.
- **FCT (descriptive):** index 12.0 to 7.3 (Polyp-PVT) and 17.4 to 10.1 (PraNet-V2), lower on 92% and 88% of images. Dice +0.77 and +2.97; on images vanilla fails (picked on one seed, scored on the others) +1.6 and +6.9, against +0.66 and +2.19 on the rest. PraNet-V2's empty masks fall from 245 to 188 over the three seeds.

## Limits

- The index costs two extra forward passes; confidence costs none and does about as well.
- Needs a polyp to be present: on a polyp-free frame a correct empty mask scores 1. No such frame was tested.
- One C2 image (`EndoCV2021_001010`) has a polyp too small to survive resizing to 352 px, so its Dice is 0 by construction. Without it the AUROCs move by at most 0.001.
- Frames of one patient are not independent, so the intervals are too narrow.
- A warning per image, within a network. It does not rank networks or recipes by accuracy (EXP-30).

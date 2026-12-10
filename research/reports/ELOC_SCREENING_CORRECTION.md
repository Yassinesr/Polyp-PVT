# ELOC screening correction

The reported seed-1 A3/A4/A5 screening in commit 99cb331 is invalid as a test of ELOC: all three logs identify the supervised-flips control, and the trainer at that commit did not call MaxUp. Preserve the historical logs and report, but do not use them as ELOC evidence.

The corrected runtime entry point is Train_noaug.py --eloc_arm A3|A4|A5 (commit 67fe8d3). The old YAML files and arm design documents are historical metadata, not executable trainer configurations; the CLI is authoritative.

| Arm | Candidate IDs | Objective |
|---|---|---|
| A3 | 0,4,7 | mean per-image supervised loss |
| A4 | 0,4,6 | max per-image supervised loss (identity, horizontal, vertical) |
| A5 | 0,4,7 | max per-image supervised loss |

ID 7 is R^3 H, not R H. The implementation uses full candidate batches; max scoring and gradient replay use train mode with buffer and RNG restoration. Mean streams one backward per candidate; max scores three candidates then replays three candidate batches with masked loss. This is not the single selected mixed-batch recompute described by the older design. Runtime, peak memory, and replay equality require local verification.

Use the same 1288 training split, validation split, seed 1, Adam 1e-4, batch 8, resolution 352, AMP, three scales, 29 executed epochs. With 161 batches, the trainer makes 483 optimizer update attempts per epoch, 14,007 total (AMP can skip overflowed steps). Disable all other orientation training paths and EMA. Select only the validation checkpoint, evaluate benchmark datasets once after training. Match baseline clipping, accumulation and preprocessing exactly.

Before full runs, verify synthetic image-mask transforms, per-image loss and gradient equality to the original PraNet-V2 loss, exact max gradients versus replay on a small deterministic train-mode model with BN, selection counts, finite loss/gradient, and real PraNet-V2 smoke runs. Verify the checkpoint and dataset manifest. The patch has been statically reviewed, not GPU validated. Do not expand to more seeds until a valid matched seed-1 gate is passed.

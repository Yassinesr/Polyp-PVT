# CODP-S2 | Stage 2 foreground ranking across orientations

Design for owner review. Source baseline 959b3f1b98c5477a6875221322dd288191ae9845 on research/eloc. No training or preregistration has occurred.

## Inputs

[Diagnostic evidence](../../../reports/ELOC_DIAGNOSTICS_2026-12-14.md) motivates testing whether a flip reveals which correctly ordered foreground/background pairs lose their order at RFB2. The matched stage 2 association depends on the probe. Shared losses had higher error rates. Mixed losses were more common. Neither observation predicts which training intervention will win.

**Question.** Does selecting mixed losses improve upright validation Dice over both plain flips and selection using only the current view? A gain confined to auxiliary supervision, extra views or ordinary ranking falsifies the proposed explanation.

### Scope of originality

[Structured KD](https://openaccess.thecvf.com/content_CVPR_2019/papers/Liu_Structured_Knowledge_Distillation_for_Semantic_Segmentation_CVPR_2019_paper.pdf) covers pairwise transfer. [RSKD](https://www.sciencedirect.com/science/article/pii/S0950705124002995) addresses rank-sensitive multi-layer medical segmentation distillation. [Dual self-distillation](https://arxiv.org/abs/2306.03271) covers intermediate supervision. [SEAM](https://arxiv.org/abs/2004.04581) covers transformation equivariance and [CL-Polyp](https://arxiv.org/abs/2507.07154) applies contrastive learning to polyps. The candidate distinction is the selection rule combining correct upstream ordering across views, downstream reversal in the target view and retained order in another view. No priority claim. E4 versus E5 tests the practical contribution of the combined rule.

### Data lock

Use the full source split, separate from the earlier ERF diagnostic partition. Git tree IDs at the source baseline:

| Partition | Pairs | Tree | Images | Targets |
|---|---:|---|---|---|
| TrainDataset | 1,288 | 922ecf7047a145deeb92c6d129ee7d3026535b43 | 0d17e88f114881f3a3eaa759badc4c0ab0e3ea75 | masks a26861002f28ad50a46b20b060e358f8950637fa |
| ValidationDataset | 162 | 16732e6ec43a2db3aa6f4bf37ee2e1ef71a48fce | 264155afd59f7e1fbfe1a4012df5555419581d51 | gt 38d1d8b4de660f187677180e69f7ab62cd19e6fc |

These identify tracked trees. Before the first run compare resolved local files to the pinned blobs or LFS object digests. For a local validation masks alias require identical paired content to gt. Reject unresolved pointers, duplicate identities, missing pairs, size changes or cross-split exact image overlap. Save sorted filename and SHA-256 manifests once and compare every arm. Patient grouping remains unverified. No benchmark or PolypGen access during screening.

## Process

### Fixed recipe

Use [Train_noaug.py](../../../../Train_noaug.py), pinned PraNet-V2 binary host with legacy attention, seed 1, Adam 0.0001 constant, batch 8, epoch argument 30 (29 executed), 352 input, stock multiscale 0.75/1/1.25, AMP, clip 0.5, accumulation 1, evaluation every epoch, EMA off. Disable ERF, extra orientation augmentation, FCT consistency and in-domain saving. Preserve initialization, transforms, host losses, data order and optimizer step counts. Expected 161 batches per epoch and 14,007 scale updates before AMP skips. Record skips. Historical FLIP1 used EMA and different selection. Rerun all arms under this common protocol.

| Arm | Intervention |
|---|---|
| E0 | FLIP1, flip_control 1, flip_passes 1, orientations 3. One random transform per image |
| E1 | Existing A6, original/H/V supervised mean |
| E2 | A6 plus the two auxiliary heads only |
| E3 | E2 plus uniform ground-truth ranking |
| E4 | E2 plus current-view reversal selection |
| E5 | E2 plus mixed reversal selection, primary candidate |
| E6 | E2 plus shared reversal selection, secondary |

E1–E6 see identical supervised orientations. E0 measures practical benefit at lower cost. E3–E6 share the same number of scoring and replay passes and candidate draws. Eligibility counts can differ. Report actual active counts and compute.

### Readouts and gradients

Only at scale 1, capture backbone.layer2 and rfb2_1 outputs. Attach separate trainable 1×1 convolutions with one output and bias, shared across views. Infer input channels from the pinned host. Initialize with Xavier uniform and zero bias in an isolated RNG context. Use the same Adam settings, separate parameter group and separate clipping for heads. Discard heads at inference. Save head state separately for audit.

Project in FP32, inverse-flip to upright, bilinearly resize logits to 352 square with align_corners false. Threshold the upright training mask at 0.5. For each head and view average positive and negative BCE-with-logits class means with equal weights. Average over both heads, all views and valid images. Exclude single-class images from auxiliary terms only. Use raw logits for BCE.

For ranking normalize each score map by subtracting its detached spatial mean and dividing by detached population standard deviation floored at 0.1. For each image draw 8,192 foreground/background pairs independently with replacement, uniformly in each class. Share coordinates across views and stages. Use a dedicated CPU generator seeded by the first eight bytes of SHA-256 of the ASCII string seed/epoch/batch/image_slot (big endian, epoch starts at 1, batch and slot at 0). Keep model RNG independent.

For each pair let e[v] and r[v] be normalized foreground minus background scores before and after RFB2. Use detached comparisons. Exclude ties in comparisons used by each gate.

- E3 accepts every sampled pair.
- E4 accepts e[v] > 0 and r[v] < 0.
- E5 requires min(e) > 0, r[v] < 0, max(r) > 0 and no zero r.
- E6 requires min(e) > 0 and max(r) < 0.

For each image and target view take the first 128 eligible draws in random draw order, or all if fewer. Average softplus(−r[v]) over selected draws. Empty selections contribute zero. Average across the full batch and three views including zeros. No resampling to fill sparse selections. The gradient updates the RFB readout and its upstream path. The encoder readout receives BCE only. No gradient crosses view selection. Log density and effective gradient norms so differences in support remain visible.

At scale 1 use supervised mean + 0.10 × auxiliary BCE + 0.05 × ramp × ranking, omitting terms absent from an arm. Ramp is zero through epoch 3, then min(1,(epoch−3)/5). Other scales use only the original objective. These are proposed fixed engineering choices for the first screen.

For E3–E6 score all views without gradients, restore model buffers and all RNG states, then replay each full batch in A6 order with gradients. Preserve one BatchNorm update per view. Compare replay masks against cached decisions on a smoke batch. Abort on mismatch, nonfinite gradients or altered segmentation-only behavior with auxiliary weights zero. Test synthetic selection, alignment, empty masks, ties, gradient routing, checkpoint loading and the existing CPU controls before any full run.

## Outputs

Use fresh worktree-local runs/CODP-S2/E0/s1 through E6/s1. Record commit, host and pretrained hashes, split manifests, command, device, elapsed time, peak memory, per-epoch losses, eligibility and sampled counts, selection epoch, checkpoint digest and per-image validation metrics. Separate smoke outputs. Never overwrite a run.

GPU 0 runs E0, E1, E3, E5. GPU 1 runs E2, E4, E6. Use comparable devices and execute serially per GPU. Historical [run timestamps](../../../artifacts/runs.tsv) give 71–74 minutes for FLIP1 and 127–132 for FLIP3. FLIP3 is only a scheduling proxy. Reserve 1.5 GPU-hours for E0, 3 each for E1–E2 and 4 each for E3–E6, totaling 23.5 GPU-hours or about 12.5 hours on the longer queue plus setup. Re-estimate from smoke timing before launch. Do not silently reduce batch size or omit controls.

## Check

Use the existing upright validation soft Dice in evaluate_all, including native-size interpolation, sigmoid, per-image min-max normalization, smoothing 1 and four-decimal per-image rounding. Select each arm's earliest strictly best raw validation checkpoint across epochs 1–29. Secondary hard FN and FP rates use the same normalized map and normalized mask at ≥0.5, averaged per image with valid class denominators. Report last epoch and last-five mean separately, selection density and runtime. No threshold searches.

**Proposed screening rule.** Differences are absolute percentage points. Advance E5 only if its best soft Dice exceeds E0 by at least 0.30 points and each of E1–E4 by at least 0.10 points, its hard FN rate is lower than E0 and its hard FP rate increases by at most 0.10 points versus E0. Require nonzero E5 updates in every post-ramp epoch and all seven complete runs. Technical failures invalidate the screen until resolved under the same protocol. E6 cannot replace E5 after looking at results. Record all failures and discordant metrics.

These cutoffs are proposed practical thresholds, not power calculations. One seed and reused validation data support screening only. If passed, separately preregister six fresh paired seeds 2–7, paired seed-level intervals and efficiency comparisons before external evaluation. A positive result still needs an independent generalization assessment.

**Review pending.** Owner or supervisor must review this exact document before preregistration. No approval is recorded here.

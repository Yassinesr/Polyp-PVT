# External multi-view fusion analysis — 2026-12-11

Status: completed retrospective, single-seed, image-level bootstrap analysis. Researcher-supplied outputs; assistant did not independently execute inference or inspect the local per-image files. No training, checkpoint selection, dataset modification, or threshold tuning.

## Protocol and estimand
For each already evaluated checkpoint, the paired per-image outcome is the normalized hard Dice at 0.5 of the three-view probability mean minus upright-view normalized hard Dice at 0.5. Confidence intervals are 10,000-resample stratified image bootstraps, resampling images independently within each dataset and averaging dataset means equally within each aggregate. "Win" is the fraction of images with positive paired delta. These are image-level descriptive intervals, not seed-level uncertainty, not a test of superiority between models, and not cluster-aware if multiple frames belong to the same patient/video.

Groups: all five datasets; distinct-source CVC-300, CVC-ColonDB, ETIS-LaribPolypDB; same-source CVC-ClinicDB and Kvasir. Source labels are the working benchmark grouping, not proof of patient/hospital independence.

## Paired fusion results (percentage points)

| Arm | All five, mean [95% CI] | Distinct-source, mean [95% CI] | Same-source, mean [95% CI] |
|---|---:|---:|---:|
| A6 | +0.852 [+0.034,+1.781] | +0.825 [-0.403,+2.213] | +0.894 [+0.181,+2.021] |
| Hard | -0.482 [-1.214,+0.352] | -0.580 [-1.735,+0.737] | -0.336 [-0.997,+0.182] |
| Persistent | +0.706 [-0.049,+1.568] | +1.349 [+0.147,+2.748] | -0.257 [-0.838,+0.214] |
| Global | +0.202 [-0.526,+0.889] | -0.296 [-1.374,+0.664] | +0.948 [+0.125,+1.909] |
| Spatial | +0.127 [-0.595,+0.930] | +0.247 [-0.925,+1.551] | -0.053 [-0.536,+0.364] |

## Per-dataset paired effects and win fractions

| Arm | CVC-300 | ClinicDB | Kvasir | ColonDB | ETIS |
|---|---:|---:|---:|---:|---:|
| A6 | +2.086 (50.0%) | +1.313 (61.3%) | +0.461 (64.0%) | +0.400 (54.5%) | -0.024 (64.8%) |
| Hard | +0.792 (58.3%) | +0.275 (69.4%) | -0.947 (54.0%) | -0.118 (52.9%) | -2.441 (54.6%) |
| Persistent | +2.181 (51.7%) | -0.307 (61.3%) | -0.203 (55.0%) | +0.507 (50.8%) | +1.358 (51.5%) |
| Global | +0.352 (68.3%) | +0.887 (74.2%) | +0.996 (66.0%) | +0.438 (63.2%) | -1.692 (70.9%) |
| Spatial | +2.159 (50.0%) | +0.268 (64.5%) | -0.375 (65.0%) | +0.498 (56.6%) | -1.912 (66.3%) |

Values are mean paired Dice change in pp; parentheses are image win fractions. Several mean/win combinations indicate asymmetric per-image effects. E.g. A6 CVC-300 has +2.086 pp mean but only 50% wins; A6 ETIS has 64.8% wins but mean -0.024 pp. Therefore means alone conceal tails and influential images. Quantile/trimmed-mean and group-aware analysis are needed before interpretation.

## Absolute performance is distinct from fusion gain
Official benchmark mDice (threshold-sweep saved-map metric) remains best for A6: 72.525% equal-dataset mean on the three distinct-source sets, compared with 71.281 hard, 70.325 persistent, 69.728 global and 69.498 spatial. These are not the same metric as the per-image normalized hard Dice used for fusion deltas.

The diagnostic hard-Dice mean-fusion values supplied for A6 on distinct-source datasets are approximately 73.423% (CVC-300 .8948, ColonDB .6870, ETIS .6209). Persistent's are approximately 71.433% (.8774, .6543, .6113). Thus persistent's larger within-arm fusion gain does not close its absolute gap to A6; A6's fused score remains about 1.99 pp higher on this diagnostic metric.

## Interpretation
1. A6 has a modest positive pooled fusion effect across all five sets and the two same-source sets, but the distinct-source interval crosses zero. The data do not establish reliable cross-source fusion benefit.
2. Persistent has a positive distinct-source within-arm fusion delta, but the persistent checkpoint's absolute official mDice remains below A6. This is not evidence that persistent training is better.
3. Hard mining loses on average through fusion. Global and spatial fusion effects are small and uncertain.
4. Pixel-oracle gaps remain diagnostic upper bounds, not a deployable correction.
5. The confidence intervals are image-resampling intervals. If images are correlated frames from the same video/patient, the intervals can be too narrow. Group IDs must be verified before any stronger inference.
6. These benchmarks have already been inspected across multiple experiments. The analysis is retrospective/exploratory and cannot serve as independent confirmation.

## Decision
- Keep A6 as the reference checkpoint and preserve conventional flips.
- Do not promote hard, persistent, global or spatial training interventions.
- Do not treat simple three-view averaging as a validated generalization method.
- Do not launch another inference-correction threshold sweep. Existing source-only probability/RGB corrections were below their exploratory effect gate, and the region-utility selector failed its gate; the current benchmark holdouts are already reused.
- Next: inspect per-image delta distributions (median, quantiles, trimmed mean, influential cases) and verify sequence/patient grouping; then complete the representation-versus-utilization diagnosis on a properly separated source development protocol. Any later training-time objective needs a specific predicted effect, a preregistered primary metric, paired seeds, and an untouched confirmation cohort. No training is authorized by this result alone.

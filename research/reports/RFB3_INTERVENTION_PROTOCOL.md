# RFB3 intervention protocol — 2026-12-11

## Objective
Improve polyp segmentation beyond supervised flips, not optimize an auxiliary error detector. Prior decodability experiments found matched 32-dimensional linear readout shared FN AUC 96.72% (layer3) vs 90.61% (RFB3), and nonlinear 96.35% vs 93.17%. Both feature readouts had inferior top-budget precision to mean-view logits. The specific open question is whether the earlier representation has information the frozen decoder can actually use to improve segmentation.

## Locked dataset
User requires standard split and benchmark membership unchanged. Use exactly original 1288 TrainDataset and 162 ValidationDataset; byte manifests must match A6. No new split, removal, relabeling or benchmark access in this screen. Prior perceptual similarity candidates are unverified; patient/video independence is not established. No further duplicate audit requested.

## Intervention
Use original legacy A6 checkpoint (SHA256 8ed8744972287cf7ad14fb89b7976380f8a7de215d774a7aea6684c6f7e70266), pinned PraNet-V2 and pretrained weights. Freeze ALL parameters and BN buffers, retain legacy attention and original final summed foreground prediction. Add residual to RFB3 output via hook, same zero-initialized trainable 32->32 pointwise affine (1056 parameters) for both arms:
- POST: standardized 32-dimensional PCA projection of RFB3 output.
- PRE: standardized 32-dimensional PCA projection of uncompressed layer3 output.
Projection fitted on identical fixed 64 training images, three aligned orientations (I/H/V presented independently), 32 random spatial positions per image/view, using no labels. No projection fitting on validation. Fixed projection and identical trainable capacity; projection computation and original source dimensionality differ. PCA on POST is a full dimensional change of coordinates, not new information. PRE is an additional path, not a direct replacement of RFB3. Under legacy degenerate attention, this intervention affects aggregation p5, not the other foreground/background refinement heads; smoke explicitly checks this. Negative result therefore rules out only the tested small residual intervention, not all feature utilization improvements.

## Training and evaluation
Paired seed 173, batch8, six actual epochs, fixed input352, Adam lr .001, clip .5, original supervised I/H/V view order, sequential backward, no extra error mining. Final summed foreground boundary-weighted BCE+IoU objective in both arms. This is a frozen-backbone diagnostic adaptation, not full original A6 training (different trainable scope, resolution schedule, loss and optimizer). Both arms include epoch0 unchanged A6 in selection, select highest original normalized soft validation Dice with ties favoring earlier epoch. Report native-mask normalized hard Dice, worst orientation, mean fusion, FN/FP (image-wise rates), shared FN/FP, recovered/damaged pixels relative to baseline, paired image wins/losses. Check original hard Dice reproduction, zero residual identity, isolated aggregation path, finite adapter gradients, and exact frozen state after training. Save only adapter plus fixed projection and base provenance; not a stock PraNet-V2 checkpoint, cannot load with old evaluation scripts unmodified.

Predeclared screen: PRE >=0.50 pp hard upright Dice above both A6 and POST and shared FN no higher than either. No threshold or hyperparameter sweeps if gate fails. Source validation previously used; selection induces optimism. Single seed, no independent external generalization or novelty claim. If passes, confirm across paired seeds and test portability to Polyp-PVT under same standard data protocol with appropriate control. If fails, examine whether POST also improves, and stop this intervention rather than tune the same data. No forced pixel edits, no GT routing at inference.

## Implementation
probe_rfb3_intervention.py, run_rfb3_intervention_suite.sh. Static source review only; local GPU smoke and execution pending. No changes to existing trainer or dataset. User runs suite on two GPUs. All results must be reported.

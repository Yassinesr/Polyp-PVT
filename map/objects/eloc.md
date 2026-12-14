---
type: object
cluster: training
universe: live
description: ELOC training, ERF splits and frozen orientation probes.
---
# ELOC training and frozen diagnostics

## Why
Separate experiments that update segmentation weights from probes that fit readouts on frozen features. FLIP1 remains the comparison for proposed training changes.

## Shape
- [Training dispatch](../../Train_noaug.py#L627-L734) defines A3–A6. A6 averages three orientations. ERF recovery is optional. See the [symbol map](../train_noaug_symbols.md).
- [ERF partition verification](../../erf_split.py) checks the manifest. A split name alone does not identify a training intervention.
- [Stage probe](../../probe_stage_decodability.py) uses upright features. [Orientation probe](../../probe_cross_orientation.py#L253-L314) compares aligned foreground/background rankings at stages 2–4. Its repeated upright view is a stability control.
- The probe reads the split and frozen base run, fits on pixel_fit and region_fit, and evaluates development. Its JSON contains sampled pairs, not independent patients or a Dice improvement.

## Connected to
- Inputs: sibling data worktree, frozen base checkpoint and pinned PraNet-V2 host. Keep these read-only.
- Outputs: worktree-local runs/cross_orientation_s1.json. Verify split, script and checkpoint hashes before interpretation.
- Changing readouts or sampling changes the diagnostic interpretation. It leaves training and saved weights untouched.
- For the next intervention follow [current state](../../research/state.md) and [design](../../workflows/01_design/CONTEXT.md).

## Check
Run `python probe_cross_orientation.py --self-test`. A NumPy pass checks classification and matching only. GPU execution requires the real inputs.

## Safe launcher previews

Use the complete research/eloc checkout, including [the shared guard](../../_tools/eloc_preview.sh). Older copies may ignore DRY_RUN and launch real jobs. First verify the guard is installed and run [the isolated test](../../test_eloc_preview.sh). The test uses disposable copies and command traps.

```bash
bash test_eloc_preview.sh
```

Only after the test passes, choose the relevant preview from the repository root.

```bash
DRY_RUN=1 bash run_eloc.sh A6 0
DRY_RUN=1 bash run_erf_base.sh 0 dataset/ERF_s1 runs/erf_s1/base
DRY_RUN=1 bash run_erf_train.sh hard 0
DRY_RUN=1 bash run_erf_audit.sh
DRY_RUN=1 bash run_binary_attention.sh global 0
DRY_RUN=1 bash run_binary_attention_suite.sh
DRY_RUN=1 bash run_rfb3_intervention_suite.sh
DRY_RUN=1 bash run_external_generalization_suite.sh
```

These eight scripts also accept `--dry-run` before or after their positional arguments. They print resolved settings and stop before output creation, Python, GPU work or child jobs. A preview does not verify paths, weights or GPU availability. Shell redirection outside the launcher can still create a file.

Missing required arguments and invalid modes fail. DRY_RUN accepts only 0 or 1. Unset or 0 without the flag means real execution. Keep the assignment on the same command line. The flag always requests preview. Do not use these instructions for other launchers or direct Python entry points.

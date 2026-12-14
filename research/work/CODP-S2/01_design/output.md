# CODP-S2 design draft

## Inputs
[Exploratory evidence](../../../reports/ELOC_DIAGNOSTICS_2026-12-14.md). Does stage 2 orientation-dependent ranking supervision improve upright PraNet-V2 Dice over FLIP1 and single-view selection?

## Process
Compare FLIP1, supervised three views, auxiliary heads, generic ranking, single-view selection, mixed degradation and shared degradation. Match sampling budgets for ranking controls. Screen one paired seed. Confirm separately with six paired seeds. Select on validation only.

## Outputs
Report validation Dice, error rates, selection counts and compute. Keep inference unchanged.

## Check
Awaiting design review. Specify split hashes, exact weights, schedule, minimum effect, false-positive tolerance and GPU budget before approval.

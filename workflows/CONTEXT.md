# Experiment sequence

## Inputs
- Reference: [research rules](../research/CONTEXT.md).
- Working: [current decision](../research/state.md).

## Process
Use the [work register](../research/work/CONTEXT.md) for all stage checks. Keep separate records for concurrent experiments.
Read only the current stage and its declared inputs. Stop at the first unmet check.

1. [Design](01_design/CONTEXT.md) the comparison using a [blank design record](../_templates/design.md).
2. [Preregister](02_preregister/CONTEXT.md) the launcher, metric, selection rule and stop criteria.
3. [Implement](03_implement/CONTEXT.md) and test behind a disabled default.
4. [Run](04_run/CONTEXT.md) the locked revision in its own worktree.
5. [Score](05_score/CONTEXT.md) every registered comparison.
6. [Synthesize](06_synthesis/CONTEXT.md) the verdict and update indexes.

## Outputs
- A report in [reports](../research/reports/_index.md) and linked [records](../research/experiments/_index.md).

## Check
Verify the six stage checks in order. Record unresolved deviations in the report. A successful infrastructure check cannot authorize training.

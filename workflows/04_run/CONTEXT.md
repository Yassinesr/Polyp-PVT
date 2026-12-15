# 04_run

## Inputs
- Reference (every run): `../../map/objects/execution.md`
- Working (this run): research/work/ID/03_implement/output.md and its check.md from the repository root.

## Process
First run `python -I _tools/icm.py require ID 03_implement` and read the approved 03_implement/output.md. Verify branch, revision, data hashes, GPU availability and fresh output paths. Follow [supported ELOC previews](../../map/objects/eloc.md#safe-launcher-previews). Other scripts may ignore DRY_RUN. Execute only the locked command after approval. Never replace active launchers.

## Outputs
Write `research/work/ID/04_run/output.md`. Link artifacts by revision and record deviations.

## Check
Verify timestamps, expected arms and seeds, checkpoint provenance and failures against the registered plan. Record the verdict beside output.md using the [register](../../research/work/CONTEXT.md).

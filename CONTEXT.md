# Research workspace

## Inputs
- Reference: [code map](map/CONTEXT.md), [maintenance](MAINTENANCE.md), [dataset policy](research/dataset_policy.md).
- Working: [current state](research/state.md) and the record or change named in the task.

## Process
1. Choose one route in [AGENTS.md](AGENTS.md). For a run use the [six stages](workflows/CONTEXT.md). For a code question use the [impact guide](map/effects/CONTEXT.md).
2. Keep ELOC work in the research/eloc worktree. Check branch and local changes first. Shared data and checkpoints are read-only. Use worktree-local output paths.
3. Keep scripts and launchers at the root because server jobs use fixed paths. Logs, model files and dataset trees are products or inputs, never navigation material. No path migration is required.
4. For structural changes use the [project skill](.agents/skills/icm-architect/SKILL.md). Review external consumers and case-folded paths before moving anything.

## Outputs
- One [research record](research/CONTEXT.md) for each completed experiment. The [ELOC route](map/objects/eloc.md) separates diagnostic observations from proposed interventions.

## Check
Follow [maintenance](MAINTENANCE.md). Read [the record verdict](research/check.md) before relying on generated records. A pass covers record structure only. Each workflow stage has its own check.

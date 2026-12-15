# Where to save work

Paths start at the repository root. Replace ID with a unique study ID and STAGE with the numbered workflow folder. Keep one authoritative copy and link to it.

| What you have | Destination | How to write |
|---|---|---|
| Question and owner | `research/work/ID/CONTEXT.md` | [Register a study](research/work/CONTEXT.md) |
| Design, protocol, implementation, run, score or synthesis record | `research/work/ID/STAGE/output.md` | Open the [current stage](workflows/CONTEXT.md) only |
| Actual review decision | `research/work/ID/STAGE/check.md` | Reviewer records evidence and digest |
| Literature or exploratory notes | `research/notes/YYYY-MM-DD_topic.md` | Link the study. Never substitute for a locked protocol |
| Final numbers | `research/reports/NAME.md` | [Report contract](research/reports/CONTEXT.md). Link from scoring |
| Experiment records | `_tools/records_data.py` | Generate EXP files with [maintenance](MAINTENANCE.md) |
| Claims and decisions | `research/claims/CLM-NN.md` and `research/decisions/DEC-NN.md` | Write scoped records and regenerate indexes |
| Current direction | [research/state.md](research/state.md) | Link the report and open decision |
| New ELOC run products | `runs/ID/ARM/SEED/` in the isolated worktree | Use fresh paths supported by the launcher. Existing fixed paths take precedence. Record actual paths and hashes in the run manifest |
| Existing logs, checkpoints, maps and datasets | Original paths | Read only. The [evidence index](research/artifacts/_index.md) covers tracked products only |
| Closed launcher stdout and tables | `evidence/runs/` and `evidence/tables/` | Follow [maintenance](MAINTENANCE.md) after closure |
| Runtime changes | Existing root entry points, `lib/` or `utils/` | Follow [impact](map/effects/change_impact.md). Preserve caller paths |
| Code navigation | `map/objects/` and `map/effects/` | Regenerate indexes after edits |
| Reusable instructions, starters and tools | `workflows/STAGE/CONTEXT.md`, `_templates/`, `_tools/` | Never store a specific study verdict here |

Generated indexes, the source catalog and research/check.md belong to their generators. The structural verdict cannot approve a scientific stage. Untracked outputs on another machine require the recorded manifest.

# 03_implement - add the behaviour behind a flag

One job: implement the experiment's training change as a new flag whose default leaves every existing run unchanged.

## Inputs
- Reference (every run): `../../map/train_noaug_symbols.md`
- Reference (every run): `../../map/effects/change_impact.md`
- Working (this run): the launcher from 02_preregister

Do NOT load: the whole of Train_noaug.py; read the line ranges the symbol map gives.

## Process
1. New flag, default off. Never change an existing default, loss, metric, split, seed behaviour or selection rule.
2. Add a CPU test next to the others (`test_*.py`) that checks the new step against an independent computation.
3. Update the symbol map and the impact table in the same commit.

## Outputs
- code + `test_<name>.py` -> repo root; updated `map/` cards

## Check
`python test_fct_step.py`, `python test_flip_consistency.py`, `python test_flip_control.py`, `python test_hosts.py --stand_in_only` all pass; write `check.md` here with their last lines.

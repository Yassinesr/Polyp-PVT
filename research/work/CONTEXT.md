# Experiment register

## Inputs
- Reference (every run): `../../workflows/CONTEXT.md`
- Working (this run): the selected study, record or proposed change.

## Process
Create a unique uppercase study ID directory with a CONTEXT.md naming the question and owner. Copy [the blank study contract](../../_templates/study.md). See [CODP-S2](CODP-S2/CONTEXT.md) for a live example. Use one ID per protocol. Run these commands from the root with the actual ID and stage.

- `python -I _tools/icm.py status ID` identifies the first incomplete stage and output hash.
- `python -I _tools/icm.py open ID 01_design` creates only a fresh draft. Resume existing drafts in place.
- `python -I _tools/icm.py require ID 01_design` checks the predecessor before advancing. Substitute the actual predecessor.

## Outputs
Each stage owns output.md and check.md. Link immutable artifacts by revision and hash. A reviewer writes pass or fail: reason on line one of check.md. A passing file needs separate reviewer:, evidence: and sha256: lines with actual values after a space. Use the digest printed by status. Never sign for another person.

## Check
Missing or failed reviews block advancement. Changing approved bytes invalidates the verdict. Run python -I _tools/icm.py audit. Reviewers verify the actual evidence. Direct shell commands bypass this workflow.

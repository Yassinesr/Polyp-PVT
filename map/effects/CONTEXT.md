# Trace a proposed change

## Inputs
- Reference: [impact table](change_impact.md), [symbols](../train_noaug_symbols.md).
- Working: the changed path and its [object card](../objects/_index.md).

## Process
Trace each change through callers, tests, artifacts and consumers. Identify unaffected arms and external jobs. For a scientific change record the decision before implementation.

## Outputs
- Updated [impact table](change_impact.md) and affected cards.

## Check
Follow each affected row to its source and test. Run the [maintenance checks](../../MAINTENANCE.md).

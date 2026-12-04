# 0008: Use random owner labels and blind repeat ratings

**Status:** accepted (2026-12-04, wave 3)

## Context

Judge calibration needs owner labels tied to the answers and excerpts the generator used. The original 60-answer random draw was too much work for the owner. Repeat ratings provide a reference for how consistently the owner applies the rubric.

## Decision

Keep the first 20 random draws in each split, for 40 answers. Label correctness and faithfulness independently, requiring excerpt support for every claim. Mark a refusal on an answerable question as a correctness fail and a faithfulness pass. Show the original evidence and answer while hiding judge scores. Draw 20 answers for re-labeling, 10 per split, and hide prior labels and notes.

## Consequences

- The cut preserves the seeded random draw order and saves owner time. The refusal rule fills four rows, leaving 36 human-rated answers eligible for the blind repeat draw.
- Both sheets verify their rebuilt prompts against the generation cache.
- Dev ratings guide calibration. Test ratings are reserved for the final comparison.

## Evidence

- [Sample and rubric (#12)](https://github.com/HelderSousa07/rag-eval-lab/pull/12) · [Reduction to 40 (#13)](https://github.com/HelderSousa07/rag-eval-lab/pull/13) · [Blind repeat draw (#15)](https://github.com/HelderSousa07/rag-eval-lab/pull/15)
- [Original labels](../../data/human_labels/labels.csv) · [Repeat draw](../../data/human_labels/relabels.csv)

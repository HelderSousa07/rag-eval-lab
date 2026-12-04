# 0009: Compute Cohen’s kappa from binary label counts

**Status:** accepted (2026-12-04, wave 3)

## Context

Calibration compares pass and fail labels for correctness and faithfulness. Raw agreement can be high when both raters often choose the same class. A binary confusion matrix supplies the counts needed for agreement corrected for chance and for recall on human failures.

## Decision

Count the rating pairs once and reuse the confusion counts for kappa, the confusion matrix and recall on human failures. Compute expected agreement from the raters' marginal totals. The installed scikit-learn function returns `nan` by default for the degenerate case. Our calculation returns an explicit `None` and also serves repeat owner ratings.

## Consequences

- The report can expose sample size, agreement, confusion counts and failure recall alongside kappa.
- Zero pairs or expected agreement of 1 yields an undefined kappa. With zero human failures, failure recall is undefined.
- The project owns the formula and its edge cases. A hand-calculated fixture checks both, and Prumo independently compared the baseline dev calculation with scikit-learn.

## Evidence

- [Implementation and independent cross-check (#15)](https://github.com/HelderSousa07/rag-eval-lab/pull/15)
- [Calibration implementation](../../src/rag_eval_lab/calibration.py) · [Hand-calculated tests](../../tests/test_calibration.py) · [Declared dependencies](../../pyproject.toml)

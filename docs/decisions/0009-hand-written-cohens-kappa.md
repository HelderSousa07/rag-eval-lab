# 0009: Compute Cohen’s kappa from binary label counts

**Status:** accepted (2026-12-04, wave 3)

## Context

Calibration compares pass and fail labels for correctness and faithfulness. Raw agreement can be high when both raters often choose the same class. A binary confusion matrix supplies the counts needed for agreement corrected for chance and for recall on human failures.

## Decision

Compute Cohen’s kappa directly from the confusion counts in Python. Use the observed agreement and the expected agreement from the two raters' marginal totals. Keep the calibration calculation independent of scikit-learn. Use the same calculation for repeat owner ratings.

## Consequences

- The report can expose sample size, agreement, confusion counts and failure recall alongside kappa.
- Zero pairs or expected agreement of 1 yields an undefined kappa. With zero human failures, failure recall is undefined.
- A hand-calculated fixture checks the formula and the degenerate case. The PR review also compared the baseline dev calculation with scikit-learn.

## Evidence

- [Implementation and independent cross-check (#15)](https://github.com/HelderSousa07/rag-eval-lab/pull/15)
- [Calibration implementation](../../src/rag_eval_lab/calibration.py) · [Hand-calculated tests](../../tests/test_calibration.py)

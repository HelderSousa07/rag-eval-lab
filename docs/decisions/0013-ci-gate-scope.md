# 0013: Gate on retrieval and correctness

**Status:** accepted (2026-12-04, wave 3; implementation in A3)

## Context

The original gate compares saved retrieval and judge aggregates with a pinned baseline. After calibration, correctness had positive measured agreement with human labels on held-out answers. Faithfulness was measured and returned κ 0.000 on test. The remaining judge metrics lack comparable human calibration evidence.

## Decision

Only the deterministic retrieval metrics (`hit@k`, `recall@k`, `MRR@k`, and `nDCG@k`) and judge v2 correctness can block CI. Keep faithfulness and all other judge metrics visible in reports as diagnostics.

## Consequences

- A blocking aggregate fails if its score is missing or drops by more than 3 percentage points against the pinned baseline. Exactly 3 points passes.
- A stale configuration hash or a mismatch with Golden v1 case IDs still blocks. CI recomputes retrieval metrics from saved rankings and aggregates from saved cases, then rejects inconsistent stored values before applying the threshold.
- Faithfulness and the other judge scores remain available for investigation. This includes contextual precision, recall, and relevancy, which the report groups under Retrieval.
- A3 applies this scope and records the versioned baseline.

## Evidence

- [Original CI gate](0007-pinned-baseline-ci-gate.md) · [Calibration decision](0012-calibrate-the-judge.md)
- [Held-out agreement and interpretation (#18)](https://github.com/HelderSousa07/rag-eval-lab/pull/18)

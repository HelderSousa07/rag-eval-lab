# 0013: Gate on retrieval and correctness

**Status:** accepted (2026-12-04, wave 3; implementation in A3)

## Context

The original gate compares saved retrieval and judge aggregates with a pinned baseline. After calibration, correctness had positive measured agreement with human labels on held-out answers. Faithfulness was measured and returned κ 0.000 on test. The remaining judge metrics lack comparable human calibration evidence.

## Decision

Only retrieval metrics and judge v2 correctness can block CI. Keep faithfulness and all other judge metrics visible in reports as diagnostics.

## Consequences

- Retrieval regressions and correctness regressions retain a blocking check against the pinned baseline.
- Faithfulness and the other judge scores remain available for investigation. Their changes are report-only.
- A3 applies this scope and records the versioned baseline.

## Evidence

- [Original CI gate](0007-pinned-baseline-ci-gate.md) · [Calibration decision](0012-calibrate-the-judge.md)
- [Held-out agreement and interpretation (#18)](https://github.com/HelderSousa07/rag-eval-lab/pull/18)

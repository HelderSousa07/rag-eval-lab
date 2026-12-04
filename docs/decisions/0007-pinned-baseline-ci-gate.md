# 0007: Gate regressions against a pinned run in CPU CI

**Status:** accepted (2026-12-03, wave 2)

## Context

Full baseline evaluations use local models. CI needs a reproducible check from committed evidence. A later partial run can share the baseline config hash, and stored aggregates can stay unchanged after case scores change.

## Decision

Load the run ID pinned in `results/baseline.json` and verify its hash and aggregates. Reject a stale config hash or a case list that differs from Golden v1. Recompute retrieval scores from saved rankings and rebuild the aggregates from the cases. Compare the recomputed retrieval and judge aggregates overall and by type. Fail when a reference score disappears or drops by more than 3 percentage points.

## Consequences

- CI can validate the saved evidence on CPU while model scoring stays local.
- A newer checkpoint cannot replace the pinned run. Exactly 3 percentage points of decline passes.
- The gate validates stored judge scores through their aggregates. Changes to the model or judge behavior require a fresh evaluation to produce new scores.

## Evidence

- [Baseline pin and gate review (#11)](https://github.com/HelderSousa07/rag-eval-lab/pull/11) · [Baseline reference](../../results/baseline.json) · [Gate and doctored-run tests](../../tests/test_gate.py)

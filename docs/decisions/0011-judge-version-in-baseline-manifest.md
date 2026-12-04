# 0011: Record judge version in the baseline manifest

**Status:** accepted (2026-12-04, wave 3)

## Context

The frozen run contract already records a judge model tag in `RagConfig`. The config hash covers those declared fields. A separate judge version is evaluation provenance, and the baseline manifest can carry metadata outside the run contract.

## Decision

Keep the judge version outside the frozen `RagConfig` and `Run` schemas. Record the version in `results/baseline.json` when publishing a versioned baseline and keep the manifest tied to the run that produced its scores.

## Consequences

- Adding version provenance to the manifest preserves the config hash and compatibility with saved runs.
- The current manifest has a run ID, config hash and aggregate scores. Readers can follow the run ID to the judge model tag. An explicit judge version entry is still pending.

## Evidence

- [Frozen config and run schemas](../../src/rag_eval_lab/contracts.py)
- [Baseline manifest shape and pinning (#11)](https://github.com/HelderSousa07/rag-eval-lab/pull/11) · [Current baseline manifest](../../results/baseline.json)

## Calibration update

Calibration now defines judge v2. Its calibration runs identify the version by the `-v2` suffix under the existing run contract. A3 will record the v2 baseline in the manifest. [Calibration decision](0012-calibrate-the-judge.md) · [CI gate scope](0013-ci-gate-scope.md)

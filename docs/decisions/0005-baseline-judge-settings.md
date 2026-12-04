# 0005: Use a separate model family for the baseline judge

**Status:** accepted (2026-12-03 UTC, wave 2)

## Context

The generator is Qwen. Using another family for evaluation reduces the risk of the judge favoring output from its own family. Gemma's default thinking also increased the runtime on the local GPU, and DeepEval's Ollama wrapper did not forward the thinking setting.

## Decision

Use `gemma4:e4b` to judge answers from `qwen3:8b` for the baseline. Send temperature 0 and `think=False`, and request the JSON schema for each metric. Include the effective settings in the judge cache identity.

## Consequences

- On the single-case check in PR #9, disabling thinking reduced the time for six metrics from about 195 s to 71 s. Contextual precision on that case moved from 0.25 to 1.0.
- A timing improvement can accompany a change in judge behavior. The baseline records the setting used for that run. Calibration will determine the final judge choice.

## Evidence

- [Runner implementation, timing and score comparison (#9)](https://github.com/HelderSousa07/rag-eval-lab/pull/9)
- [Baseline model tags](../../configs/baseline.yaml) · [Judge setup and cache identity](../../src/rag_eval_lab/run.py)

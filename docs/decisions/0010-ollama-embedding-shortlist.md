# 0010: Use the Ollama embedding shortlist for the matrix

**Status:** accepted (2026-12-04, wave 3)

## Context

The embedding experiment compares multilingual retrieval with the English-only comparison on the same English corpus. The original shortlist included `multilingual-e5`. No official Ollama model for it was available for the experiment, so using it would have required a different distribution path.

## Decision

Use `bge-m3` and `nomic-embed-text` for the retrieval matrix, with `bge-m3` as the baseline embedding. Drop `multilingual-e5` from this experiment.

## Consequences

- Both arms use the same local Ollama embedding interface.
- The matrix can compare these two models across the same chunk sizes and retrieval modes. Its evidence covers that pair of models.

## Evidence

- The first Nomic comparison uses the same pipeline for the English-embedding mutation. [PR #10](https://github.com/HelderSousa07/rag-eval-lab/pull/10)
- The published grid documents the two models used. [PR #14](https://github.com/HelderSousa07/rag-eval-lab/pull/14) · [Matrix results](../../results/matrix/matrix_v1.md)

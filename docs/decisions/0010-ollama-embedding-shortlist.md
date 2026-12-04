# 0010: Use the Ollama embedding shortlist for the matrix

**Status:** accepted (2026-12-04, wave 3)

## Context

The matrix compares a multilingual embedding model with an English-only embedding model on the same English corpus. The original shortlist included `multilingual-e5`. A check on 2026-12-04 found community uploads and no official library entries for `multilingual-e5` or its `-small`, `-base`, `-large` and `-large-instruct` variants. [Official Ollama library](https://ollama.com/library) · [Ollama model search](https://ollama.com/search?q=multilingual-e5-large)

## Decision

Use `bge-m3` and `nomic-embed-text` for the retrieval matrix, with `bge-m3` as the baseline embedding. Drop `multilingual-e5` from this experiment.

## Consequences

- Both arms use the same local Ollama embedding interface.
- The matrix compares both models across the same chunk sizes and retrieval modes. With one model per arm, language coverage and the quality of the particular models are confounded.

## Evidence

- The first Nomic comparison uses the same pipeline for the English-embedding mutation. [PR #10](https://github.com/HelderSousa07/rag-eval-lab/pull/10)
- The published grid documents the two models used. [PR #14](https://github.com/HelderSousa07/rag-eval-lab/pull/14) · [Matrix results](../../results/matrix/matrix_v1.md)

# 0003: Label relevance by document and heading anchor

**Status:** accepted (2026-12-01, wave 1)

## Context

The same documentation section can yield several overlapping chunks. Changing chunk size or overlap changes those chunks, so chunk-level relevance labels would tie the golden set to one index configuration.

## Decision

Identify a relevant section by `doc`, the path inside the pinned corpus, and `heading`, the heading anchor. Store chunk IDs in retrieved evidence for reconstruction. Score the ranked results by section, keeping the first occurrence and assigning consecutive section ranks before applying the cutoff.

## Consequences

- The same relevance labels work across chunking configurations.
- Retrieving multiple chunks from one relevant section earns credit once. A multi-hop question still requires the distinct sections in its relevance labels.
- A chunk can earn section credit even if its excerpt omits the answer. In the chunk-size matrix, two configurations can credit the same section while exposing different evidence.
- The parser must give each section a unique anchor within its page.

## Evidence

- Section identity is defined in [contracts.py](../../src/rag_eval_lab/contracts.py), and the handling of anchors is documented in [PR #2](https://github.com/HelderSousa07/rag-eval-lab/pull/2).
- Deduplication before ranking, cutoff behavior and partial recall for multi-hop cases are covered by [PR #3](https://github.com/HelderSousa07/rag-eval-lab/pull/3) and the [retrieval metric tests](../../tests/test_retrieval_metrics.py).
- The matrix varies chunk size and overlap with the section labels fixed. [PR #14](https://github.com/HelderSousa07/rag-eval-lab/pull/14)

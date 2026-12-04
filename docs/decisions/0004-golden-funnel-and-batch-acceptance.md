# 0004: Build Golden v1 after a stratified batch review

**Status:** accepted (2026-12-02, wave 1)

## Context

Generated questions and reference answers can contain errors that automated filters miss. Reviewing the entire pool by hand would require reviewing 402 candidates after deduplication.

## Decision

Generate, filter and deduplicate candidates before human review. Draw 40 with seed 42, taking 10 at random from each question type. For the batch acceptance rule (AQL), weight each type's acceptance rate by its share of the filtered pool and require at least 85%. Build Golden v1 from accepted reviewed cases and seeded draws that fill each type's quota. Keep rejected cases and known filter misses out.

## Consequences

- Every type contributes the same number of reviewed cases. Larger types carry more weight in the batch decision.
- The owner accepted 40 of 40 sampled cases. Golden v1 contains 140 cases, including 40 reviewed by the owner and 100 admitted through the batch draw.
- The artifacts preserve which cases received individual review and which were covered by batch approval.

## Evidence

- [Candidate filtering and deduplication (#4)](https://github.com/HelderSousa07/rag-eval-lab/pull/4)
- [Seeded review sample and weighted rule (#5)](https://github.com/HelderSousa07/rag-eval-lab/pull/5)
- [Batch decision and Golden v1 (#6)](https://github.com/HelderSousa07/rag-eval-lab/pull/6) · [Golden v1 data](../../data/golden/golden_v1.jsonl)

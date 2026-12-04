# 0006: Keep the default faithfulness setting until calibration

**Status:** accepted (2026-12-03, wave 2)

## Context

The evidence-only prompt rule is meant to keep answer claims grounded in retrieved excerpts. The baseline uses DeepEval's default `penalize_ambiguous_claims=False`, under which an unsupported claim can count as faithful when the excerpts do not contradict it. The human rubric requires support for every claim.

## Decision

Keep the baseline faithfulness setting through the mutation study. Evaluate stricter handling of ambiguous claims during calibration against the human rubric.

## Consequences

- Removing the evidence-only rule reduced mean faithfulness from 93.61% to 92.21% on 30 scored pairs. The 1.40 percentage-point drop fell below the mutation suite's 5-point threshold.
- The mutation miss is evidence of a limitation in this baseline judge setting. The separately recorded refusal diagnostic tests a different behavior.

## Evidence

- [Mutation results and review (#10)](https://github.com/HelderSousa07/rag-eval-lab/pull/10) · [Paired mutation table](../../results/mutations/mutations_v1.md)
- [Human faithfulness rubric (#12)](https://github.com/HelderSousa07/rag-eval-lab/pull/12) · [Labeling sheet source](../../src/rag_eval_lab/labels.py)

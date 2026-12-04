# 0012: Calibrate judge v2 on development labels

**Status:** accepted (2026-12-04, wave 3)

## Context

We compared five judge variants on the same 20 dev answers at a 0.5 pass threshold. Each cell gives Cohen’s κ and recall on human failures.

| Variant | Change | Correctness κ (fail recall) | Faithfulness κ (fail recall) |
| --- | --- | ---: | ---: |
| v1 | `gemma4:e4b`, thinking off, temperature 0 | 0.355 (0.33) | 0.055 (0.08) |
| faith-penalize | Penalize ambiguous claims | 0.355 (0.33) | −0.023 (0.69) |
| strict-correctness | Stricter GEval instructions | 0.368 (0.44) | 0.055 (0.08) |
| think | Enable thinking | 0.255 (0.33) | −0.102 (0.00) |
| big-judge | `gemma4:12b` | 0.368 (0.44) | 0.000 (0.00) |

The dev sweep tried thresholds from 0.1 to 0.9 in 0.1 increments, with and without the 3 rule-filled refusals. For v1 correctness, κ rose from 0.35 across 0.2–0.6 to 0.60 at 0.8, with fail recall 0.78. V1 faithfulness κ never exceeded 0.11. With `faith-penalize`, faithfulness κ rose from −0.02 at 0.5 to 0.34 at 0.8, or from 0.16 to 0.60 with the refusal rows excluded. The variant scored all 3 refusals as faithfulness failures. The sweep was used to choose between 0.5 and 0.8 on this small sample.

Every v1 disagreement on dev was a human failure the judge passed. For correctness, 4 answers missed key points yet scored 0.6–0.7 and 2 gave wrong code examples. For faithfulness, 10 answers made unsupported, uncontradicted claims and 2 passed despite the judge identifying the issue. The large judge passed every dev answer on faithfulness at 0.5 and averaged 100 s per case. It was dropped on dev.

## Decision

Keep `gemma4:e4b`, thinking off, and v1’s correctness instructions. For v2, set the correctness and faithfulness pass thresholds to 0.8 and use `penalize_ambiguous_claims=True` for faithfulness. Score refusals on answerable cases as correctness 0 and faithfulness 1 by rubric, with no judge call for either metric. Freeze these settings, then judge the 20 held-out test cases once.

## Consequences

- On test, correctness κ rose from 0.211 to 0.444 and fail recall from 0.25 to 0.50.
- Faithfulness κ improved on dev from 0.055 to 0.765. The gain did not generalize. On test κ fell from 0.100 to 0.000. Fail recall rose from 0.10 to 0.60, but v2 also failed 6 of the 10 answers the owner passed.
- Report agreement with and without the rubric-scored refusals. The owner's self-agreement reference awaits the blind relabel.

## Evidence

- [Dev sweep, disagreements and one held-out evaluation (#18)](https://github.com/HelderSousa07/rag-eval-lab/pull/18)
- [Saved calibration runs](../../results/calibration/runs/) · [Thresholds](../../src/rag_eval_lab/calibration.py)

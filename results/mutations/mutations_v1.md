# Evaluator mutations v1

Baseline run: `20261203T065921Z-21beb7875a2d-590abc`.
Detection requires a drop of at least 5 percentage points.
Means use paired scores. The table's primary metrics are undefined on unanswerable cases.
Elapsed wall time: 1224.7 s, including index builds if needed.

| Mutation | Metric | Rationale | Scored pairs | Baseline | Mutated | Drop (pp) | Detected |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| top-k-1 | recall@5 → recall@1 | One chunk can omit relevant sections, especially for multi-hop questions. | 119/119 | 66.39% | 37.82% | +28.57 | Yes |
| retrieval-off | hit@5 | Empty retrieval cannot hit a relevant section. | 119/119 | 68.07% | 0.00% | +68.07 | Yes |
| english-embedding | recall@5 (cross_lingual) | Portuguese queries may lose relevant English sections. | 28/28 | 57.14% | 32.14% | +25.00 | Yes |
| no-grounding | faithfulness | With penalize_ambiguous_claims=False, faithfulness counts unsupported claims as faithful when the excerpts do not contradict them. | 30/30 | 93.61% | 92.21% | +1.40 | No |
| shuffled-context | correctness | Evidence for other questions can lead to incorrect answers. | 30/30 | 80.00% | 7.00% | +73.00 | Yes |
| temperature-1-5 | correctness | Higher temperature can introduce factual errors. The qwen3:8b Modelfile caps sampling at top_k 20 and top_p 0.95. | 30/30 | 80.00% | 82.00% | -2.00 | No |

Correct refusals for `no-grounding` were 10/10 at baseline and 9/10 after mutation, using stored refusal flags. The prompt retains the refusal rule. One case changes this rate by 10 p.p.

Generation subset (seed 42, 10 per type): `fact-0040`, `fact-0009`, `fact-0110`, `fact-0091`, `fact-0083`, `fact-0049`, `fact-0037`, `fact-0167`, `fact-0183`, `fact-0224`, `mhop-0204`, `mhop-0019`, `mhop-0216`, `mhop-0161`, `mhop-0010`, `mhop-0009`, `mhop-0196`, `mhop-0020`, `mhop-0228`, `mhop-0099`, `xl-0040`, `xl-0003`, `xl-0036`, `xl-0014`, `xl-0044`, `xl-0042`, `xl-0049`, `xl-0030`, `xl-0015`, `xl-0032`, `unans-0054`, `unans-0027`, `unans-0001`, `unans-0022`, `unans-0042`, `unans-0032`, `unans-0020`, `unans-0013`, `unans-0016`, `unans-0051`.

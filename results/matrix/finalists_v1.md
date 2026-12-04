# Judged finalists v1

The two best retrieval configs by recall@5, generated on all 140 golden cases and judged with
judge v2 on correctness and faithfulness, against the v2 baseline.
Pass rates use v2's thresholds (0.8).
Failures are answerable cases below the correctness threshold: retrieval failures when recall@5 is
below 1, generation failures when it is 1.

| Config | Hit@5 | Recall@5 | Correctness | Correct (≥ 0.8) | Faithfulness | Faithful (≥ 0.8) | Correct refusals | False refusals | Retrieval failures | Generation failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c1000-bge-m3-dense-k5 (baseline) | 68.1% | 66.4% | 0.802 | 71.4% | 0.597 | 29.4% | 100.0% | 6.7% | 27 | 7 |
| c2000-bge-m3-hybrid-k5 | 80.7% | 78.6% | 0.854 | 78.2% | 0.608 | 33.6% | 100.0% | 2.5% | 16 | 10 |
| c1000-bge-m3-hybrid-k5 | 80.7% | 77.7% | 0.842 | 78.2% | 0.620 | 31.9% | 95.2% | 4.2% | 17 | 9 |

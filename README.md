# rag-eval-lab

A local, zero-cost RAG evaluation harness that measures retrieval and checks an LLM judge against human labels on English and Portuguese questions about FastAPI.

[![CI](https://github.com/HelderSousa07/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/HelderSousa07/rag-eval-lab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)

## Judge calibration

![Held-out Cohen’s kappa for judge v1 and v2. Correctness moves from 0.211 to 0.444, and faithfulness moves from 0.100 to 0.000.](docs/img/judge-calibration-test.png)

*20 held-out answers. The owner's self-agreement reference is pending the blind relabel around 2026-12-10.* [Calibration evidence](https://github.com/HelderSousa07/rag-eval-lab/pull/18)

| Result | Value |
| --- | ---: |
| Overall recall@5, retrieval baseline → best top-5 configuration | 66.4% → 78.6% |
| Held-out correctness κ, judge v1 → v2 | 0.211 → 0.444 |
| Held-out faithfulness κ, judge v1 → v2 | 0.100 → 0.000 |
| Full v2 baseline run | TODO(A3) |
| Full v2 finalist run | TODO(A3) |

## Test pyramid

```text
            / E2E · LLM judge \
        / Integration · saved-run CI \
    / Unit · section-level retrieval metrics \
```

## Quickstart

With [uv](https://docs.astral.sh/uv/) installed, run from the repository root. These commands use saved results and run on CPU.

```sh
uv sync --locked
uv run python -m pytest
uv run python -m rag_eval_lab.report results/runs/20261203T065921Z-21beb7875a2d-590abc.json --final --out .cache/report-preview
```

Open `.cache/report-preview/index.html`. **TODO(A3)** Switch the run path to the v2 baseline after A3 merges.

<details>
<summary>Regenerate the held-out PNG</summary>

With Chrome installed, add `--png .cache/report-preview` to the report command above. Copy `.cache/report-preview/judge-calibration-test.png` to `docs/img/`.

</details>

## Methodology

- **Golden set.** 490 generated → 453 passed filters → 402 after deduplication. The owner accepted 40 of 40 in a stratified review. Golden v1 contains 140 cases. [Funnel](data/golden/funnel_v1.json)
- **Retrieval.** Score document sections by hit rate, recall, MRR and nDCG across 14 configurations. [Matrix](results/matrix/matrix_v1.md)
- **Calibration.** Tune on 20 dev labels and evaluate once on 20 test labels. Compare judge and human ratings with Cohen’s κ and recall on human failures. [Calibration ADR](docs/decisions/0012-calibrate-the-judge.md)

## Three findings

1. On the best configuration, increasing k from 5 to 10 raised overall recall to 83.2%. Cross-lingual recall stayed at 57.1%. [Matrix](results/matrix/matrix_v1.md)
2. Correctness fail recall rose from 25% to 50% on test. Faithfulness reached κ 0.765 on dev and fell to 0.000 on test. [Held-out evaluation](https://github.com/HelderSousa07/rag-eval-lab/pull/18)
3. The evaluator caught 4 of 6 mutations. Shuffling context reduced mean correctness from 80% to 7%. [Mutation results](results/mutations/mutations_v1.md)

## Limitations

One reviewer labeled the cases. Thresholds were chosen on 20 dev answers and evaluated on 20 test answers. Faithfulness showed no agreement beyond chance on test (κ 0.000) and is diagnostic only. Section credit can include chunks that omit the answer.

Judge version lives outside the run contract, in the `-v2` run ID suffix and A3's `results/baseline.json` manifest. A3 limits blocking checks to deterministic retrieval metrics and correctness. [Judge version](docs/decisions/0011-judge-version-in-baseline-manifest.md) · [CI scope](docs/decisions/0013-ci-gate-scope.md)

## How this was built

The owner defined the specs and acceptance criteria and served as the human oracle. Agents implemented and cross-reviewed the work. [Decision records](docs/decisions/)

[Leia em português](README.pt-BR.md)

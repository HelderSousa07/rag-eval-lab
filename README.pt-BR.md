# rag-eval-lab

Laboratório local e sem custo para medir a recuperação e calibrar um juiz LLM em perguntas sobre FastAPI, em inglês e português.

[![CI](https://github.com/HelderSousa07/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/HelderSousa07/rag-eval-lab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)

## Calibração do juiz

![Kappa no teste. Correção sobe de 0,211 para 0,444 e fidelidade cai de 0,100 para 0,000.](docs/img/judge-calibration-test.png)

*20 respostas de teste. A concordância do avaliador consigo mesmo aguarda a nova rotulagem às cegas, por volta de 10/12/2026.* [Evidências da calibração](https://github.com/HelderSousa07/rag-eval-lab/pull/18)

## Baseline v2 e melhor finalista

Baseline v2 com hit@5 de 0,681, recall@5 de 0,664, fidelidade diagnóstica de 0,597 e 100,0% de recusas corretas.

| Métrica | Baseline v2 | `c2000-bge-m3-hybrid-k5` |
| --- | ---: | ---: |
| Recall@5 | 66,4% | 78,6% |
| Correção média | 0,802 | 0,854 |
| Respostas corretas (≥ 0,8) | 71,4% (85/119) | 78,2% (93/119) |
| Falhas de recuperação / geração (< 0,8) | 27 / 7 | 16 / 10 |
| Recusas indevidas | 6,7% | 2,5% |

## Pirâmide de testes

```text
            / E2E · juiz LLM \
        / Integração · CI com execuções salvas \
    / Unitários · métricas de recuperação por seção \
```

## Início rápido

Rode estes comandos em CPU na raiz do repositório. [Instalar o uv](https://docs.astral.sh/uv/)

```sh
uv sync --locked
uv run python -m pytest
uv run python -m rag_eval_lab.report results/runs/20261204T220807Z-21beb7875a2d-21f79d-v2.json --final --out .cache/report-preview
```

Abra `.cache/report-preview/index.html`.

<details>
<summary>Gerar novamente o PNG do teste</summary>

Com o Chrome instalado, acrescente `--png .cache/report-preview` ao comando do relatório acima. Copie `.cache/report-preview/judge-calibration-test.png` para `docs/img/`.

</details>

## Metodologia

- **Conjunto de referência.** 490 geradas → 453 após o filtro → 402 únicas. Revisão estratificada aprovou 40/40. Golden v1 tem 140 casos. [Funil](data/golden/funnel_v1.json)
- **Recuperação.** Taxa de acerto, recall, MRR e nDCG por seção em 14 configurações. [Matriz](results/matrix/matrix_v1.md)
- **Calibração.** Ajuste em dev e teste único. Usamos κ de Cohen e recall das falhas humanas. [ADR de calibração](docs/decisions/0012-calibrate-the-judge.md)

## Três achados

1. A busca melhor deslocou parte do gargalo para a geração. Aumentaram as falhas com recall completo. [Finalistas](https://github.com/HelderSousa07/rag-eval-lab/blob/82628dd107fa94ea21d7fdd40dcd57799380daad/results/matrix/finalists_v1.md)
2. O recall das falhas de correção subiu de 25% para 50% no teste. O κ de fidelidade chegou a 0,765 em dev e caiu para 0,000 no teste. [Avaliação no teste](https://github.com/HelderSousa07/rag-eval-lab/pull/18)
3. O avaliador detectou 4 de 6 mutações. Embaralhar o contexto reduziu a correção de 80% para 7%. [Resultados das mutações](results/mutations/mutations_v1.md)

## Limitações

Um avaliador rotulou os casos. Os limiares vieram de 20 respostas de dev e foram avaliados em 20 de teste. Fidelidade é diagnóstico (κ 0,000 no teste). Um trecho pode pontuar pela seção mesmo sem conter a resposta.

A versão do juiz fica fora do contrato, no sufixo `-v2` do ID da execução e no manifesto `results/baseline.json`. Só recuperação determinística e correção bloqueiam o CI. [Versão do juiz](docs/decisions/0011-judge-version-in-baseline-manifest.md) · [Escopo do CI](docs/decisions/0013-ci-gate-scope.md)

## Como foi feito

O responsável definiu as especificações, os critérios de aceite e os rótulos de referência. Agentes implementaram e revisaram. [Registros de decisão](docs/decisions/)

[Read in English](README.md)

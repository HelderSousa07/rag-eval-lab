# rag-eval-lab

Laboratório local e sem custo para medir a recuperação e calibrar um juiz LLM em perguntas sobre FastAPI, em inglês e português.

[![CI](https://github.com/HelderSousa07/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/HelderSousa07/rag-eval-lab/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)

## Calibração do juiz

![Kappa no teste. Correção sobe de 0,211 para 0,444 e fidelidade cai de 0,100 para 0,000.](docs/img/judge-calibration-test.png)

*20 respostas de teste. A autoconsistência do avaliador será medida na nova rotulagem às cegas, por volta de 10/12/2026.* [Evidências da calibração](https://github.com/HelderSousa07/rag-eval-lab/pull/18)

| Resultado | Valor |
| --- | ---: |
| Recall@5 geral, baseline → melhor configuração | 66,4% → 78,6% |
| κ de correção no teste, juiz v1 → v2 | 0,211 → 0,444 |
| κ de fidelidade no teste, juiz v1 → v2 | 0,100 → 0,000 |
| Execução completa do baseline com v2 | TODO(A3) |
| Execução completa do finalista com v2 | TODO(A3) |

## Pirâmide de testes

```text
            / E2E · juiz LLM \
        / Integração · CI com execuções salvas \
    / Unitários · métricas de recuperação por seção \
```

## Início rápido

Instale o uv e rode na raiz do repositório. São comandos em CPU com resultados salvos. [Instalar o uv](https://docs.astral.sh/uv/)

```sh
uv sync --locked
uv run python -m pytest
uv run python -m rag_eval_lab.report results/runs/20261203T065921Z-21beb7875a2d-590abc.json --final
```

Abra [o relatório](results/report/index.html).

## Metodologia

- **Conjunto de referência.** 490 perguntas geradas → 453 após o filtro → 402 após deduplicação. Amostra estratificada com 40 de 40 aprovadas. Golden v1 com 140 casos. [Funil](data/golden/funnel_v1.json)
- **Recuperação.** Taxa de acerto, recall, MRR e nDCG por seção em 14 configurações. [Matriz](results/matrix/matrix_v1.md)
- **Calibração.** Ajuste em 20 rótulos de dev e teste único em 20. Medidas de κ de Cohen e recall das falhas humanas. [ADR de calibração](docs/decisions/0012-calibrate-the-judge.md)

## Três achados

1. Com k=10, o recall geral chegou a 83,2% e o das perguntas em português ficou em 57,1%. [Matriz](results/matrix/matrix_v1.md)
2. O recall das falhas de correção subiu de 25% para 50% no teste. O κ de fidelidade chegou a 0,765 em dev e caiu para 0,000 no teste. [Avaliação no teste](https://github.com/HelderSousa07/rag-eval-lab/pull/18)
3. O avaliador detectou 4 de 6 mutações. Embaralhar o contexto reduziu a correção média de 80% para 7%. [Resultados das mutações](results/mutations/mutations_v1.md)

## Limitações

Uma pessoa rotulou os casos. Acertar a seção pode dar crédito a um trecho sem a resposta. No A3, só recuperação e correção bloquearão o CI. As demais métricas ficam no relatório. [Escopo do CI](docs/decisions/0013-ci-gate-scope.md)

## Como foi feito

O responsável definiu as especificações, os critérios de aceite e os rótulos de referência. Agentes implementaram e revisaram. [Registros de decisão](docs/decisions/)

[Read in English](README.md)

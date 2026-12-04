# 0002: Build the RAG pipeline directly in Python

**Status:** accepted (2026-12-01, wave 1)

## Context

The project evaluates retrieval and generation separately. The runner needs to see the ranked chunks, the exact excerpts in the prompt, and the answer produced from them. The same retrieval path has to serve the question CLI, controlled experiments and the evaluation runner.

## Decision

Implement chunking, retrieval and prompt construction in Python. Use `qdrant-client` in local mode and call Ollama directly for embeddings and generation. Keep LangChain and LlamaIndex out of the pipeline.

## Consequences

- The code exposes the section text, ranking and prompt at the points where the evaluator needs them.
- Tests can inject an embedder and exercise dense and hybrid retrieval on CPU.
- The project owns the chunking, index lifecycle and prompt assembly code, including how an interrupted index build is handled.

## Evidence

- The implementation and its review cover local Qdrant, dense and hybrid queries, and CPU tests for index rebuilds. [PR #2](https://github.com/HelderSousa07/rag-eval-lab/pull/2)
- The direct implementation and its declared dependencies are in [rag.py](../../src/rag_eval_lab/rag.py) and [pyproject.toml](../../pyproject.toml).

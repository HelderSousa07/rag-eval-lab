# AGENTS.md

Rules for every AI agent working in this repository (Claude Code, Codex, Antigravity). `CLAUDE.md` only points here.

## What this project is

`rag-eval-lab` is a local, zero-cost evaluation harness for RAG. The chatbot is only the *system under test*: it answers developer questions (in English or Portuguese) from the English FastAPI docs. The evaluation is the product:

- retrieval metrics kept apart from generation metrics;
- an LLM judge calibrated against human labels;
- regression gates in CI.

The plan of record is `PLANO.md` (Portuguese) in the workspace root. It is kept outside version control; if you cannot see it, ask the orchestrator. Scope changes go through the project owner.

## Hard rules

- **Confidentiality.** Never reference any employer, employer project or work product: not in code, data, commits, PRs, issues or comments. The repository will be public with its full history.
- **Everything local, zero API cost.** Models run on Ollama; Qdrant runs in local mode (`QdrantClient(path=...)`). No paid APIs, no cloud keys.
- **Contracts are frozen.** `src/rag_eval_lab/contracts.py` defines the shape of `configs/*.yaml`, `data/golden/*.jsonl`, `results/runs/*.json` and `data/human_labels/*.csv`. Changing a contract needs the owner's approval: stop and ask the orchestrator.
- **Stay in your files.** Touch only the files your task owns. Dependencies are pinned in `pyproject.toml`/`uv.lock`; a dependency change is its own small PR, never part of a feature PR.
- **One GPU job at a time.** The machine has one 8 GB GPU. Before running anything on Ollama or embeddings, claim the `Fila da GPU` note on the Maestri canvas; release it when done. Writing code in parallel is fine.
- **Repository language is English** (code, comments, docs, commits). `README.pt-BR.md` is the only Portuguese file.

## Commands

```sh
uv sync                                   # install
uv run pytest                             # fast tests (no LLM); this is what CI runs
uv run pytest -m llm                      # tests that need a local Ollama model
uv run ruff check . && uv run ruff format --check .
uv run python -m rag_eval_lab.corpus      # download the pinned corpus into data/corpus/
```

Set `DEEPEVAL_TELEMETRY_OPT_OUT=YES` when running DeepEval.

## Conventions

- Python 3.12, package in `src/rag_eval_lab/`, tests in `tests/`.
- Tests that call an LLM are marked `@pytest.mark.llm`; everything else must run on CPU in CI.
- Sections are identified by `doc` (page path inside the corpus) + `heading` (the `{ #anchor }` id). Never by chunk id: chunking changes between experiments.
- Generated or downloaded data (`data/corpus/`, `data/qdrant/`) is never committed.
- Commit and PR messages say what changed and why.

## Pull requests

Every change goes through a PR. Fill in `.github/pull_request_template.md`, including **Case study notes**: numbers, what broke or was redone, review findings. Keep that section factual; it becomes the public write-up.

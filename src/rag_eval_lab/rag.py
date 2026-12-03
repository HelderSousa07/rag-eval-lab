"""The system under test: chunk the sections, index them in local Qdrant, retrieve, and answer with Ollama.

Each config gets its own index under data/qdrant/<config_hash>/, so experiments never share one.
"""

from __future__ import annotations

import shutil
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path

import ollama
from qdrant_client import QdrantClient, models

from rag_eval_lab.contracts import RagConfig, RetrievedChunk, config_hash
from rag_eval_lab.sections import DocSection, load_sections

QDRANT_DIR = Path(__file__).resolve().parents[2] / "data" / "qdrant"
COLLECTION = "chunks"
COMPLETE = "ingest-complete"  # marker file inside an index folder
BM25 = "Qdrant/bm25"  # fastembed sparse model; qdrant-client runs it locally

Embed = Callable[[list[str]], list[list[float]]]

# Fixed refusal sentences, so the refusal rate can be measured by exact match.
REFUSAL = {
    "en": "I don't know: the documentation provided does not answer this.",
    "pt": "Não sei: a documentação fornecida não responde a isso.",
}

_ANSWER_RULES = (
    "- Answer in the language of the question (English or Portuguese).\n"
    "- If the excerpts do not answer the question, reply with exactly this sentence and nothing else:\n"
    f'  English question: "{REFUSAL["en"]}"\n'
    f'  Portuguese question: "{REFUSAL["pt"]}"\n'
    "- Be concise. Include a short code example when the excerpts support one."
)
PROMPTS = {
    "v1": (
        "You answer questions about FastAPI using only the documentation excerpts given below.\n"
        "Rules:\n"
        "- Use only the excerpts. Do not use outside knowledge.\n" + _ANSWER_RULES
    ),
    "no-grounding": "You answer questions about FastAPI.\nRules:\n" + _ANSWER_RULES,
}


def chunk_sections(sections: Iterable[DocSection], size: int, overlap: int) -> list[dict]:
    """Character windows inside each section, so a chunk never spans two sections.

    Each chunk's text starts with "<page title> > <section title>", which puts the topic into chunks
    whose body never names it. The prefix does not count toward `size`.
    """
    page_titles: dict[str, str] = {}
    chunks = []
    for s in sections:
        page_titles.setdefault(s.doc, s.title)  # the first heading of a page is its title
        prefix = s.title if s.level == 1 else f"{page_titles[s.doc]} > {s.title}"
        # shortcut: cuts at fixed character offsets, mid-word; split on paragraphs if it hurts retrieval
        for i, start in enumerate(range(0, len(s.text), size - overlap)):
            chunks.append(
                {
                    "doc": s.doc,
                    "heading": s.heading,
                    "chunk_id": f"{s.doc}#{s.heading}:{i}",
                    "text": f"{prefix}\n\n{s.text[start : start + size]}",
                }
            )
            if start + size >= len(s.text):
                break
    return chunks


def ollama_embed(model: str) -> Embed:
    return lambda texts: ollama.embed(model=model, input=texts)["embeddings"]


def index_path(config: RagConfig) -> Path:
    return QDRANT_DIR / config_hash(config)


_CLIENTS: dict[Path, QdrantClient] = {}  # local mode locks the folder: one client per path


def _client(path: Path) -> QdrantClient:
    if path not in _CLIENTS:
        _CLIENTS[path] = QdrantClient(path=str(path))
    return _CLIENTS[path]


def close_clients() -> None:
    while _CLIENTS:
        _CLIENTS.popitem()[1].close()


def ingest(
    config: RagConfig,
    sections: list[DocSection] | None = None,
    embed: Embed | None = None,
    path: Path | None = None,
    batch: int = 32,
) -> int:
    """(Re)build the index for this config from scratch; returns the number of chunks."""
    chunks = chunk_sections(
        load_sections() if sections is None else sections, config.chunk_size, config.chunk_overlap
    )
    embed = embed or ollama_embed(config.embedding_model)
    path = path or index_path(config)
    if client := _CLIENTS.pop(path, None):
        client.close()
    # Qdrant's delete_collection ignores files it cannot remove (Windows), so stale points could survive
    if path.exists():
        shutil.rmtree(path)  # raises if anything is left: never reuse a half-deleted index
    client = _client(path)
    for i in range(0, len(chunks), batch):
        part = chunks[i : i + batch]
        dense = embed([c["text"] for c in part])
        if i == 0:
            client.create_collection(
                COLLECTION,
                vectors_config={"dense": models.VectorParams(size=len(dense[0]), distance="Cosine")},
                sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)}
                if config.hybrid
                else None,
            )
        client.upsert(
            COLLECTION,
            [
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
                    vector={"dense": d}
                    | ({"bm25": models.Document(text=c["text"], model=BM25)} if config.hybrid else {}),
                    payload=c,
                )
                for c, d in zip(part, dense, strict=True)
            ],
        )
    (path / COMPLETE).touch()  # written last: an interrupted ingest leaves no marker
    return len(chunks)


def retrieve(
    question: str, config: RagConfig, embed: Embed | None = None, path: Path | None = None
) -> list[tuple[RetrievedChunk, str]]:
    """Top-k chunks with their text, from a complete index of this config."""
    path = path or index_path(config)
    if not (path / COMPLETE).exists():
        raise RuntimeError(
            f"No complete index at {path}: run `python -m rag_eval_lab ingest --config <this config>`"
        )
    client = _client(path)
    dense = (embed or ollama_embed(config.embedding_model))([question])[0]
    if config.hybrid:
        query = dict(
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=config.top_k * 4),
                models.Prefetch(
                    query=models.Document(text=question, model=BM25), using="bm25", limit=config.top_k * 4
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
        )
    else:
        query = dict(query=dense, using="dense")
    points = client.query_points(COLLECTION, limit=config.top_k, with_payload=True, **query).points
    return [
        (
            RetrievedChunk(
                doc=p.payload["doc"],
                heading=p.payload["heading"],
                chunk_id=p.payload["chunk_id"],
                score=p.score,
            ),
            p.payload["text"],
        )
        for p in points
    ]


def build_messages(
    question: str, contexts: list[tuple[RetrievedChunk, str]], prompt_version: str
) -> list[dict]:
    excerpts = "\n\n".join(f"[{i}] {c.doc}#{c.heading}\n{text}" for i, (c, text) in enumerate(contexts, 1))
    return [
        {"role": "system", "content": PROMPTS[prompt_version]},
        {"role": "user", "content": f"Documentation excerpts:\n\n{excerpts}\n\nQuestion: {question}"},
    ]


# Generation settings that RagConfig does not hold; the eval runner keys its answer cache on them.
# think=False: qwen3 would otherwise spend seconds on a hidden reasoning trace.
GENERATION = {"think": False, "options": {"temperature": 0}}


def generate(
    question: str, contexts: list[tuple[RetrievedChunk, str]], config: RagConfig, settings: dict = GENERATION
) -> str:
    reply = ollama.chat(
        model=config.generator_model,
        messages=build_messages(question, contexts, config.prompt_version),
        **settings,
    )
    return reply.message.content.strip()


def answer(question: str, config: RagConfig) -> tuple[str, list[RetrievedChunk], float]:
    """(answer, retrieved chunks, latency in ms for retrieval + generation), for the ask CLI."""
    start = time.perf_counter()
    contexts = retrieve(question, config)
    text = generate(question, contexts, config)
    return text, [c for c, _ in contexts], (time.perf_counter() - start) * 1000

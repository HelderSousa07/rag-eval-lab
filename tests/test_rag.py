import hashlib
import re
from pathlib import Path

import pytest

from rag_eval_lab.contracts import load_config
from rag_eval_lab.rag import (
    COLLECTION,
    REFUSAL,
    _client,
    answer,
    build_messages,
    chunk_sections,
    ingest,
    retrieve,
)
from rag_eval_lab.sections import DocSection, load_sections

FIXTURES = Path(__file__).parent / "fixtures" / "sections"
BASELINE = load_config(Path(__file__).parents[1] / "configs" / "baseline.yaml")


def fake_embed(texts):
    """Deterministic bag-of-words hashing into 64 dims: shared words -> similar vectors."""
    vectors = []
    for t in texts:
        v = [0.0] * 64
        for w in re.findall(r"\w+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
        vectors.append(v)
    return vectors


def test_chunks_stay_inside_sections_with_overlap():
    sections = [
        DocSection("a.md", "a", "Page A", 1, "x" * 25),
        DocSection("a.md", "b", "Part B", 2, "y" * 10),
        DocSection("a.md", "c", "Empty", 2, ""),
    ]
    chunks = chunk_sections(sections, size=10, overlap=2)
    assert [c["chunk_id"] for c in chunks] == ["a.md#a:0", "a.md#a:1", "a.md#a:2", "a.md#b:0"]
    assert [c["text"] for c in chunks] == [
        "Page A\n\n" + "x" * 10,
        "Page A\n\n" + "x" * 10,  # starts at 8: overlap of 2
        "Page A\n\n" + "x" * 9,  # starts at 16, runs to the end
        "Page A > Part B\n\n" + "y" * 10,  # one window, no trailing overlap-only chunk
    ]


@pytest.mark.parametrize("hybrid", [False, True])
def test_index_round_trip(tmp_path, hybrid):
    config = BASELINE.model_copy(
        update={"hybrid": hybrid, "chunk_size": 200, "chunk_overlap": 20, "top_k": 2}
    )
    sections = load_sections(FIXTURES)
    n = ingest(config, sections, embed=fake_embed, path=tmp_path)
    assert n == ingest(config, sections, embed=fake_embed, path=tmp_path)  # re-ingest is idempotent
    assert _client(tmp_path).count(COLLECTION).count == n

    hits = retrieve("default None optional parameters", config, embed=fake_embed, path=tmp_path)
    assert len(hits) == 2
    top, text = hits[0]
    assert (top.doc, top.heading, top.chunk_id) == (
        "tutorial/query-params.md",
        "optional-parameters",
        "tutorial/query-params.md#optional-parameters:0",
    )
    assert text.startswith("Query Parameters > Optional parameters\n\n")


def test_prompt_carries_context_and_refusals():
    hits = [(r, "Query Parameters\n\nbody") for r in []]
    system, user = build_messages("Q?", hits, "v1")
    assert REFUSAL["en"] in system["content"] and REFUSAL["pt"] in system["content"]
    assert user["content"].endswith("Question: Q?")


@pytest.mark.llm
@pytest.mark.parametrize(
    "question",
    ["How do I declare an optional query parameter?", "Como declaro um parâmetro de query opcional?"],
)
def test_answer_end_to_end(question):
    text, retrieved, latency_ms = answer(question, BASELINE)
    assert text and text not in REFUSAL.values()
    assert any(c.doc == "tutorial/query-params.md" for c in retrieved)
    assert latency_ms > 0

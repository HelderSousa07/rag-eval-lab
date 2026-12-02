import numpy as np
import pytest

from rag_eval_lab.contracts import load_golden
from rag_eval_lab.golden_funnel import (
    PLAN,
    dedup,
    judge,
    passes,
    plan_candidates,
    to_case,
    write_jsonl,
)
from rag_eval_lab.sections import DocSection


@pytest.mark.parametrize(
    ("scores", "keep"),
    [
        ({"grounded": 4, "self_contained": 4, "realistic": 4}, True),
        ({"grounded": 5, "self_contained": 4, "realistic": 3}, True),  # mean 4, min 3
        ({"grounded": 5, "self_contained": 5, "realistic": 2}, False),  # mean 4 but one below 3
        ({"grounded": 4, "self_contained": 4, "realistic": 3}, False),  # mean 3.67
    ],
)
def test_cut_rule(scores, keep):
    assert passes(scores) is keep


def test_dedup_keeps_the_higher_scoring_case():
    emb = np.array([[1, 0], [0.99, 0.141], [0, 1]], dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    kept, dropped = dedup(["a", "b", "c"], emb, {"a": 4.0, "b": 4.67, "c": 4.0})
    assert kept == ["b", "c"]
    assert dropped == {"a": "b"}


def test_dedup_tie_breaks_on_id_and_keeps_distinct():
    emb = np.eye(3, dtype=np.float32)
    assert dedup(["x", "y", "z"], emb, dict.fromkeys("xyz", 4.0)) == (["x", "y", "z"], {})


def test_judge_retries_and_counts_invalid_json():
    replies = iter(
        [
            "not json",
            '{"grounded": 9, "self_contained": 4, "realistic": 4}',
            '{"grounded": 5, "self_contained": 4, "realistic": 4, "reason": "ok", "extra": 1}',
        ]
    )
    j, invalid = judge(lambda _: next(replies), "prompt")
    assert invalid == 2  # broken JSON and an out-of-range score
    assert (j.grounded, j.self_contained, j.realistic, j.reason) == (5, 4, 4, "ok")


def test_judge_gives_up_after_retries():
    j, invalid = judge(lambda _: "{", "prompt", retries=3)
    assert j is None and invalid == 3


def _sections():
    return [
        DocSection(f"p{i // 4}.md", f"h{i}", f"Title {i}", 2, "x" * (400 if i % 5 else 250))
        for i in range(600)
    ]


def test_plan_is_deterministic_and_well_formed():
    plan = plan_candidates(_sections())
    assert plan == plan_candidates(_sections())
    assert {t: sum(p["type"] == t for p in plan) for t in PLAN} == PLAN
    assert len({p["id"] for p in plan}) == len(plan)
    single = [p["sections"][0] for p in plan if p["type"] in ("factual", "cross_lingual")]
    assert len(set(single)) == len(single)  # factual and cross-lingual never share a source section
    for p in plan:
        if p["type"] == "multi_hop":
            a, b = p["sections"]
            assert a.doc == b.doc and a != b


def test_output_validates_against_the_contract(tmp_path):
    rows = [
        {
            "id": "fact-0001",
            "type": "factual",
            "language": "en",
            "question": "Q?",
            "expected_answer": "A.",
            "relevant_sections": [{"doc": "tutorial/query-params.md", "heading": "optional-parameters"}],
        },
        {
            "id": "xl-0001",
            "type": "cross_lingual",
            "language": "pt",
            "question": "P?",
            "expected_answer": "R.",
            "relevant_sections": [{"doc": "tutorial/cors.md", "heading": "use-corsmiddleware"}],
        },
        {
            "id": "unans-0001",
            "type": "unanswerable",
            "language": "pt",
            "question": "P?",
            "expected_answer": "Não cobre.",
            "relevant_sections": [],
        },
    ]
    scores = {"grounded": 5, "self_contained": 4, "realistic": 4}
    path = tmp_path / "out.jsonl"
    write_jsonl(path, [to_case(r, scores) for r in rows])
    cases = load_golden(path)
    assert [c.id for c in cases] == ["fact-0001", "xl-0001", "unans-0001"]
    assert all(c.origin == "synthetic" and c.review.status == "pending" for c in cases)

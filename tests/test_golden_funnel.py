import json
from types import SimpleNamespace

import numpy as np
import pytest

from rag_eval_lab import golden_funnel as gf
from rag_eval_lab.contracts import load_golden
from rag_eval_lab.golden_funnel import (
    PLAN,
    dedup,
    filter_scores,
    judge,
    judge_prompt,
    looks_truncated,
    passes,
    plan_candidates,
    relabel,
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


def test_dedup_tie_keeps_the_smaller_id():
    emb = np.array([[1, 0], [1, 0]], dtype=np.float32)
    assert dedup(["b", "a"], emb, {"a": 4.0, "b": 4.0}) == (["a"], {"b": "a"})


@pytest.mark.parametrize(
    ("text", "cut"),
    [
        ("The default behavior of `check_dir` in FastAPI is set to `", True),  # fact-0029, run 1
        ("For example, `StaticFiles(directory=", True),  # fact-0149, run 1
        ("Use the `--workers` flag in the `CMD` instruction, such as `CMD [", True),  # mhop-0009, run 1
        ('Mount it with `app.mount("/static", StaticFiles(directory="static"))`.', False),
        ("Set `response_model=None` in the decorator.", False),
        ("", True),
    ],
)
def test_truncation_check(text, cut):
    assert looks_truncated(text) is cut


def test_judge_retries_and_counts_invalid_json():
    replies = iter(
        [
            "not json",
            '{"grounded": 9, "self_contained": 4, "realistic": 4}',
            '{"grounded": 5, "self_contained": 4, "realistic": 4, "reason": "ok", "extra": 1}',
        ]
    )
    j, invalid, errors = judge(lambda *_: next(replies), "prompt")
    assert (invalid, errors) == (2, 0)  # broken JSON and an out-of-range score
    assert (j.grounded, j.self_contained, j.realistic, j.reason) == (5, 4, 4, "ok")


def test_relabel_turns_single_section_multi_hop_into_factual():
    a, b = {"doc": "p.md", "heading": "a"}, {"doc": "p.md", "heading": "b"}
    mh = {"type": "multi_hop", "language": "en", "relevant_sections": [a, b]}
    cases = {f"mhop-000{i}": mh | {"id": f"mhop-000{i}"} for i in (1, 2, 3)}
    alone = {"mhop-0001": [False, True], "mhop-0002": [False, False], "mhop-0003": [None, False]}
    out, relabeled, unverified = relabel(cases, alone, first_free=131)
    assert relabeled == {"fact-0131": "mhop-0001"}
    assert out["fact-0131"]["type"] == "factual" and out["fact-0131"]["relevant_sections"] == [b]
    assert out["mhop-0002"] == cases["mhop-0002"]
    assert unverified == ["mhop-0003"] and "mhop-0003" not in out


def test_relabeled_answer_quoting_the_removed_section_is_caught():
    # fact-0191 in run 2: the sync return type lives only in the removed section
    answer = "Use `AsyncIterable[Item]` for async functions and `Iterable[Item]` otherwise."
    kept = "declare the return type as `AsyncIterable[Item]`"
    removed = ["the right return type would be `Iterable[Item]`"]
    assert gf.leans_on_removed(answer, kept, removed)
    assert not gf.leans_on_removed("Use `AsyncIterable[Item]`.", kept, removed)


def test_unanswerable_judging_is_blind_and_inverted():
    case = {"type": "unanswerable", "question": "Q?", "expected_answer": "The docs do not cover this."}
    prompt = judge_prompt(case, ["passage"])
    assert "do not cover" not in prompt and "unanswerable" not in prompt.lower()
    scores = {"grounded": 1, "self_contained": 5, "realistic": 4}  # 1 = the docs say nothing
    assert filter_scores(case, scores)["grounded"] == 5
    assert filter_scores({"type": "factual"}, scores)["grounded"] == 1


def test_resume_ignores_generations_from_another_plan(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "CACHE", tmp_path)
    plan = plan_candidates(_sections())
    rows = [
        {"id": plan[0]["id"], "plan_sha": plan[0]["plan_sha"]},
        {"id": plan[1]["id"], "plan_sha": "old"},
        {"id": "mhop-9999"},  # hashless and outside the plan: None must not match None
    ]
    (tmp_path / "generated.jsonl").write_text("".join(json.dumps(r) + chr(10) for r in rows))
    assert list(gf.load_generated(plan)) == [plan[0]["id"]]


def test_embeddings_are_cached_by_text_not_position(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "CACHE", tmp_path)
    vec = {"alpha": [1.0, 0.0], "beta": [0.0, 2.0]}
    monkeypatch.setattr(
        gf.ollama, "embed", lambda model, input: SimpleNamespace(embeddings=[vec[t] for t in input])
    )
    gf.embeddings(["alpha", "beta"], compute=True)
    assert gf.embeddings(["beta", "alpha"]).tolist() == [[0.0, 1.0], [1.0, 0.0]]
    with pytest.raises(RuntimeError):
        gf.embeddings(["gamma"])  # never silently attributed to another text


def test_judge_counts_failed_calls_apart_from_invalid_json():
    def ask(*_):
        raise gf.ollama.ResponseError("prediction aborted, token repeat limit reached", 500)

    assert judge(ask, "prompt", retries=2) == (None, 0, 2)


def test_judge_gives_up_after_retries():
    j, invalid, errors = judge(lambda *_: "{", "prompt", retries=3)
    assert j is None and (invalid, errors) == (3, 0)


def test_a_failed_judgment_is_retried_on_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "CACHE", tmp_path)
    sections = _sections()
    p = gf.plan_candidates(sections)[0]  # a factual case
    s = p["sections"][0]
    row = {"id": p["id"], "type": p["type"], "language": "en", "plan_sha": p["plan_sha"], "question": "Q?",
           "expected_answer": "A.", "relevant_sections": [{"doc": s.doc, "heading": s.heading}]}  # fmt: skip
    (tmp_path / "generated.jsonl").write_text(json.dumps(row) + chr(10))

    def down(*_):
        raise gf.ollama.ResponseError("model not found", 404)

    gf.judge_all(sections, down)
    good = '{"grounded": 5, "self_contained": 5, "realistic": 5}'
    st = gf.judge_all(sections, lambda *_: good)
    r = st["scored"][p["id"]]
    assert r["result"]["grounded"] == 5 and r["failed_calls"] == 3  # earlier failures stay counted
    assert gf.judge_all(sections)["scored"][p["id"]]["result"]["grounded"] == 5  # replay without a model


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


def test_review_sample_is_stratified_and_reproducible():
    cases = load_golden(gf.GOLDEN / "filtered_v1.jsonl")
    sample = gf.draw_sample(cases)
    assert [c.type for c in sample] == [t for t in PLAN for _ in range(10)]
    assert len({c.id for c in sample}) == 40 and {c.id for c in sample} <= {c.id for c in cases}
    assert [c.id for c in gf.draw_sample(cases)] == [c.id for c in sample]
    rows = (gf.GOLDEN / "review" / "sample_v1.csv").read_text(encoding="utf-8").splitlines()
    # the committed sample is this draw; decision and notes are the owner's
    assert [r.split(",")[:2] for r in rows[1:]] == [[c.id, c.type] for c in sample]


def test_golden_v1_keeps_the_review_and_the_mix():
    cases = load_golden(gf.GOLDEN / "filtered_v1.jsonl")
    decisions = gf.read_decisions(gf.GOLDEN / "review" / "sample_v1.csv")
    golden = gf.build_golden(cases, decisions)
    assert [c.model_dump() for c in load_golden(gf.GOLDEN / "golden_v1.jsonl")] == [
        c.model_dump() for c in golden
    ]  # the committed golden is this build
    assert {t: sum(c.type == t for c in golden) for t in PLAN} == gf.GOLDEN_MIX
    accepted = {i for i, r in decisions.items() if r["decision"] == "accept"}
    assert {c.id for c in golden if c.review.reviewer == "owner"} == accepted
    assert not {c.id for c in golden} & (set(gf.KNOWN_BAD) | set(decisions) - accepted)
    rejected = {i: {**r, "decision": "reject"} if i.startswith("fact") else r for i, r in decisions.items()}
    with pytest.raises(ValueError, match="batch rejected"):  # 0% factual weighs 234/402: 41.8% overall
        gf.build_golden(cases, rejected)


def test_fenced_text_keeps_its_own_code_fences_inside():
    block = gf.fenced("before\n```python\nx = 1\n```\nafter")
    assert block.startswith("````text\n") and block.endswith("\n````")

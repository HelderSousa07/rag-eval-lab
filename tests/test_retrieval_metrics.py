import pytest

from rag_eval_lab.contracts import GoldenCase, QuestionType, RetrievedChunk, Review, Section
from rag_eval_lab.retrieval_metrics import aggregate_retrieval_metrics, retrieval_metrics

PARAMETERS = Section(doc="tutorial/query-params.md", heading="optional-parameters")
BODY = Section(doc="tutorial/body.md", heading="request-body")
OTHER_PAGE = Section(doc="tutorial/path-params.md", heading=PARAMETERS.heading)
OTHER_HEADING = Section(doc=PARAMETERS.doc, heading="required-query-parameters")


def chunk(section: Section, chunk_id: str = "chunk", score: float = 1.0) -> RetrievedChunk:
    return RetrievedChunk(doc=section.doc, heading=section.heading, chunk_id=chunk_id, score=score)


def golden_case(case_id: str, question_type: QuestionType, *sections: Section) -> GoldenCase:
    return GoldenCase(
        id=case_id,
        question="What behavior is documented?",
        language="pt" if question_type == "cross_lingual" else "en",
        type=question_type,
        expected_answer="Answer from the docs.",
        relevant_sections=list(sections),
        origin="manual",
        review=Review(status="accepted"),
    )


def test_matches_both_document_and_heading() -> None:
    ranked = [chunk(OTHER_PAGE), chunk(OTHER_HEADING), chunk(PARAMETERS)]

    # The only relevant section is at rank 3, so DCG is 1/log2(4) and IDCG is 1.
    assert retrieval_metrics(ranked, [PARAMETERS], k=5) == pytest.approx(
        {"hit@5": 1.0, "recall@5": 1.0, "mrr@5": 1 / 3, "ndcg@5": 0.5}
    )


@pytest.mark.parametrize("ranked", [[], [chunk(OTHER_PAGE)]], ids=["empty", "relevant_section_absent"])
def test_answerable_cases_without_hits_score_zero(ranked: list[RetrievedChunk]) -> None:
    assert retrieval_metrics(ranked, [PARAMETERS], k=5) == {
        "hit@5": 0.0,
        "recall@5": 0.0,
        "mrr@5": 0.0,
        "ndcg@5": 0.0,
    }


def test_duplicate_chunks_count_once_before_applying_k() -> None:
    ranked = [
        chunk(PARAMETERS, "first"),
        chunk(PARAMETERS, "second"),
        chunk(PARAMETERS, "third"),
        chunk(OTHER_PAGE),
        chunk(BODY),
    ]

    # Only the first of two relevant sections fits in the top two distinct sections.
    # DCG is 1 and IDCG is 1 + 1/log2(3).
    assert retrieval_metrics(ranked, [PARAMETERS, BODY], k=2) == pytest.approx(
        {"hit@2": 1.0, "recall@2": 0.5, "mrr@2": 1.0, "ndcg@2": 0.6131471928}
    )

    # At k=3, DCG is 1 + 1/log2(4) and IDCG is 1 + 1/log2(3).
    assert retrieval_metrics(ranked, [PARAMETERS, BODY], k=3) == pytest.approx(
        {"hit@3": 1.0, "recall@3": 1.0, "mrr@3": 1.0, "ndcg@3": 0.9197207891}
    )


def test_mrr_ignores_sections_beyond_k() -> None:
    ranked = [chunk(OTHER_PAGE, "first"), chunk(OTHER_PAGE, "second"), chunk(PARAMETERS)]

    # The hit is outside k=1, so DCG is 0 with an IDCG of 1.
    assert retrieval_metrics(ranked, [PARAMETERS], k=1) == {
        "hit@1": 0.0,
        "recall@1": 0.0,
        "mrr@1": 0.0,
        "ndcg@1": 0.0,
    }
    assert retrieval_metrics(ranked, [PARAMETERS], k=2)["mrr@2"] == 0.5


def test_ranking_order_controls_mrr_and_ndcg() -> None:
    relevant = chunk(PARAMETERS, score=0.1)
    distractor = chunk(OTHER_PAGE, score=0.9)

    # DCG is 1 at rank 1 and 1/log2(3) at rank 2, with IDCG of 1.
    first = retrieval_metrics([relevant, distractor], [PARAMETERS], k=2)
    second = retrieval_metrics([distractor, relevant], [PARAMETERS], k=2)
    assert first == {"hit@2": 1.0, "recall@2": 1.0, "mrr@2": 1.0, "ndcg@2": 1.0}
    assert second == pytest.approx({"hit@2": 1.0, "recall@2": 1.0, "mrr@2": 0.5, "ndcg@2": 0.6309297536})


def test_ndcg_caps_the_ideal_ranking_at_k() -> None:
    # At k=1, both DCG and IDCG are 1 even though there are two relevant sections.
    assert retrieval_metrics([chunk(BODY)], [PARAMETERS, BODY], k=1) == {
        "hit@1": 1.0,
        "recall@1": 0.5,
        "mrr@1": 1.0,
        "ndcg@1": 1.0,
    }


def test_ndcg_ideal_ranking_includes_unretrieved_relevant_sections() -> None:
    # At k=5 there is room for both gold sections, so DCG is 1 and IDCG is 1 + 1/log2(3).
    assert retrieval_metrics([chunk(BODY)], [PARAMETERS, BODY], k=5) == pytest.approx(
        {"hit@5": 1.0, "recall@5": 0.5, "mrr@5": 1.0, "ndcg@5": 0.6131471928}
    )


def test_duplicate_gold_sections_count_once() -> None:
    assert retrieval_metrics([chunk(PARAMETERS)], [PARAMETERS, PARAMETERS], k=2) == {
        "hit@2": 1.0,
        "recall@2": 1.0,
        "mrr@2": 1.0,
        "ndcg@2": 1.0,
    }


def test_unanswerable_case_has_no_retrieval_scores() -> None:
    assert retrieval_metrics([chunk(OTHER_PAGE)], [], k=5) == {
        "hit@5": None,
        "recall@5": None,
        "mrr@5": None,
        "ndcg@5": None,
    }


def test_aggregates_average_cases_by_type_and_exclude_undefined_scores() -> None:
    cases = [
        golden_case("hit", "factual", PARAMETERS),
        golden_case("miss", "factual", PARAMETERS),
        golden_case("partial", "multi_hop", PARAMETERS, BODY),
        golden_case("unanswerable", "unanswerable"),
    ]
    retrieved = {
        "unanswerable": [chunk(BODY)],
        "partial": [chunk(OTHER_PAGE), chunk(BODY)],
        "miss": [],
        "hit": [chunk(PARAMETERS)],
    }

    scores = aggregate_retrieval_metrics(cases, retrieved, k=2)

    assert set(scores) == {"all", "factual", "multi_hop", "unanswerable"}
    assert scores["factual"] == {"hit@2": 0.5, "recall@2": 0.5, "mrr@2": 0.5, "ndcg@2": 0.5}
    # The multi-hop DCG is 1/log2(3) and IDCG is 1 + 1/log2(3).
    assert scores["multi_hop"] == pytest.approx(
        {"hit@2": 1.0, "recall@2": 0.5, "mrr@2": 0.5, "ndcg@2": 0.3868528072}
    )
    assert scores["unanswerable"] == {"hit@2": None, "recall@2": None, "mrr@2": None, "ndcg@2": None}
    # Overall nDCG averages 1, 0, and the multi-hop score across the three scored cases.
    assert scores["all"] == pytest.approx(
        {"hit@2": 2 / 3, "recall@2": 0.5, "mrr@2": 0.5, "ndcg@2": 0.4622842691}
    )


def test_empty_aggregate_retains_the_overall_metric_keys() -> None:
    assert aggregate_retrieval_metrics([], {}, k=3) == {
        "all": {"hit@3": None, "recall@3": None, "mrr@3": None, "ndcg@3": None}
    }


def test_aggregate_requires_a_retrieval_list_for_every_case() -> None:
    case = golden_case("missing", "factual", PARAMETERS)

    with pytest.raises(KeyError, match="missing"):
        aggregate_retrieval_metrics([case], {}, k=2)


@pytest.mark.parametrize("k", [0, -1])
def test_k_must_be_positive(k: int) -> None:
    with pytest.raises(ValueError, match="k must be positive"):
        retrieval_metrics([], [PARAMETERS], k=k)

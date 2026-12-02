"""Deterministic retrieval metrics for ranked documentation sections."""

from collections.abc import Mapping
from math import log2
from statistics import fmean
from typing import Literal

from rag_eval_lab.contracts import GoldenCase, QuestionType, RetrievedChunk, Section


def retrieval_metrics(
    retrieved: list[RetrievedChunk], relevant_sections: list[Section], k: int
) -> dict[str, float | None]:
    """Score sections by (doc, heading) in the given retrieval order.

    Keep the first occurrence of each section and assign consecutive section ranks.
    Hit, recall and binary nDCG use the first k section ranks. MRR uses all ranks.
    If there are no relevant sections, all scores are None.
    """
    if k < 1:
        raise ValueError("k must be positive")

    hit = recall = mrr = ndcg = None
    relevant = {(section.doc, section.heading) for section in relevant_sections}
    if relevant:
        ranked_sections = dict.fromkeys((chunk.doc, chunk.heading) for chunk in retrieved)
        relevant_ranks = [
            rank for rank, section in enumerate(ranked_sections, start=1) if section in relevant
        ]
        hits_at_k = [rank for rank in relevant_ranks if rank <= k]

        hit = float(bool(hits_at_k))
        recall = len(hits_at_k) / len(relevant)
        mrr = 1 / relevant_ranks[0] if relevant_ranks else 0.0
        dcg = sum(1 / log2(rank + 1) for rank in hits_at_k)
        ideal_dcg = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
        ndcg = dcg / ideal_dcg

    return {f"hit@{k}": hit, f"recall@{k}": recall, "mrr": mrr, f"ndcg@{k}": ndcg}


def aggregate_retrieval_metrics(
    golden_cases: list[GoldenCase], retrieved_by_id: Mapping[str, list[RetrievedChunk]], k: int
) -> dict[QuestionType | Literal["all"], dict[str, float | None]]:
    """Average case scores by observed question type and overall.

    Supply a ranked list keyed by each case ID, using [] for an empty retrieval.
    A group with no scored cases returns None for every metric.
    """
    undefined_scores = retrieval_metrics([], [], k)
    groups: dict[QuestionType | Literal["all"], list[dict[str, float | None]]] = {"all": []}
    for case in golden_cases:
        scores = retrieval_metrics(retrieved_by_id[case.id], case.relevant_sections, k)
        groups["all"].append(scores)
        groups.setdefault(case.type, []).append(scores)

    aggregates: dict[QuestionType | Literal["all"], dict[str, float | None]] = {}
    for question_type, rows in groups.items():
        means = {}
        for metric in undefined_scores:
            values = [row[metric] for row in rows if row[metric] is not None]
            means[metric] = fmean(values) if values else None
        aggregates[question_type] = means
    return aggregates

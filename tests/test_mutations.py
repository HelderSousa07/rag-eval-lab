from collections import Counter
from pathlib import Path

import pytest

from rag_eval_lab import mutations, rag, run
from rag_eval_lab.contracts import QUESTION_TYPES, RetrievedChunk, load_config, load_golden, load_run

CASES = load_golden(run.GOLDEN)
CONFIG = load_config(Path(__file__).parents[1] / "configs" / "baseline.yaml")


def test_generation_subset_is_stratified_and_reproducible():
    subset = mutations.draw_subset(CASES)
    assert len({case.id for case in subset}) == 40
    assert Counter(case.type for case in subset) == dict.fromkeys(QUESTION_TYPES, 10)
    assert subset == mutations.draw_subset(list(reversed(CASES)))


@pytest.mark.parametrize(
    ("baseline", "mutated", "expected"),
    [
        ([0.9, 0.3, None], [0.85, None, 0.2], (0.05, True, 1)),
        ([0.9], [0.86], (0.04, False, 1)),
        ([0.9], [0.95], (-0.05, False, 1)),
        ([0.9], [None], (None, None, 0)),
    ],
)
def test_detection_uses_only_paired_scores_and_the_drop_threshold(baseline, mutated, expected):
    result = mutations.compare(baseline, mutated)
    drop, detected, pairs = expected
    if drop is None:
        assert result["drop"] is None
    else:
        assert result["drop"] == pytest.approx(drop)
    assert (result["detected"], result["paired_cases"]) == (detected, pairs)


def test_mutations_change_the_actual_runner_inputs_and_write_runs(tmp_path, monkeypatch):
    by_question = {case.question: case for case in CASES}
    subset_cases = mutations.draw_subset(CASES)
    missed_refusal = next(c.id for c in subset_cases if c.type == "unanswerable")
    index_calls, retrieval_calls, generation_calls, judge_calls = [], [], [], []
    monkeypatch.setattr(rag, "QDRANT_DIR", tmp_path / "index")
    monkeypatch.setattr(run, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(run, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(mutations, "OUTPUT_DIR", tmp_path / "mutations")

    def retrieve(question, config, *, path=None):
        case = by_question[question]
        retrieval_calls.append((case.id, config.top_k, config.embedding_model, path))
        sections = case.relevant_sections
        if config.embedding_model == "nomic-embed-text" and case.language == "pt":
            sections = []
        return [
            (RetrievedChunk(doc=f"{case.id}.md", heading="other", chunk_id=case.id, score=1), case.id),
            *[
                (
                    RetrievedChunk(
                        doc=section.doc, heading=section.heading, chunk_id=f"{case.id}-{i}", score=0.9
                    ),
                    case.id,
                )
                for i, section in enumerate(sections)
            ],
        ][: config.top_k]

    def ingest(config):
        index_calls.append(config.embedding_model)
        path = rag.index_path(config)
        path.mkdir(parents=True)
        (path / rag.COMPLETE).touch()

    def generate(question, contexts, config, settings):
        case = by_question[question]
        ids = {text for _, text in contexts}
        generation_calls.append((case.id, ids, config.prompt_version, settings))
        if case.type == "unanswerable" and (config.prompt_version, case.id) != (
            "no-grounding",
            missed_refusal,
        ):
            return rag.REFUSAL[case.language]
        return f"{config.prompt_version}:{settings['options']['temperature']}:{','.join(sorted(ids))}"

    def judge(metric, test_case):
        judge_calls.append((metric, test_case.input))
        return 0.5, "Mutated example"

    baseline_retrieved = run.retrieve_all(CASES, CONFIG, retrieve)
    baseline_generated = {
        c.id: {"answer": rag.REFUSAL[c.language] if c.type == "unanswerable" else "Baseline answer", "ms": 0}
        for c in CASES
    }
    sampled = {c.id for c in subset_cases}
    baseline_scores = {c.id: 0.8 if c.id in sampled else 0.1 for c in CASES if c.type != "unanswerable"}
    baseline_judged = {
        case.id: (dict.fromkeys(run.JUDGE_METRICS, baseline_scores.get(case.id)), {}) for case in CASES
    }
    baseline = run.build_run(CONFIG, CASES, baseline_retrieved, baseline_generated, baseline_judged)
    retrieval_calls.clear()
    monkeypatch.setattr(rag, "retrieve", retrieve)
    monkeypatch.setattr(rag, "ingest", ingest)
    monkeypatch.setattr(rag, "generate", generate)
    monkeypatch.setattr(run, "deepeval_judge", lambda config: (judge, {m: {} for m in run.JUDGE_METRICS}))

    result = mutations.evaluate(baseline, CASES)
    rows = {row["mutation"]: row for row in result["results"]}
    assert set(rows) == {
        "top-k-1",
        "retrieval-off",
        "english-embedding",
        "no-grounding",
        "shuffled-context",
        "temperature-1-5",
    }
    assert index_calls == ["bge-m3", "nomic-embed-text"]
    assert sum(k == 1 and path == rag.index_path(CONFIG) for _, k, _, path in retrieval_calls) == 140
    assert sum(model == "nomic-embed-text" for _, _, model, _ in retrieval_calls) == 140
    assert {scope["paired_cases"] for scope in rows.values()} == {119, 28, 30}

    subset = set(result["subset_ids"])
    assert len(generation_calls) == 120
    assert {case_id for case_id, *_ in generation_calls} == subset
    assert sum(prompt == "no-grounding" for _, _, prompt, _ in generation_calls) == 40
    assert sum(settings["options"]["temperature"] == 1.5 for *_, settings in generation_calls) == 40
    shuffled = [(case_id, texts) for case_id, texts, _, _ in generation_calls if case_id not in texts]
    assert len(shuffled) == 40
    assert {donor for _, texts in shuffled for donor in texts} == subset
    assert Counter(metric for metric, _ in judge_calls) == {"faithfulness": 30, "correctness": 60}
    assert "Use only the excerpts" not in rag.PROMPTS["no-grounding"]
    assert "using only" not in rag.PROMPTS["no-grounding"]
    assert "Use only the excerpts" in rag.PROMPTS["v1"]
    assert rows["no-grounding"]["correct_refusal_rate"] == {
        "cases": 10,
        "baseline_refused": 10,
        "mutated_refused": 9,
        "baseline_value": 1.0,
        "mutated_value": 0.9,
    }

    for name, row in rows.items():
        saved = load_run(mutations.OUTPUT_DIR / "runs" / f"{row['run_id']}.json")
        assert saved.run_id.endswith(f"-{name}")
        assert len(saved.cases) == (140 if name in {"top-k-1", "retrieval-off", "english-embedding"} else 40)
        if name in {"top-k-1", "retrieval-off", "english-embedding"}:
            assert all(not case.answer and "refused" not in case.metrics for case in saved.cases)
            assert row["generation_settings"] is None
        else:
            assert row["baseline_value"] == pytest.approx(0.8)
            assert saved.aggregates["all"]["judge_failure_rate"] == 0
            assert row["generation_settings"] == {
                "temperature": 1.5 if name == "temperature-1-5" else 0,
                "prompt_version": "no-grounding" if name == "no-grounding" else "v1",
            }
        if name == "retrieval-off":
            assert all(not case.retrieved for case in saved.cases)
        assert row["detected"]

    assert not run.RUNS_DIR.exists()
    mutations.write_summary(result, mutations.OUTPUT_DIR)
    assert (tmp_path / "mutations/mutations_v1.json").is_file()
    table = (tmp_path / "mutations/mutations_v1.md").read_text(encoding="utf-8")
    assert "shuffled-context" in table
    assert "10/10 at baseline and 9/10" in table

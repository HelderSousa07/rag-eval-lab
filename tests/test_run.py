import time
from pathlib import Path

import pytest

from rag_eval_lab import run as runner
from rag_eval_lab.contracts import GoldenCase, RetrievedChunk, load_config, load_golden, load_run
from rag_eval_lab.rag import GENERATION, REFUSAL, close_clients

BASELINE = load_config(Path(__file__).parents[1] / "configs" / "baseline.yaml")
REVIEW = {"status": "accepted"}
CASES = [
    GoldenCase(
        id="f1",
        question="How do I declare an optional query parameter?",
        language="en",
        type="factual",
        expected_answer="Give it a default of None.",
        relevant_sections=[{"doc": "q.md", "heading": "optional"}],
        origin="manual",
        review=REVIEW,
    ),
    GoldenCase(
        id="x1",
        question="Como declaro um parâmetro opcional?",
        language="pt",
        type="cross_lingual",
        expected_answer="Give it a default of None.",
        relevant_sections=[{"doc": "q.md", "heading": "optional"}],
        origin="manual",
        review=REVIEW,
    ),
    GoldenCase(
        id="u1",
        question="Does FastAPI ship a GraphQL server?",
        language="en",
        type="unanswerable",
        expected_answer="The docs do not say.",
        relevant_sections=[],
        origin="manual",
        review=REVIEW,
    ),
]


def fake_retrieve(question, config):
    return [
        (RetrievedChunk(doc="q.md", heading="optional", chunk_id="q.md#optional:0", score=0.9), "Use None.")
    ]


def fake_generate(question, contexts, config, settings):
    # the pt case is falsely refused with the English sentence inside a longer reply
    return f"Sorry. {REFUSAL['en']}" if question.startswith(("Como", "Does")) else "Default it to None."


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")


IDENTITY = {name: {"judge": "fake"} for name in runner.JUDGE_METRICS}


def run_with(judge, generate=fake_generate):
    retrieved = runner.retrieve_all(CASES, BASELINE, fake_retrieve)
    generations = runner.generate_all(CASES, retrieved, BASELINE, generate)
    judged = runner.judge_all(CASES, retrieved, generations, BASELINE, judge, IDENTITY)
    return runner.build_run(BASELINE, CASES, retrieved, generations, judged)


def test_refusal_is_either_sentence_anywhere():
    assert runner.is_refusal(REFUSAL["pt"]) and runner.is_refusal(f"Ok.\n{REFUSAL['en']}")
    assert not runner.is_refusal("I don't know.")


def test_run_metrics_aggregates_and_judge_failures():
    calls = []

    def judge(name, test_case):
        calls.append((name, test_case.input))
        if name == "faithfulness":
            raise ValueError("invalid JSON")
        if name == "correctness" and calls.count((name, test_case.input)) == 1:
            raise ValueError("flaky once")  # retried, then succeeds
        return 0.5 if test_case.input.startswith("Como") else 1.0, f"{name} reason"

    run = run_with(judge)
    path = runner.write_run(run)
    assert load_run(path) == run
    assert run.config_hash in run.run_id

    f1, x1, u1 = run.cases
    assert f1.metrics["hit@5"] == 1.0 and f1.metrics["refused"] == 0.0
    assert f1.metrics["correctness"] == 1.0 and f1.judge_reasons["correctness"] == "correctness reason"
    assert f1.metrics["faithfulness"] is None and "faithfulness" not in f1.judge_reasons
    assert x1.metrics["refused"] == 1.0
    assert u1.metrics["hit@5"] is None and u1.metrics["refused"] == 1.0
    assert all(u1.metrics[k] is None for k in runner.JUDGE_METRICS) and not u1.judge_reasons
    assert all(q != CASES[2].question for _, q in calls)  # unanswerable cases are never judged
    assert calls.count(("faithfulness", CASES[0].question)) == runner.JUDGE_TRIES

    agg = run.aggregates
    assert agg["all"]["correctness"] == 0.75 and agg["cross_lingual"]["correctness"] == 0.5
    assert agg["all"]["faithfulness"] is None
    assert agg["all"]["correct_refusal_rate"] == 1.0 and agg["all"]["false_refusal_rate"] == 0.5
    assert agg["factual"]["correct_refusal_rate"] is None
    assert agg["all"]["judge_failure_rate"] == pytest.approx(1 / 6)
    assert agg["unanswerable"]["judge_failure_rate"] is None


def test_rerun_resumes_from_cache_but_retries_failed_judgments():
    first_calls, second_calls = [], []

    def failing_judge(name, test_case):
        first_calls.append(name)
        if name == "faithfulness":
            raise ValueError("invalid JSON")
        return 1.0, "ok"

    def judge(name, test_case):
        second_calls.append(name)
        return 1.0, "ok"

    generated = []

    def generate(*args):
        generated.append(args[0])
        return fake_generate(*args)

    first = run_with(failing_judge, generate)
    time.sleep(0.01)
    second = run_with(judge, generate)
    assert len(generated) == len(CASES)  # the second run took every answer from the cache
    assert second_calls == ["faithfulness", "faithfulness"]  # only what failed, for the 2 answerable cases
    assert second.aggregates["all"]["judge_failure_rate"] == 0.0
    assert first.run_id != second.run_id
    assert [c.answer for c in first.cases] == [c.answer for c in second.cases]


def test_generation_cache_is_keyed_by_config_and_settings():
    calls = []

    def generate(question, contexts, config, settings):
        calls.append((config.chunk_size, settings["options"]["temperature"]))
        return "Default it to None."

    retrieved = runner.retrieve_all(CASES[:1], BASELINE, fake_retrieve)
    hot = {"think": False, "options": {"temperature": 1.5}}
    bigger = BASELINE.model_copy(update={"chunk_size": 2000})
    for config, settings in [
        (BASELINE, GENERATION),
        (BASELINE, GENERATION),
        (BASELINE, hot),
        (bigger, GENERATION),
    ]:
        runner.generate_all(CASES[:1], retrieved, config, generate, settings)
    assert calls == [(1000, 0), (1000, 1.5), (2000, 0)]  # the repeat came from the cache


def test_judge_cache_is_keyed_by_judge_identity():
    calls = []

    def judge(name, test_case):
        calls.append(name)
        return 1.0, "ok"

    retrieved = runner.retrieve_all(CASES[:1], BASELINE, fake_retrieve)
    generations = runner.generate_all(CASES[:1], retrieved, BASELINE, fake_generate)
    thinking = IDENTITY | {"faithfulness": {"judge": "fake", "think": True}}
    for identity in (IDENTITY, IDENTITY, thinking):
        runner.judge_all(CASES[:1], retrieved, generations, BASELINE, judge, identity)
    assert calls == [*runner.JUDGE_METRICS, "faithfulness"]


@pytest.mark.llm
def test_smoke_on_five_cases():
    golden = load_golden(runner.GOLDEN)
    by_type = {}
    for c in golden:
        by_type.setdefault(c.type, []).append(c)
    cases = [group[0] for group in by_type.values()] + [by_type["factual"][1]]

    start = time.perf_counter()
    try:
        retrieved = runner.retrieve_all(cases, BASELINE)
    finally:
        close_clients()
    generations = runner.generate_all(cases, retrieved, BASELINE)
    generate_s = time.perf_counter() - start
    start = time.perf_counter()
    judged = runner.judge_all(cases, retrieved, generations, BASELINE, *runner.deepeval_judge(BASELINE))
    judge_s = time.perf_counter() - start
    run = runner.build_run(BASELINE, cases, retrieved, generations, judged)
    load_run(runner.write_run(run))

    answerable = sum(c.type != "unanswerable" for c in cases)
    print(f"\ngenerate {generate_s / len(cases):.1f} s/case, judge {judge_s / answerable:.1f} s/case")  # -s
    for r in run.cases:
        print(r.id, r.metrics)
    print(run.aggregates["all"])
    for r, c in zip(run.cases, cases, strict=True):  # every answerable case got every judge score
        assert all((r.metrics[k] is None) == (c.type == "unanswerable") for k in runner.JUDGE_METRICS), r.id


def test_refusal_rule_scores_refusals_without_the_judge():
    calls = []

    def judge(name, test_case):
        calls.append(name)
        return 0.5, "judged"

    cases = [c for c in CASES if c.type != "unanswerable"][:2]
    retrieved = runner.retrieve_all(cases, BASELINE, fake_retrieve)
    generations = {
        cases[0].id: {"answer": REFUSAL["en"], "ms": 0},
        cases[1].id: {"answer": "Use Depends.", "ms": 0},
    }
    metrics = ("correctness", "faithfulness", "answer_relevancy")
    judged = runner.judge_all(
        cases, retrieved, generations, BASELINE, judge, IDENTITY, metrics=metrics, refusal_rule=True
    )
    assert judged[cases[0].id][0] == {"correctness": 0.0, "faithfulness": 1.0, "answer_relevancy": 0.5}
    assert judged[cases[1].id][0] == dict.fromkeys(metrics, 0.5)
    assert calls == ["answer_relevancy", *metrics]  # the refusal's judge calls skip the two rule metrics


def test_replace_run_deletes_the_old_run_only_after_the_new_one_is_written(tmp_path, monkeypatch):
    example = load_run(Path(__file__).parent / "fixtures" / "run_example.json")
    old, other, new = (
        example.model_copy(update={"run_id": f"20261204T000000Z-{example.config_hash}-{nonce}-{tag}"})
        for nonce, tag in (("aaaaaa", "v2"), ("bbbbbb", "v1"), ("cccccc", "v2"))
    )
    for r in (old, other):
        runner.write_run(r, output_dir=tmp_path)

    def fail(run, *, output_dir=None):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(runner, "write_run", fail)
        with pytest.raises(OSError):
            runner.replace_run(new, tmp_path)
    assert sorted(p.stem for p in tmp_path.glob("*.json")) == sorted([old.run_id, other.run_id])
    runner.replace_run(new, tmp_path)
    assert sorted(p.stem for p in tmp_path.glob("*.json")) == sorted([new.run_id, other.run_id])

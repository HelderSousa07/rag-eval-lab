import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_eval_lab.contracts import (
    GoldenCase,
    RagConfig,
    Run,
    config_hash,
    load_config,
    load_golden,
    load_labels,
    load_run,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "golden_valid.jsonl"


def _golden_rows() -> list[dict]:
    return [json.loads(line) for line in GOLDEN.read_text(encoding="utf-8").splitlines()]


# --- the gate: every contract file committed to the repo must validate ------


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.yaml")), ids=lambda p: p.name)
def test_repo_configs_are_valid(path):
    load_config(path)


@pytest.mark.parametrize("path", sorted((ROOT / "data" / "golden").glob("*.jsonl")), ids=lambda p: p.name)
def test_repo_golden_files_are_valid(path):
    load_golden(path)


@pytest.mark.parametrize("path", sorted((ROOT / "results" / "runs").glob("*.json")), ids=lambda p: p.name)
def test_repo_runs_are_valid(path):
    load_run(path)


@pytest.mark.parametrize("path", sorted((ROOT / "data" / "human_labels").glob("*.csv")), ids=lambda p: p.name)
def test_repo_label_files_are_valid(path):
    load_labels(path)


# --- configs ----------------------------------------------------------------


def _config(**overrides) -> dict:
    return load_config(ROOT / "configs" / "baseline.yaml").model_dump() | overrides


def test_config_rejects_overlap_not_below_chunk_size():
    with pytest.raises(ValidationError, match="chunk_overlap"):
        RagConfig.model_validate(_config(chunk_size=500, chunk_overlap=500))


def test_config_rejects_unknown_keys():
    with pytest.raises(ValidationError):
        RagConfig.model_validate(_config(temperature=0.2))


def test_config_hash_is_stable_and_sensitive():
    base = RagConfig.model_validate(_config())
    assert config_hash(base) == config_hash(RagConfig.model_validate(_config()))
    assert config_hash(base) != config_hash(RagConfig.model_validate(_config(top_k=base.top_k + 1)))


# --- golden -----------------------------------------------------------------


def test_golden_fixture_covers_every_type_and_loads():
    cases = load_golden(GOLDEN)
    assert {c.type for c in cases} == {"factual", "multi_hop", "cross_lingual", "unanswerable"}


@pytest.mark.parametrize(
    ("case_id", "change", "message"),
    [
        ("u-001", {"relevant_sections": [{"doc": "a.md", "heading": "b"}]}, "no relevant sections"),
        ("f-001", {"relevant_sections": []}, "at least one relevant section"),
        ("m-001", {"relevant_sections": [{"doc": "a.md", "heading": "b"}]}, "at least two"),
        ("c-001", {"language": "en"}, "asks in pt"),
        ("f-001", {"language": "pt"}, "are cross_lingual"),
        ("f-001", {"filter_scores": None}, "filter_scores"),
        (
            "f-001",
            {"filter_scores": {"grounded": 6, "self_contained": 4, "realistic": 4}},
            "less than or equal",
        ),
        ("f-001", {"type": "trivia"}, "type"),
        ("f-001", {"review": {"status": "maybe"}}, "status"),
    ],
)
def test_golden_rejects_inconsistent_cases(case_id, change, message):
    row = next(r for r in _golden_rows() if r["id"] == case_id) | change
    with pytest.raises(ValidationError, match=message):
        GoldenCase.model_validate(row)


def test_golden_rejects_duplicate_ids(tmp_path):
    line = GOLDEN.read_text(encoding="utf-8").splitlines()[0]
    path = tmp_path / "dupes.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_golden(path)


def test_golden_error_points_to_the_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(GOLDEN.read_text(encoding="utf-8") + '{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:5"):
        load_golden(path)


# --- runs -------------------------------------------------------------------


def _run(**overrides) -> dict:
    config = RagConfig.model_validate(_config())
    return {
        "run_id": "2026-12-01-baseline",
        "config_hash": config_hash(config),
        "config": config.model_dump(),
        "created_at": "2026-12-01T12:00:00Z",
        "cases": [
            {
                "id": "f-001",
                "retrieved": [
                    {
                        "doc": "tutorial/query-params.md",
                        "heading": "optional-parameters",
                        "chunk_id": "en/tutorial/query-params.md#3",
                        "score": 0.82,
                    }
                ],
                "answer": "Use a default of None.",
                "latency_ms": 1234.5,
                "metrics": {"hit@5": 1.0, "faithfulness": None},
                "judge_reasons": {},
            }
        ],
        "aggregates": {"factual": {"hit@5": 1.0}, "all": {"hit@5": 1.0}},
    } | overrides


def test_run_round_trips(tmp_path):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(_run()), encoding="utf-8")
    assert load_run(path).cases[0].retrieved[0].score == 0.82


def test_run_rejects_stale_config_hash():
    with pytest.raises(ValidationError, match="config_hash"):
        Run.model_validate(_run(config_hash="000000000000"))


def test_run_rejects_unknown_aggregate_group():
    with pytest.raises(ValidationError):
        Run.model_validate(_run(aggregates={"trivia": {"hit@5": 1.0}}))


# --- human labels -----------------------------------------------------------


def test_labels_allow_unlabeled_rows_until_complete_is_required():
    labels = load_labels(FIXTURES / "labels_partial.csv")
    assert labels[2].correct is None
    with pytest.raises(ValueError, match="unlabeled rows"):
        load_labels(FIXTURES / "labels_partial.csv", require_complete=True)


def test_labels_reject_wrong_columns(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("id,run_id,split,correct\nf-001,run-1,dev,pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        load_labels(path)


def test_labels_reject_values_other_than_pass_fail(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("id,run_id,split,correct,faithful,notes\nf-001,run-1,dev,yes,pass,\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_labels(path)

from itertools import product

import pytest

from rag_eval_lab import matrix, run
from rag_eval_lab.contracts import config_hash, load_config, load_golden, load_run


def test_grid_is_chunk_size_by_embedding_by_hybrid_at_top_k_5():
    grid = matrix.GRID
    assert len(grid) == 12
    assert {(c.chunk_size, c.embedding_model, c.hybrid) for c in grid} == set(
        product((500, 1000, 2000), ("bge-m3", "nomic-embed-text"), (False, True))
    )
    assert all(
        c.top_k == 5 and c.chunk_overlap == {500: 75, 1000: 150, 2000: 300}[c.chunk_size] for c in grid
    )
    assert matrix.BASELINE in grid
    # only the matrix fields differ from the baseline
    fixed = {"generator_model", "judge_model", "prompt_version"}
    assert all(c.model_dump(include=fixed) == matrix.BASELINE.model_dump(include=fixed) for c in grid)


def test_matrix_runs_load_as_contract_runs_matching_their_config_files():
    runs = [load_run(p) for p in sorted((matrix.OUTPUT_DIR / "runs").glob("*.json"))]
    names = [r.run_id.split("-", 3)[3] for r in runs]
    assert sorted(names) == sorted(p.stem for p in matrix.CONFIG_DIR.glob("*.yaml"))
    assert len(set(names)) == len(matrix.GRID) + len(matrix.TOP_KS)
    case_ids = {c.id for c in load_golden(run.GOLDEN)}
    for r, n in zip(runs, names, strict=True):
        config = load_config(matrix.CONFIG_DIR / f"{n}.yaml")
        assert r.config == config and r.config_hash == config_hash(config)
        assert {c.id for c in r.cases} == case_ids


def test_a_rerun_replaces_the_configs_previous_run(tmp_path, monkeypatch):
    cases = load_golden(run.GOLDEN)
    monkeypatch.setattr(matrix, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(matrix, "CONFIG_DIR", tmp_path / "configs")
    monkeypatch.setattr(
        matrix.mutations, "_retrieve", lambda cases, config, index: {c.id: ([], 0.0) for c in cases}
    )
    first = matrix.measure(matrix.BASELINE, cases, matrix.BASELINE)["run_id"]
    second = matrix.measure(matrix.BASELINE, cases, matrix.BASELINE)["run_id"]
    assert first != second
    assert [p.stem for p in (tmp_path / "out" / "runs").glob("*.json")] == [second]


def test_finalist_row_uses_the_runs_judge_thresholds():
    example = load_run(run.ROOT / "tests" / "fixtures" / "run_example.json")
    # correctness [0.9, 0.4, 0.0, 0.5, 0.3] with recall@5 [1, 1, 0, 0.5, 0]; faithfulness has 6 scores
    v1 = matrix.finalist_row(example)
    assert (v1["correctness_pass_rate"], v1["faithfulness_pass_rate"]) == (2 / 5, 3 / 6)
    assert (v1["retrieval_failures"], v1["generation_failures"]) == (2, 1)
    v2 = matrix.finalist_row(example.model_copy(update={"run_id": f"{example.run_id}-v2"}))
    assert (v2["correctness_pass_rate"], v2["faithfulness_pass_rate"]) == (1 / 5, 2 / 6)
    assert (v2["retrieval_failures"], v2["generation_failures"]) == (3, 1)
    assert v2["correctness"] == pytest.approx(0.42) and v2["false_refusal_rate"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="judged with v2"):
        matrix.write_finalists(example, [])  # a v1 run would be labeled with v2's thresholds

import pytest

from rag_eval_lab import judge_variants, run
from rag_eval_lab.contracts import load_run


def test_each_variant_is_its_own_judge_identity_and_v1_is_the_baseline_judge():
    base = run.load_config(run.ROOT / "configs" / "baseline.yaml")
    identities = {}
    for name, (changes, keywords) in judge_variants.VARIANTS.items():
        config = base.model_copy(update=changes)
        identities[name] = {m: run.deepeval_judge(config, **keywords)[1][m] for m in judge_variants.METRICS}
    assert identities["v1"] == {m: run.deepeval_judge(base)[1][m] for m in judge_variants.METRICS}
    # v2 reuses v1's correctness and faith-penalize's faithfulness judgments; its refusal rule needs no judge
    v2 = identities.pop("v2")
    assert v2 == {"correctness": identities["v1"]["correctness"]} | {
        "faithfulness": identities["faith-penalize"]["faithfulness"]
    }
    keys = [repr(sorted(i.items())) for i in identities.values()]
    assert len(set(keys)) == len(keys)


def test_a_final_rerun_refuses_unless_asked(tmp_path, monkeypatch):
    example = load_run(run.ROOT / "tests" / "fixtures" / "run_example.json")
    run.write_run(
        example.model_copy(update={"run_id": f"20261204T000000Z-{example.config_hash}-aaaaaa-test-v2"}),
        output_dir=tmp_path,
    )
    monkeypatch.setattr(judge_variants, "OUTPUT_DIR", tmp_path)

    def inputs(split):
        raise RuntimeError(f"judging {split}")

    monkeypatch.setattr(judge_variants, "label_inputs", inputs)
    monkeypatch.setattr("sys.argv", ["judge_variants", "--final", "v2"])
    with pytest.raises(SystemExit):
        judge_variants.main()  # refused before any input is loaded
    monkeypatch.setattr("sys.argv", ["judge_variants", "--final", "--rerun-test", "v2"])
    with pytest.raises(RuntimeError, match="judging test"):
        judge_variants.main()

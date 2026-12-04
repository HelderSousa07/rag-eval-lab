from rag_eval_lab import judge_variants, run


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

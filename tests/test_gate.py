"""CI gate (PLANO section 9), on CPU.

CI checks the run that results/baseline.json pins by run_id. `gate_failures` takes any candidate run, so a
new run can be checked against the same reference: it must come from the current configs/baseline.yaml,
its stored retrieval metrics and aggregates must match a recomputation against golden_v1, and no
recomputed retrieval aggregate or correctness may drop more than 3 p.p. below results/baseline.json. The
other judge metrics are computed and reported but do not block.
"""

import json
from pathlib import Path

from rag_eval_lab.calibration import PASS_THRESHOLDS, judge_version
from rag_eval_lab.contracts import config_hash, load_config, load_golden, load_run
from rag_eval_lab.retrieval_metrics import retrieval_metrics
from rag_eval_lab.run import GOLDEN, aggregate

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "baseline.yaml"
BASELINE = ROOT / "results" / "baseline.json"
MAX_DROP = 0.03
RETRIEVAL_METRICS = ("hit", "recall", "mrr", "ndcg")  # deterministic, scored @k
# Correctness is the only judge metric with measured agreement (test kappa 0.444); faithfulness had 0.000.
BLOCKING_JUDGE_METRICS = ("correctness",)


def gate_failures(run, baseline, config, golden) -> list[str]:
    if run.config_hash != config_hash(config):
        return ["results are stale: rerun the baseline"]
    if judge_version(run) != baseline["judge"]:  # v1 and v2 runs share the config hash
        return ["judge version differs from baseline.json"]
    by_id = {c.id: c for c in golden}
    if sorted(c.id for c in run.cases) != sorted(by_id):
        return ["the run's cases differ from golden_v1: rerun the baseline"]
    failures = []
    for c in run.cases:
        expected = retrieval_metrics(c.retrieved, by_id[c.id].relevant_sections, run.config.top_k)
        if any(c.metrics.get(k) != v for k, v in expected.items()):
            failures.append(f"{c.id}: stored retrieval metrics differ from a recomputation")
    computed = aggregate([by_id[c.id] for c in run.cases], run.cases)
    if computed != run.aggregates:
        failures.append("stored aggregates differ from a recomputation over the cases")
    for group, reference in baseline["aggregates"].items():
        for key, before in reference.items():
            name, _, k = key.partition("@")
            if before is None or not ((name in RETRIEVAL_METRICS and k) or key in BLOCKING_JUDGE_METRICS):
                continue
            after = computed.get(group, {}).get(key)
            if after is None or before - after > MAX_DROP + 1e-9:  # tolerance: exactly 3 p.p. passes
                failures.append(f"{group} {key}: {before:.4f} -> {after} (drop over 3 p.p.)")
    return failures


def load_baseline():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    return baseline, load_run(ROOT / "results" / "runs" / f"{baseline['run_id']}.json")


def test_pinned_baseline_run_passes_the_gate():
    baseline, run = load_baseline()
    assert (run.config_hash, run.aggregates) == (baseline["config_hash"], baseline["aggregates"])
    assert judge_version(run) == baseline["judge"]
    assert baseline["pass_thresholds"] == PASS_THRESHOLDS[baseline["judge"]]
    assert gate_failures(run, baseline, load_config(CONFIG), load_golden(GOLDEN)) == []


def test_gate_fails_on_doctored_runs():
    baseline, run = load_baseline()
    config, golden = load_config(CONFIG), load_golden(GOLDEN)
    by_id = {c.id: c for c in golden}

    raised = json.loads(json.dumps(baseline))  # a 4 p.p. drop is the reference sitting 4 p.p. higher
    raised["aggregates"]["all"]["correctness"] += 0.04
    raised["aggregates"]["factual"]["hit@5"] += 0.04
    raised["aggregates"]["multi_hop"]["recall@5"] += 0.03  # exactly 3 p.p. is allowed
    raised["aggregates"]["all"]["faithfulness"] += 0.20  # reported, not blocking
    raised["aggregates"]["all"]["contextual_precision@5"] = 1.0  # an '@' alone does not make a key blocking
    failures = gate_failures(run, raised, config, golden)
    assert [f.split(":")[0] for f in failures] == ["all correctness", "factual hit@5"]

    unfaithful = run.model_copy(deep=True)  # coherent: every answer scored unfaithful, nothing else moved
    for c in unfaithful.cases:
        if c.metrics.get("faithfulness") is not None:
            c.metrics["faithfulness"] = 0.0
    unfaithful.aggregates = aggregate([by_id[c.id] for c in unfaithful.cases], unfaithful.cases)
    assert gate_failures(unfaithful, baseline, config, golden) == []

    doctored = run.model_copy(deep=True)
    doctored.cases[0].metrics["hit@5"] = 1 - doctored.cases[0].metrics["hit@5"]
    assert f"{run.cases[0].id}: stored retrieval metrics differ from a recomputation" in gate_failures(
        doctored, baseline, config, golden
    )

    stale_aggregates = run.model_copy(deep=True)
    stale_aggregates.cases[0].metrics["correctness"] = 0.0  # scores changed, old aggregates kept
    assert "stored aggregates differ from a recomputation over the cases" in gate_failures(
        stale_aggregates, baseline, config, golden
    )

    declined = run.model_copy(deep=True)  # coherent: retrieval found nothing, every answer scored 0
    for c in declined.cases:
        c.retrieved = []
        c.metrics |= retrieval_metrics([], by_id[c.id].relevant_sections, config.top_k)
        if c.metrics["correctness"] is not None:
            c.metrics["correctness"] = 0.0
    declined.aggregates = aggregate([by_id[c.id] for c in declined.cases], declined.cases)
    failures = gate_failures(declined, baseline, config, golden)
    assert "all hit@5" in [f.split(":")[0] for f in failures]
    assert "all correctness" in [f.split(":")[0] for f in failures]
    assert not any("recomputation" in f for f in failures)

    v1_run = load_run(ROOT / "results" / "runs" / "20261203T065921Z-21beb7875a2d-590abc.json")
    assert gate_failures(v1_run, baseline, config, golden) == ["judge version differs from baseline.json"]

    changed = config.model_copy(update={"chunk_size": config.chunk_size + 1})
    assert gate_failures(run, baseline, changed, golden) == ["results are stale: rerun the baseline"]

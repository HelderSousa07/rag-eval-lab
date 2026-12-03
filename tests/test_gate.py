"""CI gate (PLANO section 9), on CPU: the newest committed run in results/runs/ is the baseline run.

It must come from the current configs/baseline.yaml, its stored retrieval metrics must match a
recomputation against golden_v1, and no retrieval or judge aggregate may drop more than 3 p.p. below
results/baseline.json.
"""

import json
from pathlib import Path

from rag_eval_lab.contracts import config_hash, load_config, load_golden, load_run
from rag_eval_lab.retrieval_metrics import retrieval_metrics
from rag_eval_lab.run import GOLDEN, JUDGE_METRICS

ROOT = Path(__file__).parents[1]
CONFIG = ROOT / "configs" / "baseline.yaml"
BASELINE = ROOT / "results" / "baseline.json"
# Judge limits stay "baseline minus 3 p.p." until the Wave 3 calibration sets them from human labels.
MAX_DROP = 0.03


def gate_failures(run, baseline, config, golden) -> list[str]:
    if run.config_hash != config_hash(config):
        return ["results are stale: rerun the baseline"]
    failures = []
    by_id = {c.id: c for c in golden}
    if sorted(c.id for c in run.cases) != sorted(by_id):
        failures.append("the run's cases differ from golden_v1: rerun the baseline")
    else:
        for c in run.cases:
            expected = retrieval_metrics(c.retrieved, by_id[c.id].relevant_sections, run.config.top_k)
            if any(c.metrics.get(k) != v for k, v in expected.items()):
                failures.append(f"{c.id}: stored retrieval metrics differ from a recomputation")
    for group, reference in baseline["aggregates"].items():
        for key, before in reference.items():
            if before is None or not ("@" in key or key in JUDGE_METRICS):
                continue
            after = run.aggregates.get(group, {}).get(key)
            if after is None or before - after > MAX_DROP + 1e-9:  # tolerance: exactly 3 p.p. passes
                failures.append(f"{group} {key}: {before:.4f} -> {after} (drop over 3 p.p.)")
    return failures


def newest_run():
    return max((load_run(p) for p in (ROOT / "results" / "runs").glob("*.json")), key=lambda r: r.created_at)


def test_committed_baseline_run_passes_the_gate():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert gate_failures(newest_run(), baseline, load_config(CONFIG), load_golden(GOLDEN)) == []


def test_gate_fails_on_a_doctored_run():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    config, golden = load_config(CONFIG), load_golden(GOLDEN)
    run = newest_run()

    dropped = run.model_copy(deep=True)
    dropped.aggregates["all"]["correctness"] -= 0.04
    dropped.aggregates["factual"]["hit@5"] -= 0.04
    dropped.aggregates["multi_hop"]["recall@5"] -= 0.03  # exactly 3 p.p. is allowed
    failures = gate_failures(dropped, baseline, config, golden)
    assert [f.split(":")[0] for f in failures] == ["all correctness", "factual hit@5"]

    doctored = run.model_copy(deep=True)
    doctored.cases[0].metrics["hit@5"] = 1 - doctored.cases[0].metrics["hit@5"]
    assert gate_failures(doctored, baseline, config, golden) == [
        f"{run.cases[0].id}: stored retrieval metrics differ from a recomputation"
    ]

    changed = config.model_copy(update={"chunk_size": config.chunk_size + 1})
    assert gate_failures(run, baseline, changed, golden) == ["results are stale: rerun the baseline"]

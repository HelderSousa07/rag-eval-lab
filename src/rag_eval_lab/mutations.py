"""Compare evaluator mutations with a saved full baseline run."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from statistics import fmean

from rag_eval_lab import rag, run
from rag_eval_lab.contracts import (
    QUESTION_TYPES,
    CaseResult,
    GoldenCase,
    RagConfig,
    Run,
    load_golden,
    load_run,
)

SEED = 42
CASES_PER_TYPE = 10
# One full-score drop in 30 pairs is 3.33 p.p. The judge reproduced scores exactly at temperature 0.
DETECTION_THRESHOLD = 0.05
ENGLISH_EMBEDDING = "nomic-embed-text"
OUTPUT_DIR = run.ROOT / "results" / "mutations"


@dataclass(frozen=True)
class Mutation:
    name: str
    metric: str
    why: str
    config: dict[str, int | str] = field(default_factory=dict)
    scope: str = "all"


MUTATIONS = (
    Mutation(
        "top-k-1",
        "recall",
        "One chunk can omit relevant sections, especially for multi-hop questions.",
        {"top_k": 1},
    ),
    Mutation("retrieval-off", "hit", "Empty retrieval cannot hit a relevant section."),
    Mutation(
        "english-embedding",
        "recall",
        "Portuguese queries may lose relevant English sections.",
        {"embedding_model": ENGLISH_EMBEDDING},
        "cross_lingual",
    ),
    Mutation(
        "no-grounding",
        "faithfulness",
        "With penalize_ambiguous_claims=False, faithfulness counts unsupported claims as faithful "
        "when the excerpts do not contradict them.",
        {"prompt_version": "no-grounding"},
    ),
    Mutation(
        "shuffled-context", "correctness", "Evidence for other questions can lead to incorrect answers."
    ),
    Mutation(
        "temperature-1-5",
        "correctness",
        "Higher temperature can introduce factual errors. The qwen3:8b Modelfile caps sampling "
        "at top_k 20 and top_p 0.95.",
    ),
)


def draw_subset(cases: list[GoldenCase]) -> list[GoldenCase]:
    rng = random.Random(SEED)
    return [
        case
        for kind in QUESTION_TYPES
        for case in rng.sample(
            sorted((c for c in cases if c.type == kind), key=lambda c: c.id), CASES_PER_TYPE
        )
    ]


def compare(baseline: list[float | None], mutated: list[float | None]) -> dict:
    pairs = [(a, b) for a, b in zip(baseline, mutated, strict=True) if a is not None and b is not None]
    original = fmean(a for a, _ in pairs) if pairs else None
    changed = fmean(b for _, b in pairs) if pairs else None
    drop = original - changed if original is not None and changed is not None else None
    return {
        "baseline_value": original,
        "mutated_value": changed,
        "drop": drop,
        "detected": round(drop, 12) >= DETECTION_THRESHOLD if drop is not None else None,
        "paired_cases": len(pairs),
        "eligible_cases": len(baseline),
    }


def compare_correct_refusals(
    baseline: dict[str, CaseResult], mutated: dict[str, CaseResult], cases: list[GoldenCase]
) -> dict:
    ids = [case.id for case in cases if case.type == "unanswerable"]
    baseline_refused = sum(baseline[case_id].metrics["refused"] == 1 for case_id in ids)
    mutated_refused = sum(mutated[case_id].metrics["refused"] == 1 for case_id in ids)
    return {
        "cases": len(ids),
        "baseline_refused": baseline_refused,
        "mutated_refused": mutated_refused,
        "baseline_value": baseline_refused / len(ids),
        "mutated_value": mutated_refused / len(ids),
    }


def _retrieve(cases: list[GoldenCase], config: RagConfig, index_config: RagConfig) -> dict:
    path = rag.index_path(index_config)
    try:
        if not (path / rag.COMPLETE).is_file():
            rag.ingest(index_config)
        return run.retrieve_all(cases, config, partial(rag.retrieve, path=path))
    finally:
        rag.close_clients()


def evaluate(baseline: Run, cases: list[GoldenCase]) -> dict:
    original = {case.id: case for case in baseline.cases}
    if original.keys() != {case.id for case in cases}:
        raise ValueError("The baseline run must contain exactly the cases in golden_v1")
    base = baseline.config
    if base.top_k == 1 or base.embedding_model == ENGLISH_EMBEDDING or base.prompt_version != "v1":
        raise ValueError("Use the unmodified baseline config with v1, top_k > 1, and the baseline embedding")

    subset = draw_subset(cases)
    # A rotation of a shuffled list assigns every question a different donor.
    shuffled_ids = [case.id for case in subset]
    random.Random(SEED).shuffle(shuffled_ids)
    donors = dict(zip(shuffled_ids, shuffled_ids[1:] + shuffled_ids[:1], strict=True))
    baseline_contexts = None
    rows = []
    start = time.perf_counter()
    for mutation in MUTATIONS:
        print(f"Running {mutation.name}", flush=True)
        started = time.perf_counter()
        config = base.model_copy(update=mutation.config)
        uses_judge = mutation.metric in run.JUDGE_METRICS
        selected = subset if uses_judge else cases
        generations = judged = None
        generation_settings = None

        if uses_judge:
            if baseline_contexts is None:
                baseline_contexts = _retrieve(subset, base, base)
                for case in subset:
                    current = [chunk.chunk_id for chunk, _ in baseline_contexts[case.id][0]]
                    saved = [chunk.chunk_id for chunk in original[case.id].retrieved]
                    if current != saved:
                        raise ValueError(f"Retrieved chunks for {case.id} differ from the saved baseline")
            retrieved = baseline_contexts
            if mutation.name == "shuffled-context":
                retrieved = {
                    case_id: (baseline_contexts[donor][0], baseline_contexts[case_id][1])
                    for case_id, donor in donors.items()
                }
            settings = rag.GENERATION
            if mutation.name == "temperature-1-5":
                settings = settings | {"options": settings["options"] | {"temperature": 1.5}}
            generation_settings = {
                "temperature": settings["options"]["temperature"],
                "prompt_version": config.prompt_version,
            }
            generations = run.generate_all(selected, retrieved, config, rag.generate, settings=settings)
            judged = run.judge_all(
                selected,
                retrieved,
                generations,
                config,
                *run.deepeval_judge(config),
                metrics=(mutation.metric,),
            )
        elif mutation.name == "retrieval-off":
            retrieved = run.retrieve_all(selected, config, lambda question, config: [])
        else:
            index_config = config if mutation.name == "english-embedding" else base
            retrieved = _retrieve(selected, config, index_config)

        mutated = run.build_run(config, selected, retrieved, generations, judged)
        mutated.run_id += f"-{mutation.name}"
        print(run.write_run(mutated, output_dir=OUTPUT_DIR / "runs"), flush=True)

        baseline_key = mutation.metric if uses_judge else f"{mutation.metric}@{base.top_k}"
        mutated_key = mutation.metric if uses_judge else f"{mutation.metric}@{config.top_k}"
        included = [
            case.id
            for case in selected
            if case.type != "unanswerable" and (mutation.scope == "all" or mutation.scope == case.type)
        ]
        changed = {case.id: case for case in mutated.cases}
        row = {
            "mutation": mutation.name,
            "why": mutation.why,
            "scope": mutation.scope,
            "cases": len(selected),
            "baseline_metric": baseline_key,
            "mutated_metric": mutated_key,
            **compare(
                [original[case_id].metrics.get(baseline_key) for case_id in included],
                [changed[case_id].metrics.get(mutated_key) for case_id in included],
            ),
            "run_id": mutated.run_id,
            "generation_settings": generation_settings,
            "elapsed_seconds": time.perf_counter() - started,
        }
        if mutation.name == "no-grounding":
            row["correct_refusal_rate"] = compare_correct_refusals(original, changed, selected)
        rows.append(row)
    return {
        "baseline_run_id": baseline.run_id,
        "seed": SEED,
        "subset_ids": [case.id for case in subset],
        "context_donors": donors,
        "drop_threshold": DETECTION_THRESHOLD,
        "elapsed_seconds": time.perf_counter() - start,
        "results": rows,
    }


def write_summary(summary: dict, output: Path = OUTPUT_DIR) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "mutations_v1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Evaluator mutations v1",
        "",
        f"Baseline run: `{summary['baseline_run_id']}`.",
        f"Detection requires a drop of at least {summary['drop_threshold'] * 100:g} percentage points.",
        "Means use paired scores. The table's primary metrics are undefined on unanswerable cases.",
        f"Elapsed wall time: {summary['elapsed_seconds']:.1f} s, including index builds if needed.",
        "",
        "| Mutation | Metric | Rationale | Scored pairs | Baseline | Mutated | Drop (pp) | Detected |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in summary["results"]:
        metric = row["baseline_metric"]
        if row["mutated_metric"] != metric:
            metric += f" → {row['mutated_metric']}"
        if row["scope"] != "all":
            metric += f" ({row['scope']})"
        drop = row["drop"]
        if drop is None:
            baseline = mutated = delta = "—"
            detected = "Unavailable"
        else:
            baseline = f"{row['baseline_value']:.2%}"
            mutated = f"{row['mutated_value']:.2%}"
            delta = f"{drop * 100:+.2f}"
            detected = "Yes" if row["detected"] else "No"
        lines.append(
            f"| {row['mutation']} | {metric} | {row['why']} | {row['paired_cases']}/{row['eligible_cases']}"
            f" | {baseline} | {mutated} | {delta} | {detected} |"
        )
    refusals = next(
        row["correct_refusal_rate"] for row in summary["results"] if "correct_refusal_rate" in row
    )
    total = refusals["cases"]
    lines.extend(
        (
            "",
            f"Correct refusals for `no-grounding` were {refusals['baseline_refused']}/{total} at baseline "
            f"and {refusals['mutated_refused']}/{total} after mutation, using stored refusal flags. "
            f"The prompt retains the refusal rule. One case changes this rate by {100 / total:g} p.p.",
        )
    )
    subset = ", ".join(f"`{case_id}`" for case_id in summary["subset_ids"])
    lines.extend(("", f"Generation subset (seed {summary['seed']}, 10 per type): {subset}.", ""))
    (output / "mutations_v1.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="full A2 baseline run JSON")
    args = parser.parse_args()
    summary = evaluate(load_run(args.baseline), load_golden(run.GOLDEN))
    write_summary(summary)
    print(OUTPUT_DIR / "mutations_v1.md")


if __name__ == "__main__":
    main()

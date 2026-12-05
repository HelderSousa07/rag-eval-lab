"""Retrieval config matrix: `python -m rag_eval_lab.matrix`.

Scores retrieval only (no generation, no judge) on the whole golden set for every config in GRID, then
for top_k 3 and 10 on the best one (highest recall@5 over all cases; ndcg@5 breaks ties). Writes each
config to configs/matrix/<name>.yaml, each run to results/matrix/runs/ and the table to
results/matrix/matrix_v1.{md,json}.

`--finalists BASELINE_RUN RUN ...` writes results/matrix/finalists_v1.{md,json}: judged finalist runs
(results/matrix/judged/) against the judged baseline, on retrieval, correctness, faithfulness and refusals.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from statistics import fmean

import yaml

from rag_eval_lab import calibration, mutations, rag, report, run
from rag_eval_lab.contracts import QUESTION_TYPES, RagConfig, Run, load_config, load_golden, load_run

CONFIG_DIR = run.ROOT / "configs" / "matrix"
OUTPUT_DIR = run.ROOT / "results" / "matrix"
BASELINE = load_config(run.ROOT / "configs" / "baseline.yaml")
TOP_KS = (3, 10)
# Grouped by embedding model, so only one model is loaded at a time.
GRID = [
    BASELINE.model_copy(
        update={
            "chunk_size": size,
            "chunk_overlap": size * 15 // 100,
            "embedding_model": model,
            "hybrid": hybrid,
            "top_k": 5,
        }
    )
    for model in ("bge-m3", "nomic-embed-text")
    for size in (500, 1000, 2000)
    for hybrid in (False, True)
]
METRICS = ("hit", "recall", "mrr", "ndcg")


def name(config: RagConfig) -> str:
    search = "hybrid" if config.hybrid else "dense"
    return f"c{config.chunk_size}-{config.embedding_model}-{search}-k{config.top_k}"


def measure(config: RagConfig, cases: list, index_config: RagConfig | None = None) -> dict:
    """Write the config, (re)build its index unless `index_config` names one to reuse, score retrieval."""
    path = CONFIG_DIR / f"{name(config)}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.model_dump(), sort_keys=False), encoding="utf-8")
    config = load_config(path)  # the run records exactly what the file holds
    build_s = None
    if index_config is None:
        index_config = config
        start = time.perf_counter()
        rag.ingest(config)
        build_s = time.perf_counter() - start
    result = run.build_run(config, cases, mutations._retrieve(cases, config, index_config))
    result.run_id += f"-{name(config)}"
    print(run.replace_run(result, OUTPUT_DIR / "runs"), flush=True)  # the folder matches the table
    return {
        "name": name(config),
        "run_id": result.run_id,
        "config": config.model_dump(),
        "index_build_seconds": build_s,
        "aggregates": result.aggregates,
    }


def write_table(summary: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "matrix_v1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Retrieval config matrix v1",
        "",
        "Retrieval metrics only, over the whole golden set; metrics are @k with k = the config's top_k.",
        "Unanswerable cases have no relevant sections and are left out of every mean.",
        f"Best grid config (highest recall@5, ndcg@5 breaks ties): `{summary['best']}`. "
        f"Baseline: `{summary['baseline']}`.",
        f"Elapsed wall time: {summary['elapsed_seconds']:.0f} s.",
    ]
    for group in ("all", *(t for t in QUESTION_TYPES if t != "unanswerable")):
        lines += ["", f"## {group}", "", "| Config | k | Index build (s) | Hit | Recall | MRR | nDCG |"]
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in summary["results"]:
            k = row["config"]["top_k"]
            agg = row["aggregates"][group]
            build = row["index_build_seconds"]
            label = row["name"] + " (baseline)" * (row["name"] == summary["baseline"])
            lines.append(
                f"| {label} | {k} | {'reused' if build is None else f'{build:.0f}'} | "
                + " | ".join(f"{agg[f'{m}@{k}']:.3f}" for m in METRICS)
                + " |"
            )
    (OUTPUT_DIR / "matrix_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def finalist_row(result: Run) -> dict:
    """Headline numbers of one judged run; pass rates use its judge version's thresholds."""
    thresholds = calibration.PASS_THRESHOLDS[calibration.judge_version(result)]
    agg, k = result.aggregates["all"], result.config.top_k
    row = {"name": name(result.config), "run_id": result.run_id, f"hit@{k}": agg[f"hit@{k}"]}
    row[f"recall@{k}"] = agg[f"recall@{k}"]
    for metric in ("correctness", "faithfulness"):
        scores = [c.metrics[metric] for c in result.cases if c.metrics.get(metric) is not None]
        row[metric] = fmean(scores)
        row[f"{metric}_pass_rate"] = fmean(score >= thresholds[metric] for score in scores)
    row["correct_refusal_rate"] = agg["correct_refusal_rate"]
    row["false_refusal_rate"] = agg["false_refusal_rate"]
    row["retrieval_failures"], row["generation_failures"] = report.failure_split(result)
    return row


def write_finalists(baseline: Run, finalists: list[Run]) -> None:
    runs = (baseline, *finalists)
    # the table's labels say v2 thresholds and @5: refuse anything else rather than mislabel it
    if any(calibration.judge_version(r) != "v2" or r.config.top_k != 5 for r in runs):
        raise ValueError("finalists table: every run must be judged with v2 at top_k 5")
    rows = [finalist_row(r) for r in runs]
    out = OUTPUT_DIR / "finalists_v1"
    out.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    pct = "{:.1%}".format
    lines = [
        "# Judged finalists v1",
        "",
        "The two best retrieval configs by recall@5, generated on all 140 golden cases and judged with",
        "judge v2 on correctness and faithfulness, against the v2 baseline.",
        "Pass rates use v2's thresholds (0.8).",
        "Failures are answerable cases below the correctness threshold: retrieval failures when recall@5 is",
        "below 1, generation failures when it is 1.",
        "",
        "| Config | Hit@5 | Recall@5 | Correctness | Correct (≥ 0.8) | Faithfulness | Faithful (≥ 0.8) "
        "| Correct refusals | False refusals | Retrieval failures | Generation failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        label = row["name"] + " (baseline)" * (row["run_id"] == baseline.run_id)
        lines.append(
            f"| {label} | {pct(row['hit@5'])} | {pct(row['recall@5'])} | {row['correctness']:.3f} "
            f"| {pct(row['correctness_pass_rate'])} | {row['faithfulness']:.3f} "
            f"| {pct(row['faithfulness_pass_rate'])} | {pct(row['correct_refusal_rate'])} "
            f"| {pct(row['false_refusal_rate'])} | {row['retrieval_failures']} "
            f"| {row['generation_failures']} |"
        )
    out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.with_suffix(".md"))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_lab.matrix")
    parser.add_argument("--finalists", type=Path, nargs="+", metavar="RUN_JSON", help="baseline run first")
    args = parser.parse_args()
    if args.finalists:
        baseline, *finalists = map(load_run, args.finalists)
        write_finalists(baseline, finalists)
        return
    cases = load_golden(run.GOLDEN)
    start = time.perf_counter()
    rows = []
    for config in GRID:
        if rows and rows[-1]["config"]["embedding_model"] != config.embedding_model:
            # Wave 2: Ollama crashed loading a model while another still held the GPU
            subprocess.run(["ollama", "stop", rows[-1]["config"]["embedding_model"]], check=True)
        rows.append(measure(config, cases))
    best = max(rows, key=lambda r: (r["aggregates"]["all"]["recall@5"], r["aggregates"]["all"]["ndcg@5"]))
    best_config = load_config(CONFIG_DIR / f"{best['name']}.yaml")
    if rows[-1]["config"]["embedding_model"] != best_config.embedding_model:
        subprocess.run(["ollama", "stop", rows[-1]["config"]["embedding_model"]], check=True)
    for k in TOP_KS:
        rows.append(measure(best_config.model_copy(update={"top_k": k}), cases, best_config))
    write_table(
        {
            "golden": run.GOLDEN.name,
            "baseline": name(BASELINE),
            "best": best["name"],
            "elapsed_seconds": time.perf_counter() - start,
            "results": rows,
        }
    )
    print(OUTPUT_DIR / "matrix_v1.md")


if __name__ == "__main__":
    main()

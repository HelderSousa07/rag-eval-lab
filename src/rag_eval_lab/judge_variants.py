"""Judge variants on the dev labels: `python -m rag_eval_lab.judge_variants [variant ...]`.

Re-judges the dev split of data/human_labels/labels.csv on correctness and faithfulness, once per judge
variant, with the answers and excerpts the labeled run produced: answers come from the generation cache,
excerpts are rebuilt from the chunk ids that run saved. Writes one contract Run per variant to
results/calibration/runs/. Test labels are never read past their split: test is scored once, at the end.
"""

from __future__ import annotations

import argparse
import time

from rag_eval_lab import rag, run
from rag_eval_lab.contracts import GoldenCase, Run, load_golden, load_labels, load_run
from rag_eval_lab.sections import load_sections

LABELS = run.ROOT / "data" / "human_labels" / "labels.csv"
OUTPUT_DIR = run.ROOT / "results" / "calibration" / "runs"
METRICS = ("correctness", "faithfulness")
BIG_JUDGE = "gemma4:12b"
STRICT_CORRECTNESS_STEPS = [
    "List the key points of the expected output. Any key point missing from the actual output is a failure.",
    "Any material factual error, or any statement contradicting the expected output, is a failure, "
    "whatever else is right.",
    "A refusal (saying the documentation does not answer) is a failure: the expected output has an answer.",
    "The two may be in different languages (English or Portuguese): judge the meaning, not the language "
    "or the wording.",
    "Extra detail or code is fine unless it is wrong.",
]
# name -> (RagConfig changes, deepeval_judge keywords)
VARIANTS = {
    "v1": ({}, {}),
    "faith-penalize": ({}, {"penalize_ambiguous_claims": True}),
    "strict-correctness": ({}, {"correctness_steps": STRICT_CORRECTNESS_STEPS}),
    "think": ({}, {"think": True}),
    "big-judge": ({"judge_model": BIG_JUDGE}, {}),
}


def dev_inputs() -> tuple[Run, list[GoldenCase], dict, dict]:
    """The labeled run, its dev cases, their excerpts and their cached answers."""
    dev = [label for label in load_labels(LABELS, require_complete=True) if label.split == "dev"]
    (run_id,) = {label.run_id for label in dev}
    labeled = load_run(run.RUNS_DIR / f"{run_id}.json")
    ids = {label.id for label in dev}
    cases = [c for c in load_golden(run.GOLDEN) if c.id in ids]
    base = labeled.config
    texts = {
        c["chunk_id"]: c["text"]
        for c in rag.chunk_sections(load_sections(), base.chunk_size, base.chunk_overlap)
    }
    saved = {r.id: r for r in labeled.cases}
    # retrieval ms is not re-measured here: 0
    retrieved = {c.id: ([(ch, texts[ch.chunk_id]) for ch in saved[c.id].retrieved], 0.0) for c in cases}
    for c in cases:  # never generate here: a miss means the excerpts were not rebuilt exactly
        key = run.generation_key(c.question, retrieved[c.id][0], base)
        if not run.cache_path("generations", key).exists():
            raise RuntimeError(f"no cached answer for {c.id}: excerpts differ from the labeled run")
    generations = run.generate_all(cases, retrieved, base)
    if any(generations[c.id]["answer"] != saved[c.id].answer for c in cases):
        raise RuntimeError("cached answers differ from the labeled run")
    return labeled, cases, retrieved, generations


def judge_variant(name: str, labeled: Run, cases: list, retrieved: dict, generations: dict) -> Run:
    changes, keywords = VARIANTS[name]
    config = labeled.config.model_copy(update=changes)
    judged = run.judge_all(
        cases, retrieved, generations, config, *run.deepeval_judge(config, **keywords), metrics=METRICS
    )
    result = run.build_run(config, cases, retrieved, generations, judged)
    result.run_id += f"-{name}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variants", nargs="*", default=list(VARIANTS))
    args = parser.parse_args()
    inputs = dev_inputs()
    for name in args.variants:
        start = time.perf_counter()
        result = judge_variant(name, *inputs)
        for old in OUTPUT_DIR.glob(f"*-{name}.json"):
            old.unlink()  # a rerun replaces the variant's run: the report plots every run in the folder
        path = run.write_run(result, output_dir=OUTPUT_DIR)
        print(f"{name}: {path.name}, {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()

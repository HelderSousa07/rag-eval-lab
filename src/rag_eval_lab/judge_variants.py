"""Judge variants on the labels: `python -m rag_eval_lab.judge_variants [--final] [variant ...]`.

Re-judges the dev split of data/human_labels/labels.csv on correctness and faithfulness, once per judge
variant, with the answers and excerpts the labeled run produced: answers come from the generation cache,
excerpts are rebuilt from the chunk ids that run saved. Writes one contract Run per variant to
results/calibration/runs/, its run_id ending in the variant. `--final` judges the test split instead, only
with v1 and the chosen v2, once, after v2 was picked on dev; those runs end in "test-<variant>".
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
    "v2": ({}, run.JUDGE_V2),  # plus refusals scored by the rubric rule
}
FINAL_VARIANTS = ("v1", "v2")


def label_inputs(split: str = "dev") -> tuple[Run, list[GoldenCase], dict, dict]:
    """The labeled run, the split's cases, their excerpts and their cached answers."""
    selected = [label for label in load_labels(LABELS, require_complete=True) if label.split == split]
    (run_id,) = {label.run_id for label in selected}
    labeled = load_run(run.RUNS_DIR / f"{run_id}.json")
    ids = {label.id for label in selected}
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


def judge_variant(
    name: str, labeled: Run, cases: list, retrieved: dict, generations: dict, tag: str | None = None
) -> Run:
    changes, keywords = VARIANTS[name]
    config = labeled.config.model_copy(update=changes)
    judged = run.judge_all(
        cases,
        retrieved,
        generations,
        config,
        *run.deepeval_judge(config, **keywords),
        metrics=METRICS,
        refusal_rule=name == "v2",
    )
    result = run.build_run(config, cases, retrieved, generations, judged)
    result.run_id += f"-{tag or name}"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="judge the held-out test split (v1 and v2 only)")
    parser.add_argument(
        "--rerun-test", action="store_true", help="with --final, replace test runs that already exist"
    )
    parser.add_argument("variants", nargs="*")
    args = parser.parse_args()
    variants = list(dict.fromkeys(args.variants or (FINAL_VARIANTS if args.final else VARIANTS)))
    if args.final and set(variants) - set(FINAL_VARIANTS):
        parser.error(f"--final judges test with {FINAL_VARIANTS} only")
    if args.final and not args.rerun_test:
        # test is judged once by design: an existing test run is the result, not a cache
        done = {run.run_tag(p) for p in OUTPUT_DIR.glob("*.json")} & {f"test-{name}" for name in variants}
        if done:
            parser.error(f"test already judged for {sorted(done)}; pass --rerun-test to replace it")
    inputs = label_inputs("test" if args.final else "dev")
    for name in variants:
        start = time.perf_counter()
        tag = f"test-{name}" if args.final else name
        # a rerun replaces the variant's run: the report plots every run in the folder
        path = run.replace_run(judge_variant(name, *inputs, tag=tag), OUTPUT_DIR)
        print(f"{name}: {path.name}, {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()

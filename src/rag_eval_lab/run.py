"""Eval runner: `python -m rag_eval_lab.run configs/baseline.yaml [--limit N]`.

Runs a config over the golden set in three separate steps (retrieve, generate, judge) and writes
results/runs/<run_id>.json as a contract `Run`. The generator and the judge do not fit in the GPU
together, so every answer is generated before any is judged. Generations and judgments are cached under
.cache/, keyed by a hash of what produced them, so a rerun resumes where the last one stopped: run a long
set in chunks by raising --limit. A failed judgment is never cached.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")  # before deepeval is imported

import deepeval
from deepeval.test_case import LLMTestCase

from rag_eval_lab.contracts import (
    CaseResult,
    GoldenCase,
    RagConfig,
    RetrievedChunk,
    Run,
    config_hash,
    load_config,
    load_golden,
    load_run,
)
from rag_eval_lab.rag import GENERATION, REFUSAL, build_messages, close_clients, generate, retrieve
from rag_eval_lab.retrieval_metrics import retrieval_metrics

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "data" / "golden" / "golden_v1.jsonl"
RUNS_DIR = ROOT / "results" / "runs"
CACHE_DIR = ROOT / ".cache"

JUDGE_METRICS = (
    "contextual_precision",
    "contextual_recall",
    "contextual_relevancy",
    "faithfulness",
    "answer_relevancy",
    "correctness",
)
JUDGE_TRIES = 3
JUDGE_THINK = False  # gemma4 thinks by default; off is ~3x faster per case (owner to confirm)
# Fixed steps: GEval would otherwise ask the judge to write its own steps, which may differ between runs.
# Judge v2 (Wave 3 A2 calibration): v1 with these deepeval_judge keywords, and refusals scored by the rubric
# rule (judge_all's refusal_rule). Its pass thresholds are in calibration.PASS_THRESHOLDS.
JUDGE_V2 = {"penalize_ambiguous_claims": True}
# The labeling rubric: every answerable question has an answer, so a refusal is incorrect but claims nothing.
REFUSAL_SCORES = {"correctness": 0.0, "faithfulness": 1.0}
CORRECTNESS_STEPS = [
    "Compare the facts in the actual output with the expected output; contradicting it is a serious error.",
    "Check the actual output covers the key points of the expected output; missing ones lower the score.",
    "The two may be in different languages (English or Portuguese): judge the meaning, not the language "
    "or the wording.",
    "Extra detail or code is fine unless it contradicts the expected output.",
]

Contexts = list[tuple[RetrievedChunk, str]]
# (metric name, test case) -> (score in 0..1, reason); raises when the judge fails
Judge = Callable[[str, LLMTestCase], tuple[float, str]]


def is_refusal(text: str) -> bool:
    return any(sentence in text for sentence in REFUSAL.values())


def cache_path(kind: str, key: list) -> Path:
    digest = hashlib.sha256(
        json.dumps(key, sort_keys=True, ensure_ascii=False, default=str).encode()
    ).hexdigest()
    return CACHE_DIR / kind / f"{digest}.json"


def _cached(kind: str, key: list, compute: Callable[[], dict]) -> dict:
    path = cache_path(kind, key)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    value = compute()  # raises on failure, so a failure is never written
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)  # an interrupted write never leaves a half-written entry
    return value


def retrieve_all(
    cases: list[GoldenCase], config: RagConfig, retrieve_fn: Callable[[str, RagConfig], Contexts] = retrieve
) -> dict[str, tuple[Contexts, float]]:
    """Case id -> (chunks with their text, retrieval ms). Not cached: it is fast and deterministic."""
    out = {}
    for c in cases:
        start = time.perf_counter()
        out[c.id] = (retrieve_fn(c.question, config), (time.perf_counter() - start) * 1000)
    return out


def generation_key(
    question: str,
    contexts: Contexts,
    config: RagConfig,
    generate_fn: Callable[[str, Contexts, RagConfig, dict], str] = generate,
    settings: dict = GENERATION,
) -> list:
    # the messages carry the prompt, the question and the retrieved texts
    return [
        config_hash(config),
        settings,
        f"{generate_fn.__module__}.{generate_fn.__qualname__}",
        build_messages(question, contexts, config.prompt_version),
    ]


def generate_all(
    cases: list[GoldenCase],
    retrieved: dict[str, tuple[Contexts, float]],
    config: RagConfig,
    generate_fn: Callable[[str, Contexts, RagConfig, dict], str] = generate,
    settings: dict = GENERATION,
) -> dict[str, dict]:
    """Case id -> {"answer", "ms"}. `settings`: generation options outside RagConfig (think, temperature)."""
    out = {}
    for n, c in enumerate(cases, 1):
        contexts = retrieved[c.id][0]

        def compute(c=c, contexts=contexts) -> dict:
            start = time.perf_counter()
            text = generate_fn(c.question, contexts, config, settings)
            return {"answer": text, "ms": (time.perf_counter() - start) * 1000}

        out[c.id] = _cached(
            "generations", generation_key(c.question, contexts, config, generate_fn, settings), compute
        )
        print(f"generated {n}/{len(cases)}", file=sys.stderr)
    return out


def judge_all(
    cases: list[GoldenCase],
    retrieved: dict[str, tuple[Contexts, float]],
    generations: dict[str, dict],
    config: RagConfig,
    judge_fn: Judge,
    judge_identity: dict[str, dict],
    *,
    metrics: tuple[str, ...] = JUDGE_METRICS,
    refusal_rule: bool = False,
) -> dict[str, tuple[dict[str, float | None], dict[str, str]]]:
    """Case id -> (judge metrics, judge reasons). Unanswerable cases are scored by `refused` only.

    `judge_identity` maps each metric to everything that produced its scores (model, settings, metric
    prompt and parameters); it keys the judgment cache together with the test case. With `refusal_rule`, a
    refused answerable case gets REFUSAL_SCORES on those metrics without calling the judge.
    """
    out = {}
    for n, c in enumerate(cases, 1):
        scores: dict[str, float | None] = dict.fromkeys(metrics)
        reasons: dict[str, str] = {}
        if c.type != "unanswerable":
            test_case = LLMTestCase(
                input=c.question,
                actual_output=generations[c.id]["answer"],
                expected_output=c.expected_answer,
                retrieval_context=[text for _, text in retrieved[c.id][0]],
            )
            for name in metrics:
                if refusal_rule and name in REFUSAL_SCORES and is_refusal(test_case.actual_output):
                    scores[name], reasons[name] = REFUSAL_SCORES[name], "refusal: scored by the rubric rule"
                    continue
                key = [
                    name,
                    judge_identity[name],
                    test_case.input,
                    test_case.actual_output,
                    test_case.expected_output,
                    test_case.retrieval_context,
                ]

                def compute(name=name, test_case=test_case) -> dict:
                    score, reason = judge_fn(name, test_case)
                    if score is None or not 0 <= score <= 1:
                        raise ValueError(f"score out of range: {score}")
                    return {"score": score, "reason": reason or ""}

                for attempt in range(1, JUDGE_TRIES + 1):
                    try:
                        result = _cached("judgments", key, compute)
                    except Exception as e:  # a judge failure stays None and is counted
                        print(f"judge {name} on {c.id} failed (try {attempt}): {e!r}", file=sys.stderr)
                    else:
                        scores[name], reasons[name] = result["score"], result["reason"]
                        break
        out[c.id] = (scores, reasons)
        print(f"judged {n}/{len(cases)}", file=sys.stderr)
    return out


def deepeval_judge(
    config: RagConfig,
    *,
    think: bool = JUDGE_THINK,
    correctness_steps: list[str] = CORRECTNESS_STEPS,
    penalize_ambiguous_claims: bool = False,
) -> tuple[Judge, dict[str, dict]]:
    """The judge and its identity per metric (see judge_all). The keywords are the calibration variants."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
        GEval,
    )
    from deepeval.models import OllamaModel
    from deepeval.test_case import SingleTurnParams

    class NoThinkOllama(OllamaModel):
        # DeepEval never passes `think`, and gemma4 thinks by default: about 6x the tokens per call
        def load_model(self, async_mode: bool = False):
            client = super().load_model(async_mode)
            client.chat = functools.partial(client.chat, think=think)
            return client

    # OllamaModel sends the metric's pydantic schema as Ollama's `format`, so replies are constrained JSON
    model = NoThinkOllama(model=config.judge_model, temperature=0)
    common = dict(model=model, async_mode=False)
    metrics = {
        "contextual_precision": ContextualPrecisionMetric(**common),
        "contextual_recall": ContextualRecallMetric(**common),
        "contextual_relevancy": ContextualRelevancyMetric(**common),
        "faithfulness": FaithfulnessMetric(penalize_ambiguous_claims=penalize_ambiguous_claims, **common),
        "answer_relevancy": AnswerRelevancyMetric(**common),
        "correctness": GEval(
            name="Correctness",
            evaluation_steps=correctness_steps,
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            **common,
        ),
    }

    def judge(name: str, test_case: LLMTestCase) -> tuple[float, str]:
        metric = metrics[name]
        metric.measure(test_case, _show_indicator=False)
        return metric.score, metric.reason

    settings = {
        "deepeval": deepeval.__version__,  # pins the metric prompt templates
        "model": config.judge_model,
        "think": think,
        "temperature": model.temperature,
        "generation_kwargs": model.generation_kwargs,
    }
    identity = {
        name: settings
        | {
            "metric": type(m).__qualname__,
            "template": m.evaluation_template.__qualname__,
            # the metric's parameters, read before any measure() adds per-call state
            "params": {
                k: v for k, v in vars(m).items() if isinstance(v, str | int | float | bool | list | None)
            },
        }
        for name, m in metrics.items()
    }
    return judge, identity


def _mean(values: list[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return fmean(values) if values else None


def aggregate(cases: list[GoldenCase], results: list[CaseResult]) -> dict[str, dict[str, float | None]]:
    """Per question type and "all": the mean of every metric over the cases where it is not None."""
    types = {c.id: c.type for c in cases}
    groups: dict[str, list[CaseResult]] = {"all": results}
    for r in results:
        groups.setdefault(types[r.id], []).append(r)
    out = {}
    for group, rows in groups.items():
        metrics = dict.fromkeys(k for r in rows for k in r.metrics)
        agg = {k: _mean([r.metrics.get(k) for r in rows]) for k in metrics}
        answerable = [r for r in rows if types[r.id] != "unanswerable"]
        unanswerable = [r for r in rows if types[r.id] == "unanswerable"]
        if "refused" in metrics:
            agg["correct_refusal_rate"] = _mean([r.metrics.get("refused") for r in unanswerable])
            agg["false_refusal_rate"] = _mean([r.metrics.get("refused") for r in answerable])
        if metrics.keys() & JUDGE_METRICS:
            # Only requested judge slots count (six per answerable case in a full evaluation).
            agg["judge_failure_rate"] = _mean(
                [float(r.metrics[k] is None) for r in answerable for k in JUDGE_METRICS if k in r.metrics]
            )
        out[group] = agg
    return out


def build_run(
    config: RagConfig,
    cases: list[GoldenCase],
    retrieved: dict[str, tuple[Contexts, float]],
    generations: dict[str, dict] | None = None,
    judged: dict[str, tuple[dict[str, float | None], dict[str, str]]] | None = None,
) -> Run:
    results = []
    for c in cases:
        contexts, retrieval_ms = retrieved[c.id]
        scores, reasons = judged[c.id] if judged is not None else ({}, {})
        metrics = retrieval_metrics([chunk for chunk, _ in contexts], c.relevant_sections, config.top_k)
        answer, latency_ms = "", retrieval_ms
        if generations is not None:
            generation = generations[c.id]
            answer = generation["answer"]
            latency_ms += generation["ms"]
            metrics["refused"] = float(is_refusal(answer))
        results.append(
            CaseResult(
                id=c.id,
                retrieved=[chunk for chunk, _ in contexts],
                answer=answer,
                latency_ms=latency_ms,
                metrics=metrics | scores,
                judge_reasons=reasons,
            )
        )
    created = datetime.now(UTC)
    digest = config_hash(config)
    return Run(
        run_id=f"{created:%Y%m%dT%H%M%SZ}-{digest}-{uuid.uuid4().hex[:6]}",
        config_hash=digest,
        config=config,
        created_at=created,
        cases=results,
        aggregates=aggregate(cases, results),
    )


def write_run(run: Run, *, output_dir: Path | None = None) -> Path:
    output_dir = RUNS_DIR if output_dir is None else output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{run.run_id}.json"
    path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    load_run(path)  # what was written must load back as a contract Run
    return path


def run_tag(path: Path) -> str:
    """What follows the nonce in a run file's id, e.g. a matrix config or a judge variant ("" if none)."""
    parts = path.stem.split("-", 3)
    return parts[3] if len(parts) == 4 else ""


def replace_run(run: Run, output_dir: Path) -> Path:
    """Write the run; only then delete earlier runs in output_dir with the same tag."""
    path = write_run(run, output_dir=output_dir)
    for old in output_dir.glob("*.json") if run_tag(path) else ():  # an untagged run replaces nothing
        if old != path and run_tag(old) == run_tag(path):
            old.unlink()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_lab.run")
    parser.add_argument("config")
    parser.add_argument("--limit", type=int, help="only the first N golden cases")
    parser.add_argument("--judge", choices=("v1", "v2"), default="v1", help="judge version (default v1)")
    parser.add_argument("--metrics", nargs="+", choices=JUDGE_METRICS, default=JUDGE_METRICS)
    parser.add_argument("--out", type=Path, default=RUNS_DIR, help="output folder (default results/runs)")
    args = parser.parse_args()
    config = load_config(args.config)
    cases = load_golden(GOLDEN)[: args.limit]

    try:
        retrieved = retrieve_all(cases, config)
    finally:
        close_clients()
    start = time.perf_counter()
    generations = generate_all(cases, retrieved, config)
    generate_s = time.perf_counter() - start
    start = time.perf_counter()
    v2 = args.judge == "v2"
    judge = deepeval_judge(config, **JUDGE_V2) if v2 else deepeval_judge(config)
    judged = judge_all(
        cases, retrieved, generations, config, *judge, metrics=tuple(args.metrics), refusal_rule=v2
    )
    judge_s = time.perf_counter() - start

    run = build_run(config, cases, retrieved, generations, judged)
    if v2:
        run.run_id += "-v2"  # calibration.judge_version reads it: v2's pass thresholds apply
    path = write_run(run, output_dir=args.out)
    print(f"{path}: {len(cases)} cases, generate {generate_s:.0f}s, judge {judge_s:.0f}s")
    print(json.dumps(run.aggregates["all"], indent=2))


if __name__ == "__main__":
    main()

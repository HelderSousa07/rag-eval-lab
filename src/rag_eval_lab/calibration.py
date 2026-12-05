"""Compare judge scores with human labels on dev, or on held-out test with --final."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from rag_eval_lab.contracts import Label, Run, load_labels, load_run
from rag_eval_lab.labels import LABELS, REFUSAL_RULE, RELABELS, RUNS_DIR, labeled_run

# Pass cutoffs per judge version. v1 keeps the midpoint of the 0-to-1 scale. v2's were chosen on the 20 dev
# cases: a choice between 0.5 and 0.8, not a tuned optimum.
PASS_THRESHOLDS = {
    "v1": {"correctness": 0.5, "faithfulness": 0.5},
    "v2": {"correctness": 0.8, "faithfulness": 0.8},
}
METRICS = {"correctness": "correct", "faithfulness": "faithful"}


@dataclass(frozen=True)
class Agreement:
    n: int
    agreement: float | None
    kappa: float | None
    confusion: tuple[tuple[int, int], tuple[int, int]]
    fail_recall: float | None


def agreement_metrics(pairs: Iterable[tuple[bool, bool]]) -> Agreement:
    """Compare (reference pass, predicted pass) pairs, with fail first in the matrix."""
    counts = Counter(pairs)
    fail_fail, fail_pass = counts[False, False], counts[False, True]
    pass_fail, pass_pass = counts[True, False], counts[True, True]
    n = sum(counts.values())
    confusion = ((fail_fail, fail_pass), (pass_fail, pass_pass))
    if not n:
        return Agreement(n, None, None, confusion, None)

    agreement = (fail_fail + pass_pass) / n
    human_fail = fail_fail + fail_pass
    judge_fail = fail_fail + pass_fail
    expected = (human_fail * judge_fail + (n - human_fail) * (n - judge_fail)) / n**2
    kappa = (agreement - expected) / (1 - expected) if expected < 1 else None
    fail_recall = fail_fail / human_fail if human_fail else None
    return Agreement(n, agreement, kappa, confusion, fail_recall)


def judge_version(run: Run) -> str:
    """A run scored by judge v2 ends its run_id with "-v2" (judge_variants); every other run is v1."""
    return "v2" if run.run_id.endswith("-v2") else "v1"


def judge_agreement(labels: list[Label], run: Run) -> dict[str, Agreement]:
    """Pair scores by case id only when they refer to the exact answer the human rated."""
    cases = {case.id: case for case in run.cases}
    labeled_answers: dict[str, dict[str, str]] = {}
    for lb in labels:
        case = cases.get(lb.id)
        if case is None or not any(
            (score := case.metrics.get(metric)) is not None and isfinite(score) for metric in METRICS
        ):
            continue
        if lb.run_id not in labeled_answers:
            labeled_run = load_run(RUNS_DIR / f"{lb.run_id}.json")
            labeled_answers[lb.run_id] = {original.id: original.answer for original in labeled_run.cases}
        if labeled_answers[lb.run_id].get(lb.id) != case.answer:
            raise ValueError(f"{lb.id}: answer does not match labeled run {lb.run_id}")
    thresholds = PASS_THRESHOLDS[judge_version(run)]
    return {
        metric: agreement_metrics(
            (getattr(lb, field) == "pass", score >= thresholds[metric])
            for lb in labels
            if lb.id in cases and (score := cases[lb.id].metrics.get(metric)) is not None and isfinite(score)
        )
        for metric, field in METRICS.items()
    }


def owner_agreement(labels: list[Label], relabels: list[Label]) -> dict[str, Agreement]:
    """Compare repeat ratings for the same original answers."""
    originals = {lb.id: lb for lb in labels}
    pairs = [(originals[lb.id], lb) for lb in relabels if lb.id in originals]
    for original, repeat in pairs:
        if (original.run_id, original.split) != (repeat.run_id, repeat.split):
            raise ValueError(f"{repeat.id}: relabel run or split differs from the original")
    return {
        metric: agreement_metrics(
            (getattr(original, field) == "pass", getattr(repeat, field) == "pass")
            for original, repeat in pairs
        )
        for metric, field in METRICS.items()
    }


def print_agreement(
    title: str, results: dict[str, Agreement], *, without_rule: dict[str, Agreement] | None = None
) -> None:
    def display(value: float | None) -> str:
        return "N/A" if value is None else f"{value:.4f}"

    print(title)
    print("Confusion matrix rows = reference, columns = compared rater (fail, pass)")
    for metric, result in results.items():
        comparison = ""
        if without_rule is not None:
            human_only = without_rule[metric]
            comparison = f" kappa_without_rule={display(human_only.kappa)} (n={human_only.n})"
        print(
            f"{metric}: n={result.n} agreement={display(result.agreement)} "
            f"kappa={display(result.kappa)} confusion={result.confusion} "
            f"fail_recall={display(result.fail_recall)}{comparison}"
        )


def select_labels(labels: list[Label], *, final: bool) -> list[Label]:
    """Return complete labels from the one split available for judge comparison."""
    split = "test" if final else "dev"
    selected = [lb for lb in labels if lb.split == split]
    if any(lb.correct is None or lb.faithful is None for lb in selected):
        raise ValueError(f"{split} labels must be complete")
    return selected


def owner_reference(labels: list[Label], *, final: bool) -> dict[str, Agreement] | None:
    """Use the dev relabels for tuning and the pooled relabels for the final reference."""
    if not RELABELS.exists():
        return None
    relabels = load_labels(RELABELS)
    if not relabels or any(lb.correct is None or lb.faithful is None for lb in relabels):
        return None
    originals = labels if final else select_labels(labels, final=False)
    if any(lb.correct is None or lb.faithful is None for lb in originals):
        raise ValueError("original labels must be complete to calculate owner self-agreement")
    return owner_agreement(originals, relabels)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_lab.calibration")
    parser.add_argument("--run", type=Path, help="judge run JSON (defaults to the labeled v1 run)")
    parser.add_argument("--final", action="store_true", help="evaluate the judge on held-out test rows")
    args = parser.parse_args()

    split = "test" if args.final else "dev"
    labels = load_labels(LABELS)
    try:
        selected = select_labels(labels, final=args.final)
        owner = owner_reference(labels, final=args.final)
    except ValueError as error:
        parser.error(str(error))
    run = load_run(args.run) if args.run is not None else labeled_run()
    human_only = [lb for lb in selected if lb.notes != REFUSAL_RULE]
    rule_count = len(selected) - len(human_only)
    results = judge_agreement(selected, run)
    without_rule = judge_agreement(human_only, run) if rule_count else results
    version = judge_version(run)
    print(f"Run {run.run_id}, judge {version}, pass thresholds >= {PASS_THRESHOLDS[version]}")
    print(f"{len(selected)} {split} rows, including {rule_count} filled by the refusal rule")
    print_agreement(f"Judge vs human ({split})", results, without_rule=without_rule)

    if owner is not None:
        ceiling_split = "dev + test" if args.final else "dev"
        print_agreement(f"Owner self-agreement ({ceiling_split})", owner)


if __name__ == "__main__":
    main()

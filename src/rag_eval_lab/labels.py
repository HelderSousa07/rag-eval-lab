"""Human labels for judge calibration (PLANO section 7).

Use `python -m rag_eval_lab.labels sample|sheet|relabel`.

`sample` draws 60 judged answers at random from the labeled run (the judge v1 baseline), splits them
30 dev / 30 test, keeps the first 20 of each split in draw order (the owner cut the labeling to 40) and
writes data/human_labels/labels.csv. Refusals are filled by the rubric's rule; every other label is empty.
`sheet` writes the labeling sheet: one offline HTML page, in the CSV's order, with what the generator
saw and answered and no judge score or reason, so the labels stay blind to the judge. The sheet holds
corpus text and is rebuilt from the CSV, the run and the local corpus, so it is gitignored.
`relabel` draws 10 human-labeled cases per split and writes a blank relabels.csv and a blind sheet.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
from pathlib import Path

from rag_eval_lab.contracts import LABEL_COLUMNS, GoldenCase, Label, Run, load_golden, load_labels, load_run
from rag_eval_lab.rag import chunk_sections
from rag_eval_lab.run import GOLDEN, ROOT, RUNS_DIR, cache_path, generation_key
from rag_eval_lab.sections import load_sections

# The judge v1 baseline the labels were drawn from. results/baseline.json pinned it then; it pins v2 now.
LABELED_RUN = RUNS_DIR / "20261203T065921Z-21beb7875a2d-590abc.json"
LABELS = ROOT / "data" / "human_labels" / "labels.csv"
SHEET = ROOT / "data" / "human_labels" / "sheet.html"
RELABELS = LABELS.with_name("relabels.csv")
RELABEL_SHEET = SHEET.with_name("relabel_sheet.html")
SEED = 20261203
SIZE = 60  # half dev, half test
PER_SPLIT = 20  # labeled per split: a random cut, since the draw order is random
RELABEL_PER_SPLIT = 10
REFUSAL_RULE = "refusal: filled by the rubric rule"


def labeled_run() -> Run:
    return load_run(LABELED_RUN)


def draw(run: Run, seed: int = SEED, size: int = SIZE) -> list[Label]:
    """A random sample of the cases the judge scored on both correctness and faithfulness, in draw order."""
    judged = [
        c.id
        for c in run.cases
        if c.metrics.get("correctness") is not None and c.metrics.get("faithfulness") is not None
    ]
    rng = random.Random(seed)
    ids = rng.sample(judged, size)
    dev = set(rng.sample(ids, size // 2))
    kept = set([i for i in ids if i in dev][:PER_SPLIT] + [i for i in ids if i not in dev][:PER_SPLIT])
    return [
        Label(id=i, run_id=run.run_id, split="dev" if i in dev else "test", correct=None, faithful=None)
        for i in ids
        if i in kept
    ]


def draw_relabels(labels: list[Label], seed: int = SEED) -> list[Label]:
    """Sample human-labeled cases within each split, then shuffle the combined draw."""
    rng = random.Random(seed)
    drawn = []
    for split in ("dev", "test"):
        eligible = [
            lb
            for lb in labels
            if lb.split == split
            and lb.notes != REFUSAL_RULE
            and lb.correct is not None
            and lb.faithful is not None
        ]
        if len(eligible) < RELABEL_PER_SPLIT:
            raise ValueError(f"{split}: need {RELABEL_PER_SPLIT} human-labeled rows for relabeling")
        drawn.extend(rng.sample(eligible, RELABEL_PER_SPLIT))
    rng.shuffle(drawn)
    return [lb.model_copy(update={"correct": None, "faithful": None, "notes": ""}) for lb in drawn]


def fill_refusals(labels: list[Label], run: Run) -> list[Label]:
    """The rubric's rule: these questions have answers, so a refusal is correct = fail, faithful = pass."""
    refused = {c.id for c in run.cases if c.metrics.get("refused")}
    update = {"correct": "fail", "faithful": "pass", "notes": REFUSAL_RULE}
    return [lb.model_copy(update=update) if lb.id in refused else lb for lb in labels]


def write_labels(labels: list[Label], path: Path = LABELS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:  # never overwrite labels the owner filled in
        writer = csv.DictWriter(f, LABEL_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(lb.model_dump(mode="json") for lb in labels)


def chunk_texts(run: Run) -> dict[str, str]:
    """chunk_id -> the text the generator saw, rebuilt by chunking the local corpus with the run's config."""
    return {
        c["chunk_id"]: c["text"]
        for c in chunk_sections(load_sections(), run.config.chunk_size, run.config.chunk_overlap)
    }


def check_evidence(labels: list[Label], run: Run, golden: list[GoldenCase], texts: dict[str, str]) -> None:
    """Raise unless each case's rebuilt prompt is the one its answer was generated from (generation cache)."""
    questions, results = {c.id: c.question for c in golden}, {c.id: c for c in run.cases}
    for lb in labels:
        retrieved = results[lb.id].retrieved
        if missing := [ch.chunk_id for ch in retrieved if ch.chunk_id not in texts]:
            raise ValueError(
                f"{lb.id}: {missing} not in the local corpus (run python -m rag_eval_lab.corpus)"
            )
        contexts = [(ch, texts[ch.chunk_id]) for ch in retrieved]
        path = cache_path("generations", generation_key(questions[lb.id], contexts, run.config))
        if (
            not path.exists()
            or json.loads(path.read_text(encoding="utf-8"))["answer"] != results[lb.id].answer
        ):
            raise ValueError(
                f"{lb.id}: the rebuilt excerpts are not the ones the generator saw "
                "(corpus drift, or no .cache/generations entry from the run)"
            )


def sheet_html(
    labels: list[Label], run: Run, golden: list[GoldenCase], texts: dict[str, str], *, relabel: bool = False
) -> str:
    title, csv_name = ("Relabeling sheet", "relabels.csv") if relabel else ("Labeling sheet", "labels.csv")
    cases, results = {c.id: c for c in golden}, {c.id: c for c in run.cases}
    e = html.escape
    parts = []
    for n, lb in enumerate(labels, 1):
        case, result = cases[lb.id], results[lb.id]
        excerpts = "".join(
            f"<h4>[{i}] {e(ch.doc)}#{e(ch.heading)}</h4><pre>{e(texts[ch.chunk_id])}</pre>"
            for i, ch in enumerate(result.retrieved, 1)
        )
        parts.append(
            f'<section id="{e(lb.id)}"><h2>{n}. {e(lb.id)} &middot; {lb.split} &middot; {e(case.type)}</h2>'
            f"<h3>Question</h3><p class=q>{e(case.question)}</p>"
            f"<h3>Expected answer</h3><pre>{e(case.expected_answer)}</pre>"
            f"<details open><summary>Excerpts the generator saw ({len(result.retrieved)})</summary>{excerpts}"
            f"</details><h3>Answer</h3><pre class=a>{e(result.answer)}</pre></section>"
        )
    return (
        f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>'
        "body{font-family:system-ui,sans-serif;max-width:60rem;margin:auto;padding:1rem;line-height:1.4}"
        "section{border-top:2px solid #888;margin-top:2rem}pre{white-space:pre-wrap;background:#f4f4f4;"
        "padding:.5rem}pre.a{background:#eef4ff}.q{font-size:1.15em;font-weight:600}</style></head><body>"
        f"<h1>{title}: {len(labels)} answers from run {e(run.run_id)}</h1>"
        "<p>For each answer, fill <code>correct</code> and <code>faithful</code> with <code>pass</code> or "
        f"<code>fail</code> in <code>data/human_labels/{csv_name}</code> (same order as this page). "
        "Label the two independently. <b>correct</b>: pass if the answer gives the key points "
        "of the expected answer and makes no material error. <b>faithful</b> (strict): pass only if "
        "every claim in the answer is "
        "backed by the excerpts shown; a claim they neither support nor contradict fails it. Every question "
        "here has an answer in the docs, so a refusal is <code>correct</code> = fail and "
        "<code>faithful</code> "
        "= pass (it claims nothing). Judge scores are left out on purpose.</p>"
        + "".join(parts)
        + "</body></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m rag_eval_lab.labels")
    parser.add_argument("command", choices=["sample", "sheet", "relabel"])
    command = parser.parse_args().command
    if command == "sample":
        run = labeled_run()
        labels = fill_refusals(draw(run), run)
    else:
        labels = load_labels(LABELS)
        if command == "relabel":
            if RELABELS.exists():
                raise FileExistsError(f"Refusing to overwrite {RELABELS}")
            labels = draw_relabels(labels)
        (run_id,) = {lb.run_id for lb in labels}
        run = load_run(RUNS_DIR / f"{run_id}.json")
    golden, texts = load_golden(GOLDEN), chunk_texts(run)
    check_evidence(labels, run, golden, texts)  # before any write: a failure leaves no CSV behind
    relabel = command == "relabel"
    csv_path, sheet_path = (RELABELS, RELABEL_SHEET) if relabel else (LABELS, SHEET)
    page = sheet_html(labels, run, golden, texts, relabel=relabel)
    if command != "sheet":
        write_labels(labels, csv_path)
        print(f"{csv_path}: {len(labels)} rows")
    sheet_path.write_text(page, encoding="utf-8")
    print(f"{sheet_path}: {len(labels)} answers")


if __name__ == "__main__":
    main()

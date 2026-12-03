import pytest

from rag_eval_lab import labels as L
from rag_eval_lab.contracts import load_golden, load_labels
from rag_eval_lab.run import GOLDEN, JUDGE_METRICS


def test_draw_is_reproducible_and_matches_the_committed_csv(tmp_path):
    run = L.pinned_run()
    labels = L.draw(run)
    assert labels == L.draw(run)
    path = tmp_path / "labels.csv"
    L.write_labels(labels, path)
    assert load_labels(path) == labels == load_labels(L.LABELS)  # contract format, as committed
    with pytest.raises(FileExistsError):
        L.write_labels(labels, path)

    scored = {c.id for c in run.cases if c.metrics["correctness"] is not None}
    assert len({lb.id for lb in labels}) == 60 and {lb.id for lb in labels} <= scored
    assert sorted(lb.split for lb in labels) == ["dev"] * 30 + ["test"] * 30
    assert all(lb.correct is lb.faithful is None and lb.notes == "" for lb in labels)


def test_sheet_carries_no_judge_score():
    run = L.pinned_run()
    labels = load_labels(L.LABELS)
    # CI has no corpus, so the excerpt texts are stand-ins
    texts = {ch.chunk_id: f"text of {ch.chunk_id}" for c in run.cases for ch in c.retrieved}
    page = L.sheet_html(labels, run, load_golden(GOLDEN), texts)
    assert page.count("<section") == 60
    results = {c.id: c for c in run.cases}
    for lb in labels:
        assert results[lb.id].retrieved[0].chunk_id in page
        for reason in results[lb.id].judge_reasons.values():
            assert reason not in page
    assert not any(name in page for name in JUDGE_METRICS)

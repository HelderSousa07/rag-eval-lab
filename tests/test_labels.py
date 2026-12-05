import pytest

from rag_eval_lab import labels as L
from rag_eval_lab import run as runner
from rag_eval_lab.contracts import load_golden, load_labels
from rag_eval_lab.run import GOLDEN, JUDGE_METRICS


def test_draw_is_reproducible_and_matches_the_committed_csv(tmp_path):
    run = L.labeled_run()
    labels = L.fill_refusals(L.draw(run), run)
    assert labels == L.fill_refusals(L.draw(run), run)
    path = tmp_path / "labels.csv"
    L.write_labels(labels, path)
    assert load_labels(path) == labels  # contract format
    committed = load_labels(L.LABELS, require_complete=True)  # the owner's labels on this draw
    assert [(lb.id, lb.run_id, lb.split) for lb in committed] == [
        (lb.id, lb.run_id, lb.split) for lb in labels
    ]
    assert all(lb in committed for lb in labels if lb.correct)  # refusal rows kept as the rule filled them
    with pytest.raises(FileExistsError):
        L.write_labels(labels, path)

    scored = {c.id for c in run.cases if c.metrics["correctness"] is not None}
    assert len({lb.id for lb in labels}) == 40 and {lb.id for lb in labels} <= scored
    assert sorted(lb.split for lb in labels) == ["dev"] * 20 + ["test"] * 20
    assert [lb.id for lb in labels] == [lb.id for lb in L.draw(run)]  # the cut keeps the draw order
    refused = {c.id for c in run.cases if c.metrics["refused"]}
    for lb in labels:
        filled = (lb.correct, lb.faithful, lb.notes) == ("fail", "pass", L.REFUSAL_RULE)
        assert filled if lb.id in refused else lb.correct is lb.faithful is None and lb.notes == ""


def test_sheet_carries_no_judge_score():
    run = L.labeled_run()
    labels = load_labels(L.LABELS)
    # CI has no corpus, so the excerpt texts are stand-ins
    texts = {ch.chunk_id: f"text of {ch.chunk_id}" for c in run.cases for ch in c.retrieved}
    page = L.sheet_html(labels, run, load_golden(GOLDEN), texts)
    assert page.count("<section") == 40
    results = {c.id: c for c in run.cases}
    for lb in labels:
        assert results[lb.id].retrieved[0].chunk_id in page
        for reason in results[lb.id].judge_reasons.values():
            assert reason not in page
    assert not any(name in page for name in JUDGE_METRICS)


def test_sheet_refuses_excerpts_the_generator_did_not_see(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path / "cache")
    run, golden = L.labeled_run(), load_golden(GOLDEN)
    labels = load_labels(L.LABELS)[:1]
    case = {c.id: c for c in run.cases}[labels[0].id]
    texts = {ch.chunk_id: f"text of {ch.chunk_id}" for ch in case.retrieved}
    question = {c.id: c.question for c in golden}[case.id]
    key = runner.generation_key(question, [(ch, texts[ch.chunk_id]) for ch in case.retrieved], run.config)
    runner._cached("generations", key, lambda: {"answer": case.answer, "ms": 1.0})
    L.check_evidence(labels, run, golden, texts)

    drifted = texts | {case.retrieved[0].chunk_id: "edited since the run"}
    with pytest.raises(ValueError, match=f"{case.id}: the rebuilt excerpts"):
        L.check_evidence(labels, run, golden, drifted)
    with pytest.raises(ValueError, match="not in the local corpus"):
        L.check_evidence(labels, run, golden, {})


def test_relabel_draw_is_reproducible_balanced_and_blind(tmp_path, monkeypatch):
    originals = load_labels(L.LABELS, require_complete=True)
    relabels = L.draw_relabels(originals)
    assert relabels == L.draw_relabels(originals)
    assert len({lb.id for lb in relabels}) == 20
    assert sorted(lb.split for lb in relabels) == ["dev"] * 10 + ["test"] * 10
    assert {lb.id for lb in relabels}.isdisjoint(lb.id for lb in originals if lb.notes == L.REFUSAL_RULE)
    assert [lb.id for lb in relabels] != [lb.id for lb in originals if lb.id in {r.id for r in relabels}]

    run = L.labeled_run()
    texts = {ch.chunk_id: "excerpt text" for case in run.cases for ch in case.retrieved}
    golden = load_golden(GOLDEN)
    csv_path, sheet_path = tmp_path / "relabels.csv", tmp_path / "relabel_sheet.html"
    monkeypatch.setattr(L, "RELABELS", csv_path)
    monkeypatch.setattr(L, "RELABEL_SHEET", sheet_path)
    monkeypatch.setattr(L, "chunk_texts", lambda run: texts)
    monkeypatch.setattr("sys.argv", ["labels", "relabel"])

    with pytest.raises(ValueError, match="the rebuilt excerpts"):
        L.main()
    assert not csv_path.exists() and not sheet_path.exists()

    checked = []
    monkeypatch.setattr(L, "check_evidence", lambda labels, *_: checked.extend(labels))
    L.main()
    assert checked == load_labels(csv_path) == relabels
    assert all(lb.correct is lb.faithful is None and lb.notes == "" for lb in relabels)
    page = sheet_path.read_text(encoding="utf-8")
    assert page.count("<section") == 20
    assert [page.index(f'<section id="{lb.id}">') for lb in relabels] == sorted(
        page.index(f'<section id="{lb.id}">') for lb in relabels
    )
    assert page == L.sheet_html(
        [
            lb.model_copy(update={"correct": "fail", "faithful": "pass", "notes": "PRIVATE NOTE"})
            for lb in relabels
        ],
        run,
        golden,
        texts,
        relabel=True,
    )
    assert "relabels.csv" in page
    assert not any(name in page for name in JUDGE_METRICS)
    assert not any(
        reason in page
        for case in run.cases
        if case.id in {lb.id for lb in relabels}
        for reason in case.judge_reasons.values()
    )

    with pytest.raises(FileExistsError):
        L.main()
    assert load_labels(csv_path) == relabels

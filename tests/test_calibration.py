import pytest

from rag_eval_lab import calibration as C
from rag_eval_lab import labels as L


def test_binary_agreement_matches_hand_calculation():
    # Human fail/pass by judge fail/pass: [[2, 2], [1, 5]].
    pairs = [(False, False)] * 2 + [(False, True)] * 2 + [(True, False)] + [(True, True)] * 5
    result = C.agreement_metrics(pairs)
    assert result.n == 10
    assert result.confusion == ((2, 2), (1, 5))
    assert result.agreement == pytest.approx(0.7)
    # Chance agreement is (4 * 3 + 6 * 7) / 100 = 0.54.
    assert result.kappa == pytest.approx(8 / 23)
    assert result.fail_recall == pytest.approx(0.5)


def test_binary_agreement_handles_undefined_metrics():
    result = C.agreement_metrics([(True, True), (True, True)])
    assert result.agreement == 1
    assert result.kappa is None  # expected agreement is 1
    assert result.fail_recall is None
    assert C.agreement_metrics([]).agreement is None


def test_calibration_cli_gates_splits_and_accepts_partial_runs(tmp_path, monkeypatch, capsys):
    run = L.labeled_run()
    originals = L.load_labels(L.LABELS, require_complete=True)
    dev = next(lb for lb in originals if lb.split == "dev")
    test = dev.model_copy(update={"id": "synthetic-test", "split": "test"})
    labels_path = tmp_path / "labels.csv"
    relabels_path = tmp_path / "relabels.csv"
    passed = dev.model_copy(update={"correct": "pass", "faithful": "fail", "notes": L.REFUSAL_RULE})
    L.write_labels([passed, test], labels_path)
    L.write_labels([dev, test], relabels_path)
    monkeypatch.setattr(C, "LABELS", labels_path)
    monkeypatch.setattr(C, "RELABELS", relabels_path)
    case = next(case for case in run.cases if case.id == dev.id)
    test_case = case.model_copy(update={"id": test.id})
    labeled = run.model_copy(update={"cases": [case, test_case]})
    (tmp_path / f"{run.run_id}.json").write_text(labeled.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr(C, "RUNS_DIR", tmp_path)
    partial = run.model_copy(
        update={
            "run_id": "partial-dev",
            "cases": [case.model_copy(update={"metrics": {"correctness": 0.5, "faithfulness": 0.49}})],
        }
    )
    path = tmp_path / "partial.json"
    path.write_text(partial.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["calibration", "--run", str(path)])
    C.main()
    dev_output = capsys.readouterr().out
    assert "Judge vs human (dev)" in dev_output
    assert "including 1 filled by the refusal rule" in dev_output
    assert "Run partial-dev" in dev_output
    assert "correctness: n=1 agreement=1.0000" in dev_output
    assert "faithfulness: n=1 agreement=1.0000" in dev_output
    assert dev_output.count("kappa_without_rule=N/A (n=0)") == 2
    assert "Owner self-agreement (dev)" in dev_output
    assert "(test)" not in dev_output

    synthetic_run = partial.model_copy(
        update={"cases": [*partial.cases, partial.cases[0].model_copy(update={"id": test.id})]}
    )
    monkeypatch.setattr(C, "labeled_run", lambda: synthetic_run)
    monkeypatch.setattr("sys.argv", ["calibration", "--final"])
    C.main()
    final_output = capsys.readouterr().out
    assert "Judge vs human (test)" in final_output
    assert "correctness: n=1" in final_output
    assert "Owner self-agreement (dev + test)" in final_output
    assert "correctness: n=2" in final_output
    assert "Judge vs human (dev)" not in final_output


def test_judge_agreement_rejects_an_answer_different_from_the_labeled_run():
    run = L.labeled_run()
    label = next(lb for lb in L.load_labels(L.LABELS) if lb.split == "dev")
    case = next(case for case in run.cases if case.id == label.id)
    changed = case.model_copy(update={"answer": case.answer + " Changed answer."})
    candidate = run.model_copy(update={"cases": [changed]})
    with pytest.raises(ValueError, match=label.id):
        C.judge_agreement([label], candidate)


def test_v2_runs_pass_at_the_v2_thresholds_and_other_runs_at_v1():
    run = L.labeled_run()
    dev = next(lb for lb in L.load_labels(L.LABELS) if lb.split == "dev" and lb.correct == "pass")
    case = next(c for c in run.cases if c.id == dev.id)
    scored = case.model_copy(update={"metrics": {"correctness": 0.7, "faithfulness": 0.8}})
    for suffix, correct_agrees in (("variant", True), ("test-v2", False)):
        variant = run.model_copy(update={"run_id": f"{run.run_id}-{suffix}", "cases": [scored]})
        assert C.judge_agreement([dev], variant)["correctness"].agreement == correct_agrees
    assert C.PASS_THRESHOLDS["v1"] == {"correctness": 0.5, "faithfulness": 0.5}

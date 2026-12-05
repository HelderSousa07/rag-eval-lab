import re
import subprocess
import sys
from pathlib import Path

import pytest
from kaleido.errors import ChromeNotFoundError

from rag_eval_lab import calibration, report
from rag_eval_lab.contracts import Label, config_hash, load_run
from rag_eval_lab.labels import write_labels
from rag_eval_lab.report import main

EXAMPLE = Path(__file__).parent / "fixtures" / "run_example.json"


def build_report(output: Path, *runs: Path) -> str:
    result = subprocess.run(
        [sys.executable, "-m", "rag_eval_lab.report", *map(str, runs), "--out", str(output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return (output / "index.html").read_text(encoding="utf-8")


def test_report_shows_quality_failure_split_and_refusal_rates(tmp_path):
    html = build_report(tmp_path / "report", EXAMPLE)
    stats = dict(re.findall(r"<dt>([^<]+)</dt>\s*<dd>([^<]+)</dd>", html))

    assert stats["Retrieval quality · Hit@5"] == "66.7%"
    assert stats["Generation quality · Mean correctness"] == "42.0%"
    assert stats["Retrieval failures"] == "2"
    assert stats["Generation failures"] == "1"
    assert stats["Correct refusal rate"] == "50.0%"
    assert stats["False refusal rate"] == "16.7%"
    assert stats["Judge failure rate"] == "2.8%"
    assert re.findall(r'<th scope="col">([^<]+)</th>', html)[:5] == [
        "Metric",
        "Factual",
        "Multi-hop",
        "Cross-lingual",
        "Unanswerable",
    ]
    assert '<th scope="row">Recall@5</th><td>100.0%</td><td>25.0%</td><td>50.0%</td><td>—</td>' in html
    assert '<th scope="row">Refused</th><td>0.0%</td><td>50.0%</td><td>0.0%</td><td>50.0%</td>' in html


def test_report_compares_runs_and_loads_plotly_once(tmp_path):
    second = tmp_path / "second.json"
    run = load_run(EXAMPLE)
    run.run_id = "example-alternative"
    run.aggregates["all"]["correctness"] = None
    second.write_text(run.model_dump_json(), encoding="utf-8")

    html = build_report(tmp_path / "report", EXAMPLE, second)

    assert re.search(r'"name":"example-baseline".*?"name":"example-alternative"', html)
    assert '"barmode":"group"' in html
    assert '"y":[0.6666666666666666,null]' in html
    assert html.count('src="https://cdn.plot.ly/') == 1
    assert '"x":[490,453,402,140]' in html
    assert "40 sampled, 40 accepted, 100%" in html


def test_report_uses_each_runs_retrieval_cutoff(tmp_path):
    top_one = tmp_path / "top-one.json"
    run = load_run(EXAMPLE)
    run.run_id = "example-top-one"
    run.config.top_k = 1
    run.config_hash = config_hash(run.config)
    for metrics in [*(case.metrics for case in run.cases), *run.aggregates.values()]:
        for key in ("hit", "recall", "mrr", "ndcg"):
            metrics[f"{key}@1"] = metrics.pop(f"{key}@5")
    top_one.write_text(run.model_dump_json(), encoding="utf-8")

    html = build_report(tmp_path / "report", EXAMPLE, top_one)

    assert "<dt>Retrieval quality · Hit@1</dt><dd>66.7%</dd>" in html
    assert '<th scope="row">Recall@1</th><td>100.0%</td><td>25.0%</td><td>50.0%</td><td>—</td>' in html
    assert '"customdata":["Hit@1","Mean correctness"]' in html
    assert html.count('"y":[0.6666666666666666,0.42000000000000004]') == 2


def test_wrong_multi_hop_answer_with_partial_recall_is_a_retrieval_failure(tmp_path):
    partial = tmp_path / "partial.json"
    run = load_run(EXAMPLE)
    cases = {case.id: case for case in run.cases}
    cases["mhop-0010"].metrics["correctness"] = 0.4
    cases["xl-0003"].metrics["correctness"] = 0.8
    partial.write_text(run.model_dump_json(), encoding="utf-8")

    html = build_report(tmp_path / "report", partial)
    stats = dict(re.findall(r"<dt>([^<]+)</dt>\s*<dd>([^<]+)</dd>", html))

    assert stats["Retrieval failures"] == "2"  # One miss and one partial retrieval among wrong answers.
    assert stats["Generation failures"] == "1"


def test_report_exports_plotly_pngs(tmp_path, monkeypatch):
    second = tmp_path / "second.json"
    run = load_run(EXAMPLE)
    run.run_id = "example-alternative"
    second.write_text(run.model_dump_json(), encoding="utf-8")
    html_dir = tmp_path / "report"
    png_dir = tmp_path / "img"
    monkeypatch.setattr(
        sys,
        "argv",
        ["rag_eval_lab.report", str(EXAMPLE), str(second), "--out", str(html_dir), "--png", str(png_dir)],
    )

    try:
        main()
    except ChromeNotFoundError:
        pytest.skip("Kaleido could not find Chrome or Chromium for PNG export")

    assert (html_dir / "index.html").exists()
    for name in ("golden-funnel", "run-comparison", "retrieval-matrix"):
        assert (png_dir / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_matrix_chart_uses_top_five_and_table_includes_the_cutoff_sweep(monkeypatch):
    charts = {}

    def chart(figure, chart_id, png_dir):
        charts[chart_id] = figure
        return ""

    monkeypatch.setattr(report, "_chart", chart)
    html = report._retrieval_matrix(None)
    figure = charts["retrieval-matrix"]
    assert len(figure.data) == 2
    assert [trace.name for trace in figure.data] == ["All", "Cross-lingual"]
    assert all(len(trace.x) == 12 for trace in figure.data)
    baseline = list(figure.data[0].y).index("c1000-bge-m3-dense-k5")
    assert figure.data[0].x[baseline] == pytest.approx(0.6638655)
    assert figure.data[1].x[baseline] == pytest.approx(0.5714286)
    assert any("(baseline)" in tick.lower() for tick in figure.layout.yaxis.ticktext)
    assert "c2000-bge-m3-hybrid-k3" in html
    assert "c2000-bge-m3-hybrid-k10" in html
    assert "83.2%" in html and "57.1%" in html


def test_calibration_report_uses_fixture_runs_and_gates_held_out_rows(tmp_path, monkeypatch):
    labeled = load_run(EXAMPLE)
    cases = labeled.cases[:4]
    labels = [
        Label(
            id=case.id,
            run_id=labeled.run_id,
            split="dev" if i < 2 else "test",
            correct=("fail", "pass")[i % 2],
            faithful=("fail", "pass")[i % 2],
        )
        for i, case in enumerate(cases)
    ]
    (tmp_path / f"{labeled.run_id}.json").write_text(labeled.model_dump_json(), encoding="utf-8")
    labels_path, relabels_path = tmp_path / "labels.csv", tmp_path / "relabels.csv"
    write_labels(labels, labels_path)
    write_labels([lb.model_copy(update={"correct": None, "faithful": None}) for lb in labels], relabels_path)
    variants = tmp_path / "variants"
    monkeypatch.setattr(calibration, "LABELS", labels_path)
    monkeypatch.setattr(calibration, "RELABELS", relabels_path)
    monkeypatch.setattr(calibration, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(report, "CALIBRATION_RUNS", variants)
    charts = {}

    def chart(figure, chart_id, png_dir):
        charts[chart_id] = figure
        return ""

    monkeypatch.setattr(report, "_chart", chart)
    out = tmp_path / "report"
    args = ["rag_eval_lab.report", str(EXAMPLE), "--out", str(out)]

    def render(*flags):
        monkeypatch.setattr(sys, "argv", args + list(flags))
        report.main()
        return (out / "index.html").read_text(encoding="utf-8")

    assert "Judge variants pending" in render()
    variants.mkdir()
    full_variant = f"20261204T181514Z-{labeled.config_hash}-cc6812-variant-v1"
    dev_variant = "variant-v2 &copy;"
    for name, correctness, faithfulness in (
        (full_variant, (0, 1, 1, 0), (1, 0, 1, 1)),
        (dev_variant, (1, 0), (0, 1)),
    ):
        scored = [
            case.model_copy(update={"metrics": {"correctness": correct, "faithfulness": faithful}})
            for case, correct, faithful in zip(
                cases[: len(correctness)], correctness, faithfulness, strict=True
            )
        ]
        run = labeled.model_copy(update={"run_id": name, "cases": scored})
        (variants / f"{name}.json").write_text(run.model_dump_json(), encoding="utf-8")

    dev = render()
    assert "Owner self-agreement pending" in dev
    assert "Calibration · Dev" in dev and "Calibration · Test" not in dev
    assert "<td>1.0000</td><td>2</td><td>100.0%</td>" in dev
    assert "<td>-1.0000</td><td>2</td><td>0.0%</td>" in dev
    figure = charts["judge-calibration"]
    assert list(figure.layout.xaxis2.ticktext) == ["variant-v1", "variant-v2 &amp;copy;"]
    assert list(figure.data[0].x) == [full_variant, "variant-v2 &amp;copy;"]
    assert ">variant-v2 &amp;copy;</th>" in dev
    assert ">variant-v1</th>" in dev
    assert list(figure.data[0].y) == [1, -1]
    assert list(figure.data[1].y) == [-1, 1]
    assert not figure.layout.shapes

    relabels_path.unlink()
    write_labels(labels, relabels_path)
    assert "Owner self-agreement (dev)" in render()
    dev_chart = charts["judge-calibration"]
    assert [line.y0 for line in dev_chart.layout.shapes] == [1, 1]
    final = render("--final")
    assert "Calibration · Test" in final and "Calibration · Dev" not in final
    assert "Owner self-agreement (dev + test)" in final
    assert charts["judge-calibration"] is dev_chart
    test_chart = charts["judge-calibration-test"]
    assert list(test_chart.data[0].y) == [-1]
    assert list(test_chart.data[1].y) == [0]
    [label] = [note for note in test_chart.layout.annotations if note.text == "0.000"]
    assert (label.x, label.y) == (full_variant, 0)
    assert "variant-v2" not in final

    (variants / f"{full_variant}.json").unlink()
    charts.clear()
    assert "No judge variants have held-out test pairs." in render("--final")
    assert "judge-calibration-test" not in charts

import re
import subprocess
import sys
from pathlib import Path

import pytest
from kaleido.errors import ChromeNotFoundError

from rag_eval_lab.contracts import config_hash, load_run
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
    assert re.findall(r'<th scope="col">([^<]+)</th>', html) == [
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
    for name in ("golden-funnel", "run-comparison"):
        assert (png_dir / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

import re
import subprocess
import sys
from pathlib import Path

from rag_eval_lab.contracts import load_run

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
    assert stats["Retrieval missed"] == "2"
    assert stats["Retrieved but answered wrong"] == "1"
    assert stats["Retrieved without a correctness score"] == "1"
    assert stats["Correct refusal rate"] == "50.0%"
    assert stats["False refusal rate"] == "16.7%"
    assert stats["Judge failure rate"] == "16.7%"
    assert "Factual" in html and "Multi-hop" in html and "Cross-lingual" in html and "Unanswerable" in html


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
    assert '"x":[490,453,402,40,40,140]' in html
    assert "100.0% accepted" in html

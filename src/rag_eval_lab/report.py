"""Render a static HTML report from saved evaluation runs."""

import argparse
import csv
import json
from html import escape
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version

from rag_eval_lab.contracts import QUESTION_TYPES, Run, load_golden, load_run

GOLDEN = Path(__file__).resolve().parents[2] / "data" / "golden"
# The midpoint of the 0–1 correctness scale marks a low-scoring answer for this report.
CORRECTNESS_THRESHOLD = 0.5
RATE_METRICS = (
    ("correct_refusal_rate", "Correct refusal rate"),
    ("false_refusal_rate", "False refusal rate"),
    ("judge_failure_rate", "Judge failure rate"),
)
METRIC_GROUPS = {
    "Retrieval": (
        ("hit@{k}", "Hit@{k}"),
        ("recall@{k}", "Recall@{k}"),
        ("mrr@{k}", "MRR@{k}"),
        ("ndcg@{k}", "nDCG@{k}"),
        ("contextual_precision", "Contextual precision"),
        ("contextual_recall", "Contextual recall"),
        ("contextual_relevancy", "Contextual relevancy"),
    ),
    "Generation": (
        ("faithfulness", "Faithfulness"),
        ("answer_relevancy", "Answer relevancy"),
        ("correctness", "Correctness"),
    ),
    "Refusals and judge coverage": (("refused", "Refused"), *RATE_METRICS),
}
TYPE_LABELS = ("Factual", "Multi-hop", "Cross-lingual", "Unanswerable")


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _run_summary(run: Run) -> str:
    k = run.config.top_k
    retrieval_failures = generation_failures = 0
    for case in run.cases:
        recall = case.metrics.get(f"recall@{k}")
        correctness = case.metrics.get("correctness")
        if correctness is None or correctness >= CORRECTNESS_THRESHOLD or recall is None:
            continue
        if recall < 1:
            retrieval_failures += 1
        elif recall == 1:
            generation_failures += 1

    overall = run.aggregates.get("all", {})
    headline_metrics = (
        (f"hit@{k}", f"Retrieval quality · Hit@{k}"),
        ("correctness", "Generation quality · Mean correctness"),
    )
    headline = "".join(
        f"<div><dt>{label}</dt><dd>{_percent(overall.get(key))}</dd></div>" for key, label in headline_metrics
    )
    failures = (
        ("Retrieval failures", retrieval_failures),
        ("Generation failures", generation_failures),
    )
    stats = (*failures, *((label, _percent(overall.get(key))) for key, label in RATE_METRICS))
    details = "".join(f"<div><dt>{label}</dt><dd>{value}</dd></div>" for label, value in stats)
    return f"""
    <article class="panel summary">
      <h2><code>{escape(run.run_id)}</code> <small>{len(run.cases)} cases</small></h2>
      <dl class="headline">{headline}</dl>
      <dl class="stats">{details}</dl>
    </article>"""


def _metric_table(run: Run) -> str:
    headers = "".join(f'<th scope="col">{label}</th>' for label in TYPE_LABELS)
    groups = []
    for group, metrics in METRIC_GROUPS.items():
        rows = [f'<tr class="group"><th scope="rowgroup" colspan="5">{group}</th></tr>']
        for key, label in metrics:
            key = key.format(k=run.config.top_k)
            label = label.format(k=run.config.top_k)
            values = "".join(
                f"<td>{_percent(run.aggregates.get(kind, {}).get(key))}</td>" for kind in QUESTION_TYPES
            )
            rows.append(f'<tr><th scope="row">{label}</th>{values}</tr>')
        groups.append(f"<tbody>{''.join(rows)}</tbody>")
    return f"""
    <div class="panel table-wrap">
      <table>
        <caption><code>{escape(run.run_id)}</code></caption>
        <thead><tr><th scope="col">Metric</th>{headers}</tr></thead>
        {"".join(groups)}
      </table>
    </div>"""


def _chart(figure: go.Figure, chart_id: str, png_dir: Path | None) -> str:
    figure.update_layout(
        template="plotly_white",
        font=dict(family="system-ui, sans-serif", color="#243b4a"),
        paper_bgcolor="#fff",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    if png_dir is not None:
        import kaleido

        kaleido.write_fig_sync(
            figure,
            path=png_dir / f"{chart_id}.png",
            opts={"scale": 2},
            kopts={"enable_gpu": False},
        )
    return figure.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={"displayModeBar": False, "responsive": True},
        div_id=chart_id,
    )


def _comparison(runs: list[Run], png_dir: Path | None) -> str:
    fig = go.Figure()
    cutoffs = {run.config.top_k for run in runs}
    cutoff = cutoffs.pop() if len(cutoffs) == 1 else "k"
    for run in runs:
        overall = run.aggregates.get("all", {})
        k = run.config.top_k
        fig.add_bar(
            name=escape(run.run_id),
            x=[f"Retrieval<br>Hit@{cutoff}", "Generation<br>Mean correctness"],
            y=[overall.get(f"hit@{k}"), overall.get("correctness")],
            customdata=[f"Hit@{k}", "Mean correctness"],
            hovertemplate="%{customdata}: %{y:.1%}",
        )
    fig.update_layout(
        barmode="group",
        height=320,
        colorway=["#087a6c", "#5159a7", "#ad572f", "#3473a4", "#894d73"],
        legend=dict(orientation="h", y=-0.28),
        margin=dict(l=42, r=12, t=12, b=80),
        yaxis=dict(range=[0, 1], tickformat=".0%"),
    )
    chart = _chart(fig, "run-comparison", png_dir)
    return f'<section class="panel"><h2>Run comparison</h2>{chart}</section>'


def _golden_funnel(png_dir: Path | None) -> str:
    stages = json.loads((GOLDEN / "funnel_v1.json").read_text(encoding="utf-8"))["stages"]
    with (GOLDEN / "review" / "sample_v1.csv").open(encoding="utf-8", newline="") as f:
        decisions = [row["decision"].strip() for row in csv.DictReader(f)]
    reviewed = sum(decision in {"accept", "reject"} for decision in decisions)
    accepted = decisions.count("accept")
    golden_count = len(load_golden(GOLDEN / "golden_v1.jsonl"))
    counts = [stages[key]["total"] for key in ("generated", "passed_filter", "after_dedup")]
    counts.append(golden_count)

    fig = go.Figure(
        go.Bar(
            y=["Generated", "Past filter", "After dedup", "Golden v1"],
            x=counts,
            orientation="h",
            marker_color=["#087a6c"] * 3 + ["#243b4a"],
            texttemplate="%{x}",
            textposition="outside",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(l=95, r=12, t=5, b=40),
        xaxis=dict(visible=False, range=[0, max(counts) * 1.15]),
        yaxis=dict(autorange="reversed"),
    )
    acceptance = f"{accepted / reviewed:.0%}" if reviewed else "—"
    fig.add_annotation(
        text=f"{reviewed} sampled, {accepted} accepted, {acceptance}",
        xref="paper",
        yref="paper",
        x=0,
        y=0,
        xanchor="left",
        yanchor="top",
        yshift=-8,
        showarrow=False,
    )
    return f"""
    <section class="panel">
      <h2>Golden dataset funnel</h2>
      <p>A stratified sample checked the deduplicated pool before Golden v1 was selected.</p>
      {_chart(fig, "golden-funnel", png_dir)}
    </section>"""


def _render(runs: list[Run], png_dir: Path | None) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RAG evaluation report · rag-eval-lab</title>
  <script src="https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js" charset="utf-8"></script>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: #f2f5f4; color: #162e3c; font: 16px/1.5 system-ui, sans-serif; }}
    main {{ width: min(70rem, calc(100% - 2rem)); margin: 2.5rem auto 4rem; }}
    header {{ border-top: 4px solid #087a6c; padding: 1.25rem 0 .25rem; }}
    header p:first-child {{ color: #087065; font-weight: 750; }}
    h1 {{ font-size: clamp(2rem, 5vw, 3.75rem); line-height: 1.05; letter-spacing: -.035em;
          max-width: 20ch; margin: .25em 0 .4em; }}
    h2 {{ font-size: 1.25rem; margin: 0 0 .5rem; overflow-wrap: anywhere; }}
    p {{ margin: .5rem 0 1rem; color: #425763; }}
    small {{ color: #425763; font-weight: 500; margin-left: .75rem; }}
    .panel {{ background: #fff; border: 1px solid #d7e1df; border-radius: .75rem;
              margin: 0 0 1rem; padding: clamp(.9rem, 3vw, 1.6rem); }}
    dl {{ margin: 0; display: grid; gap: .75rem; }}
    dt {{ font-size: .875rem; color: #425763; }}
    dd {{ margin: 0; font-variant-numeric: tabular-nums; font-weight: 700; }}
    .headline {{ grid-template-columns: repeat(auto-fit, minmax(min(100%, 14rem), 1fr)); }}
    .headline div {{ border-left: 4px solid #087a6c; background: #eff7f5; padding: .75rem 1rem; }}
    .headline div + div {{ border-color: #5159a7; background: #f2f2fa; }}
    .headline dd {{ font-size: 2.35rem; line-height: 1.15; }}
    .stats {{ grid-template-columns: repeat(auto-fit, minmax(min(100%, 9rem), 1fr));
              margin-top: 1.15rem; }}
    .stats dd {{ font-size: 1.25rem; }}
    .breakdown {{ margin-top: 1.6rem; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; min-width: 33rem; width: 100%; font-size: .9rem; }}
    caption {{ text-align: left; font-size: 1rem; font-weight: 700; padding-bottom: .75rem; }}
    th, td {{ padding: .45rem .6rem; border-bottom: 1px solid #d7e1df; text-align: right; }}
    th:first-child {{ text-align: left; }}
    td {{ font-variant-numeric: tabular-nums; }}
    .group th {{ background: #eff7f5; }}
  </style>
</head>
<body>
  <main>
    <header>
      <p>rag-eval-lab</p>
      <h1>Your RAG accuracy is two numbers, not one.</h1>
      <p>Hit@k tracks whether retrieval found a relevant section among the top k results.
        Mean correctness tracks how well scored answers match the expected answer.</p>
    </header>
    {"".join(map(_run_summary, runs))}
    <p>Answers below {CORRECTNESS_THRESHOLD:g} correctness count as retrieval failures when recall@k is
      below 1, and as generation failures when recall@k is 1.</p>
    <p>Correct refusals are measured on unanswerable cases and false refusals on answerable cases.
      The judge failure rate uses six attempted metric slots per answerable case.</p>
    {_comparison(runs, png_dir) if len(runs) > 1 else ""}
    {_golden_funnel(png_dir)}
    <section class="breakdown">
      <h2>Metrics by question type</h2>
      <p>— indicates a missing or inapplicable score.</p>
      {"".join(map(_metric_table, runs))}
    </section>
  </main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", metavar="RUN_JSON")
    parser.add_argument("--out", type=Path, default=Path("results/report"), help="output directory")
    parser.add_argument(
        "--png", type=Path, metavar="DIR", help="also export the charts as PNGs (requires Chrome)"
    )
    args = parser.parse_args()

    runs = [load_run(path) for path in args.runs]
    if args.png is not None:
        args.png.mkdir(parents=True, exist_ok=True)
    html = _render(runs, args.png)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "index.html"
    output.write_text(html, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

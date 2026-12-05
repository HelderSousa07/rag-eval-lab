"""Render a static HTML report from saved evaluation runs."""

import argparse
import csv
import json
import re
from html import escape
from pathlib import Path

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
from plotly.subplots import make_subplots

from rag_eval_lab import calibration
from rag_eval_lab.contracts import QUESTION_TYPES, Run, load_golden, load_labels, load_run

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "data" / "golden"
MATRIX = ROOT / "results" / "matrix" / "matrix_v1.json"
CALIBRATION_RUNS = ROOT / "results" / "calibration" / "runs"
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


def failure_split(run: Run) -> tuple[int, int]:
    """(retrieval, generation) failures: answers below the run's correctness pass threshold, by recall@k."""
    k = run.config.top_k
    threshold = calibration.PASS_THRESHOLDS[calibration.judge_version(run)]["correctness"]
    retrieval_failures = generation_failures = 0
    for case in run.cases:
        recall = case.metrics.get(f"recall@{k}")
        correctness = case.metrics.get("correctness")
        if correctness is None or correctness >= threshold or recall is None:
            continue
        if recall < 1:
            retrieval_failures += 1
        elif recall == 1:
            generation_failures += 1
    return retrieval_failures, generation_failures


def _run_summary(run: Run) -> str:
    k = run.config.top_k
    retrieval_failures, generation_failures = failure_split(run)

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


def _retrieval_matrix(png_dir: Path | None) -> str:
    if not MATRIX.exists():
        return ""
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    baseline = matrix["baseline"]
    rows = matrix["results"]
    top_five = [row for row in rows if row["config"]["top_k"] == 5]
    names = [row["name"] for row in top_five]
    ticks = []
    for row in top_five:
        config = row["config"]
        model = config["embedding_model"].removesuffix("-embed-text")
        search = "hybrid" if config["hybrid"] else "dense"
        label = f"{config['chunk_size']} · {model} · {search}"
        ticks.append(f"{label} (baseline)" if row["name"] == baseline else label)

    fig = go.Figure()
    for group, label, color in (
        ("all", "All", "#087a6c"),
        ("cross_lingual", "Cross-lingual", "#5159a7"),
    ):
        fig.add_bar(
            name=label,
            x=[row["aggregates"][group]["recall@5"] for row in top_five],
            y=names,
            orientation="h",
            marker_color=color,
            hovertemplate="%{y}<br>Recall@5 %{x:.1%}",
        )
    fig.update_layout(
        barmode="group",
        height=75 + 32 * len(names),
        legend=dict(orientation="h", x=0, y=1.08),
        margin=dict(l=168, r=24, t=30, b=42),
        xaxis=dict(range=[0, 1], dtick=0.2, tickformat=".0%", title="Recall@5"),
        yaxis=dict(
            autorange="reversed", tickvals=names, ticktext=ticks, tickfont=dict(size=10), ticklabelstandoff=4
        ),
    )

    table_rows = []
    for row in rows:
        name, k = row["name"], row["config"]["top_k"]
        label = escape(name) + (" (baseline)" if name == baseline else "")
        overall, cross = row["aggregates"]["all"], row["aggregates"]["cross_lingual"]
        build = row["index_build_seconds"]
        cells = ["Reused" if build is None else f"{build:.0f}"]
        cells.extend(_percent(overall[f"{metric}@{k}"]) for metric in ("hit", "recall", "mrr", "ndcg"))
        cells.append(_percent(cross[f"recall@{k}"]))
        table_rows.append(
            f'<tr><th scope="row">{label}</th><td>{k}</td>'
            + "".join(f"<td>{value}</td>" for value in cells)
            + "</tr>"
        )
    return f"""
    <section class="panel">
      <h2>Retrieval configuration matrix</h2>
      <p>The chart compares the top-five grid. The table also includes the top-3 and top-10 runs.</p>
      {_chart(fig, "retrieval-matrix", png_dir)}
      <div class="table-wrap">
        <table>
          <caption>Retrieval metrics at each configuration's cutoff</caption>
          <thead><tr><th scope="col">Configuration</th><th scope="col">k</th>
            <th scope="col">Index build (s)</th><th scope="col">Hit</th><th scope="col">Recall</th>
            <th scope="col">MRR</th><th scope="col">nDCG</th><th scope="col">Cross-lingual recall</th></tr>
          </thead>
          <tbody>{"".join(table_rows)}</tbody>
        </table>
      </div>
    </section>"""


def _kappa(value: float | None) -> str:
    return "—" if value is None else f"{value:.4f}"


def _variant_name(run_id: str) -> str:
    # The calibration runner appends the variant to the standard timestamp/hash/nonce id.
    prefix = re.match(r"^\d{8}T\d{6}Z-[0-9a-f]{12}-[0-9a-f]{6}-", run_id)
    return run_id[prefix.end() :] if prefix else run_id


def _calibration_chart(
    variants: dict[str, dict[str, calibration.Agreement]],
    owner: dict[str, calibration.Agreement] | None,
    png_dir: Path | None,
    *,
    final: bool,
) -> str:
    metrics = list(calibration.METRICS)
    names = list(variants)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=[m.title() for m in metrics])
    for i, (metric, color) in enumerate(zip(metrics, ("#087a6c", "#5159a7"), strict=True), 1):
        values = [results[metric] for results in variants.values()]
        fig.add_bar(
            x=names,
            y=[result.kappa for result in values],
            name=metric.title(),
            marker_color=color,
            showlegend=False,
            customdata=[[result.n, _percent(result.fail_recall)] for result in values],
            hovertemplate="%{x}<br>κ %{y:.4f}<br>n %{customdata[0]}<br>Fail recall %{customdata[1]}",
            row=i,
            col=1,
        )
        for name, result in zip(names, values, strict=True):
            if result.kappa == 0:
                fig.add_annotation(x=name, y=0, text="0.000", showarrow=False, yshift=9, row=i, col=1)
        if owner is not None and owner[metric].kappa is not None:
            fig.add_hline(y=owner[metric].kappa, row=i, col=1, line_dash="dash", line_color="#92506b")
    fig.update_yaxes(range=[-1.05, 1.05], title_text="Cohen’s κ")
    fig.update_xaxes(
        type="category",
        automargin=True,
        tickangle=-25,
        tickvals=names,
        ticktext=[_variant_name(n) for n in names],
    )
    fig.update_layout(height=490, margin=dict(l=65, r=15, t=42, b=65))
    return _chart(fig, "judge-calibration-test" if final else "judge-calibration", png_dir)


def _calibration(png_dir: Path | None, *, final: bool) -> str:
    title = "Calibration · Test" if final else "Calibration · Dev"
    labels = load_labels(calibration.LABELS)
    selected = calibration.select_labels(labels, final=final)
    owner = calibration.owner_reference(labels, final=final)
    owner_summary = "Owner self-agreement pending."
    if owner is not None:
        owner_split = "dev + test" if final else "dev"
        values = ", ".join(f"{m} κ {_kappa(v.kappa)} (n={v.n})" for m, v in owner.items())
        owner_summary = f"Owner self-agreement ({owner_split}) · {values}."
    paths = sorted(CALIBRATION_RUNS.glob("*.json"))
    variants = {}
    for path in paths:
        results = calibration.judge_agreement(selected, load_run(path))
        if any(result.n for result in results.values()):  # test-only runs have no dev pairs, and vice versa
            variants[escape(path.stem)] = results
    if not variants:
        split = "held-out test" if final else "dev"
        message = f"No judge variants have {split} pairs." if paths else "Judge variants pending."
        return f'    <section class="panel"><h2>{title}</h2><p>{message}</p><p>{owner_summary}</p></section>'

    if owner is not None and any(value.kappa is not None for value in owner.values()):
        owner_summary += " Dashed lines show the owner reference."
    chart = _calibration_chart(variants, owner, png_dir, final=final)
    table_rows = "".join(
        f'<tr><th scope="row" title="{name}">{_variant_name(name)}</th><td>{metric.title()}</td>'
        f"<td>{_kappa(result.kappa)}</td><td>{result.n}</td><td>{_percent(result.fail_recall)}</td></tr>"
        for name, results in variants.items()
        for metric, result in results.items()
    )
    return f"""
    <section class="panel">
      <h2>{title}</h2>
      <p>{owner_summary}</p>
      {chart}
      <div class="table-wrap">
        <table>
          <thead><tr><th scope="col">Judge variant</th><th scope="col">Metric</th>
            <th scope="col">Cohen’s κ</th><th scope="col">n</th>
            <th scope="col">Recall on human fail</th></tr></thead>
          <tbody>{table_rows}</tbody>
        </table>
      </div>
    </section>"""


def _render(runs: list[Run], png_dir: Path | None, *, final: bool = False) -> str:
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
    <p>Answers below the judge's correctness pass threshold (judge v1 0.5, v2 0.8) count as retrieval
      failures when recall@k is below 1, and as generation failures when recall@k is 1.</p>
    <p>Correct refusals are measured on unanswerable cases and false refusals on answerable cases.
      The judge failure rate uses six attempted metric slots per answerable case.</p>
    {_comparison(runs, png_dir) if len(runs) > 1 else ""}
    {_golden_funnel(png_dir)}
    <section class="breakdown">
      <h2>Metrics by question type</h2>
      <p>— indicates a missing or inapplicable score.</p>
      {"".join(map(_metric_table, runs))}
    </section>
{_retrieval_matrix(png_dir)}
{_calibration(png_dir, final=final)}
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
    parser.add_argument("--final", action="store_true", help="show held-out judge calibration instead of dev")
    args = parser.parse_args()

    runs = [load_run(path) for path in args.runs]
    if args.png is not None:
        args.png.mkdir(parents=True, exist_ok=True)
    html = _render(runs, args.png, final=args.final)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / "index.html"
    output.write_text(html, encoding="utf-8", newline="\n")
    print(output)


if __name__ == "__main__":
    main()

"""CLI: `python -m rag_eval_lab ingest|ask "question" [--config configs/baseline.yaml]`."""

from __future__ import annotations

import argparse
import time

from rag_eval_lab.contracts import load_config
from rag_eval_lab.rag import answer, close_clients, index_path, ingest


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="configs/baseline.yaml")
    parser = argparse.ArgumentParser(prog="rag_eval_lab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", parents=[common], help="build the index for the config")
    sub.add_parser("ask", parents=[common], help="answer a question from the docs").add_argument("question")
    args = parser.parse_args()
    config = load_config(args.config)

    try:
        if args.command == "ingest":
            start = time.perf_counter()
            n = ingest(config)
            print(f"{n} chunks indexed in {time.perf_counter() - start:.1f}s -> {index_path(config)}")
        else:
            text, retrieved, latency_ms = answer(args.question, config)
            print(text, "\n\nRetrieved sections:")
            for c in retrieved:
                print(f"  {c.score:.3f}  {c.doc}#{c.heading}")
            print(f"\n{latency_ms:.0f} ms")
    finally:
        close_clients()  # closing them at interpreter exit instead raises ImportError


if __name__ == "__main__":
    main()

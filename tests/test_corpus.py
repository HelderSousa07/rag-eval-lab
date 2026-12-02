from pathlib import Path

import pytest

from rag_eval_lab.corpus import corpus_path

SHA = "fastapi-05e6df7e906c3decba377c37548019973f40bf15"


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        (f"{SHA}/docs/en/docs/tutorial/query-params.md", Path("tutorial/query-params.md")),
        (f"{SHA}/docs/en/docs/index.md", Path("index.md")),
        (f"{SHA}/docs/pt/docs/index.md", None),  # only English is indexed
        (f"{SHA}/docs/es/docs/index.md", None),  # language we do not use
        (f"{SHA}/docs/en/mkdocs.yml", None),  # not a page
        (f"{SHA}/docs/pt/llm-prompt.md", None),  # outside docs/<lang>/docs
        (f"{SHA}/docs/en/docs/img/logo.png", None),
        (f"{SHA}/docs/en/docs/../../../evil.md", None),
        (f"{SHA}/fastapi/__init__.py", None),
    ],
)
def test_corpus_path(member, expected):
    assert corpus_path(member) == expected

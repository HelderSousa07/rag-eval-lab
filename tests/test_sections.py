from pathlib import Path

from rag_eval_lab.sections import DocSection, load_sections

FIXTURES = Path(__file__).parent / "fixtures" / "sections"


def test_parse_fixture_corpus():
    assert load_sections(FIXTURES) == [
        DocSection(
            "tutorial/query-params.md",
            "query-parameters",
            "Query Parameters",
            1,
            "Function parameters that are not path parameters are query parameters.",
            1,
        ),
        DocSection(
            "tutorial/query-params.md",
            "optional-parameters",
            "Optional parameters",
            2,
            "Set their default to `None`:\n\n```python\n# This is a comment, not a heading\n"
            "def read(q: str | None = None): ...\n```",
            0,
        ),
        DocSection("tutorial/query-params.md", "deep", "Deep", 3, "", 1),
        DocSection("tutorial/query-params.md", "no-anchor-here", "No anchor here", 2, "Text.", 0),
    ]

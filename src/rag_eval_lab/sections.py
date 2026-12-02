"""Split the corpus pages into sections: the unit of relevance in the golden set and the run results.

A section is the body under one heading, up to the next heading of any level. It is identified by
`doc` (page path relative to the corpus, POSIX style) and `heading` (the `{ #anchor }` id).

Code examples are not in the corpus: the docs pull them in with `{* ../../docs_src/... *}` include
directives that point outside docs/en. Those lines are stripped: they only carry a file path, which
is noise for embeddings and BM25. Each section counts the directives it lost in `code_includes`, so a
caller can tell a section whose example was stripped (e.g. empty text, code_includes > 0).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rag_eval_lab.corpus import CORPUS_DIR

# Pages (or folders, ending in "/") that are not user docs; paths relative to the corpus.
EXCLUDED = {
    "_llm-test.md": "test page for the translation prompt, not docs",
    "agent-banner.md": "banner snippet included by other pages, no headings",
    "translation-banner.md": "banner snippet included by other pages, no headings",
    "release-notes.md": "changelog (740 KB, no anchors); would swamp the index with version entries",
    "reference/": "mkdocstrings stubs (`::: fastapi.X`); the API text is generated from code, not here",
    "fastapi-people.md": "Jinja template over YAML data that is not in the corpus",
    "external-links.md": "Jinja template over YAML data that is not in the corpus",
    "newsletter.md": "an iframe embed, no content",
    "management.md": "repository governance, not FastAPI usage",
    "contributing.md": "contributor guide, not FastAPI usage",
    "translations.md": "translation process for contributors, not FastAPI usage",
}

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*(?:\{\s*#([^\s}]+)\s*\})?\s*$")
_INCLUDE = re.compile(r"^\s*\{\*.*\*\}\s*$")


@dataclass(frozen=True)
class DocSection:
    doc: str  # page path relative to the corpus, e.g. "tutorial/query-params.md"
    heading: str  # anchor id without "#", e.g. "optional-parameters"
    title: str  # heading text without the anchor
    level: int  # 1 for "#", 2 for "##", ...
    text: str  # body until the next heading, stripped; may be empty
    code_includes: int = 0  # `{* ... *}` directive lines stripped from text


def is_excluded(doc: str) -> bool:
    return any(doc == p or (p.endswith("/") and doc.startswith(p)) for p in EXCLUDED)


def _slug(title: str) -> str:
    # fallback for a heading without an anchor, close to mkdocs' default toc slug
    return re.sub(r"[\s-]+", "-", re.sub(r"[^\w\s-]", "", title.lower())).strip("-")


def parse_page(doc: str, markdown: str) -> list[DocSection]:
    """Sections of one page, in order. Text before the first heading (front matter) is dropped."""
    sections: list[DocSection] = []
    head: tuple[str, str, int] | None = None
    body: list[str] = []
    includes = 0
    in_fence = False

    def flush() -> None:
        if head is not None:
            text = "\n".join(body).strip()
            sections.append(DocSection(doc, head[0], head[1], head[2], text, includes))

    for line in markdown.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif not in_fence and (m := _HEADING.match(line)):
            flush()
            title = m.group(2)
            head, body, includes = (m.group(3) or _slug(title), title, len(m.group(1))), [], 0
            continue
        elif not in_fence and _INCLUDE.match(line):
            includes += 1
            continue
        body.append(line)
    flush()
    return sections


def load_sections(corpus_dir: Path = CORPUS_DIR) -> list[DocSection]:
    """Every section of every kept page, pages in path order."""
    sections = []
    for path in sorted(corpus_dir.rglob("*.md")):
        doc = path.relative_to(corpus_dir).as_posix()
        if not is_excluded(doc):
            sections.extend(parse_page(doc, path.read_text(encoding="utf-8")))
    return sections

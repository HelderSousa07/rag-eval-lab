"""Split the corpus pages into sections: the unit of relevance in the golden set and the run results.

A section is the body under one heading, up to the next heading of any level. It is identified by
`doc` (page path relative to the corpus, POSIX style) and `heading` (the `{ #anchor }` id).

Code examples are not in the corpus: the docs pull them in with `{* ../../docs_src/... *}` include
directives that point outside docs/en. Those lines are stripped: they only carry a file path, which
is noise for embeddings and BM25. Each section counts the directives it lost in `code_includes`, so a
caller can tell a section whose example was stripped (e.g. empty text, code_includes > 0).

The API reference pages pull their content from the code with mkdocstrings (`::: fastapi.X` plus an
indented options block). That generated text is not in the corpus either, so those lines are dropped
and only the authored prose of the reference pages is kept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from rag_eval_lab.corpus import CORPUS_DIR

# Pages that are not user docs; paths relative to the corpus.
EXCLUDED = {
    "_llm-test.md": "test page for the translation prompt, not docs",
    "agent-banner.md": "banner snippet included by other pages, no headings",
    "translation-banner.md": "banner snippet included by other pages, no headings",
    "release-notes.md": "changelog (740 KB, no anchors); would swamp the index with version entries",
    "fastapi-people.md": "Jinja template over YAML data that is not in the corpus",
    "external-links.md": "Jinja template over YAML data that is not in the corpus",
    "newsletter.md": "an iframe embed, no content",
    "management.md": "repository governance, not FastAPI usage",
    "contributing.md": "contributor guide, not FastAPI usage",
    "translations.md": "translation process for contributors, not FastAPI usage",
}

_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*(?:\{\s*#([^\s}]+)\s*\})?\s*$")
_INCLUDE = re.compile(r"^\s*\{\*.*\*\}\s*$")
_FENCE = re.compile(r"^\s*(`{3,})")


@dataclass(frozen=True)
class DocSection:
    doc: str  # page path relative to the corpus, e.g. "tutorial/query-params.md"
    heading: str  # anchor id without "#", e.g. "optional-parameters"
    title: str  # heading text without the anchor
    level: int  # 1 for "#", 2 for "##", ...
    text: str  # body until the next heading, stripped; may be empty
    code_includes: int = 0  # `{* ... *}` directive lines stripped from text


def _slug(title: str) -> str:
    # fallback for a heading without an anchor, as mkdocs' default toc slug
    return re.sub(r"[\s-]+", "-", re.sub(r"[^\w\s-]", "", title.lower())).strip("-")


def parse_page(doc: str, markdown: str) -> list[DocSection]:
    """Sections of one page, in order. Text before the first heading (front matter) is dropped.

    A repeated anchor gets the suffix the rendered page gives it: `_1`, `_2`, ...
    """
    sections: list[DocSection] = []
    head: tuple[str, str, int] | None = None
    body: list[str] = []
    includes = 0
    fence = ""  # the open fence's backticks; a fence closes only on at least as many
    in_directive = False
    seen: set[str] = set()

    def flush() -> None:
        if head is not None:
            text = "\n".join(body).strip()
            sections.append(DocSection(doc, head[0], head[1], head[2], text, includes))

    for line in markdown.splitlines():
        in_directive = in_directive and line[:1].isspace() and bool(line.strip())
        if f := _FENCE.match(line):
            if not fence:
                fence = f.group(1)
            elif line.strip() == f.group(1) and len(f.group(1)) >= len(fence):
                fence = ""
        elif fence:
            pass  # code: keep the line as is
        elif m := _HEADING.match(line):
            flush()
            title = m.group(2)
            anchor = base = m.group(3) or _slug(title)
            n = 0
            while anchor in seen:
                n += 1
                anchor = f"{base}_{n}"
            seen.add(anchor)
            head, body, includes = (anchor, title, len(m.group(1))), [], 0
            continue
        elif _INCLUDE.match(line):
            includes += 1
            continue
        elif in_directive or line.startswith("::: "):
            in_directive = True
            continue
        body.append(line)
    flush()
    return sections


def load_sections(corpus_dir: Path = CORPUS_DIR) -> list[DocSection]:
    """Every section of every kept page, pages in path order."""
    sections = []
    for path in sorted(corpus_dir.rglob("*.md")):
        doc = path.relative_to(corpus_dir).as_posix()
        if doc not in EXCLUDED:
            sections.extend(parse_page(doc, path.read_text(encoding="utf-8")))
    return sections

# 0001: Index only the English FastAPI docs; Portuguese questions are cross-lingual

**Status:** accepted (2026-12-01, wave 0)

## Context

The plan was to index both `docs/en` and `docs/pt` of the FastAPI repository and to draw cross-lingual test cases from pages that exist only in English (a partial translation). At the pinned version (0.165.0) the Portuguese docs are LLM-translated and nearly complete: 127 of 159 pages. The 32 English-only pages are API reference stubs generated from code, plus project pages (release notes, contributing, people). Only one of them has real content, so the target of 20% cross-lingual cases was not reachable.

Older versions (for example 0.115.0, September 2024) still have a partial human translation with 37 English-only content pages, but their Portuguese headings carry no `{ #anchor }` ids, so a section could no longer be identified the same way in both languages, and the docs would be two years old.

## Decision

Index only `docs/en` at FastAPI 0.165.0. Questions are asked in English or Portuguese; every answerable Portuguese question is `cross_lingual`. This mirrors a common real setup: documentation in English, users who ask in their own language.

## Consequences

- Any page can produce a cross-lingual case, and the multilingual-vs-English-only embedding experiment gets a clean signal.
- Sections are identified by page path + heading anchor, in one language only.
- The Portuguese translation is not used by the system under test.

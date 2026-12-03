"""Golden-dataset funnel, steps 1 to 5 (PLANO.md, section 6): generate candidates, filter, deduplicate,
draw the human review sample, decide the batch and build golden v1.

Usage, one GPU phase at a time (each is resumable: work is cached in .cache/golden_funnel/):
    uv run python -m rag_eval_lab.golden_funnel generate   # generator_model (qwen3:8b)
    uv run python -m rag_eval_lab.golden_funnel embed      # embedding_model (bge-m3)
    uv run python -m rag_eval_lab.golden_funnel judge      # judge_model (gemma4:e4b)
    uv run python -m rag_eval_lab.golden_funnel finalize   # CPU: cut, dedup, write data/golden/*_v1.*
    uv run python -m rag_eval_lab.golden_funnel sample     # CPU: data/golden/review/sample_v1.{md,csv}
    uv run python -m rag_eval_lab.golden_funnel golden     # CPU: batch decision, data/golden/golden_v1.jsonl

Every cached record carries a hash of what produced it (plan entry, text, judge prompt); a record whose
hash no longer matches is redone, so a resumed run never mixes plans or shows stale evidence.

Cross-lingual questions are generated in English from the section, then translated to pt-BR: the
DeepEval templates are English-only, and one generation path keeps them comparable to factual ones.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import ollama
from pydantic import BaseModel, ValidationError

from rag_eval_lab.contracts import FilterScores, GoldenCase, Review, load_config, load_golden
from rag_eval_lab.corpus import FASTAPI_COMMIT
from rag_eval_lab.sections import DocSection, load_sections

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT / "configs" / "baseline.yaml")
CACHE = ROOT / ".cache" / "golden_funnel"
GOLDEN = ROOT / "data" / "golden"

SEED = 42
GEN_OPTIONS = {"temperature": 0.7, "seed": SEED, "num_ctx": 8192}
JUDGE_OPTIONS = {"temperature": 0, "num_ctx": 8192}
MIN_SECTION_CHARS = 400  # shorter sections are mostly a stripped code example plus a sentence
# multi_hop is oversupplied: the necessity check turns single-section questions into factual ones
# Run 2 kept 24 of 90 multi_hop (57 were single-section), 8% of the pool; 240 brings it to ~15%.
PLAN = {"factual": 130, "multi_hop": 240, "cross_lingual": 60, "unanswerable": 60}
JUDGE_RETRIES = 3
DEDUP_THRESHOLD = 0.9
NEAREST_K = 5
UNANSWERABLE_EXPECTED = {
    "en": "The FastAPI documentation does not cover this.",
    "pt": "A documentação do FastAPI não cobre isso.",
}
# One generation prompt per area; 2 questions in English and 1 in Portuguese each (20 x 3 = 60).
# ORM/migrations, GraphQL and user accounts were dropped after review: the docs give a supported route.
UNANSWERABLE_AREAS = [
    "a built-in admin panel",
    "server-side frontend components and UI widgets",
    "a built-in task scheduler or cron jobs",
    "built-in distributed caching",
    "built-in rate limiting and quotas",
    "hot-reloading configuration from a remote config server",
    "built-in message queue or event bus integration",
    "built-in email sending",
    "built-in multi-tenant support",
    "automatic API versioning",
    "built-in file storage on cloud providers",
    "a built-in visual drag-and-drop API designer",
    "built-in payment processing",
    "built-in feature flags",
    "built-in A/B testing of endpoints",
    "built-in audit logging of user actions",
    "built-in PDF or spreadsheet report generation",
    "built-in full-text search over the database",
    "built-in image resizing and thumbnails",
    "built-in translation of response messages into the user's language",
]


# Owner-side rulings that override the blind corpus check, keyed by question text (ids move between runs).
# PR #4 review: the docs mention Celery and RabbitMQ but give no integration procedure -> borderline.
MANUAL_BORDERLINE = {
    "How do I integrate a message queue like RabbitMQ with FastAPI to handle background tasks?"
}


def sha(obj) -> str:
    text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


# --- section selection ------------------------------------------------------


def section_key(s: DocSection) -> str:
    return f"{s.doc}#{s.heading}"


def section_text(s: DocSection) -> str:
    return f"## {s.title}\n\n{s.text}"


def plan_candidates(sections: list[DocSection], seed: int = SEED) -> list[dict]:
    """Deterministic list of candidates to generate: id, type, language, source sections, plan_sha."""
    rng = random.Random(seed)
    pool = [s for s in sections if len(s.text) >= MIN_SECTION_CHARS]
    rng.shuffle(pool)
    n_fact, n_xl = PLAN["factual"], PLAN["cross_lingual"]
    plan = []
    # factual and cross-lingual use disjoint sections, so a translation never duplicates a factual case
    for i, s in enumerate(pool[:n_fact], 1):
        plan.append({"id": f"fact-{i:04d}", "type": "factual", "language": "en", "sections": [s]})
    for i, s in enumerate(pool[n_fact : n_fact + n_xl], 1):
        plan.append({"id": f"xl-{i:04d}", "type": "cross_lingual", "language": "pt", "sections": [s]})
    # multi-hop: two consecutive sections of the same page (related by construction)
    long = [s for s in sections if len(s.text) >= MIN_SECTION_CHARS // 2]
    pairs = [(a, b) for a, b in zip(long, long[1:], strict=False) if a.doc == b.doc]
    for i, (a, b) in enumerate(rng.sample(pairs, PLAN["multi_hop"]), 1):
        plan.append({"id": f"mhop-{i:04d}", "type": "multi_hop", "language": "en", "sections": [a, b]})
    n = 0
    for area in UNANSWERABLE_AREAS:
        for lang in ("en", "en", "pt"):
            n += 1
            uid = f"unans-{n:04d}"
            plan.append({"id": uid, "type": "unanswerable", "language": lang, "sections": [], "area": area})
    for p in plan:
        p["plan_sha"] = sha(
            {k: p.get(k) for k in ("id", "type", "language", "area")}
            | {"sections": [sha(section_key(s) + section_text(s)) for s in p["sections"]]}
        )
    return plan


def plan_hash(plan: list[dict]) -> str:
    return sha([p["plan_sha"] for p in plan])


# --- cache ------------------------------------------------------------------


def read_jsonl(path: Path, key: str = "id") -> dict[str, dict]:
    """Rows by key; a later row for the same key replaces an earlier one."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r[key]: r for r in rows}


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def add_time(phase: str, seconds: float) -> None:
    path = CACHE / "times.json"
    times = json.loads(path.read_text()) if path.exists() else {}
    times[phase] = round(times.get(phase, 0) + seconds, 1)
    path.write_text(json.dumps(times, indent=2))


def load_generated(plan: list[dict]) -> dict[str, dict]:
    """Cached generations that belong to this exact plan; rows from any other plan are ignored."""
    current = {p["id"]: p["plan_sha"] for p in plan}
    rows = read_jsonl(CACHE / "generated.jsonl")
    return {i: r for i, r in rows.items() if i in current and current[i] == r.get("plan_sha")}


# --- phase 1: generation (generator_model) ----------------------------------


def chat(model: str, prompt: str, options: dict, schema: type[BaseModel] | None = None) -> str:
    r = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        format=schema.model_json_schema() if schema else None,
        options=options,
        think=False,
    )
    return r.message.content


def _synthesizer(multi_hop: bool):
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.synthesizer import Synthesizer
    from deepeval.synthesizer.config import EvolutionConfig, StylingConfig
    from deepeval.synthesizer.types import Evolution

    class OllamaNoThink(DeepEvalBaseLLM):
        # deepeval's OllamaModel cannot pass think=False; qwen3 would spend minutes thinking per call
        def load_model(self):
            return self.name

        def get_model_name(self):
            return self.name

        def generate(self, prompt, schema=None):
            out = chat(self.name, prompt, GEN_OPTIONS, schema)
            return schema.model_validate_json(out) if schema else out

        async def a_generate(self, prompt, schema=None):
            r = await ollama.AsyncClient().chat(
                model=self.name,
                messages=[{"role": "user", "content": prompt}],
                format=schema.model_json_schema() if schema else None,
                options=GEN_OPTIONS,
                think=False,
            )
            out = r.message.content
            return schema.model_validate_json(out) if schema else out

    task = "Answer developer questions using the FastAPI documentation."
    if multi_hop:
        task += " The question must need facts from both passages to be answered."
    return Synthesizer(
        model=OllamaNoThink(CONFIG.generator_model),
        max_concurrent=4,
        evolution_config=(
            EvolutionConfig(num_evolutions=1, evolutions={Evolution.MULTICONTEXT: 1.0})
            if multi_hop
            else EvolutionConfig(num_evolutions=0)
        ),
        styling_config=StylingConfig(
            scenario="A Python developer building a web API with FastAPI asks a question.",
            task=task,
            input_format="One short, natural question a developer would type, answerable from the text.",
        ),
    )


class UnanswerableBatch(BaseModel):
    questions: list[str]


# Expected answers and translations are plain text, never JSON: under a JSON schema qwen3 sometimes
# writes an unescaped `"` (e.g. `directory="static"`), which closes the string and cuts the answer.
def answer(question: str, passages: list[str]) -> str:
    prompt = (
        "Answer the developer's question using only the documentation passages below. Give a complete "
        "answer in 1-3 sentences, with the exact names and values the passages give. Plain text, no "
        "code blocks.\n\nPassages:\n" + "\n\n---\n\n".join(passages) + f"\n\nQuestion: {question}\nAnswer:"
    )
    return chat(CONFIG.generator_model, prompt, GEN_OPTIONS)


def translate(text: str) -> str:
    prompt = (
        "Translate into Brazilian Portuguese, the way a Brazilian developer would write it. Keep code "
        "identifiers, library names and the English technical terms Brazilian developers use as is. "
        f"Reply with the translation only.\n\n{text}"
    )
    return chat(CONFIG.generator_model, prompt, GEN_OPTIONS)


def unanswerable_questions(area: str, language: str, n: int) -> list[str]:
    lang = "English" if language == "en" else "Brazilian Portuguese"
    prompt = (
        f"FastAPI is a Python web framework. Write {n} distinct questions, in {lang}, that a developer "
        f"might ask about {area} in FastAPI, a feature FastAPI itself does not provide. Each question must "
        "sound natural and assume the feature exists, e.g. 'How do I enable X in FastAPI?'. "
        'Return JSON {"questions": [...]}.'
    )
    out = chat(CONFIG.generator_model, prompt, GEN_OPTIONS, UnanswerableBatch)
    return UnanswerableBatch.model_validate_json(out).questions[:n]


def generate(plan: list[dict]) -> None:
    random.seed(SEED)  # deepeval picks evolutions with the global random
    path = CACHE / "generated.jsonl"
    done = load_generated(plan)
    todo = [p for p in plan if p["id"] not in done]
    print(f"generate: {len(done)} cached for this plan, {len(todo)} to do")

    def row(p: dict, question: str, answer: str) -> dict:
        secs = [{"doc": s.doc, "heading": s.heading} for s in p["sections"]]
        return {k: p[k] for k in ("id", "type", "language", "plan_sha")} | {
            "question": question.strip(),
            "expected_answer": answer.strip(),
            "relevant_sections": secs,
        }

    for multi_hop in (False, True):
        batch_plan = [p for p in todo if p["sections"] and (p["type"] == "multi_hop") == multi_hop]
        if not batch_plan:
            continue
        synth = _synthesizer(multi_hop)
        for i in range(0, len(batch_plan), 8):
            batch = batch_plan[i : i + 8]
            t = time.time()
            goldens = synth.generate_goldens_from_contexts(
                contexts=[[section_text(s) for s in p["sections"]] for p in batch],
                include_expected_output=False,
                max_goldens_per_context=1,
                source_files=[p["id"] for p in batch],
            )
            by_id = {g.source_file: g for g in goldens}
            for p in batch:
                g = by_id.get(p["id"])
                if g is None:  # the generator returned nothing; a rerun retries it
                    continue
                q = g.input
                a = answer(q, [section_text(s) for s in p["sections"]])
                if p["type"] == "cross_lingual":
                    q, a = translate(q), translate(a)
                append_jsonl(path, row(p, q, a))
            add_time("generate", time.time() - t)
            print(f"  {min(i + 8, len(batch_plan))}/{len(batch_plan)} (multi_hop={multi_hop})")

    by_area: dict[str, list[dict]] = {}
    for p in todo:
        if p["type"] == "unanswerable":
            by_area.setdefault(p["area"], []).append(p)
    for area, ps in by_area.items():
        t = time.time()
        for lang in ("en", "pt"):
            mine = [p for p in ps if p["language"] == lang]
            if mine:
                for p, q in zip(mine, unanswerable_questions(area, lang, len(mine)), strict=False):
                    append_jsonl(path, row(p, q, UNANSWERABLE_EXPECTED[lang]))
        add_time("generate", time.time() - t)


def looks_truncated(text: str) -> bool:
    """Cheap check for a cut-off question or answer: unbalanced brackets, backticks or double quotes,
    or a last character that cannot end a sentence."""
    # shortcut: a list written "1) ... 2) ..." counts as unbalanced; fine for 1-3 sentence answers
    t = text.rstrip()
    return (
        not t
        or t[-1] in "([{=,:"
        or any(t.count(a) != t.count(b) for a, b in ("()", "[]", "{}"))
        or t.count("`") % 2 == 1
        or t.count('"') % 2 == 1
    )


# --- phase 2: embeddings (embedding_model) ----------------------------------


def embeddings(texts: list[str], compute: bool = False) -> np.ndarray:
    """Unit vectors for texts, cached by text hash so a vector can never be attributed to other text.

    With compute=False a text missing from the cache is an error (CPU phases must not call the GPU).
    """
    path = CACHE / "embeddings.npz"
    cache = dict(np.load(path)) if path.exists() else {}
    keys = [sha(t) for t in texts]
    missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in cache}
    if missing:
        if not compute:
            raise RuntimeError(f"{len(missing)} texts have no cached embedding; run the embed phase")
        todo = list(missing.items())
        for i in range(0, len(todo), 32):
            chunk = todo[i : i + 32]
            vecs = ollama.embed(model=CONFIG.embedding_model, input=[t for _, t in chunk]).embeddings
            for (k, _), v in zip(chunk, vecs, strict=True):
                v = np.array(v, dtype=np.float32)
                cache[k] = v / np.linalg.norm(v)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **cache)
    return np.stack([cache[k] for k in keys]) if keys else np.zeros((0, 0), dtype=np.float32)


def embed_phase(sections: list[DocSection]) -> None:
    t = time.time()
    generated = load_generated(plan_candidates(sections))
    embeddings([section_text(s) for s in sections], compute=True)
    embeddings([r["question"] for r in generated.values()], compute=True)
    add_time("embed", time.time() - t)


def nearest_sections(sections: list[DocSection], questions: dict[str, str], k: int = NEAREST_K):
    """Corpus check for unanswerable candidates: the k closest sections by embedding plus the k
    closest by TF-IDF (dense alone missed oauth2-scopes for a "roles and permissions" question)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    if not questions:
        return {}
    texts = [section_text(s) for s in sections]
    sec = embeddings(texts)
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    sec_lex = tfidf.fit_transform(texts)
    out = {}
    q_emb = embeddings(list(questions.values()))  # one cache load, not one per question
    for n, (qid, question) in enumerate(questions.items()):
        # shortcut: the lexical leg is English-only, so it adds little for pt questions
        dense = sec @ q_emb[n]
        lex = (sec_lex @ tfidf.transform([question]).T).toarray().ravel()
        top = dict.fromkeys([*np.argsort(-dense)[:k], *np.argsort(-lex)[:k]])
        out[qid] = [
            {
                "doc": sections[j].doc,
                "heading": sections[j].heading,
                "dense": round(float(dense[j]), 4),
                "lexical": round(float(lex[j]), 4),
            }
            for j in top
        ]
    return out


# --- phase 3: judge (judge_model) ------------------------------------------

GROUNDED_ANSWERABLE = """grounded: can the question be answered from the passages alone, and is the \
expected answer complete, correct and fully supported by them? Code examples were removed from these docs.
  5 = yes to both, no doubt.
  4 = yes, but the expected answer leaves out a minor detail the passages give.
  3 = answerable, but the expected answer is partly unsupported or incomplete.
  2 = the passages only partly answer it, the answer needs code that is not shown, or the expected \
answer is cut off.
  1 = the passages do not answer it, or the expected answer is wrong."""

# Blind: the judge is not told the question is meant to be unanswerable and never sees the refusal.
GROUNDED_BLIND = """grounded: do the passages answer the question? It counts as answered when they \
explain how to do it, or say FastAPI does not do it itself and point to the supported way (e.g. a \
library) with enough detail to act on.
  5 = fully answered, no doubt.
  4 = answered, with minor gaps.
  3 = they mention related tools or the topic but give no procedure.
  2 = only loosely related.
  1 = nothing relevant."""

OTHER_CRITERIA = """self_contained: does the question make sense on its own, without the passages?
  5 = clear on its own, no doubt.
  4 = clear, slightly vague wording.
  3 = understandable, but the reader must guess what it refers to.
  2 = refers to something not given ("this example", "the code above", "the passage").
  1 = meaningless without the passages.
realistic: would a developer using FastAPI ask exactly this?
  5 = yes, no doubt; natural wording, no typos.
  4 = plausible, slightly unnatural wording.
  3 = plausible but odd, or it has a typo or a made-up word.
  2 = unlikely: trivia about the docs themselves, or not about FastAPI.
  1 = nobody would ask this."""


class Judgment(FilterScores):
    model_config = {"extra": "ignore"}
    reason: str = ""


class Sufficiency(BaseModel):
    sufficient: bool


class Support(BaseModel):
    supported: bool


def judge_prompt(case: dict, passages: list[str]) -> str:
    blind = case["type"] == "unanswerable"
    shown = "" if blind else f"\nExpected answer: {case['expected_answer']}"
    return (
        "You are reviewing candidate questions for a test set of a FastAPI documentation chatbot. "
        "Questions may be in English or Portuguese; the docs are in English. Score each criterion from "
        "1 to 5 using the anchors; give 5 only when there is no doubt.\n\n"
        + (GROUNDED_BLIND if blind else GROUNDED_ANSWERABLE)
        + "\n"
        + OTHER_CRITERIA
        + f"\n\nQuestion: {case['question']}{shown}\n\nPassages:\n"
        + "\n\n---\n\n".join(passages)
        + '\n\nReturn only JSON: {"grounded": int, "self_contained": int, "realistic": int, "reason": str}'
    )


def sufficiency_prompt(case: dict, passage: str) -> str:
    # judged against the question only: details the generated answer adds must not make a section "needed"
    return (
        "Can the question below be fully answered using only this documentation passage? Answer true "
        "only if the passage alone contains everything needed to answer what the question asks.\n\n"
        f"Question: {case['question']}\n\nPassage:\n{passage}\n\n"
        'Return only JSON: {"sufficient": true or false}'
    )


def support_prompt(case: dict, passage: str) -> str:
    return (
        "Is every statement in the reference answer below supported by this documentation passage? "
        "Answer false if any statement is missing from the passage or contradicts it.\n\n"
        f"Question: {case['question']}\nReference answer: {case['expected_answer']}\n\n"
        f"Passage:\n{passage}\n\n"
        'Return only JSON: {"supported": true or false}'
    )


def judge(ask, prompt: str, schema: type[BaseModel] = Judgment, retries: int = JUDGE_RETRIES):
    """Ask until the reply is valid JSON for schema.

    Returns (parsed or None, invalid JSON replies, failed calls). A failed call is an error from
    Ollama: model unavailable, connection refused, or a reply aborted for looping ("token repeat
    limit reached").
    """
    invalid = errors = 0
    for _ in range(retries):
        try:
            reply = ask(prompt, schema)
        except (ollama.ResponseError, ConnectionError):
            errors += 1
            continue
        try:
            return schema.model_validate_json(reply), invalid, errors
        except ValidationError:
            invalid += 1
    return None, invalid, errors


def leans_on_removed(answer: str, kept: str, removed: list[str]) -> bool:
    """True if the answer quotes a `code` span found in a removed section but not in the kept one: the
    deterministic half of the support check (gemma4 called such answers supported)."""

    def has(text: str, q: str) -> bool:  # whole token: `Iterable[Item]` is not in `AsyncIterable[Item]`
        return re.search(r"(?<![\w.])" + re.escape(q) + r"(?!\w)", text) is not None

    spans = re.findall(r"`([^`]+)`", answer)
    return any(any(has(r, q) for r in removed) and not has(kept, q) for q in spans)


def relabel(cases: dict[str, dict], alone: dict[str, list[bool | None]], first_free: int):
    """Multi-hop cases that one section answers alone become factual on that section, with a new id.

    alone maps a multi_hop id to, per labeled section, whether that section alone is sufficient for
    the question (None: the check failed). With two sections, a section is needed exactly when the
    other is not sufficient, so "neither sufficient" is a true multi-hop case. A case that cannot be
    verified is dropped. Returns (cases after relabeling, {new id: old id}, [dropped unverified ids]).
    """
    out, relabeled, unverified, n = {}, {}, [], first_free
    for cid, c in sorted(cases.items()):
        flags = alone.get(cid)
        if c["type"] == "multi_hop" and flags and True in flags:
            new = f"fact-{n:04d}"
            n += 1
            sec = c["relevant_sections"][flags.index(True)]
            out[new] = c | {"id": new, "type": "factual", "relevant_sections": [sec]}
            relabeled[new] = cid
        elif c["type"] == "multi_hop" and flags and None in flags:
            unverified.append(cid)
        else:
            out[cid] = c
    return out, relabeled, unverified


def judge_all(sections: list[DocSection], ask=None) -> dict:
    """Run (ask given) or replay from cache (ask=None) every judge step; returns the funnel state.

    Steps: truncation check -> multi-hop sufficiency (relabel) -> support check of each relabeled
    answer against its kept section -> corpus check for unanswerable -> scores.
    A cached judgment is reused only if its prompt hash matches, so changed evidence is re-judged;
    a cached failure (no result) is retried by the next judge run.
    """
    by_key = {section_key(s): s for s in sections}
    plan = plan_candidates(sections)
    generated = load_generated(plan)
    truncated = sorted(
        i
        for i, r in generated.items()
        if looks_truncated(r["question"]) or looks_truncated(r["expected_answer"])
    )
    cases = {i: r for i, r in generated.items() if i not in truncated}

    def passages(secs: list[dict]) -> list[str]:
        return [section_text(by_key[f"{s['doc']}#{s['heading']}"]) for s in secs]

    store: dict[Path, dict[str, dict]] = {}
    calls: dict[str, list[dict]] = {"sufficiency": [], "support": [], "judge": []}
    files = {"sufficiency": "sufficiency.jsonl", "support": "support.jsonl", "judge": "judged.jsonl"}

    def cached(step: str, key: str, prompt: str, schema: type[BaseModel]) -> dict:
        path = CACHE / files[step]
        rows = store.setdefault(path, read_jsonl(path, "key"))
        row = rows.get(key)
        fresh = row is not None and row["prompt_sha"] == sha(prompt)
        if fresh and (row["result"] is not None or ask is None):
            calls[step].append(row)
            return row
        if ask is None:
            raise RuntimeError(f"{key}: no current judgment in {path.name}; run the judge phase")
        t = time.time()
        parsed, invalid, errors = judge(ask, prompt, schema)
        prev = row if fresh else {}  # a retried failure keeps its earlier failures in the counts
        row = {
            "key": key,
            "prompt_sha": sha(prompt),
            "result": parsed.model_dump() if parsed else None,
            "invalid_json": prev.get("invalid_json", 0) + invalid,
            "failed_calls": prev.get("failed_calls", 0) + errors,
        }
        append_jsonl(path, row)
        rows[key] = row
        calls[step].append(row)
        add_time("judge", time.time() - t)
        return row

    alone = {}
    for cid, c in sorted(cases.items()):
        if c["type"] == "multi_hop":
            alone[cid] = []
            for sec, text in zip(c["relevant_sections"], passages(c["relevant_sections"]), strict=True):
                key = f"{cid}|{sec['doc']}#{sec['heading']}"
                r = cached("sufficiency", key, sufficiency_prompt(c, text), Sufficiency)
                alone[cid].append(r["result"]["sufficient"] if r["result"] else None)
    cases, relabeled, unverified = relabel(cases, alone, first_free=PLAN["factual"] + 1)

    # a relabeled case keeps its generated answer, which may lean on the section that was removed
    unsupported = {}
    for new, old in sorted(relabeled.items()):
        sec = cases[new]["relevant_sections"][0]
        kept = passages([sec])[0]
        removed = passages([s for s in generated[old]["relevant_sections"] if s != sec])
        r = cached(
            "support", f"{old}|{sec['doc']}#{sec['heading']}", support_prompt(cases[new], kept), Support
        )
        if leans_on_removed(cases[new]["expected_answer"], kept, removed):
            unsupported[new] = "quotes code found only in the removed section"
        elif not (r["result"] and r["result"]["supported"]):
            unsupported[new] = "judge: answer not supported by the kept section"
        if new in unsupported:
            del cases[new]

    unans = {i: c["question"] for i, c in cases.items() if c["type"] == "unanswerable"}
    nearest = nearest_sections(sections, unans)
    scored = {}
    for n, (cid, c) in enumerate(sorted(cases.items()), 1):
        evidence = passages(nearest.get(cid, c["relevant_sections"]))
        scored[cid] = cached("judge", cid, judge_prompt(c, evidence), Judgment)
        if ask and n % 20 == 0:
            print(f"  judged {n}/{len(cases)}")
    return {
        "plan": plan,
        "generated": generated,
        "truncated": truncated,
        "relabeled": relabeled,
        "unverified": unverified,
        "unsupported": unsupported,
        "cases": cases,
        "scored": scored,
        "nearest": nearest,
        "calls": calls,
    }


def judge_phase(sections: list[DocSection]) -> None:
    def ask(prompt: str, schema: type[BaseModel]) -> str:
        r = ollama.chat(
            model=CONFIG.judge_model,
            messages=[{"role": "user", "content": prompt}],
            # the yes/no checks are schema-constrained so the reply is just {"sufficient": true} and has
            # no free text to loop in; the scoring prompt keeps the JSON mode its cached judgments used
            format="json" if schema is Judgment else schema.model_json_schema(),
            options=JUDGE_OPTIONS,
            think=False,
        )
        return r.message.content

    judge_all(sections, ask)


# --- phase 4: cut, dedup, outputs (CPU) -------------------------------------


def passes(scores: dict) -> bool:
    """PLANO section 6: mean >= 4 and no criterion below 3."""
    v = list(scores.values())
    return sum(v) / len(v) >= 4 and min(v) >= 3


def filter_scores(case: dict, result: dict) -> dict:
    """The judge's scores as stored. For unanswerable cases the blind judge rated how well the docs
    answer the question, so grounded is inverted: 5 = the docs do not answer it."""
    s = {k: result[k] for k in ("grounded", "self_contained", "realistic")}
    return s | {"grounded": 6 - s["grounded"]} if case["type"] == "unanswerable" else s


def dedup(ids: list[str], emb: np.ndarray, score: dict[str, float], threshold: float = DEDUP_THRESHOLD):
    """Greedy: best-scoring first; drop a case whose cosine to a kept one is > threshold.

    emb rows are unit vectors aligned with ids. Returns (kept ids, {dropped id: kept id it duplicates}).
    """
    order = sorted(range(len(ids)), key=lambda i: (-score[ids[i]], ids[i]))
    kept: list[int] = []
    dropped = {}
    for i in order:
        sims = emb[kept] @ emb[i] if kept else np.array([])
        if sims.size and sims.max() > threshold:
            dropped[ids[i]] = ids[kept[int(sims.argmax())]]
        else:
            kept.append(i)
    return sorted(ids[i] for i in kept), dropped


def to_case(row: dict, scores: dict) -> GoldenCase:
    return GoldenCase(
        **{k: row[k] for k in ("id", "question", "language", "type", "expected_answer", "relevant_sections")},
        origin="synthetic",
        filter_scores=scores,
        review={"status": "pending"},
    )


def write_jsonl(path: Path, cases: list[GoldenCase]) -> None:
    path.write_text("".join(c.model_dump_json(exclude_none=True) + "\n" for c in cases), encoding="utf-8")
    load_golden(path)  # the contract check


def finalize(sections: list[DocSection]) -> dict:
    st = judge_all(sections)
    work, scored = st["cases"], st["scored"]
    failed = sorted(i for i in work if scored[i]["result"] is None)
    manual = sorted(i for i in work if work[i]["question"] in MANUAL_BORDERLINE and i not in failed)
    raw = {i: scored[i]["result"]["grounded"] for i in st["nearest"] if i not in failed}
    for i in manual:  # a copy: the cached judgment itself stays as the judge gave it
        scored[i] = scored[i] | {"result": scored[i]["result"] | {"grounded": 3}}
    cases = [
        to_case(work[i], filter_scores(work[i], scored[i]["result"])) for i in sorted(work) if i not in failed
    ]
    passed = [c for c in cases if passes(c.filter_scores.model_dump())]
    mean = {c.id: sum(c.filter_scores.model_dump().values()) / 3 for c in passed}
    kept, dropped = dedup([c.id for c in passed], embeddings([c.question for c in passed]), mean)
    survivors = [c for c in passed if c.id in set(kept)]
    docs_answer = {i: scored[i]["result"]["grounded"] for i in st["nearest"] if i not in failed}
    borderline = sorted(i for i, g in docs_answer.items() if g == 3)

    write_jsonl(GOLDEN / "candidates_v1.jsonl", cases)
    write_jsonl(GOLDEN / "filtered_v1.jsonl", survivors)
    (GOLDEN / "unanswerable_check_v1.json").write_text(
        json.dumps(
            {
                i: {
                    "nearest_sections": st["nearest"][i],
                    "docs_answer_score_raw": raw[i],  # blind judge, 5 = the docs fully answer it
                    "docs_answer_score": g,  # after manual rulings
                    "judge_reason": scored[i]["result"]["reason"],
                    "verdict": "not answered" if g <= 2 else "borderline" if g == 3 else "answered: dropped",
                }
                for i, g in sorted(docs_answer.items())
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def count(types: list[str]) -> dict:
        return {t: types.count(t) for t in PLAN} | {"total": len(types)}

    calls = st["calls"]
    every = [r for rows in calls.values() for r in rows]
    invalid = sum(r["invalid_json"] for r in every)
    errors = sum(r.get("failed_calls", 0) for r in every)
    attempts = invalid + errors + sum(r["result"] is not None for r in every)
    criteria = ("grounded", "self_contained", "realistic")
    funnel = {
        "stages": {
            "planned": dict(PLAN) | {"total": sum(PLAN.values())},
            "generated": count([r["type"] for r in st["generated"].values()]),
            "after_truncation_check": count(
                [r["type"] for i, r in st["generated"].items() if i not in st["truncated"]]
            ),
            "after_multi_hop_checks": count([c["type"] for c in work.values()]),
            "judged": count([c.type for c in cases]),
            "passed_filter": count([c.type for c in passed]),
            "after_dedup": count([c.type for c in survivors]),
        },
        "truncated": st["truncated"],
        "multi_hop_relabeled_to_factual": st["relabeled"],
        "multi_hop_unverified_dropped": st["unverified"],
        "relabeled_answer_unsupported_dropped": {
            i: {"from": st["relabeled"][i], "why": why} for i, why in st["unsupported"].items()
        },
        "unanswerable_borderline": borderline,
        "unanswerable_manual_rulings": {i: "borderline (owner-side ruling on PR #4)" for i in manual},
        "criteria": {
            k: {
                "mean": round(sum(getattr(c.filter_scores, k) for c in cases) / len(cases), 2),
                "share_ge_4": round(sum(getattr(c.filter_scores, k) >= 4 for c in cases) / len(cases), 3),
                "share_lt_3": round(sum(getattr(c.filter_scores, k) < 3 for c in cases) / len(cases), 3),
            }
            for k in criteria
        },
        "judge": {
            "model": CONFIG.judge_model,
            "calls": {step: len(rows) for step, rows in calls.items()},
            "attempts": attempts,
            "invalid_json": invalid,
            "invalid_json_rate": round(invalid / attempts, 4) if attempts else 0,
            "failed_calls": errors,
            "failed_call_rate": round(errors / attempts, 4) if attempts else 0,
            "failed_after_retries": {
                step: sorted(r["key"] for r in rows if r["result"] is None) for step, rows in calls.items()
            },
        },
        "dedup": {"threshold": DEDUP_THRESHOLD, "model": CONFIG.embedding_model, "dropped": dropped},
        "generation": {
            "model": CONFIG.generator_model,
            "seed": SEED,
            "options": GEN_OPTIONS,
            "min_section_chars": MIN_SECTION_CHARS,
            "plan": PLAN,
            "plan_sha256": plan_hash(st["plan"]),
            "corpus_commit": FASTAPI_COMMIT,
            "sections_py_sha256": sha(
                (ROOT / "src" / "rag_eval_lab" / "sections.py").read_text(encoding="utf-8")
            ),
            "n_sections": len(sections),
            "deepeval_synthesizer": "questions only; 0 evolutions, multi_hop: 1 MULTICONTEXT evolution",
            "expected_answers": "plain-text generator call over the source sections (no JSON)",
            "cross_lingual": "generated in English, then question and answer translated to pt-BR",
        },
        "gpu_seconds": json.loads((CACHE / "times.json").read_text()),
    }
    (GOLDEN / "funnel_v1.json").write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    return funnel


# --- step 3: the human review sample (CPU) ----------------------------------

SAMPLE_PER_TYPE = 10
ACCEPT_THRESHOLD = 0.85


def draw_sample(
    cases: list[GoldenCase], per_type: int = SAMPLE_PER_TYPE, seed: int = SEED
) -> list[GoldenCase]:
    """PLANO section 6, step 3: per_type cases of each type, simple random within each stratum."""
    rng = random.Random(seed)
    out = []
    for t in PLAN:
        pool = sorted((c for c in cases if c.type == t), key=lambda c: c.id)
        out += sorted(rng.sample(pool, per_type), key=lambda c: c.id)
    return out


def fenced(text: str) -> str:
    """text in a code fence longer than any backtick run inside it, so its own fences and headings stay
    inside the block."""
    run = max((len(m) for m in re.findall(r"`+", text)), default=0)
    fence = "`" * max(3, run + 1)
    return f"{fence}text\n{text}\n{fence}"


def write_sample(sections: list[DocSection]) -> list[GoldenCase]:
    by_key = {section_key(s): s for s in sections}
    cases = load_golden(GOLDEN / "filtered_v1.jsonl")
    check = json.loads((GOLDEN / "unanswerable_check_v1.json").read_text(encoding="utf-8"))
    borderline = set(
        json.loads((GOLDEN / "funnel_v1.json").read_text(encoding="utf-8"))["unanswerable_borderline"]
    )
    pool = {t: sum(c.type == t for c in cases) for t in PLAN}
    sample = draw_sample(cases)

    def text(sec: dict) -> str:
        return section_text(by_key[f"{sec['doc']}#{sec['heading']}"])

    shares = " + ".join(f"{pool[t]}/{len(cases)} × acc({t})" for t in PLAN)
    lines = [
        "# Golden dataset v1: human review sample",
        "",
        f"PLANO section 6, step 3. {len(sample)} cases drawn from `data/golden/filtered_v1.jsonl` "
        f"({len(cases)} cases), {SAMPLE_PER_TYPE} per type, simple random within each type with seed "
        f"{SEED} (`uv run python -m rag_eval_lab.golden_funnel sample`). No case was picked by hand.",
        "",
        "| type | pool | sampled |",
        "|---|---|---|",
        *(f"| {t} | {pool[t]} | {SAMPLE_PER_TYPE} |" for t in PLAN),
        f"| total | {len(cases)} | {len(sample)} |",
        "",
        "## How to review",
        "",
        "Record `accept` or `reject` for each case in `sample_v1.csv` (column `decision`; `notes` is "
        "free text).",
        "Accept a case only if all of these hold:",
        "",
        "- **Grounded:** the question can be answered from the listed sections alone (their full text is "
        "shown below each case).",
        "- **Self-contained:** the question makes sense without any other context.",
        "- **Realistic:** a developer would ask it.",
        "- **Expected answer:** correct and complete, and supported by the listed sections.",
        "- **multi_hop:** the question needs every listed section; one section alone is not enough.",
        "- **unanswerable:** the corpus does not answer it. The nearest sections the corpus check looked at "
        "are shown, but the docs may answer it elsewhere; reject if you know they do.",
        "",
        "## Batch decision (PLANO section 6, step 4)",
        "",
        "- Acceptance per type: acc(type) = accepted / 10.",
        f"- Overall acceptance, weighted by each type's share of the pool: {shares}.",
        f"- The batch is approved if the overall acceptance is ≥ {ACCEPT_THRESHOLD:.0%}; the rejected sample "
        "cases then leave the set. Below that, the generator or the filter is adjusted and the funnel "
        "repeated.",
        "",
        "For unanswerable cases the filter score `grounded` is inverted: 5 means the blind judge found that "
        "the docs do not answer the question.",
        "",
        "Borderline unanswerable cases (the blind corpus check scored them 3 of 5) are marked "
        "**borderline**.",
    ]
    for c in sample:
        s = c.filter_scores
        lines += [
            "",
            "---",
            "",
            f"## {c.id}" + (" (borderline)" if c.id in borderline else ""),
            "",
            f"- **type:** {c.type}  ",
            f"- **language:** {c.language}  ",
            f"- **filter scores:** grounded {s.grounded}, self_contained {s.self_contained}, "
            f"realistic {s.realistic}",
            "",
            f"**Question:** {c.question}",
            "",
            f"**Expected answer:** {c.expected_answer}",
        ]
        for sec in c.relevant_sections:
            lines += [
                "",
                f"**Relevant section:** `{sec.doc}#{sec.heading}`",
                "",
                fenced(text(sec.model_dump())),
            ]
        if c.type == "unanswerable":
            u = check[c.id]
            lines += [
                "",
                f"**Corpus check:** blind judge score {u['docs_answer_score']} of 5 that the docs answer it "
                f"(raw {u['docs_answer_score_raw']}); verdict: {u['verdict']}. "
                f"Judge's reason: {u['judge_reason']}",
                "",
                "Nearest sections the check looked at (dense top 5, then lexical top 5; overlaps once):",
            ]
            for sec in u["nearest_sections"]:
                lines += [
                    "",
                    f"<details><summary><code>{sec['doc']}#{sec['heading']}</code></summary>",
                    "",
                    fenced(text(sec)),
                    "",
                    "</details>",
                ]
    review = GOLDEN / "review"
    review.mkdir(exist_ok=True)
    (review / "sample_v1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = "id,type,decision,notes\n" + "".join(f"{c.id},{c.type},,\n" for c in sample)
    (review / "sample_v1.csv").write_text(rows, encoding="utf-8")
    return sample


# --- steps 4 and 5: batch decision and golden v1 (CPU) ----------------------

GOLDEN_MIX = {"factual": 70, "multi_hop": 21, "cross_lingual": 28, "unanswerable": 21}  # 140 at 50/15/20/15
# Judge misses found by the cross-review of PR #4; the sample draw left them out, so they stay out unreviewed.
KNOWN_BAD = {
    "unans-0030": "the docs answer it",
    "mhop-0119": "expected answer is wrong",
    "mhop-0140": "expected answer is wrong",
}


def read_decisions(path: Path) -> dict[str, dict]:
    """The owner's sample_v1.csv, keyed by id; every row must be decided."""
    with path.open(encoding="utf-8", newline="") as f:
        rows = {r["id"]: {k: v.strip() for k, v in r.items()} for r in csv.DictReader(f)}
    undecided = sorted(i for i, r in rows.items() if r["decision"] not in ("accept", "reject"))
    if undecided:
        raise ValueError(f"{path.name}: decision must be accept or reject: {undecided}")
    return rows


def acceptance(cases: list[GoldenCase], decisions: dict[str, dict]) -> tuple[dict[str, float], float]:
    """PLANO section 6, step 4: accepted share per type, and overall weighted by each type's pool share."""
    kind = {c.id: c.type for c in cases}
    per_type = {}
    for t in PLAN:
        decided = [r["decision"] for i, r in decisions.items() if kind[i] == t]
        per_type[t] = decided.count("accept") / len(decided)
    overall = sum(per_type[t] * list(kind.values()).count(t) for t in PLAN) / len(cases)
    return per_type, overall


def build_golden(cases: list[GoldenCase], decisions: dict[str, dict], seed: int = SEED) -> list[GoldenCase]:
    """PLANO section 6, step 5: the accepted sample cases plus a seeded draw of unreviewed ones, per type."""
    _, overall = acceptance(cases, decisions)
    if overall < ACCEPT_THRESHOLD:
        raise ValueError(f"batch rejected ({overall:.1%} < {ACCEPT_THRESHOLD:.0%}): adjust the funnel, rerun")
    batch = Review(status="accepted", notes="batch approved by the sample_v1 review; not reviewed one by one")
    rng = random.Random(seed)
    out = []
    for t, n in GOLDEN_MIX.items():
        pool = sorted((c for c in cases if c.type == t), key=lambda c: c.id)
        picked = []
        for c in pool:
            r = decisions.get(c.id)
            if r and r["decision"] == "accept":
                review = Review(status="accepted", reviewer="owner", notes=r["notes"] or None)
                picked.append(c.model_copy(update={"review": review}))
        rest = [c for c in pool if c.id not in decisions and c.id not in KNOWN_BAD]
        picked += [c.model_copy(update={"review": batch}) for c in rng.sample(rest, n - len(picked))]
        out += sorted(picked, key=lambda c: c.id)
    return out


def write_golden() -> dict:
    cases = load_golden(GOLDEN / "filtered_v1.jsonl")
    decisions = read_decisions(GOLDEN / "review" / "sample_v1.csv")
    per_type, overall = acceptance(cases, decisions)
    golden = build_golden(cases, decisions)
    write_jsonl(GOLDEN / "golden_v1.jsonl", golden)
    return {
        "acceptance": {**{t: round(a, 3) for t, a in per_type.items()}, "weighted": round(overall, 3)},
        "golden_v1": {t: sum(c.type == t for c in golden) for t in GOLDEN_MIX} | {"total": len(golden)},
    }


if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else ""
    secs = load_sections()
    if phase == "generate":
        generate(plan_candidates(secs))
    elif phase == "embed":
        embed_phase(secs)
    elif phase == "judge":
        judge_phase(secs)
    elif phase == "finalize":
        print(json.dumps(finalize(secs)["stages"], indent=2))
    elif phase == "sample":
        print(" ".join(c.id for c in write_sample(secs)))
    elif phase == "golden":
        print(json.dumps(write_golden(), indent=2))
    else:
        sys.exit(__doc__)

"""Golden-dataset funnel, steps 1 and 2 (PLANO.md, section 6): generate candidates, filter, deduplicate.

Usage, one GPU phase at a time (each is resumable: work is cached in .cache/golden_funnel/):
    uv run python -m rag_eval_lab.golden_funnel generate   # generator_model (qwen3:8b)
    uv run python -m rag_eval_lab.golden_funnel embed      # embedding_model (bge-m3)
    uv run python -m rag_eval_lab.golden_funnel judge      # judge_model (gemma4:e4b)
    uv run python -m rag_eval_lab.golden_funnel finalize   # CPU: cut, dedup, write data/golden/*_v1.*

Cross-lingual questions are generated in English from the section, then translated to pt-BR: the
DeepEval templates are English-only, and one generation path keeps them comparable to factual ones.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import ollama
from pydantic import BaseModel, ValidationError

from rag_eval_lab.contracts import FilterScores, GoldenCase, load_config, load_golden
from rag_eval_lab.sections import DocSection, load_sections

ROOT = Path(__file__).resolve().parents[2]
CONFIG = load_config(ROOT / "configs" / "baseline.yaml")
CACHE = ROOT / ".cache" / "golden_funnel"
GOLDEN = ROOT / "data" / "golden"

SEED = 42
GEN_OPTIONS = {"temperature": 0.7, "seed": SEED, "num_ctx": 8192}
JUDGE_OPTIONS = {"temperature": 0, "num_ctx": 8192}
MIN_SECTION_CHARS = 400  # shorter sections are mostly a stripped code example plus a sentence
PLAN = {"factual": 150, "multi_hop": 50, "cross_lingual": 60, "unanswerable": 45}
PREFIX = {"factual": "fact", "multi_hop": "mhop", "cross_lingual": "xl", "unanswerable": "unans"}
JUDGE_RETRIES = 3
DEDUP_THRESHOLD = 0.9
NEAREST_K = 5
UNANSWERABLE_EXPECTED = {
    "en": "The FastAPI documentation does not cover this.",
    "pt": "A documentação do FastAPI não cobre isso.",
}
# One generation prompt per area; 2 questions in English and 1 in Portuguese each (15 x 3 = 45).
UNANSWERABLE_AREAS = [
    "built-in database ORM and migrations",
    "a built-in admin panel",
    "server-side frontend components and UI widgets",
    "built-in user registration and account management",
    "a built-in task scheduler or cron jobs",
    "built-in distributed caching",
    "built-in GraphQL server implementation",
    "built-in rate limiting and quotas",
    "hot-reloading configuration from a remote config server",
    "built-in message queue or event bus integration",
    "built-in email sending",
    "built-in multi-tenant support",
    "automatic API versioning",
    "built-in file storage on cloud providers",
    "a built-in visual drag-and-drop API designer",
]

# --- section selection ------------------------------------------------------


def section_key(s: DocSection) -> str:
    return f"{s.doc}#{s.heading}"


def section_text(s: DocSection) -> str:
    return f"## {s.title}\n\n{s.text}"


def plan_candidates(sections: list[DocSection], seed: int = SEED) -> list[dict]:
    """Deterministic list of candidates to generate: id, type, language and source sections."""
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
            plan.append(
                {
                    "id": f"unans-{n:04d}",
                    "type": "unanswerable",
                    "language": lang,
                    "sections": [],
                    "area": area,
                }
            )
    return plan


# --- cache ------------------------------------------------------------------


def read_jsonl(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def add_time(phase: str, seconds: float) -> None:
    path = CACHE / "times.json"
    times = json.loads(path.read_text()) if path.exists() else {}
    times[phase] = round(times.get(phase, 0) + seconds, 1)
    path.write_text(json.dumps(times, indent=2))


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
            expected_output_format="A concise answer in 1-3 sentences.",
        ),
    )


class Translation(BaseModel):
    question: str
    expected_answer: str


class UnanswerableBatch(BaseModel):
    questions: list[str]


def translate(question: str, answer: str) -> Translation:
    prompt = (
        "Translate this developer question and its answer into Brazilian Portuguese, the way a Brazilian "
        "developer would write them. Keep code identifiers, library names and English technical terms "
        "that Brazilian developers use as is.\n"
        f"Question: {question}\nAnswer: {answer}\n"
        'Return JSON {"question": ..., "expected_answer": ...}.'
    )
    return Translation.model_validate_json(chat(CONFIG.generator_model, prompt, GEN_OPTIONS, Translation))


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
    done = read_jsonl(path)
    todo = [p for p in plan if p["id"] not in done]
    print(f"generate: {len(done)} cached, {len(todo)} to do")

    def row(p: dict, question: str, answer: str) -> dict:
        secs = [{"doc": s.doc, "heading": s.heading} for s in p["sections"]]
        return {k: p[k] for k in ("id", "type", "language")} | {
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
                max_goldens_per_context=1,
                source_files=[p["id"] for p in batch],
            )
            by_id = {g.source_file: g for g in goldens}
            for p in batch:
                g = by_id.get(p["id"])
                if g is None:  # the generator returned nothing; a rerun retries it
                    continue
                q, a = g.input, g.expected_output
                if p["type"] == "cross_lingual":
                    tr = translate(q, a)
                    q, a = tr.question, tr.expected_answer
                append_jsonl(path, row(p, q, a))
            add_time("generate", time.time() - t)
            print(
                f"  {min(i + 8, len(batch_plan))}/{len(batch_plan)} {'multi_hop' if multi_hop else 'single'}"
            )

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


# --- phase 2: embeddings (embedding_model) ----------------------------------


def embed(texts: list[str]) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), 32):
        vecs += ollama.embed(model=CONFIG.embedding_model, input=texts[i : i + 32]).embeddings
    v = np.array(vecs, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed_phase(sections: list[DocSection]) -> None:
    t = time.time()
    generated = read_jsonl(CACHE / "generated.jsonl")
    ids = sorted(generated)
    np.save(CACHE / "section_emb.npy", embed([section_text(s) for s in sections]))
    np.save(CACHE / "question_emb.npy", embed([generated[i]["question"] for i in ids]))
    (CACHE / "question_ids.json").write_text(json.dumps(ids))
    add_time("embed", time.time() - t)


def nearest_sections(sections: list[DocSection], k: int = NEAREST_K) -> dict[str, list[dict]]:
    """Corpus check for unanswerable candidates: the k closest sections by embedding plus the k
    closest by TF-IDF (dense alone missed oauth2-scopes for a "roles and permissions" question)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    sec = np.load(CACHE / "section_emb.npy")
    q = np.load(CACHE / "question_emb.npy")
    ids = json.loads((CACHE / "question_ids.json").read_text())
    generated = read_jsonl(CACHE / "generated.jsonl")
    tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    sec_lex = tfidf.fit_transform([section_text(s) for s in sections])
    out = {}
    for i, qid in enumerate(ids):
        if qid.startswith("unans-"):
            # shortcut: the lexical leg is English-only, so it adds little for pt questions
            dense = sec @ q[i]
            lex = (sec_lex @ tfidf.transform([generated[qid]["question"]]).T).toarray().ravel()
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

CRITERIA = """Score each criterion from 1 (worst) to 5 (best):
- grounded: {grounded}
- self_contained: does the question make sense on its own, without seeing the passages (no "this \
example", "the code above", "the passage")?
- realistic: would a developer using FastAPI actually ask this?"""

GROUNDED_ANSWERABLE = (
    "can the question be answered using only the passages below? Code examples were removed from these "
    "docs: if the answer needs code that is not shown, score 2 or less."
)
GROUNDED_UNANSWERABLE = (
    "the question is meant to be UNANSWERABLE from the FastAPI docs. The passages below are the closest "
    "sections of the docs. Score 5 if none of them answers the question, 1 if one of them clearly does."
)


class Judgment(FilterScores):
    model_config = {"extra": "ignore"}
    reason: str = ""


def judge_prompt(case: dict, passages: list[str]) -> str:
    grounded = GROUNDED_UNANSWERABLE if case["type"] == "unanswerable" else GROUNDED_ANSWERABLE
    return (
        "You are reviewing candidate questions for a test set of a FastAPI documentation chatbot. "
        "Questions may be in English or Portuguese; the docs are in English.\n\n"
        + CRITERIA.format(grounded=grounded)
        + f"\n\nQuestion: {case['question']}\nExpected answer: {case['expected_answer']}\n\nPassages:\n"
        + "\n\n---\n\n".join(passages)
        + '\n\nReturn only JSON: {"grounded": int, "self_contained": int, "realistic": int, "reason": str}'
    )


def judge(ask, prompt: str, retries: int = JUDGE_RETRIES) -> tuple[Judgment | None, int]:
    """Ask until the reply is valid JSON with scores in range; returns (judgment, invalid replies)."""
    invalid = 0
    for _ in range(retries):
        try:
            return Judgment.model_validate_json(ask(prompt)), invalid
        except ValidationError:
            invalid += 1
    return None, invalid


def judge_phase(sections: list[DocSection]) -> None:
    by_key = {section_key(s): s for s in sections}
    nearest = nearest_sections(sections)
    (CACHE / "nearest.json").write_text(json.dumps(nearest, indent=1))
    path = CACHE / "judged.jsonl"
    done = read_jsonl(path)
    generated = read_jsonl(CACHE / "generated.jsonl")
    todo = [c for i, c in sorted(generated.items()) if i not in done]
    print(f"judge: {len(done)} cached, {len(todo)} to do")

    def ask(prompt: str) -> str:
        r = ollama.chat(
            model=CONFIG.judge_model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options=JUDGE_OPTIONS,
            think=False,
        )
        return r.message.content

    for n, case in enumerate(todo, 1):
        t = time.time()
        secs = nearest.get(case["id"], case["relevant_sections"])
        passages = [section_text(by_key[f"{s['doc']}#{s['heading']}"]) for s in secs]
        j, invalid = judge(ask, judge_prompt(case, passages))
        scores = j.model_dump(include={"grounded", "self_contained", "realistic"}) if j else None
        append_jsonl(
            path,
            {"id": case["id"], "scores": scores, "reason": j.reason if j else None, "invalid_json": invalid},
        )
        add_time("judge", time.time() - t)
        if n % 10 == 0:
            print(f"  {n}/{len(todo)}")


# --- phase 4: cut, dedup, outputs (CPU) -------------------------------------


def passes(scores: dict) -> bool:
    """PLANO section 6: mean >= 4 and no criterion below 3."""
    v = list(scores.values())
    return sum(v) / len(v) >= 4 and min(v) >= 3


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


def finalize() -> dict:
    generated = read_jsonl(CACHE / "generated.jsonl")
    judged = read_jsonl(CACHE / "judged.jsonl")
    failed = sorted(i for i in generated if not (judged.get(i) or {}).get("scores"))
    cases = [to_case(generated[i], judged[i]["scores"]) for i in sorted(generated) if i not in failed]
    passed = [c for c in cases if passes(c.filter_scores.model_dump())]

    ids = json.loads((CACHE / "question_ids.json").read_text())
    emb = np.load(CACHE / "question_emb.npy")
    row = {qid: n for n, qid in enumerate(ids)}
    pid = [c.id for c in passed]
    mean = {c.id: sum(c.filter_scores.model_dump().values()) / 3 for c in passed}
    kept, dropped = dedup(pid, emb[[row[i] for i in pid]], mean)
    survivors = [c for c in passed if c.id in set(kept)]

    write_jsonl(GOLDEN / "candidates_v1.jsonl", cases)
    write_jsonl(GOLDEN / "filtered_v1.jsonl", survivors)
    nearest = json.loads((CACHE / "nearest.json").read_text())
    (GOLDEN / "unanswerable_check_v1.json").write_text(
        json.dumps(
            {
                c.id: {"nearest_sections": nearest[c.id], "judge_grounded": c.filter_scores.grounded}
                | {"judge_reason": judged[c.id]["reason"]}
                for c in cases
                if c.type == "unanswerable"
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    def count(types: list[str]) -> dict:
        return {t: types.count(t) for t in PLAN} | {"total": len(types)}

    attempts = sum(judged[i]["invalid_json"] + (1 if judged[i]["scores"] else 0) for i in judged)
    invalid = sum(r["invalid_json"] for r in judged.values())
    criteria = ("grounded", "self_contained", "realistic")
    funnel = {
        "stages": {
            "planned": {t: n for t, n in PLAN.items()} | {"total": sum(PLAN.values())},
            "generated": count([r["type"] for r in generated.values()]),
            "judged": count([c.type for c in cases]),
            "passed_filter": count([c.type for c in passed]),
            "after_dedup": count([c.type for c in survivors]),
        },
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
            "attempts": attempts,
            "invalid_json": invalid,
            "invalid_json_rate": round(invalid / attempts, 4) if attempts else 0,
            "failed_after_retries": failed,
        },
        "dedup": {"threshold": DEDUP_THRESHOLD, "model": CONFIG.embedding_model, "dropped": dropped},
        "generation": {
            "model": CONFIG.generator_model,
            "seed": SEED,
            "options": GEN_OPTIONS,
            "min_section_chars": MIN_SECTION_CHARS,
            "plan": PLAN,
            "deepeval_synthesizer": "0 evolutions; multi_hop: 1 MULTICONTEXT evolution",
            "cross_lingual": "generated in English, then translated to pt-BR by the generator",
        },
        "gpu_seconds": json.loads((CACHE / "times.json").read_text()),
    }
    (GOLDEN / "funnel_v1.json").write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    return funnel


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
        print(json.dumps(finalize()["stages"], indent=2))
    else:
        sys.exit(__doc__)

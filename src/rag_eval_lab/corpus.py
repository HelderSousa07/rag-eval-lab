"""Download the FastAPI English docs (the corpus) at a pinned commit.

Usage: uv run python -m rag_eval_lab.corpus
Writes data/corpus/fastapi-<tag>/<page>.md; page paths are the `doc` field of the contracts.
Only English is indexed: questions in Portuguese are answered from English docs (cross-lingual).
"""

from __future__ import annotations

import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

FASTAPI_TAG = "0.165.0"
FASTAPI_COMMIT = "05e6df7e906c3decba377c37548019973f40bf15"  # the commit tag 0.165.0 points to
CORPUS_DIR = Path(__file__).resolve().parents[2] / "data" / "corpus" / f"fastapi-{FASTAPI_TAG}"


def corpus_path(member: str) -> Path | None:
    """Map a tarball member to its place in the corpus, or None if it is not a docs page we keep.

    `fastapi-<sha>/docs/en/docs/tutorial/cors.md` -> `tutorial/cors.md`
    """
    parts = member.split("/")
    if len(parts) < 5 or parts[1:4] != ["docs", "en", "docs"]:
        return None
    if not member.endswith(".md") or ".." in parts:
        return None
    return Path(*parts[4:])


def download(dest: Path = CORPUS_DIR) -> int:
    url = f"https://codeload.github.com/fastapi/fastapi/tar.gz/{FASTAPI_COMMIT}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        archive = io.BytesIO(resp.read())
    if dest.exists():
        shutil.rmtree(dest)
    count = 0
    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
        for member in tar:
            target = corpus_path(member.name)
            if target is None or not member.isfile():
                continue
            out = dest / target
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(tar.extractfile(member).read())
            count += 1
    return count


if __name__ == "__main__":
    count = download()
    print(f"FastAPI {FASTAPI_TAG} ({FASTAPI_COMMIT[:7]}): {count} English pages -> {CORPUS_DIR}")

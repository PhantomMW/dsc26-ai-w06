"""Runbook search over hisn/data/runbooks. You write this file."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

_RUNBOOKS_DIR = Path(__file__).resolve().parent / "data" / "runbooks"


@dataclass(frozen=True)
class _Runbook:
    id: str
    title: str
    snippet: str
    search_text: str


def _parse_runbook(path: Path) -> _Runbook:
    raw = path.read_text(encoding="utf-8")
    meta: dict[str, str] = {}
    body = raw

    if raw.lstrip().startswith("---"):
        parts = re.split(r"^---\s*$", raw.lstrip(), maxsplit=2, flags=re.MULTILINE)
        if len(parts) == 3:
            for line in parts[1].splitlines():
                if ":" in line:
                    key, val = line.split(":", 1)
                    meta[key.strip().lower()] = val.strip()
            body = parts[2]

    rb_id = meta.get("id") or path.stem
    title = meta.get("title") or rb_id

    lines = body.strip().splitlines()
    if lines and lines[0].lstrip().startswith("#"):
        lines = lines[1:]
    clean_body = " ".join(" ".join(lines).split())
    snippet = clean_body or title

    # Repeat the title to give topic phrases higher weight than passing body mentions.
    search_text = f"{rb_id} {title} {title} {clean_body}"
    return _Runbook(id=rb_id, title=title, snippet=snippet, search_text=search_text)


@lru_cache(maxsize=1)
def _load_index() -> tuple[
    tuple[_Runbook, ...],
    TfidfVectorizer,
    np.ndarray,
    TfidfVectorizer,
    np.ndarray,
]:
    paths = sorted(_RUNBOOKS_DIR.glob("*.md"))
    runbooks = tuple(_parse_runbook(p) for p in paths)
    corpus = [rb.search_text for rb in runbooks]

    word_vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)(?:[a-zA-Z]{2,}|[0-9]{2,})",
    )
    word_matrix = word_vec.fit_transform(corpus).toarray()

    char_vec = TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(4, 5),
        sublinear_tf=True,
    )
    char_matrix = char_vec.fit_transform(corpus).toarray()

    return runbooks, word_vec, word_matrix, char_vec, char_matrix


def search_runbooks(query: str, k: int = 3) -> list[dict]:
    """Search Hisn's SOC runbooks.

    Returns up to `k` results, each `{"id", "title", "snippet", "score"}`, best first, ties
    broken by ID ascending. `k` is clamped to 1-10. A blank (empty or whitespace-only) query
    returns `[]`.
    """
    if not isinstance(query, str) or not query.strip():
        return []

    k_clamped = max(1, min(10, int(k)))
    runbooks, word_vec, word_matrix, char_vec, char_matrix = _load_index()

    q_word = word_vec.transform([query]).toarray()[0]
    q_char = char_vec.transform([query]).toarray()[0]

    word_scores = word_matrix @ q_word
    char_scores = char_matrix @ q_char
    scores = 0.75 * word_scores + 0.25 * char_scores

    results = [
        {
            "id": rb.id,
            "title": rb.title,
            "snippet": rb.snippet,
            "score": float(scores[idx]),
        }
        for idx, rb in enumerate(runbooks)
    ]
    results.sort(key=lambda item: (-item["score"], item["id"]))
    return results[:k_clamped]

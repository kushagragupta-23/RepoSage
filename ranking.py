"""Merge the search lists and put the best results first.

The ideas behind these rules and their numbers (0.3, 0.5 and so on) come from Semble
(https://github.com/MinishLab/semble, MIT licence). The code here is a shorter version for RepoSage.
Their numbers were not tuned on RepoSage's own test questions. Rule 6 is RepoSage's own.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import PurePosixPath

from langchain_core.documents import Document

RRF_CONSTANT = 60        # The usual value for reciprocal rank fusion.
SEVERAL_HITS_BONUS = 0.3
DEFINITION_BONUS = 1.5
TEST_OR_EXAMPLE = 0.3    # Multiplied with the score, so smaller means further down.
PACKAGE_FILE = 0.5       # __init__.py mostly repeats names from other files.
SAME_FILE_AGAIN = 0.3

_TEST_OR_EXAMPLE_PATH = re.compile(r"(^|/)(tests?|testing|examples?)/|(^|/)(test_[^/]*|[^/]*_test)\.\w+$")
_TEST_WORDS = {"test", "example", "sample"}
# Names such as get_user, getUser or UserService. Ordinary words don't count.
_CODE_NAME = re.compile(r"\b(?:_+\w+|[A-Za-z]\w*_\w+|[A-Z][a-z0-9]+[A-Z]\w*|[a-z]+[A-Z]\w*)\b")


def merge_lists(lists: list[list[Document]]) -> dict[int, float]:
    """Reciprocal rank fusion: being near the top of a list counts, and being in several lists adds up.

    LangChain's EnsembleRetriever does the same but hides the scores, and the rules below need them.
    """
    scores: dict[int, float] = {}
    for documents in lists:
        for rank, doc in enumerate(documents, 1):
            chunk_id = doc.metadata["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_CONSTANT + rank)
    return scores


def _same_word(a: str, b: str) -> bool:
    """dependency and dependencies count as the same word, because one starts with most of the other."""
    short, long = sorted((a, b), key=len)
    return short == long or (len(short) >= 3 and long.startswith(short))


def _path_words(path: str, tokens) -> set[str]:
    file = PurePosixPath(path)
    return set(tokens(f"{file.stem} {file.parent.name}"))


def _repeats(doc: Document, other: Document) -> bool:
    """True if at least half of the shorter chunk is lines that the other chunk shows too."""
    a, b = doc.metadata, other.metadata
    if a["relative_path"] != b["relative_path"] or a.get("cell") != b.get("cell"):
        return False
    shared = min(a["line_end"], b["line_end"]) - max(a["line_start"], b["line_start"]) + 1
    return shared >= 0.5 * min(a["line_end"] - a["line_start"], b["line_end"] - b["line_start"]) + 0.5


def rank(question: str, lists: list[list[Document]], all_chunks: list[Document], k: int, tokens) -> list[Document]:
    """Return the best k chunks. tokens is the function that splits text into searchable words."""
    scores = merge_lists(lists)
    if not scores:
        return []
    chunks = {i: all_chunks[i] for i in scores}
    path_of = {i: doc.metadata["relative_path"] for i, doc in chunks.items()}
    best = max(scores.values())
    ranked = dict(scores)

    # 1. A file with several good chunks is probably about the topic, so its best chunk moves up.
    per_file: Counter = Counter()
    for i, score in scores.items():
        per_file[path_of[i]] += score
    for path, total in per_file.items():
        top = max((i for i in scores if path_of[i] == path), key=scores.get)
        ranked[top] += best * SEVERAL_HITS_BONUS * total / max(per_file.values())

    # 2. The question uses words from the file or folder name, as in "session" and sessions.py.
    words = {w for w in tokens(question) if len(w) > 2}
    for i in ranked:
        in_path = _path_words(path_of[i], tokens)
        found = sum(any(_same_word(w, p) for p in in_path) for w in words)
        if words and found / len(words) >= 0.1:
            ranked[i] += best * found / len(words)

    # 3. The question names a function or class, so the chunk that defines it moves up.
    names = set(_CODE_NAME.findall(question))
    for doc in all_chunks if names else []:
        m = doc.metadata
        if m.get("symbol") in names and m.get("symbol_type") not in (None, "file"):
            i = m["chunk_id"]
            chunks[i], path_of[i] = doc, m["relative_path"]
            ranked[i] = ranked.get(i, 0.0) + best * DEFINITION_BONUS

    # 4. Tests and examples use the code but rarely explain it. Leave them alone if they were asked for.
    wants_tests = bool(_TEST_WORDS & set(tokens(question)))
    for i in ranked:
        if not wants_tests and _TEST_OR_EXAMPLE_PATH.search(path_of[i]):
            ranked[i] *= TEST_OR_EXAMPLE
        if path_of[i].endswith("__init__.py"):
            ranked[i] *= PACKAGE_FILE

    # 5. Never show the same lines twice, and prefer a new file over more of the same one.
    kept: list[int] = []
    for i in sorted(ranked, key=ranked.get, reverse=True):
        if not any(_repeats(chunks[i], chunks[j]) for j in kept):
            kept.append(i)
    already: Counter = Counter()
    for i in kept:
        ranked[i] *= SAME_FILE_AGAIN ** already[path_of[i]]
        already[path_of[i]] += 1

    # 6. The rules above can push out a clear match, such as the second of two short functions in one
    # file. A chunk that every search puts in its first two places always stays.
    first_places = [{doc.metadata["chunk_id"] for doc in documents[:2]} for documents in lists]
    agreed = set.intersection(*first_places) & set(kept)
    best_k = sorted(kept, key=lambda i: (i in agreed, ranked[i]), reverse=True)[:k]
    return [chunks[i] for i in sorted(best_k, key=ranked.get, reverse=True)]

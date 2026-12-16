"""Document retrieval: local BM25 by default, Azure AI Search hybrid when configured."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

DOCS_DIR = Path(__file__).resolve().parents[2] / "data" / "docs"
_STOPWORDS = set(
    "a an and are at be before below by check do for from has have high how i if in is it low me my normal not of on "
    "or please range routine show tell that the there this to up was what when where which why with above".split()
)
_SYNONYMS = {"temp": "temperature", "cleaning": "cip"}

Doc = dict[str, str]


class Retriever(Protocol):
    name: str

    def search(self, query: str, tags: Sequence[str] = (), top: int = 3) -> list[Doc]: ...


def load_docs(folder: Path = DOCS_DIR) -> list[Doc]:
    docs = []
    for path in sorted(folder.glob("*.md")):
        _, header, body = path.read_text(encoding="utf-8").split("---", 2)
        meta = dict(line.split(": ", 1) for line in header.strip().splitlines())
        docs.append({"doc": meta["id"], "title": meta["title"], "tags": meta["tags"], "content": body.strip()})
    if not docs:
        raise FileNotFoundError(f"no documents found in {folder}")
    return docs


def tokenize(text: str) -> list[str]:
    words = (w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS)
    singular = (w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)
    return [_SYNONYMS.get(w, w) for w in singular]


class LocalRetriever:
    """BM25 ranking. Returns nothing when nothing matches, instead of an unrelated document."""

    name = "local-bm25"

    def __init__(self, docs: Sequence[Doc] | None = None) -> None:
        self.docs = list(docs) if docs is not None else load_docs()
        self._counts = [Counter(tokenize(f"{d['doc']} {d['title']} {d['tags']} {d['content']}")) for d in self.docs]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._avg = sum(self._lengths) / len(self._lengths)
        self._df = Counter(term for c in self._counts for term in c)

    def _score(self, terms: Sequence[str], i: int, k1: float = 1.5, b: float = 0.75) -> float:
        score = 0.0
        for term in set(terms):
            tf = self._counts[i][term]
            if tf:
                idf = math.log(1 + (len(self.docs) - self._df[term] + 0.5) / (self._df[term] + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self._lengths[i] / self._avg))
        return score

    def search(self, query: str, tags: Sequence[str] = (), top: int = 3) -> list[Doc]:
        """Documents for alarming tags always come first, then the best query matches."""
        terms = tokenize(query)
        ranked = []
        for i, doc in enumerate(self.docs):
            tagged = bool(set(doc["tags"].split()) & set(tags))
            score = self._score(terms, i)
            if tagged or score > 0:
                ranked.append((tagged, score, doc))
        ranked.sort(key=lambda r: (r[0], r[1]), reverse=True)
        return [doc for _, _, doc in ranked[:top]]

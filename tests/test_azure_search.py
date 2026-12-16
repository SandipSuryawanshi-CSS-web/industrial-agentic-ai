"""Checks our calls to the Azure SDK using fakes. This does not contact Azure."""

from types import SimpleNamespace

import pytest

pytest.importorskip("azure.search.documents")

from src.rag.azure_search import AzureSearchRetriever, build_index  # noqa: E402
from src.settings import Settings  # noqa: E402

SETTINGS = Settings("https://ai.test", "chat", "embed", "https://search.test")


class FakeOpenAI:
    def __init__(self):
        self.embeddings = self

    def create(self, model, input):
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2]) for _ in input])


class FakeSearch:
    def __init__(self, ok=True):
        self.ok, self.uploaded, self.query = ok, [], {}

    def search(self, **kwargs):
        self.query = kwargs
        return [{"doc": "D-1", "title": "t", "tags": "x", "content": "c", "@search.score": 1.0}]

    def upload_documents(self, docs):
        self.uploaded = docs
        return [SimpleNamespace(key=d["id"], succeeded=self.ok) for d in docs]


def test_hybrid_query():
    search = FakeSearch()
    docs = AzureSearchRetriever(SETTINGS, search, FakeOpenAI()).search("alarm", ["outlet_temp"])
    assert docs == [{"doc": "D-1", "title": "t", "tags": "x", "content": "c"}]
    assert search.query["search_text"] == "alarm outlet temp"
    assert search.query["vector_queries"][0].fields == "embedding"


def test_build_index():
    created = []
    index_client = SimpleNamespace(create_or_update_index=created.append)
    search = FakeSearch()
    assert build_index(SETTINGS, index_client, search, FakeOpenAI()) == 3
    assert created[0].fields[-1].vector_search_dimensions == 2
    assert search.uploaded[0]["embedding"] == [0.1, 0.2]
    with pytest.raises(RuntimeError):
        build_index(SETTINGS, index_client, FakeSearch(ok=False), FakeOpenAI())

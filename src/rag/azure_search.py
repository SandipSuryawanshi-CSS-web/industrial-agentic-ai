"""Azure AI Search: hybrid (keyword + vector) retrieval and index creation."""

from collections.abc import Sequence

from src.rag.retriever import Doc, load_docs
from src.settings import Settings, openai_client


def _embed(client, settings: Settings, texts: list[str]) -> list[list[float]]:
    result = client.embeddings.create(model=settings.embedding_deployment, input=texts)
    return [item.embedding for item in result.data]


class AzureSearchRetriever:
    name = "azure-ai-search-hybrid"

    def __init__(self, settings: Settings, search=None, openai=None) -> None:
        self.settings = settings
        self.openai = openai or openai_client(settings)
        if search is None:
            from azure.identity import DefaultAzureCredential
            from azure.search.documents import SearchClient

            search = SearchClient(settings.search_endpoint, settings.search_index, DefaultAzureCredential())
        self.client = search

    def search(self, query: str, tags: Sequence[str] = (), top: int = 3) -> list[Doc]:
        from azure.search.documents.models import VectorizedQuery

        text = " ".join([query, *(t.replace("_", " ") for t in tags)])
        vector = _embed(self.openai, self.settings, [text])[0]
        results = self.client.search(
            search_text=text,
            vector_queries=[VectorizedQuery(vector=vector, k_nearest_neighbors=top, fields="embedding")],
            select=["doc", "title", "tags", "content"],
            top=top,
        )
        return [{key: r[key] for key in ("doc", "title", "tags", "content")} for r in results]


def build_index(settings: Settings, index_client=None, search=None, openai=None) -> int:
    """Create or update the index and upload every file in data/docs."""
    from azure.search.documents.indexes import models as m

    if not settings.use_search:
        raise ValueError("set AZURE_SEARCH_ENDPOINT, AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    if index_client is None or search is None:
        from azure.identity import DefaultAzureCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient

        credential = DefaultAzureCredential()
        index_client = SearchIndexClient(settings.search_endpoint, credential)
        search = SearchClient(settings.search_endpoint, settings.search_index, credential)

    docs = load_docs()
    vectors = _embed(openai or openai_client(settings), settings, [f"{d['title']}\n{d['content']}" for d in docs])
    string = m.SearchFieldDataType.String
    index_client.create_or_update_index(
        m.SearchIndex(
            name=settings.search_index,
            fields=[
                m.SimpleField(name="id", type=string, key=True),
                m.SearchableField(name="doc", type=string),
                m.SearchableField(name="title", type=string),
                m.SearchableField(name="tags", type=string),
                m.SearchableField(name="content", type=string),
                m.SearchField(
                    name="embedding",
                    type=m.SearchFieldDataType.Collection(m.SearchFieldDataType.Single),
                    searchable=True,
                    vector_search_dimensions=len(vectors[0]),
                    vector_search_profile_name="default",
                ),
            ],
            vector_search=m.VectorSearch(
                algorithms=[m.HnswAlgorithmConfiguration(name="hnsw")],
                profiles=[m.VectorSearchProfile(name="default", algorithm_configuration_name="hnsw")],
            ),
        )
    )
    results = search.upload_documents(
        [{**d, "id": d["doc"], "embedding": v} for d, v in zip(docs, vectors, strict=True)]
    )
    failed = [r.key for r in results if not r.succeeded]
    if failed:
        raise RuntimeError(f"failed to index: {failed}")
    return len(docs)

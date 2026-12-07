from collections.abc import Sequence

from olist_agent.agent.nodes.schema import make_full_schema, make_retrieve_tables
from olist_agent.agent.retrieval import Embeddings, TableRetriever
from olist_agent.agent.schema import Table

KEYWORDS = ("order", "product", "seller")


class KeywordEmbedder:
    """Fake embedder: one dimension per keyword, so similarity is predictable."""

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> Embeddings:
        self.calls += 1
        vectors = [[float(text.lower().count(word)) for word in KEYWORDS] for text in texts]
        return Embeddings(vectors=vectors, tokens=10 * len(texts))


TABLES = [
    Table("fct_orders", "Order totals per order.", ()),
    Table("dim_products", "Product catalog and product category.", ()),
    Table("dim_sellers", "Seller location.", ()),
]


def test_retriever_ranks_most_similar_tables_first() -> None:
    retriever = TableRetriever(TABLES, KeywordEmbedder())

    tables, tokens = retriever.retrieve("Which product category sells best?", k=2)

    assert [t.name for t in tables][0] == "dim_products"
    assert len(tables) == 2
    assert tokens == 10


def test_table_docs_are_embedded_once() -> None:
    embedder = KeywordEmbedder()
    retriever = TableRetriever(TABLES, embedder)

    retriever.retrieve("orders?", k=1)
    retriever.retrieve("sellers?", k=1)

    assert embedder.calls == 3  # one index build + one per question
    assert retriever.index_tokens == 30


def test_retrieve_node_limits_schema_and_counts_tokens() -> None:
    node = make_retrieve_tables(TableRetriever(TABLES, KeywordEmbedder()), k=1)

    update = node({"question": "Where is each seller located?"})

    assert update["tables"] == ["dim_sellers"]
    assert "marts.dim_sellers" in update["schema_prompt"]
    assert "fct_orders" not in update["schema_prompt"]
    assert update["embedding_tokens"] == 10


def test_full_schema_node_includes_every_table() -> None:
    update = make_full_schema(TABLES)({"question": "anything"})
    assert update["tables"] == ["fct_orders", "dim_products", "dim_sellers"]

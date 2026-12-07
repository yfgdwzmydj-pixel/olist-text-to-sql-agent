"""Rank warehouse tables by semantic similarity between a question and the table docs."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from olist_agent.agent.schema import Table

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass(frozen=True)
class Embeddings:
    vectors: list[list[float]]
    tokens: int


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> Embeddings: ...


class OpenAIEmbedder:
    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL, client: OpenAI | None = None) -> None:
        self._model = model
        self._client = client or OpenAI()

    def embed(self, texts: Sequence[str]) -> Embeddings:
        response = self._client.embeddings.create(model=self._model, input=list(texts))
        return Embeddings(
            vectors=[item.embedding for item in response.data],
            tokens=response.usage.prompt_tokens,
        )


class TableRetriever:
    """Embeds every table's documentation once, then ranks tables per question."""

    def __init__(self, tables: Sequence[Table], embedder: Embedder) -> None:
        self._tables = list(tables)
        self._embedder = embedder
        index = embedder.embed([table.to_prompt() for table in self._tables])
        self._vectors = index.vectors
        self.index_tokens = index.tokens

    def retrieve(self, question: str, k: int) -> tuple[list[Table], int]:
        """Return the ``k`` most similar tables and the embedding tokens used."""
        query = self._embedder.embed([question])
        scores = [_cosine(query.vectors[0], vector) for vector in self._vectors]
        ranked = sorted(zip(scores, self._tables, strict=True), key=lambda pair: -pair[0])
        return [table for _, table in ranked[:k]], query.tokens


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0

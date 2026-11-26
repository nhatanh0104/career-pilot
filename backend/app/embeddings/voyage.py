"""Voyage AI embeddings over plain HTTP: batching, retries and dimension checks.

One endpoint is all we need, so this skips the `voyageai` SDK (numpy, its own retry logic)
and keeps the client easy to replay in tests via `httpx2.MockTransport`.
"""

import logging
import random
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Annotated, Literal, Protocol

import httpx2
from fastapi import Depends

from app.config import Settings, get_settings
from app.models import EMBEDDING_DIM

logger = logging.getLogger(__name__)

BATCH_SIZE = 64
BACKOFF_BASE_S = 0.5
BACKOFF_MAX_S = 8.0
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

InputType = Literal["document", "query"]


class EmbeddingError(Exception):
    """Embedding failed; callers degrade (unembedded chunks, keyword-only search)."""


class EmbeddingNotConfigured(EmbeddingError):
    pass


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]: ...


class VoyageEmbedder:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.voyageai.com/v1",
        timeout: float = 30.0,
        max_retries: int = 4,
        client: httpx2.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise EmbeddingNotConfigured("VOYAGE_API_KEY is not set.")
        self.model = model
        self.max_retries = max_retries
        self._sleep = sleep
        self._client = client or httpx2.Client(base_url=base_url, timeout=timeout)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def close(self) -> None:
        self._client.close()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Many queries in batched requests (fit analysis: one query per requirement)."""
        return self._embed(texts, "query")

    def _embed(self, texts: Sequence[str], input_type: InputType) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = list(texts[start : start + BATCH_SIZE])
            vectors.extend(self._embed_batch(batch, input_type))
        return vectors

    def _embed_batch(self, batch: list[str], input_type: InputType) -> list[list[float]]:
        body = self._post(
            {
                "input": batch,
                "model": self.model,
                "input_type": input_type,
                "output_dimension": EMBEDDING_DIM,
            }
        )
        try:
            # `index` is authoritative; don't rely on the response order.
            items = sorted(body["data"], key=lambda item: item["index"])
            vectors = [item["embedding"] for item in items]
        except (KeyError, TypeError) as exc:
            raise EmbeddingError("Malformed Voyage response.") from exc
        if len(vectors) != len(batch):
            raise EmbeddingError(f"Voyage returned {len(vectors)} vectors for {len(batch)} inputs.")
        if any(len(vector) != EMBEDDING_DIM for vector in vectors):
            raise EmbeddingError(f"Voyage returned vectors that aren't {EMBEDDING_DIM}-dim.")
        # Counts only: the input text is never logged.
        logger.info(
            "voyage embed input_type=%s inputs=%s tokens=%s",
            input_type,
            len(batch),
            body.get("usage", {}).get("total_tokens"),
        )
        return vectors

    def _post(self, payload: dict) -> dict:
        for attempt in range(self.max_retries + 1):
            retry_after: float | None = None
            try:
                response = self._client.post("/embeddings", json=payload, headers=self._headers)
            except (httpx2.TimeoutException, httpx2.TransportError) as exc:
                failure = f"{type(exc).__name__}"
            else:
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in RETRY_STATUSES:
                    # No response body: it can echo the input text.
                    raise EmbeddingError(f"Voyage request failed with HTTP {response.status_code}.")
                failure = f"HTTP {response.status_code}"
                retry_after = _parse_retry_after(response.headers.get("retry-after"))

            if attempt == self.max_retries:
                raise EmbeddingError(f"Voyage request failed after {attempt + 1} tries: {failure}.")
            delay = retry_after if retry_after is not None else _backoff(attempt)
            logger.warning("voyage %s, retrying in %.1fs (attempt %s)", failure, delay, attempt + 1)
            self._sleep(delay)
        raise AssertionError("unreachable")


def _backoff(attempt: int) -> float:
    return min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2**attempt) * random.uniform(0.5, 1.0)


def _parse_retry_after(value: str | None) -> float | None:
    try:
        return min(BACKOFF_MAX_S, max(0.0, float(value))) if value else None
    except ValueError:
        return None  # The HTTP-date form; fall back to backoff.


def build_embedder(settings: Settings, *, request: bool = False) -> VoyageEmbedder:
    """`request=True` uses the shorter API-request timeout and retries (see `Settings`)."""
    return VoyageEmbedder(
        api_key=settings.voyage_api_key.get_secret_value(),
        model=settings.voyage_model,
        base_url=settings.voyage_base_url,
        timeout=settings.voyage_request_timeout_s if request else settings.voyage_timeout_s,
        max_retries=settings.voyage_request_max_retries if request else settings.voyage_max_retries,
    )


def get_embedder(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[Embedder | None]:
    """FastAPI dependency: `None` without an API key, so routes can degrade instead of failing."""
    if not settings.voyage_api_key.get_secret_value():
        yield None
        return
    embedder = build_embedder(settings, request=True)
    try:
        yield embedder
    finally:
        embedder.close()

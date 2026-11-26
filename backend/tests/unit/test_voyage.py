import json
import random

import httpx2
import pytest

from app.config import Settings
from app.embeddings.voyage import (
    EmbeddingError,
    EmbeddingNotConfigured,
    VoyageEmbedder,
    build_embedder,
    get_embedder,
)
from app.models import EMBEDDING_DIM


def _voyage_response(inputs: list[str], dim: int = EMBEDDING_DIM, shuffle: bool = False) -> dict:
    """A response in Voyage's /v1/embeddings shape; vector[0] encodes the input's position."""
    data = [
        {"object": "embedding", "embedding": [float(i)] + [0.0] * (dim - 1), "index": i}
        for i in range(len(inputs))
    ]
    if shuffle:
        random.Random(0).shuffle(data)
    return {
        "object": "list",
        "data": data,
        "model": "voyage-3.5",
        "usage": {"total_tokens": 10 * len(inputs)},
    }


def _embedder(handler, max_retries: int = 2) -> tuple[VoyageEmbedder, list[float]]:
    sleeps: list[float] = []
    client = httpx2.Client(
        transport=httpx2.MockTransport(handler), base_url="https://api.voyageai.com/v1"
    )
    embedder = VoyageEmbedder(
        api_key="test-key",
        model="voyage-3.5",
        max_retries=max_retries,
        client=client,
        sleep=sleeps.append,
    )
    return embedder, sleeps


def test_batches_of_64_in_input_order() -> None:
    requests: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        requests.append(body)
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.url.path == "/v1/embeddings"
        return httpx2.Response(200, json=_voyage_response(body["input"], shuffle=True))

    embedder, _ = _embedder(handler)
    vectors = embedder.embed_documents([f"chunk {i}" for i in range(130)])

    assert [len(r["input"]) for r in requests] == [64, 64, 2]
    assert {r["input_type"] for r in requests} == {"document"}
    assert {r["output_dimension"] for r in requests} == {EMBEDDING_DIM}
    assert len(vectors) == 130
    # Each batch is reordered by `index`, even though the response was shuffled.
    assert [v[0] for v in vectors] == [float(i % 64) for i in range(130)]


def test_query_uses_query_input_type() -> None:
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        seen.append(body["input_type"])
        return httpx2.Response(200, json=_voyage_response(body["input"]))

    embedder, _ = _embedder(handler)

    assert len(embedder.embed_query("python")) == EMBEDDING_DIM
    assert seen == ["query"]

    assert len(embedder.embed_queries(["python", "sql"])) == 2
    assert seen == ["query", "query"]


def test_retries_429_using_retry_after() -> None:
    responses = iter(
        [
            httpx2.Response(429, headers={"retry-after": "2"}),
            httpx2.Response(503),
            None,
        ]
    )

    def handler(request: httpx2.Request) -> httpx2.Response:
        response = next(responses)
        return response or httpx2.Response(
            200, json=_voyage_response(json.loads(request.content)["input"])
        )

    embedder, sleeps = _embedder(handler)

    assert len(embedder.embed_documents(["a"])) == 1
    assert sleeps[0] == 2.0
    assert len(sleeps) == 2


def test_retries_timeouts() -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx2.ReadTimeout("slow", request=request)
        return httpx2.Response(200, json=_voyage_response(["a"]))

    embedder, sleeps = _embedder(handler)

    assert len(embedder.embed_documents(["a"])) == 1
    assert len(sleeps) == 1


def test_gives_up_after_max_retries() -> None:
    embedder, sleeps = _embedder(lambda request: httpx2.Response(500), max_retries=2)

    with pytest.raises(EmbeddingError, match="after 3 tries"):
        embedder.embed_documents(["a"])
    assert len(sleeps) == 2


def test_client_errors_fail_immediately_without_echoing_the_body() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(400, json={"detail": "bad input: <résumé text>"})

    embedder, sleeps = _embedder(handler)

    with pytest.raises(EmbeddingError) as excinfo:
        embedder.embed_documents(["a"])
    assert "HTTP 400" in str(excinfo.value)
    assert "résumé" not in str(excinfo.value)
    assert sleeps == []


def test_wrong_dimension_is_an_error() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json=_voyage_response(["a"], dim=512))

    embedder, _ = _embedder(handler)

    with pytest.raises(EmbeddingError, match="1024"):
        embedder.embed_documents(["a"])


def test_missing_key() -> None:
    with pytest.raises(EmbeddingNotConfigured):
        VoyageEmbedder(api_key="", model="voyage-3.5")
    # The dependency degrades to None instead, so uploads and hybrid search keep working.
    assert list(get_embedder(Settings(_env_file=None))) == [None]


def test_api_requests_use_shorter_limits() -> None:
    """API requests degrade after ~30 s; scripts and evals keep the patient defaults."""
    settings = Settings(_env_file=None, voyage_api_key="test-key")
    (api,) = list(get_embedder(settings))
    assert isinstance(api, VoyageEmbedder)
    assert api.max_retries == settings.voyage_request_max_retries == 2
    assert api._client.timeout.read == settings.voyage_request_timeout_s == 10.0

    script = build_embedder(settings)
    assert script.max_retries == settings.voyage_max_retries == 4
    assert script._client.timeout.read == settings.voyage_timeout_s == 30.0
    script.close()

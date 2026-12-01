import json

import httpx
import pytest

from config import Config
from providers import get_provider


@pytest.fixture
def local_transport(monkeypatch):
    """Record the request and verify the transport ignores proxies and redirects."""
    client = httpx.Client

    def install(handler):
        def make_client(**kwargs):
            assert kwargs["trust_env"] is False
            assert kwargs["follow_redirects"] is False
            return client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setenv("HTTP_PROXY", "http://example.invalid:8000")
        monkeypatch.setattr("providers.llama_server.httpx.Client", make_client)

    return install


def test_local_completion_uses_effective_port(local_transport, monkeypatch):
    monkeypatch.setattr("providers.llama_server.resolve_llama_port", lambda port: port + 1)

    def handle(request):
        assert str(request.url) == "http://127.0.0.1:8081/v1/chat/completions"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        assert body["grammar"] == "root ::= ..."
        assert body["messages"] == [{"role": "user", "content": "договор"}]
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    local_transport(handle)
    provider = get_provider(Config())
    try:
        assert provider.complete(
            [{"role": "user", "content": "договор"}], grammar="root ::= ...",
        ) == "{}"
    finally:
        provider.close()


def test_local_model_never_follows_remote_redirect(local_transport):
    urls = []

    def handle(request):
        urls.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://example.invalid/completions"})

    local_transport(handle)
    provider = get_provider(Config())
    try:
        with pytest.raises(httpx.HTTPStatusError):
            provider.complete([{"role": "user", "content": "договор"}])
        assert urls == ["http://127.0.0.1:8080/v1/chat/completions"]
    finally:
        provider.close()


def test_logprobs_request_includes_source_excerpt(local_transport):
    def handle(request):
        body = json.loads(request.content)
        assert body["logprobs"] is True
        assert "Уникальный фрагмент договора" in body["messages"][1]["content"]
        return httpx.Response(200, json={"choices": [{"logprobs": {"content": [
            {"logprob": -1.0}, {"logprob": -3.0},
        ]}}]})

    local_transport(handle)
    provider = get_provider(Config())
    try:
        assert provider.get_logprobs("Уникальный фрагмент договора", ["amount"]) == {
            "_min": -3.0, "_mean": -2.0,
        }
    finally:
        provider.close()

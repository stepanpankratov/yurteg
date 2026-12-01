"""Проверки подключения локальной модели и постобработки результата."""
import json
from unittest.mock import MagicMock

import pytest

from config import Config
from modules.ai_extractor import extract_metadata
from modules.models import ContractMetadata


@pytest.fixture
def provider():
    client = MagicMock()
    client.name = "llama-server"
    client.complete.return_value = json.dumps({
        "contract_type": "Договор аренды",
        "counterparty": "ООО Тест",
        "subject": "Аренда офиса",
        "parties": [],
        "special_conditions": [],
    })
    client.get_logprobs.return_value = {"_mean": -2, "_min": -3}
    return client


def test_provider_is_required():
    with pytest.raises(ValueError, match="provider обязателен"):
        extract_metadata("Текст договора", Config())


def test_local_provider_receives_document_and_grammar(provider):
    source_text = "Договор аренды офиса"
    result = extract_metadata(source_text, Config(), provider=provider)

    messages = provider.complete.call_args.args[0]
    assert source_text in messages[1]["content"]
    assert provider.complete.call_args.kwargs["grammar"].startswith("# GBNF")
    assert isinstance(result, ContractMetadata)


def test_sanitized_metadata_replaces_model_response(provider, monkeypatch):
    def sanitize(raw, *, source_text):
        assert isinstance(raw, dict)
        assert source_text == "Договор аренды офиса"
        return {**raw, "contract_type": "САНИТИЗИРОВАНО"}

    monkeypatch.setattr("modules.ai_extractor.sanitize_metadata", sanitize)
    result = extract_metadata("Договор аренды офиса", Config(), provider=provider)
    assert result.contract_type == "САНИТИЗИРОВАНО"


def test_failed_local_request_retries_only_the_local_provider(provider, monkeypatch):
    monkeypatch.setattr("modules.ai_extractor.time.sleep", lambda _: None)
    provider.complete.side_effect = RuntimeError("local model unavailable")

    with pytest.raises(RuntimeError, match="Локальная модель"):
        extract_metadata("Текст договора", Config(ai_max_retries=2), provider=provider)

    assert provider.complete.call_count == 2
    provider.get_logprobs.assert_not_called()


def test_logprobs_gets_actual_document_text(provider):
    result = extract_metadata("Текст договора", Config(), provider=provider)
    provider.get_logprobs.assert_called_once_with(
        "Текст договора", ["contract_type", "counterparty", "amount"],
    )
    assert result.confidence == 0.5

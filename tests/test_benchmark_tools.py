import httpx

from config import Config
from providers.llama_server import LlamaServerProvider
from scripts.benchmark_import import _measure_stages
from scripts.benchmark_profiles import extract_known_fields


def test_rules_require_unambiguous_named_parties_and_price():
    text = """Договор поставки № 18-А
Стороны: ООО «Склад» (покупатель) и ООО «Вектор» (поставщик).
Экземпляр для нашей организации ООО «Склад».
Срок действия заканчивается 05.02.2027.
Итого по договору: 38 400 руб.
Штраф за утерю пропуска — 900 руб.
"""
    metadata = extract_known_fields(text, Config())
    assert metadata is not None
    assert metadata.counterparty == "ООО «Вектор»"
    assert metadata.date_end == "2027-02-05"
    assert metadata.amount == "38 400 руб."
    assert extract_known_fields(text + "Общая цена: 80 000 руб.", Config()) is None
    assert extract_known_fields(text.replace("нашей организации", "партнёра"), Config()) is None


def test_benchmark_reads_server_timings_and_token_counts(monkeypatch):
    def init_local_client(provider, config):
        provider._client = httpx.Client(
            base_url="http://127.0.0.1:8080/v1/",
            transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={
                "choices": [{"message": {"content": "{}"}}],
                "timings": {"prompt_ms": 10, "predicted_ms": 20},
                "usage": {"prompt_tokens": 30},
            })),
        )

    monkeypatch.setattr(LlamaServerProvider, "__init__", init_local_client)
    with _measure_stages("full") as stages:
        provider = LlamaServerProvider(Config())
        try:
            assert provider.complete([]) == "{}"
        finally:
            provider.close()

    assert stages["llama_http_responses"] == 1
    assert stages["llama_prompt_seconds"] == 0.01
    assert stages["llama_generation_seconds"] == 0.02
    assert stages["llama_prompt_tokens"] == 30


def test_benchmark_excludes_server_timings_across_system_sleep(monkeypatch):
    llama_times = iter([1.0, 3601.1])
    monkeypatch.setattr("scripts.benchmark_import._llama_clock", lambda: next(llama_times))

    def init_local_client(provider, config):
        provider._client = httpx.Client(
            base_url="http://127.0.0.1:8080/v1/",
            transport=httpx.MockTransport(lambda _request: httpx.Response(200, json={
                "choices": [{"message": {"content": "{}"}}],
                "timings": {"prompt_ms": 10, "predicted_ms": 3600000},
            })),
        )

    monkeypatch.setattr(LlamaServerProvider, "__init__", init_local_client)
    with _measure_stages("full") as stages:
        provider = LlamaServerProvider(Config())
        try:
            assert provider.complete([]) == "{}"
        finally:
            provider.close()

    assert stages["llama_http_responses"] == stages["llama_interrupted_responses"] == 1
    assert stages["llama_timing_responses"] == stages["llama_generation_seconds"] == 0

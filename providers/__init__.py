"""Создание клиента локальной модели."""

from config import Config
from providers.llama_server import LlamaServerProvider


def get_provider(config: Config) -> LlamaServerProvider:
    return LlamaServerProvider(config)

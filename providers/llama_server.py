"""Клиент локального llama-server."""
import logging

import httpx

from config import Config
from providers.base import LLMProvider
from services.llama_server import resolve_llama_port

logger = logging.getLogger(__name__)


class LlamaServerProvider(LLMProvider):
    name = "llama-server"

    def __init__(self, config: Config) -> None:
        port = resolve_llama_port(config.llama_server_port)
        self._client = httpx.Client(
            base_url=f"http://127.0.0.1:{port}/v1/",
            timeout=120.0,
            trust_env=False,
            follow_redirects=False,
        )

    def _request_choice(self, request: dict) -> dict:
        response = self._client.post("chat/completions", json=request)
        response.raise_for_status()
        choices = response.json().get("choices")
        if not choices:
            raise RuntimeError("llama-server вернул пустой choices")
        return choices[0]

    def complete(self, messages: list[dict], **kwargs) -> str:
        request = {
            "model": "local",
            "temperature": kwargs.get("temperature", 0.05),
            "max_tokens": kwargs.get("max_tokens", 1024),
            "messages": messages,
        }
        if grammar := kwargs.get("grammar"):
            request["grammar"] = grammar

        choice = self._request_choice(request)
        content = choice.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("llama-server вернул пустой ответ")
        return content

    def get_logprobs(self, source_text: str, fields_to_check: list[str]) -> dict[str, float]:
        fields = ", ".join(fields_to_check)
        request = {
            "model": "local",
            "temperature": 0.0,
            "max_tokens": 100,
            "messages": [
                {"role": "system", "content": "Извлеки данные из юридического документа."},
                {
                    "role": "user",
                    "content": (
                        f"Верни только JSON с полями {fields}.\n\n"
                        f"Текст документа:\n{source_text[:2000]}"
                    ),
                },
            ],
            "logprobs": True,
            "top_logprobs": 1,
        }
        try:
            choice = self._request_choice(request)
            tokens = (choice.get("logprobs") or {}).get("content") or []
            logprobs = [
                token["logprob"]
                for token in tokens
                if isinstance(token.get("logprob"), (int, float))
            ]
        except (httpx.HTTPError, RuntimeError, TypeError, ValueError, AttributeError) as exc:
            logger.warning("Не удалось получить logprobs локальной модели: %s", exc)
            return {}

        if not logprobs:
            return {}
        return {"_min": min(logprobs), "_mean": sum(logprobs) / len(logprobs)}

    def close(self) -> None:
        self._client.close()

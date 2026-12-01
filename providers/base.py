"""Интерфейс клиента локальной модели."""
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Контракт извлечения метаданных из ответа модели."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Идентификатор провайдера для логирования."""
        ...

    @abstractmethod
    def complete(self, messages: list[dict], **kwargs) -> str:
        """Отправляет запрос к LLM, возвращает текстовый ответ.

        Args:
            messages: список сообщений в формате OpenAI [{role, content}, ...]
            **kwargs: провайдер-специфичные параметры

        Returns:
            Строка с ответом модели.

        Raises:
            RuntimeError: при неустранимой ошибке провайдера.
        """
        ...

    def get_logprobs(
        self,
        source_text: str,
        fields_to_check: list[str],
    ) -> dict[str, float]:
        """Возвращает logprobs для оценки уверенности. По умолчанию — пустой dict."""
        return {}

    @abstractmethod
    def close(self) -> None:
        """Закрывает HTTP-соединения провайдера."""
        ...

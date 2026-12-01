"""Централизованная конфигурация приложения."""
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

APP_VERSION = "1.0.0"


def is_demo_mode() -> bool:
    """True, если приложение запущено в локальном режиме демонстрации.

    Включается переменной окружения DEMO_MODE=1. Десктоп-сборка её не задаёт,
    поэтому ведёт себя как раньше. Демо-режим: авто-засев тестовых данных на
    старте + отключение AI-действий (загрузка папки, шаблон, версии).
    """
    return os.environ.get("DEMO_MODE", "").lower() in ("1", "true")


@dataclass
class Config:
    """Все настройки приложения в одном месте."""

    # Поддерживаемые форматы
    supported_extensions: tuple[str, ...] = (".pdf", ".docx")
    max_file_size_mb: int = 50

    # Локальная LLM (llama-server)
    ai_max_retries: int = 2
    llama_server_port: int = 8080
    llama_model_filename: str = "yurteg-v3-Q4_K_M.gguf"
    max_workers: int = 5  # потоков для параллельных AI-запросов
    warning_days_threshold: int = 30  # порог предупреждения о сроках (дней)

    # Валидация
    confidence_high: float = 0.8
    confidence_low: float = 0.5
    validation_mode: Literal["off", "selective", "full"] = "off"

    # Справочник типов документов (подсказки для AI, не ограничения)
    document_types_hints: list[str] = field(default_factory=lambda: [
        # Договоры
        "Договор оказания услуг",
        "Договор купли-продажи",
        "Договор поставки",
        "Договор аренды",
        "Договор подряда",
        "Договор займа",
        "Договор лизинга",
        "Договор комиссии",
        "Договор хранения",
        "Договор цессии",
        "Договор безвозмездного пользования",
        "Договор страхования",
        "Договор транспортной экспедиции",
        "Договор коммерческой концессии",
        "Агентский договор",
        "Лицензионный договор",
        "Договор мены",
        "Договор найма жилого помещения",
        "Договор субаренды",
        "Субагентский договор",
        "Договор простого товарищества",
        "Договор о совместной деятельности",
        "Договор дарения",
        "Договор поручения",
        "Договор банковского вклада",
        "Договор банковского счета",
        "Брачный договор",
        "Договор вестинга",
        "Эскроу-договор",
        "Договор контрактации",
        "Договор долевого участия в строительстве",
        "Договор перевозки",
        "Договор поручительства",
        "Договор перевода долга",
        "Кредитный договор",
        "Договор факторинга",
        "Трудовой договор",
        # Дополнительные соглашения
        "Дополнительное соглашение",
        "Рамочный договор",
        "Соглашение о расторжении",
        # Финансовые / бухгалтерские
        "Счёт на оплату",
        "Счёт-фактура",
        "УПД",
        "Акт выполненных работ",
        "Акт сверки",
        "Акт приема-передачи",
        "Товарная накладная",
        # Корпоративные
        "Протокол общего собрания",
        "Решение единственного участника",
        "Устав",
        "Корпоративный договор",
        "Соглашение о предоставлении опциона",
        "Передаточный акт",
        # Персональные данные
        "Согласие на обработку ПД",
        "Согласие на обработку биометрических ПД",
        "Политика обработки ПД",
        "Политика конфиденциальности",
        "Положение об обработке ПД",
        "Уведомление об обработке ПД",
        "Уведомление об уничтожении ПД",
        "Приказ о назначении ответственного за ПД",
        # Трудовые
        "Приказ",
        "Должностная инструкция",
        "Уведомление о расторжении трудового договора",
        # Судебные
        "Исковое заявление",
        "Претензия",
        "Протокол разногласий",
        "Апелляционная жалоба",
        "Кассационная жалоба",
        "Мировое соглашение",
        "Отзыв на исковое заявление",
        # Прочие
        "Доверенность",
        "Банковская гарантия",
        "Коммерческое предложение",
        "Соглашение о конфиденциальности",
        "Оферта на оказание услуг",
        "Пользовательское соглашение",
        "Правила акции",
        "Гарантийное письмо",
        "Карточка контрагента",
        "Расписка",
        "Положение",
    ])

    # Имя выходной папки
    output_folder_name: str = "ЮрТэг_Результат"

    def __post_init__(self) -> None:
        if type(self.llama_server_port) is not int or not (0 < self.llama_server_port <= 65535):
            logger.warning("Неверный порт %r, использую 8080", self.llama_server_port)
            self.llama_server_port = 8080

        if self.validation_mode not in {"off", "selective", "full"}:
            logger.warning("Неверный validation_mode %r, использую off", self.validation_mode)
            self.validation_mode = "off"

        if self.max_workers < 1:
            logger.warning("max_workers < 1, использую 1")
            self.max_workers = 1

        if not (0 <= self.confidence_low < self.confidence_high <= 1):
            raise ValueError(
                "Ожидается 0 <= confidence_low < confidence_high <= 1"
            )

    @property
    def active_model(self) -> str:
        """Возвращает имя файла локальной модели."""
        return self.llama_model_filename


# ---------------------------------------------------------------------------
# Settings persistence — централизованное хранение настроек
# ---------------------------------------------------------------------------

_SETTINGS_DIR = Path.home() / ".yurteg"
_SETTINGS_FILE = (_SETTINGS_DIR / "demo" if is_demo_mode() else _SETTINGS_DIR) / "settings.json"
_settings_lock = threading.Lock()
_CONFIG_SETTING_KEYS = {
    "llama_server_port",
    "max_workers",
    "warning_days_threshold",
    "confidence_high",
    "confidence_low",
    "validation_mode",
}


def load_settings() -> dict:
    """Загружает персистентные настройки из ~/.yurteg/settings.json."""
    try:
        if _SETTINGS_FILE.exists():
            settings = json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(settings, dict):
                return settings
            logger.warning("Ожидался объект в settings.json — используются дефолты")
    except json.JSONDecodeError as e:
        logger.warning("settings.json повреждён: %s — используются дефолты", e)
    except OSError as e:
        logger.warning("Не удалось прочитать settings.json: %s — используются дефолты", e)
    return {}


def save_setting(key: str, value) -> None:
    """Сохраняет один ключ в ~/.yurteg/settings.json (merge, thread-safe)."""
    with _settings_lock:
        s = load_settings()
        s[key] = value
        _SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SETTINGS_FILE.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            os.chmod(_SETTINGS_FILE, 0o600)
        except OSError:
            pass  # Windows не поддерживает POSIX chmod


def load_runtime_config(**overrides: Any) -> Config:
    """Собирает Config из дефолтов, settings.json и явных overrides."""
    settings = load_settings()
    config_kwargs = {
        key: settings[key]
        for key in _CONFIG_SETTING_KEYS
        if key in settings
    }
    high = config_kwargs.get("confidence_high", Config.confidence_high)
    low = config_kwargs.get("confidence_low", Config.confidence_low)
    if type(low) not in (int, float) or type(high) not in (int, float) or not (0 <= low < high <= 1):
        logger.warning("Неверные пороги уверенности в settings.json — используются дефолты")
        config_kwargs.pop("confidence_low", None)
        config_kwargs.pop("confidence_high", None)
    config_kwargs.update(overrides)
    return Config(**config_kwargs)

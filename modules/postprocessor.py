"""Post-processing ответов локальной модели (llama-server).

Каждое поле ContractMetadata имеет свой профиль допустимых символов.
Санитайзер применяется после получения JSON-ответа от llama-server,
до передачи данных в валидатор и БД.
"""
import re
import logging
from datetime import date
from decimal import Decimal
from difflib import get_close_matches
from pathlib import Path

from config import Config as _Config
from runtime_paths import get_resource_path
from typing import Any, Optional

logger = logging.getLogger(__name__)

# ── Справочник типов для fuzzy-match ─────────────────────────────────────────
_KNOWN_TYPES_LIST: list[str] = _Config().document_types_hints
_KNOWN_TYPES_SET: set[str] = set(_KNOWN_TYPES_LIST)

# ── Профили полей ─────────────────────────────────────────────────────────────

FIELD_PROFILES: dict[str, str] = {
    # Только кириллица + пробелы + пунктуация (латиница удаляется)
    "contract_type":        "cyrillic_only",
    "special_conditions":   "cyrillic_only",
    # Кириллица + латиница + цифры + пробелы + пунктуация
    "counterparty":         "cyrillic_latin",
    "parties":              "cyrillic_latin",
    "subject":              "cyrillic_latin",
    "amount":               "cyrillic_latin",
    # Строго из допустимого набора значений
    "payment_frequency":    "enum",
    "payment_direction":    "enum",
    # Формат YYYY-MM-DD или None
    "date_signed":          "date",
    "date_start":           "date",
    "date_end":             "date",
    # Числовое значение
    "confidence":           "number",
    "payment_amount":       "number",
    # Булево значение
    "is_template":          "boolean",
}

ENUM_VALUES: dict[str, set[str]] = {
    "payment_frequency": {"monthly", "quarterly", "yearly", "once"},
    "payment_direction": {"income", "expense"},
}

# ── Регулярные выражения для профилей ────────────────────────────────────────

# Только кириллица + цифры + пробелы + базовая пунктуация (без латиницы)
_RE_CYRILLIC_ONLY = re.compile(
    r"[^\u0400-\u04FF\u0451\u0401\s\d.,;:!?()«»\"\u2014\u2013\-/№%₽]"
)

# Кириллица + латиница + цифры + пробелы + расширенная пунктуация
_RE_CYRILLIC_LATIN = re.compile(
    r"[^\u0400-\u04FF\u0451\u0401a-zA-Z\s\d.,;:!?()«»\"\u2014\u2013\-/№%₽€$£&@]"
)

# Дата YYYY-MM-DD
_RE_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Пустые/нулевые строки
_NULL_STRINGS = frozenset({"none", "null", "", "н/д", "н.д.", "отсутствует", "нет данных"})

# Аббревиатуры, которые НЕ удаляются из cyrillic_only полей
# Источник: CONTEXT.md Phase 29 — юридически важные сокращения
ABBREVIATION_WHITELIST: tuple[str, ...] = (
    "NDA", "SLA", "GPS",
    "ИНН", "МРОТ", "НДС", "ООО", "ИП", "ЗАО", "ОАО",
)
_KNOWN_ABBREVIATION = re.compile(r"\b(?:" + "|".join(ABBREVIATION_WHITELIST) + r")\b")

_CURRENCY_ALIASES = {
    "руб": "RUB",
    "руб.": "RUB",
    "рубль": "RUB",
    "рубля": "RUB",
    "рублей": "RUB",
    "₽": "RUB",
    "rur": "RUB",
    "€": "EUR",
    "евро": "EUR",
    "$": "USD",
    "доллар": "USD",
    "доллара": "USD",
    "долларов": "USD",
    "£": "GBP",
}
_CURRENCY_TERMS = sorted(
    (*_CURRENCY_ALIASES, "RUB", "EUR", "USD", "GBP", "CHF", "KZT", "BYN", "CNY", "JPY", "AED"),
    key=len,
    reverse=True,
)
_CURRENCY_PATTERN = "(?:" + "|".join(map(re.escape, _CURRENCY_TERMS)) + ")"
_MONEY_NUMBER = r"-?(?:[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+|[0-9]+)(?:[.,][0-9]{1,2})?"
_MONEY_FRAGMENT = re.compile(
    rf"(?<![\w.,])(?P<number>{_MONEY_NUMBER})(?:\s*\([^()\n]{{1,120}}\))?\s*"
    rf"(?P<currency>{_CURRENCY_PATTERN})(?![^\W\d_])"
    rf"|(?<!\w)(?P<prefix>{_CURRENCY_PATTERN})\s*(?P<value>{_MONEY_NUMBER})(?![\d.,])",
    re.IGNORECASE,
)


def _money_values(text: str) -> set[tuple[Decimal, str]]:
    values = set()
    for match in _MONEY_FRAGMENT.finditer(text):
        number = match.group("number") or match.group("value")
        currency = (match.group("currency") or match.group("prefix")).lower()
        normalized = Decimal("".join(number.split()).replace(",", "."))
        values.add((normalized, _CURRENCY_ALIASES.get(currency, currency.upper())))
    return values


def _protect_abbreviations(value: str) -> tuple[str, dict[str, str]]:
    """Заменяет аббревиатуры из whitelist на placeholder-ы перед regex.

    Placeholder использует только символы из _RE_CYRILLIC_ONLY allowlist
    (цифры + «»), чтобы пережить фильтрацию без искажений.

    Returns:
        (protected_value, {placeholder: original_abbr})
    """
    placeholders: dict[str, str] = {}
    for i, abbr in enumerate(ABBREVIATION_WHITELIST):
        pattern = re.compile(r"(?<![A-Za-zА-Яа-яЁё])" + re.escape(abbr) + r"(?![A-Za-zА-Яа-яЁё])")
        placeholder = f"«{i}»"
        if pattern.search(value):
            value = pattern.sub(placeholder, value)
            placeholders[placeholder] = abbr
    return value, placeholders


def _restore_abbreviations(value: str, placeholders: dict[str, str]) -> str:
    """Восстанавливает аббревиатуры из placeholder-ов."""
    for placeholder, abbr in placeholders.items():
        value = value.replace(placeholder, abbr)
    return value


# ── Санитайзер ────────────────────────────────────────────────────────────────

def _to_none_if_empty(value: Any) -> Any:
    """Приводит строковые «null»-эквиваленты к Python None."""
    if isinstance(value, str) and value.strip().lower() in _NULL_STRINGS:
        return None
    return value


def _sanitize_string(value: str, profile: str, field: str) -> Optional[str]:
    """Применяет профиль очистки к строке."""
    value = value.strip()
    if not value:
        return None

    if profile == "cyrillic_only":
        # Защищаем аббревиатуры из whitelist перед regex
        protected, placeholders = _protect_abbreviations(value)
        cleaned = _RE_CYRILLIC_ONLY.sub("", protected).strip()
        # Восстанавливаем аббревиатуры
        if placeholders:
            cleaned = _restore_abbreviations(cleaned, placeholders)
            # Убираем двойные пробелы после удаления не-whitelist латиницы
            cleaned = re.sub(r" {2,}", " ", cleaned).strip()
        return cleaned if cleaned else None

    if profile == "cyrillic_latin":
        cleaned = _RE_CYRILLIC_LATIN.sub("", value).strip()
        return cleaned if cleaned else None

    if profile == "enum":
        allowed = ENUM_VALUES.get(field, set())
        return value if value in allowed else None

    if profile == "date":
        if not _RE_DATE.fullmatch(value):
            return None
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            logger.debug("Невалидная дата в поле %s: %r", field, value)
            return None

    # Для остальных профилей (number, boolean) — обработка отдельно
    return value


def _sanitize_value(value: Any, profile: str, field: str) -> Any:
    """Применяет профиль к значению любого типа."""
    # Нормализация null-значений
    value = _to_none_if_empty(value)
    if value is None:
        return None

    if profile == "number":
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            try:
                return float(value.strip().replace(",", ".").replace(" ", ""))
            except (ValueError, AttributeError):
                logger.debug("Не удалось преобразовать в число поле %s: %r", field, value)
                return None
        return None

    if profile == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "да", "yes")
        return bool(value)

    if isinstance(value, str):
        return _sanitize_string(value, profile, field)

    # Для list-полей — обработка элементов
    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, str):
                cleaned = _sanitize_string(item, profile, field)
                if cleaned is not None:
                    result.append(cleaned)
            elif item is not None:
                result.append(item)
        return result

    return value


def sanitize_metadata(raw: dict, source_text: str = "") -> dict:
    """Очищает сырой dict ответа локальной модели по профилям полей.

    - Нормализует строки "None", "null", "" → None
    - Для list-полей (parties, special_conditions) — профиль применяется к каждому элементу
    - Строки очищаются по профилю допустимых символов
    - Невалидные enum-значения → None
    - Невалидные даты → None
    - Числовые строки → float
    - Булевы строки → bool
    - Anti-hallucination: amount обнуляется если не найден в тексте

    Args:
        raw: Сырой dict из JSON-ответа модели.
        source_text: Исходный текст документа для верификации.

    Returns:
        Очищенный dict, готовый для передачи в ContractMetadata.
    """
    result: dict = {}

    # Обрабатываем все известные поля по профилям
    for field, profile in FIELD_PROFILES.items():
        if field not in raw:
            continue
        value = raw[field]
        result[field] = _sanitize_value(value, profile, field)

    # Копируем поля без профиля (если вдруг есть) без изменений
    for field, value in raw.items():
        if field not in FIELD_PROFILES:
            result[field] = _to_none_if_empty(value)

    # Fuzzy-match contract_type к справочнику
    ct = result.get("contract_type")
    if isinstance(ct, str) and ct not in _KNOWN_TYPES_SET and not _KNOWN_ABBREVIATION.search(ct):
        matches = get_close_matches(ct, _KNOWN_TYPES_LIST, n=1, cutoff=0.90)
        if matches:
            logger.info("Fuzzy-match contract_type: %r → %r", ct, matches[0])
            result["contract_type"] = matches[0]

    # Нормализация ИП в counterparty и parties
    _IP_PREFIX = re.compile(
        r"^[Ии]ндивидуальный\s+[Пп]редприниматель\s+",
    )
    cp = result.get("counterparty")
    if cp and _IP_PREFIX.match(cp):
        result["counterparty"] = _IP_PREFIX.sub("ИП ", cp)
    parties = result.get("parties")
    if isinstance(parties, list):
        result["parties"] = [
            _IP_PREFIX.sub("ИП ", p) if isinstance(p, str) and _IP_PREFIX.match(p) else p
            for p in parties
        ]

    amt = result.get("amount")
    if source_text and isinstance(amt, str):
        expected = _money_values(amt)
        if len(expected) != 1 or not expected <= _money_values(source_text):
            logger.info("Сумма и валюта не подтверждены текстом")
            result["amount"] = None

    # Гарантируем что list-поля — всегда list, не None
    for list_field in ("parties", "special_conditions"):
        if list_field in result and result[list_field] is None:
            result[list_field] = []

    return result


def get_grammar_path() -> Path:
    """Возвращает абсолютный путь к файлу GBNF грамматики.

    Returns:
        Path к data/contract.gbnf относительно корня проекта.
    """
    return get_resource_path("data", "contract.gbnf")

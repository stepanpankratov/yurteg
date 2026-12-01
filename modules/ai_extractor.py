"""Извлечение метаданных юридических документов локальной моделью."""
import json
import logging
import math
import re
import time
from contextlib import closing
from dataclasses import asdict
from datetime import date, datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Optional

from dateutil import parser as dateutil_parser
from dateutil.parser import ParserError

from config import Config
from modules.models import ContractMetadata
from modules.postprocessor import _money_values, sanitize_metadata
from runtime_paths import get_resource_path

if TYPE_CHECKING:
    from providers.base import LLMProvider

logger = logging.getLogger(__name__)


# --- Logprobs / Confidence ---

_KEY_FIELDS = ("contract_type", "counterparty", "amount")


def _load_grammar() -> str:
    """Загружает GBNF грамматику из data/contract.gbnf. Raises FileNotFoundError."""
    grammar_path = get_resource_path("data", "contract.gbnf")
    if not grammar_path.exists():
        raise FileNotFoundError(f"GBNF грамматика не найдена: {grammar_path}")
    return grammar_path.read_text(encoding="utf-8")


def _validate_subject(metadata: ContractMetadata, source_text: str) -> None:
    """Anti-hallucination: обнулить subject если он не из текста документа.

    Проверяет, что хотя бы 30% значимых слов subject встречаются в тексте.
    Если нет — модель выдумала subject, ставим None.
    """
    subject = metadata.subject
    if not subject or not source_text:
        return
    # Значимые слова (>3 символов) из subject
    words = [w.lower().strip(".,;:!?«»\"'()") for w in subject.split() if len(w) > 3]
    if not words:
        return
    source_lower = source_text.lower()
    matches = sum(1 for w in words if w in source_lower)
    ratio = matches / len(words)
    if ratio < 0.3:
        logger.info("Subject отклонён (%.0f%% совпадение): %s", ratio * 100, subject[:80])
        metadata.subject = None


def _has_suspicious_nulls(metadata: ContractMetadata) -> bool:
    """True если хотя бы одно ключевое поле пустое — требуется logprobs-проверка."""
    return any(
        getattr(metadata, field) is None
        for field in _KEY_FIELDS
    )


def _compute_confidence_from_logprobs(
    provider: "LLMProvider",
    source_text: str,
) -> float:
    """Вычисляет confidence через logprobs второго запроса.

    Returns:
        float 0.0..1.0 — нормализованный confidence из logprobs.
        0.0 если get_logprobs недоступен у провайдера или запрос не удался.
    """
    if not hasattr(provider, "get_logprobs"):
        return 0.0

    try:
        lp = provider.get_logprobs(source_text, list(_KEY_FIELDS))
    except Exception as exc:
        logger.warning("logprobs запрос не удался: %s", exc)
        return 0.0

    if not isinstance(lp, dict) or not lp:
        return 0.0

    mean_lp = lp.get("_mean", 0.0)
    min_lp = lp.get("_min", 0.0)

    # Защита от нечисловых значений (напр. при моках в тестах)
    if not isinstance(mean_lp, (int, float)) or not isinstance(min_lp, (int, float)):
        return 0.0

    # Линейная нормализация: диапазон [-4, 0] → [0.0, 1.0]
    # -2.0 (порог) → 0.5; 0.0 → 1.0; -4.0 и ниже → 0.0
    normalized = max(0.0, min(1.0, (mean_lp + 4.0) / 4.0))

    logger.debug(
        "logprobs confidence: min=%.3f mean=%.3f → confidence=%.3f",
        min_lp, mean_lp, normalized,
    )
    return normalized

# --- Промпты ---

SYSTEM_PROMPT = """Ты — опытный юрист-аналитик. Извлеки структурированные метаданные из юридического документа.

ПРАВИЛА:
1. Отвечай СТРОГО чистым JSON. Без текста до/после, без обёрток ```json```.
2. Отсутствующую информацию ставь null (не пустую строку "").
3. Списки всегда массивы: parties=[], special_conditions=[]. Никогда не null и не строка.
4. Сумму пиши с пробелами-разделителями и валютой: "1 500 000 руб.", "25 000 EUR".
5. Даты строго YYYY-MM-DD.
6. Шаблон с пустыми полями: is_template=true, counterparty=null, parties=[].
7. ФИО пиши в именительном падеже. Названия организаций сохраняй как в тексте.
8. contract_type: одинаковые документы ВСЕГДА называй одинаково. Правила именования:
    - Договоры: "Договор {чего}" — "Договор поставки", "Договор аренды", "Договор подряда", "Договор оказания услуг"
    - Соглашения: "Соглашение о {чём}" — "Соглашение о конфиденциальности", "Соглашение о расторжении"
    - ПД (различай!): "Политика обработки ПД", "Положение об обработке ПД", "Согласие на обработку ПД", "Приказ о назначении ответственного за ПД" — это РАЗНЫЕ документы
    - Корпоративные: "Решение единственного участника", "Протокол общего собрания", "Устав"
    - Кадровые/приказы: "Приказ о {чём}" — "Приказ о приёме на работу"
    - Акты: "Акт {чего}" — "Акт выполненных работ", "Акт сверки"
    СТРОГО используй тип из предложенного списка. Новый тип — только если ни один не подходит.
9. КОНТРАГЕНТ (counterparty) — это ДРУГАЯ сторона договора, а не наша. В parties перечисляй ВСЕ стороны.
10. Формат ИП: ВСЕГДА пиши "ИП Фамилия Имя Отчество". НЕ "Индивидуальный предприниматель Фамилия...", НЕ "индивидуальный предприниматель", НЕ "И.П.". Примеры: "ИП Фокина Дарья Владимировна", "ИП Кучма Андрей Владимирович"."""

USER_PROMPT_TEMPLATE = """Извлеки метаданные из текста юридического документа.

Известные типы документов (используй подходящий из списка или определи свой):
{document_types}

Верни JSON с полями:
- contract_type (string): тип документа. Примеры: "Договор поставки", "Счёт на оплату", "Акт выполненных работ", "Коммерческое предложение"
- counterparty (string): основной контрагент (организация или ФИО)
- subject (string): предмет документа — ТОЛЬКО из текста, не выдумывай. Цитируй или кратко перефразируй
- date_signed (string|null): дата подписания, YYYY-MM-DD
- date_start (string|null): дата начала действия, YYYY-MM-DD
- date_end (string|null): дата окончания, YYYY-MM-DD
- amount (string|null): общая фиксированная сумма договора с валютой (пример: "1 500 000 руб."). Если сумма указана в процентах или не зафиксирована — null
- special_conditions (array of strings): особые условия (штрафы, неустойки, гарантии). Пустой массив [] если нет
- parties (array of strings): все стороны документа. Пустой массив [] если не определены
- contract_number (string|null): номер договора/документа (например "№ 123/2024" или "б/н") или null если нет
- is_template (bool): true если документ — шаблон/бланк с пустыми полями
- payment_terms (string|null): дословная цитата условия оплаты со сроком и периодичностью, если указаны, или null
- payment_amount (number|null): сумма одного платежа — только числовое значение без валюты или null
- payment_frequency (string|null): периодичность платежей — "monthly", "quarterly", "yearly", "once" или null
- payment_direction (string|null): "income" если деньги поступают от контрагента, "expense" если платим мы. Если направление неясно, верни null.

Пример ответа:
{{"contract_type": "Договор оказания услуг", "counterparty": "ООО \u00abАльфа\u00bb", "subject": "Оказание юридических консультационных услуг", "date_signed": "2024-03-15", "date_start": "2024-04-01", "date_end": "2025-03-31", "amount": "500 000 руб.", "contract_number": "№ 123/2024", "special_conditions": ["Неустойка 0.1% за каждый день просрочки", "Гарантийный срок 12 месяцев"], "parties": ["ООО \u00abАльфа\u00bb", "ИП Иванов Иван Иванович"], "is_template": false, "payment_terms": "ежемесячно до 5-го числа", "payment_amount": 50000, "payment_frequency": "monthly", "payment_direction": "income"}}

Текст документа:
{text}"""

FALLBACK_PROMPT_TEMPLATE = """Текст документа не удалось обработать полностью. Извлеки базовую информацию.

Определи:
- contract_type (string): тип документа
- counterparty (string): контрагент
- subject (string): предмет (кратко)
- confidence (float): уверенность 0.0-1.0

Верни только JSON с этими полями.

Текст (первые 3000 символов):
{text}"""

VERIFY_PROMPT = """Проверь, соответствуют ли эти метаданные тексту документа.

Начало текста документа:
{text_preview}

Извлечённые метаданные:
{metadata_json}

Верни JSON:
- correct (bool): true если метаданные в целом верны
- corrections (array): список исправлений, каждое — объект с полями "field", "current", "suggested"
- reasoning (string): краткое пояснение

Отвечай СТРОГО в формате JSON, без обёрток."""


# Таблица замены русских названий месяцев на английские для dateutil
_RU_MONTHS: dict[str, str] = {
    "января": "January", "январь": "January",
    "февраля": "February", "февраль": "February",
    "марта": "March", "март": "March",
    "апреля": "April", "апрель": "April",
    "мая": "May", "май": "May",
    "июня": "June", "июнь": "June",
    "июля": "July", "июль": "July",
    "августа": "August", "август": "August",
    "сентября": "September", "сентябрь": "September",
    "октября": "October", "октябрь": "October",
    "ноября": "November", "ноябрь": "November",
    "декабря": "December", "декабрь": "December",
}


def _translate_ru_months(text: str) -> str:
    """Заменяет русские названия месяцев на английские для dateutil."""
    for ru, en in _RU_MONTHS.items():
        text = re.sub(ru, en, text, flags=re.IGNORECASE)
    return text


def _normalize_date(raw: str | None) -> str | None:
    """Нормализует строку с датой в формат YYYY-MM-DD (ISO 8601).

    Возвращает None если строка непарсируема, год-only, или None на входе.
    Логирует оригинальное значение при неудаче.

    Примеры:
        "31 декабря 2025 г." → "2025-12-31"
        "31.12.2025"         → "2025-12-31"
        "31.12.25"           → "2025-12-31"
        "January 1, 2025"    → "2025-01-01"
        "2025-12-31"         → "2025-12-31"  (fast path)
        "бессрочный"         → None
        "2025"               → None  (year-only: dateutil даёт misleading результат)
        None                 → None
    """
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw or raw.lower() in ("null", "none", ""):
        return None

    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            parsed = date.fromisoformat(raw)
        else:
            translated = re.sub(r"\s*(г\.?|года)\s*$", "", _translate_ru_months(raw)).strip()
            parsed = dateutil_parser.parse(
                translated, dayfirst=True, default=datetime(2000, 1, 1),
            ).date()
            # Разные defaults позволяют обнаружить отсутствующие год, месяц или день.
            check = dateutil_parser.parse(
                translated, dayfirst=True, default=datetime(2001, 2, 2),
            ).date()
            if parsed != check:
                return None
    except (ParserError, ValueError, OverflowError):
        logger.warning("Не удалось нормализовать дату: %r", raw)
        return None
    return parsed.isoformat() if 1990 <= parsed.year <= 2099 else None



_REQUISITES = re.compile(
    r"(?:^|\|)\s*(?:ИНН\s*\d|КПП\s*\d|ОГРН(?:ИП)?\s*\d|БИК\s*\d|"
    r"[РрPp]/[СсCc]\s*\d|[КкKk]/[СсCc]\s*\d|"
    r"Банковские реквизиты|Расчетный счет|Корреспондентский счет|"
    r"Адрес:\s|Юридический адрес|Фактический адрес|Почтовый адрес)",
    re.IGNORECASE,
)


def extract_metadata(
    source_text: str,
    config: Config,
    provider: "LLMProvider | None" = None,
) -> ContractMetadata:
    """Извлекает метаданные с помощью локального клиента модели."""
    if provider is None:
        raise ValueError("provider обязателен")

    text = "\n".join(line for line in source_text.split("\n") if not _REQUISITES.search(line))
    if len(text) > 30_000:
        logger.warning(
            "Текст документа обрезан до 30 000 символов (оригинал: %d символов). "
            "Часть документа не будет проанализирована.",
            len(text),
        )
    text = text[:30_000]

    user_prompt = USER_PROMPT_TEMPLATE.format(
        document_types=", ".join(f'"{item}"' for item in config.document_types_hints),
        text=text,
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        grammar = _load_grammar()
    except FileNotFoundError as exc:
        logger.warning("GBNF грамматика недоступна: %s", exc)
        grammar = None

    raw = _request_metadata(provider, messages, config.ai_max_retries, grammar=grammar)
    result = _json_to_metadata(
        sanitize_metadata(asdict(_json_to_metadata(raw)), source_text=source_text)
    )
    _validate_subject(result, source_text)

    if not any((result.contract_type, result.counterparty, result.subject)):
        logger.info("Упрощённое извлечение из начала документа")
        short_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": FALLBACK_PROMPT_TEMPLATE.format(text=text[:3000])},
        ]
        try:
            raw = _request_metadata(provider, short_messages, config.ai_max_retries)
        except RuntimeError as exc:
            logger.warning("Упрощённое извлечение не удалось: %s", exc)
        else:
            simplified = _json_to_metadata(
                sanitize_metadata(asdict(_json_to_metadata(raw)), source_text=source_text)
            )
            _validate_subject(simplified, source_text)
            if simplified.contract_type or simplified.counterparty:
                result = simplified

    if _has_suspicious_nulls(result):
        result.confidence = _compute_confidence_from_logprobs(provider, text)
    _confirm_payment_terms(result, source_text)
    return result


def _confirm_payment_terms(metadata: ContractMetadata, source_text: str) -> None:
    """Keep only an exact quote and a currency supported by a matching amount."""
    terms = metadata.payment_terms
    if terms and " ".join(terms.casefold().split()) not in " ".join(source_text.casefold().split()):
        metadata.payment_terms = None

    metadata.payment_currency = None
    if metadata.payment_amount is None:
        return
    amount = Decimal(str(metadata.payment_amount))
    terms_money = _money_values(metadata.payment_terms or "")
    currencies = {
        currency
        for value, currency in terms_money or _money_values(source_text)
        if value == amount
    }
    if len(currencies) == 1:
        metadata.payment_currency = currencies.pop()


def _request_metadata(
    provider: "LLMProvider",
    messages: list[dict],
    max_retries: int,
    **kwargs: object,
) -> dict:
    last_error: Exception | None = None
    for attempt in range(max_retries):
        try:
            raw_text = provider.complete(messages, **kwargs)
            data = _parse_json_response(raw_text)
            if not isinstance(data, dict):
                raise ValueError("Ожидался JSON-объект")
            return data
        except Exception as exc:
            last_error = exc
            logger.warning(
                "%s: ошибка попытки %d/%d: %s",
                provider.name, attempt + 1, max_retries, exc,
            )
            if attempt < max_retries - 1:
                time.sleep(1)

    raise RuntimeError(f"Локальная модель не обработала документ: {last_error}") from last_error


def verify_metadata(
    source_text_preview: str,
    metadata: ContractMetadata,
    config: Config,
    provider: "LLMProvider | None" = None,
) -> dict:
    """
    AI-валидация L5 (опциональная).

    Отправляет первые 500 символов текста + метаданные на верификацию.
    Использует provider.complete() — если provider не передан, создаётся через get_provider(config).

    Возвращает: {"correct": bool, "corrections": [...], "reasoning": str}
    При ошибке: {"correct": True, "corrections": [], "reasoning": "verification_failed"}
    """
    if provider is None:
        from providers import get_provider

        with closing(get_provider(config)) as local_provider:
            return verify_metadata(source_text_preview, metadata, config, provider=local_provider)

    try:
        metadata_dict = {
            "contract_type": metadata.contract_type,
            "counterparty": metadata.counterparty,
            "subject": metadata.subject,
            "date_signed": metadata.date_signed,
            "amount": metadata.amount,
            "parties": metadata.parties,
        }

        user_prompt = VERIFY_PROMPT.format(
            text_preview=source_text_preview[:500],
            metadata_json=json.dumps(metadata_dict, ensure_ascii=False, indent=2),
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        raw_text = provider.complete(messages, temperature=0, max_tokens=1000)
        if not raw_text:
            raise ValueError("Пустой ответ")

        result = _parse_json_response(raw_text)

        return {
            "correct": result.get("correct", True),
            "corrections": result.get("corrections", []),
            "reasoning": result.get("reasoning", ""),
        }

    except Exception as e:
        logger.warning("AI-верификация не удалась: %s", e)
        return {
            "correct": True,
            "corrections": [],
            "reasoning": "verification_failed",
        }


def _safe_float(val) -> Optional[float]:
    """Безопасное приведение к float: None/пустое → None, невалидное → None."""
    try:
        amount = float(val) if val is not None else None
        return amount if amount is not None and math.isfinite(amount) else None
    except (ValueError, TypeError):
        return None


def _parse_json_response(raw: str) -> dict:
    """Извлекает JSON из ответа модели (может быть обёрнут по-разному)."""
    # Шаг 0: Убрать блоки <think>...</think> (thinking-модели)
    cleaned = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL).strip()

    # Попытка 1: прямой парсинг
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Попытка 2: извлечь из ```json ... ```
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Попытка 3: найти первый { ... } блок
    match = re.search(r'\{.*\}', cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    raise json.JSONDecodeError("Не найден JSON в ответе модели", raw, 0)


def _json_to_metadata(data: dict) -> ContractMetadata:
    """Конвертирует dict в ContractMetadata с безопасным доступом."""
    # Безопасное извлечение списковых полей: null → [], строка → [строка]
    raw_conditions = data.get("special_conditions")
    if raw_conditions is None:
        special_conditions = []
    elif isinstance(raw_conditions, str):
        special_conditions = [raw_conditions]
    elif isinstance(raw_conditions, list):
        special_conditions = raw_conditions
    else:
        special_conditions = []

    raw_parties = data.get("parties")
    if raw_parties is None:
        parties = []
    elif isinstance(raw_parties, list):
        parties = [str(p) for p in raw_parties if p is not None]
    else:
        parties = []

    # Безопасное извлечение confidence: null, строка, невалидное → 0.0
    raw_conf = data.get("confidence")
    try:
        confidence = float(raw_conf) if raw_conf is not None else 0.0
        if not (0.0 <= confidence <= 1.0):
            confidence = max(0.0, min(1.0, confidence))
    except (ValueError, TypeError):
        confidence = 0.0

    payment_terms = data.get("payment_terms")
    payment_currency = data.get("payment_currency")
    return ContractMetadata(
        contract_type=data.get("document_type") or data.get("contract_type"),
        counterparty=data.get("counterparty"),
        subject=data.get("subject"),
        date_signed=_normalize_date(data.get("date_signed")),
        date_start=_normalize_date(data.get("date_start")),
        date_end=_normalize_date(data.get("date_end")),
        amount=data.get("amount"),
        special_conditions=special_conditions,
        parties=parties,
        confidence=confidence,
        is_template=bool(data.get("is_template", False)),
        payment_amount=_safe_float(data.get("payment_amount")),
        payment_frequency=data.get("payment_frequency"),
        payment_direction=data.get("payment_direction"),
        payment_terms=payment_terms.strip() or None if isinstance(payment_terms, str) else None,
        payment_currency=payment_currency if isinstance(payment_currency, str) else None,
        contract_number=data.get("contract_number"),
    )

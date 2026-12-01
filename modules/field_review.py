"""Find contract clauses for manual review of extracted values."""

import re

from modules.ai_extractor import _normalize_date
from modules.models import ContractMetadata, FieldReview
from modules.postprocessor import _MONEY_FRAGMENT, _money_values

FIELD_LABELS = {
    "date_end": "Дата окончания",
    "amount": "Сумма договора",
    "counterparty": "Контрагент",
}

_CLAUSE_BOUNDARY = re.compile(r"(?<=[.!?;])\s+(?=[А-ЯЁA-Z])|\n[ \t]*\n|\n(?=[ \t]*\d+[.)]\s)")
_EXPIRY_LEAD = re.compile(
    r"\b(?:срок\s+действия|дат[ау]\s+окончания|действует|действуют|"
    r"действителен|заключ[её]н\w*\s+на\s+срок|прекращает\s+действие|срок\s+истекает|"
    r"последним\s+дн[её]м\s+действия|дата\s+прекращения\s+действия)\b",
    re.IGNORECASE,
)
_OPEN_ENDED = re.compile(
    r"бессрочн|неопредел[её]нн|до\s+полн\w*\s+исполн|не\s+установлена\b",
    re.IGNORECASE,
)
_END_SEPARATOR = re.compile(r"\b(?:до|по|не\s+позднее)\s+", re.IGNORECASE)
_START_DATE = re.compile(r"\b(?:начина\w*|вступа\w*|с\s+(?=[\d«\"]))", re.IGNORECASE)
_EXPLICIT_DATE = re.compile(
    r"(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{4}"
    r"|[«\"]?\d{1,2}[»\"]?\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа"
    r"|сентября|октября|ноября|декабря)\s+\d{4})(?!\d)",
    re.IGNORECASE,
)
_TOTAL_AMOUNT_LEAD = re.compile(
    r"\b(?:(?:общая|общую|итоговая|итоговую|полная)\s+(?:сумма|сумму|цена|цену|стоимость)|"
    r"итого\s+по\s+договору|"
    r"(?:сумма|цена|стоимость)\s+(?:(?:настоящего|данного)\s+)?(?:договора|контракта|работ|услуг))\b",
    re.IGNORECASE,
)
_PARTIAL_AMOUNT = re.compile(r"аванс|предоплат|штраф|неустойк|\bндс\b|\bв\s+месяц\b", re.IGNORECASE)
_INCLUDES_VAT = re.compile(r"\b(?:с(?:\s+уч[её]том)?|включая)\s+ндс\b", re.IGNORECASE)
_ESTIMATED_AMOUNT = re.compile(
    r"\b(?:ориентировочн\w*|предварительн\w*|не\s+(?:должна\s+)?превыша\w*|"
    r"не\s+более|не\s+менее)\b|\bдо\s*$",
    re.IGNORECASE,
)
_UNIT_PRICE = re.compile(r"\s*[,]?\s*(?:в\s+месяц|за\s+(?:месяц|квартал|единицу)|ежемесячно)\b", re.IGNORECASE)
_PARTY_MENTION = re.compile(
    r"\b(?:ооо|ао|пао|ип|индивидуальн\w*\s+предпринимател\w*|"
    r"обществ\w*\s+с\s+ограниченн\w*\s+ответственность\w*|"
    r"контрагент|заказчик|исполнитель|поставщик|покупатель|арендатор|арендодатель)\b",
    re.IGNORECASE,
)
_OWN_ORGANIZATION = re.compile(
    r'\b(?:наша\s+организация|для\s+нашей\s+организации)\s*[:—-]?\s*'
    r'(?P<name>(?:(?:ООО|АО|ПАО|ИП)\s+)?(?:«[^»]+»|"[^"\n]+"))',
    re.IGNORECASE,
)
_PARTY_FORMS = {
    "общество с ограниченной ответственностью": "ооо",
    "индивидуальный предприниматель": "ип",
    "акционерное общество": "ао",
}


def _clauses(source: str, leads: re.Pattern[str]) -> list[str]:
    excerpts = []
    consumed = 0
    for lead in leads.finditer(source):
        if lead.start() < consumed:
            continue
        limit = min(lead.start() + 260, len(source))
        boundary = _CLAUSE_BOUNDARY.search(source, lead.end(), limit)
        consumed = boundary.start() if boundary else limit
        excerpts.append(source[lead.start():consumed].strip())
    return excerpts


def _end_dates(clause: str) -> set[str]:
    # A range can contain both the start date and the end date.
    separator = _END_SEPARATOR.search(clause)
    if not separator and _START_DATE.search(clause):
        return set()
    tail = clause[separator.end():] if separator else clause
    return {
        normalized for match in _EXPLICIT_DATE.finditer(tail)
        if (normalized := _normalize_date(match[0].translate(str.maketrans('', '', '«»"'))))
    }


def _review_date_end(value: str | None, source: str) -> FieldReview | None:
    clauses = _clauses(source, _EXPIRY_LEAD)
    dates_by_clause = [(clause, _end_dates(clause)) for clause in clauses]
    dated_clauses = [(clause, dates) for clause, dates in dates_by_clause if dates]
    open_ended = next((clause for clause in clauses if _OPEN_ENDED.search(clause)), None)
    if dated_clauses and open_ended:
        return FieldReview("date_end", "Условия срока сочетают явную дату и открытый срок.", open_ended)
    dates = set().union(*(dates for _, dates in dated_clauses))
    if len(dates) > 1:
        return FieldReview("date_end", "В условиях срока указано несколько дат окончания.", dated_clauses[0][0])
    if dates and dates == {value}:
        return FieldReview("date_end")
    if dated_clauses:
        reason = (
            "Дата в карточке расходится с условием о сроке."
            if value else "В договоре указана дата окончания, а поле в карточке пустое."
        )
        return FieldReview("date_end", reason, dated_clauses[0][0])
    if value or any(not _OPEN_ENDED.search(clause) for clause in clauses):
        return FieldReview("date_end", "В условиях срока не найдена явная дата окончания.", next(iter(clauses), None))
    return FieldReview("date_end") if clauses else None


def _review_amount(value: str | None, source: str) -> FieldReview | None:
    clauses = _clauses(source, _TOTAL_AMOUNT_LEAD)
    priced_clauses = []
    for clause in clauses:
        match = _MONEY_FRAGMENT.search(clause)
        if not match:
            continue
        prefix = _INCLUDES_VAT.sub("", clause[:match.start()])
        if (
            _PARTIAL_AMOUNT.search(prefix)
            or _ESTIMATED_AMOUNT.search(prefix)
            or _UNIT_PRICE.match(clause[match.end():])
        ):
            continue
        priced_clauses.append((clause, _money_values(match[0])))
    totals = set().union(*(prices for _, prices in priced_clauses))
    expected = _money_values(value or "")
    if len(totals) > 1:
        return FieldReview("amount", "Условия о цене содержат разные суммы или валюты.", priced_clauses[0][0])
    if totals and totals == expected:
        return FieldReview("amount")
    if priced_clauses:
        reason = (
            "Сумма или валюта в карточке расходится с условием о цене."
            if value else "В договоре указана цена, а поле в карточке пустое."
        )
        return FieldReview("amount", reason, priced_clauses[0][0])
    if value or clauses:
        excerpt = next(iter(clauses), None)
        if excerpt is None and expected:
            excerpt = next((match[0] for match in _MONEY_FRAGMENT.finditer(source)
                            if _money_values(match[0]) == expected), None)
        return FieldReview("amount", "Не найдена однозначная общая цена договора.", excerpt)
    return None


def _name_words(text: str) -> str:
    words = " ".join(re.findall(r"[^\W_]+", text.casefold().replace("ё", "е")))
    for full_name, short_name in _PARTY_FORMS.items():
        words = re.sub(rf"\b{full_name}\b", short_name, words)
    return f" {words} "


def _review_counterparty(value: str | None, source: str) -> FieldReview | None:
    if value:
        name = _name_words(value)
        for match in _OWN_ORGANIZATION.finditer(source):
            if name == _name_words(match["name"]):
                return FieldReview("counterparty", "В карточке указана наша организация.", match[0])
        if name.strip() and name in _name_words(source):
            return FieldReview("counterparty")
    excerpts = _clauses(source, _PARTY_MENTION)
    reason = "Наименование из карточки не найдено в тексте." if value else "Поле контрагента пустое."
    return FieldReview("counterparty", reason, next(iter(excerpts), None))


def check_fields(metadata: ContractMetadata, source: str) -> tuple[list[FieldReview], list[str]]:
    """Return fields to review and fields supported by the extracted text."""
    if metadata.is_template:
        return [], []
    checks = (
        _review_date_end(metadata.date_end, source),
        _review_amount(metadata.amount, source),
        _review_counterparty(metadata.counterparty, source),
    )
    return (
        [check for check in checks if check and check.reason],
        [check.field for check in checks if check and not check.reason],
    )


def below_review_threshold(validation_score: float | None, confidence: float | None, threshold: float) -> bool:
    score = validation_score if validation_score is not None else confidence or None
    return score is not None and score < threshold

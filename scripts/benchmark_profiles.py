"""Experimental extraction profiles for the local import benchmark."""

import re

from config import Config
from modules.ai_extractor import _normalize_date
from modules.models import ContractMetadata
from modules.postprocessor import _money_values

COMPACT_SYSTEM_PROMPT = (
    "Извлеки данные договора в JSON. Сохраняй смысл полей. "
    "Контрагент — другая сторона, указанная в договоре. "
    "Сумма — общая цена с валютой. Пустое поле — null. Даты — YYYY-MM-DD."
)
COMPACT_USER_PROMPT = "Извлеки метаданные. Найди тип, стороны, предмет и реквизиты договора.\n\nТекст документа:\n{text}"

_ORGANIZATION = r'(?:ООО|ПАО|АО)\s+(?:«[^»]+»|"[^"\n]+")'
_OWN_ORGANIZATION = re.compile(rf"для нашей организации\s+({_ORGANIZATION})", re.IGNORECASE)
_PARTIES = re.compile(r"^\s*Стороны\s*:\s*(.+)", re.IGNORECASE | re.MULTILINE)
_PRICE = re.compile(r"(?:общ(?:ая|ую) (?:цену|сумму|сумма|цена)|цена договора|итого по договору)", re.IGNORECASE)
_EXPIRY = re.compile(
    r"(?:срок действия\s+(?:заканчивается|истекает)|последним\s+дн[её]м\s+действия\s+договора\s+является)"
    r"\s+(\d{1,2}\.\d{1,2}\.\d{4}|\d{1,2}\s+[а-яё]+\s+\d{4}(?:\s+года)?)",
    re.IGNORECASE,
)


def extract_known_fields(text: str, config: Config) -> ContractMetadata | None:
    """Recognize a template with explicit parties, expiry and total price."""
    title = next((line.strip() for line in text.splitlines() if line.strip()), "")
    contract_type = next((
        value for value in config.document_types_hints
        if title.casefold().startswith(f"{value.casefold()} №")
    ), None)
    own = _OWN_ORGANIZATION.search(text)
    parties = _PARTIES.search(text)
    if not contract_type or not own or not parties:
        return None

    names = re.findall(_ORGANIZATION, parties[1], re.IGNORECASE)
    other = [name for name in names if name.casefold() != own[1].casefold()]
    dates = {_normalize_date(value) for value in _EXPIRY.findall(text)}
    amounts = set()
    for line in text.splitlines():
        if _PRICE.search(line):
            amounts.update(_money_values(line))
    if len(names) != 2 or len(other) != 1 or len(dates) != 1 or None in dates or len(amounts) != 1:
        return None

    value, currency = amounts.pop()
    currency_label = "руб." if currency == "RUB" else currency
    amount = f"{value:,f}".replace(",", " ")
    return ContractMetadata(
        contract_type=contract_type,
        counterparty=other[0],
        date_end=dates.pop(),
        amount=f"{amount} {currency_label}",
        parties=names,
    )

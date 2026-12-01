"""Сервис платёжного календаря.

Разворачивает периодические платежи из ContractMetadata в конкретные даты
и сохраняет в SQLite таблицу payments. Формирует события в формате FullCalendar.

Не зависит от UI-слоя — вызывается из pipeline_service и main.py.
"""
import logging
import math
import re
from contextlib import nullcontext
from datetime import date
from typing import Optional

from dateutil.relativedelta import relativedelta

from modules.ai_extractor import _normalize_date
from modules.database import Database
from modules.models import ContractMetadata

logger = logging.getLogger(__name__)

FREQUENCY_MONTHS = {"monthly": 1, "quarterly": 3, "yearly": 12}
_PERIOD_MARKERS = {
    "monthly": re.compile(r"ежемесячн\w*|\bкажд\w*\s+месяц\w*", re.IGNORECASE),
    "quarterly": re.compile(r"ежеквартальн\w*|\bкажд\w*\s+квартал\w*", re.IGNORECASE),
    "yearly": re.compile(r"ежегодн\w*|\bкажд\w*\s+год\w*", re.IGNORECASE),
}
_PAYMENT_DAY = re.compile(r"\b(\d{1,2})(?:[-‑–]?(?:го|е))?\s+числ[оа]\b", re.IGNORECASE)
_LAST_DAY = re.compile(r"последн\w+\s+(?:календарн\w+\s+)?день\s+месяца", re.IGNORECASE)
_PAYMENT_DATE = re.compile(
    r"(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4}"
    r"|\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа"
    r"|сентября|октября|ноября|декабря)\s+\d{4})(?!\d)",
    re.IGNORECASE,
)

# Цвета направления платежа (FullCalendar backgroundColor)
DIRECTION_COLOR = {
    "income":  "#22c55e",   # зелёный
    "expense": "#ef4444",   # красный
}


def _parse_date(s: Optional[str]) -> Optional[date]:
    """Парсит ISO 8601 строку в date. Возвращает None при ошибке."""
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def unroll_payments(
    start: date,
    end: date,
    amount: float,
    frequency: Optional[str],
    direction: str | None = None,
    *,
    due_day: int | None = None,
) -> list[dict]:
    """Разворачивает периодический платёж в список событий.

    Для разового платежа (frequency=None или 'once') возвращает одну запись.
    Для периодических — все даты от start до end включительно.

    Returns: список dict с ключами: date (date), amount (float),
             direction (str), is_periodic (bool), frequency (str|None)
    """
    if amount is not None and amount < 0:
        raise ValueError(f"Сумма платежа не может быть отрицательной: {amount}")
    if start > end:
        raise ValueError(f"Дата начала ({start}) позже даты окончания ({end})")

    valid_frequencies = {None, "once", "monthly", "quarterly", "yearly"}
    if frequency not in valid_frequencies:
        raise ValueError(f"Неизвестная частота платежа: {frequency!r}")

    step = FREQUENCY_MONTHS.get(frequency or "")

    if step is None:
        return [{
            "date": start,
            "amount": amount,
            "direction": direction,
            "is_periodic": False,
            "frequency": None,
        }]

    result = []
    month_count = (end.year - start.year) * 12 + end.month - start.month
    for offset in range(0, month_count + 1, step):
        current = start + relativedelta(months=offset, day=due_day or start.day)
        if current > end:
            break
        result.append({
            "date": current,
            "amount": amount,
            "direction": direction,
            "is_periodic": True,
            "frequency": frequency,
        })

    return result


def _payment_schedule(
    meta: ContractMetadata,
) -> tuple[tuple[date, date, str | None, int | None] | None, str | None]:
    if not any((meta.payment_amount is not None, meta.payment_terms, meta.payment_frequency,
                meta.payment_direction, meta.payment_currency)):
        return None, None
    if meta.payment_amount is None or not math.isfinite(meta.payment_amount) or meta.payment_amount < 0:
        return None, "Проверьте сумму платежа"
    if meta.payment_direction not in DIRECTION_COLOR:
        return None, "Проверьте направление платежа"
    if not re.fullmatch(r"[A-Z]{3}", meta.payment_currency or ""):
        return None, "Проверьте валюту платежа"
    if not meta.payment_terms:
        return None, "Проверьте условие и дату платежа"

    terms = meta.payment_terms
    periods = [frequency for frequency, marker in _PERIOD_MARKERS.items() if marker.search(terms)]
    frequency = periods[0] if len(periods) == 1 else None
    if len(periods) > 1 or meta.payment_frequency not in (None, frequency or "once"):
        return None, "Проверьте периодичность платежа"

    dates = {_normalize_date(match[0]) for match in _PAYMENT_DATE.finditer(terms)}
    if None in dates or len(dates) > 1:
        return None, "Проверьте явные даты платежей"
    explicit_date = _parse_date(next(iter(dates), None))

    if frequency is None:
        if explicit_date is None:
            return None, "Укажите явную дату разового платежа"
        return (explicit_date, explicit_date, None, None), None

    start = _parse_date(meta.date_start)
    end = _parse_date(meta.date_end)
    if start is None or end is None or start > end:
        return None, "Проверьте период действия договора для платежей"

    due_day = None
    first_date = explicit_date
    if frequency == "monthly":
        days = {int(match[1]) for match in _PAYMENT_DAY.finditer(terms)}
        if _LAST_DAY.search(terms):
            days.add(31)
        if len(days) > 1 or any(not 1 <= day <= 31 for day in days):
            return None, "Проверьте день ежемесячного платежа"
        due_day = next(iter(days), None)
        if due_day is not None:
            if first_date:
                if first_date != first_date + relativedelta(day=due_day):
                    return None, "Дата первого платежа расходится с ежемесячным условием"
            else:
                first_date = start + relativedelta(day=due_day)
                if first_date < start:
                    first_date = start + relativedelta(months=1, day=due_day)

    if first_date is None or not start <= first_date <= end:
        return None, "Проверьте дату первого периодического платежа"
    return (first_date, end, frequency, due_day), None


def payment_review_reason(meta: ContractMetadata) -> str | None:
    """Return a review note for payment terms that do not yield a safe schedule."""
    _, reason = _payment_schedule(meta)
    return reason


def format_payment_amount(amount: float, currency: str | None) -> str:
    value = f"{amount:,.2f}".rstrip("0").rstrip(".").replace(",", " ").replace(".", ",")
    return f"{value} {currency or '(валюта не указана)'}"


def save_payments(
    db: Database,
    contract_id: int,
    meta: ContractMetadata,
    *,
    commit: bool = True,
) -> int:
    """Сохраняет платежи для договора в таблицу payments.

    Удаляет существующие записи перед записью (идемпотентно).
    Returns: количество сохранённых записей.
    """
    schedule, reason = _payment_schedule(meta)
    events = []
    if schedule is not None and meta.payment_amount is not None:
        start, end, frequency, due_day = schedule
        events = unroll_payments(
            start, end, meta.payment_amount, frequency, meta.payment_direction, due_day=due_day,
        )

    with db.lock, (db.conn if commit else nullcontext()):
        db.conn.execute("DELETE FROM payments WHERE contract_id=?", (contract_id,))
        db.conn.executemany(
            """INSERT INTO payments (contract_id, payment_date, amount, currency, direction,
                                     is_periodic, frequency)
               VALUES (:contract_id, :payment_date, :amount, :currency, :direction,
                       :is_periodic, :frequency)""",
            [
                {
                    "contract_id": contract_id,
                    "payment_date": e["date"].isoformat(),
                    "amount": e["amount"],
                    "currency": meta.payment_currency,
                    "direction": e["direction"],
                    "is_periodic": 1 if e["is_periodic"] else 0,
                    "frequency": e["frequency"],
                }
                for e in events
            ],
        )

    if reason:
        logger.info("contract_id=%d: %s", contract_id, reason)
    return len(events)


def get_calendar_events(
    db: Database,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> list[dict]:
    """Возвращает события календаря в формате FullCalendar.

    Если start_date/end_date заданы — фильтрует по диапазону.
    Каждое событие: title, start, end, backgroundColor, extendedProps.
    """
    sql = """
        SELECT p.id, p.contract_id, p.payment_date, p.amount,
               p.currency, p.direction,
               c.counterparty, c.contract_type, c.filename
        FROM payments p
        JOIN contracts c ON c.id = p.contract_id
        WHERE c.status = 'done'
    """
    params: list = []
    if start_date:
        sql += " AND p.payment_date >= ?"
        params.append(start_date.isoformat())
    if end_date:
        sql += " AND p.payment_date <= ?"
        params.append(end_date.isoformat())
    sql += " ORDER BY p.payment_date ASC"

    with db.lock:
        rows = db.conn.execute(sql, params).fetchall()

    events = []
    for row in rows:
        _, cid, pdate, amount, currency, direction, counterparty, ctype, fname = row
        color = DIRECTION_COLOR.get(direction, "#9ca3af")
        amount_str = format_payment_amount(amount, currency)
        title = f"{counterparty or fname} • {amount_str}"
        events.append({
            "title": title,
            "start": pdate,
            "end": pdate,
            "backgroundColor": color,
            "extendedProps": {
                "contract_id": cid,
                "direction": direction,
                "amount": amount,
                "currency": currency,
                "counterparty": counterparty,
                "contract_type": ctype,
            },
        })
    return events

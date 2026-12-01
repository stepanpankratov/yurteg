"""Тесты платёжного сервиса (Phase 2).

LIFE-07: Периодические платежи разворачиваются правильно (monthly/quarterly/yearly)
"""
import pytest
from datetime import date


@pytest.fixture
def temp_db(tmp_path):
    """Создаёт временную БД с миграциями для тестов."""
    try:
        from modules.database import Database
        db = Database(tmp_path / "test.db")
        yield db
        db.close()
    except ImportError:
        pytest.skip("modules.database недоступен — запустите после 02-01")


def test_payment_unroll():
    """LIFE-07: Периодические платежи разворачиваются в список конкретных дат."""
    from services.payment_service import unroll_payments

    # Ежемесячный платёж на 3 месяца
    payments = unroll_payments(
        start=date(2026, 1, 1),
        end=date(2026, 3, 31),
        amount=50_000.0,
        frequency="monthly",
        direction="expense",
    )
    assert len(payments) == 3, f"Ожидается 3 платежа (monthly x3), получено {len(payments)}"
    assert all(isinstance(p, dict) for p in payments)
    assert all(p["direction"] == "expense" for p in payments)
    assert all(p["amount"] == 50_000.0 for p in payments)

    # Ежеквартальный платёж на год
    payments_q = unroll_payments(
        start=date(2026, 1, 1),
        end=date(2026, 12, 31),
        amount=100_000.0,
        frequency="quarterly",
        direction="income",
    )
    assert len(payments_q) == 4, f"Ожидается 4 платежа (quarterly x4), получено {len(payments_q)}"


def test_payment_save_and_load(temp_db):
    """LIFE-07: Платежи сохраняются в БД через save_payments и загружаются через get_calendar_events."""
    from services.payment_service import save_payments, get_calendar_events
    from modules.models import ContractMetadata

    db = temp_db
    conn = db.conn
    conn.execute(
        "INSERT INTO contracts (filename, original_path, status) "
        "VALUES ('pay_test.pdf', '/tmp/p.pdf', 'done')"
    )
    conn.commit()
    cid = conn.execute("SELECT id FROM contracts WHERE filename='pay_test.pdf'").fetchone()[0]

    # Короткий месяц не сдвигает будущие платежи с 31-го числа.
    meta = ContractMetadata(
        contract_type="Договор",
        counterparty="ООО Тест",
        payment_amount=10_000.0,
        payment_direction="expense",
        payment_frequency="monthly",
        payment_terms="Оплата ежемесячно до 31-го числа",
        payment_currency="EUR",
        date_start="2026-01-01",
        date_end="2026-03-31",
    )
    count = save_payments(db, cid, meta)
    assert count == 3

    events = get_calendar_events(db)
    contract_events = [e for e in events if e.get("extendedProps", {}).get("contract_id") == cid]
    assert [event["start"] for event in contract_events] == [
        "2026-01-31", "2026-02-28", "2026-03-31",
    ]
    assert all(event["extendedProps"]["currency"] == "EUR" for event in contract_events)
    assert all("10 000 EUR" in event["title"] for event in contract_events)


def test_once_uses_explicit_payment_date_and_keeps_decimals(temp_db):
    from modules.models import ContractMetadata
    from services.payment_service import get_calendar_events, payment_review_reason, save_payments

    with temp_db.conn:
        cid = temp_db.conn.execute(
            "INSERT INTO contracts (filename, original_path, status) VALUES ('doc.pdf', '/tmp/doc.pdf', 'done')",
        ).lastrowid
    meta = ContractMetadata(
        date_signed="2026-01-01",
        payment_amount=350.75,
        payment_currency="USD",
        payment_direction="income",
        payment_terms="Сумма платежа 350,75 USD, оплата 15.03.2026.",
    )
    assert payment_review_reason(meta) is None
    assert save_payments(temp_db, cid, meta) == 1
    event, = get_calendar_events(temp_db)
    assert event["start"] == "2026-03-15"
    assert "350,75 USD" in event["title"]


def test_ambiguous_schedule_does_not_invent_date_or_direction(temp_db):
    from modules.models import ContractMetadata
    from services.payment_service import get_calendar_events, payment_review_reason, save_payments

    with temp_db.conn:
        cid = temp_db.conn.execute(
            "INSERT INTO contracts (filename, original_path, status) VALUES ('doc.pdf', '/tmp/doc.pdf', 'done')",
        ).lastrowid
    meta = ContractMetadata(
        date_signed="2026-01-01",
        date_start="2026-01-11",
        payment_amount=100,
        payment_currency="RUB",
        payment_terms="Оплата в течение пяти дней после подписания акта.",
    )
    assert "направление" in payment_review_reason(meta)
    assert save_payments(temp_db, cid, meta) == 0
    meta.payment_direction = "expense"
    assert "явную дату" in payment_review_reason(meta)
    assert save_payments(temp_db, cid, meta) == 0
    assert get_calendar_events(temp_db) == []


def test_legacy_payment_does_not_assume_rubles(temp_db):
    from services.payment_service import get_calendar_events

    with temp_db.conn:
        cid = temp_db.conn.execute(
            "INSERT INTO contracts (filename, original_path, status) VALUES ('doc.pdf', '/tmp/doc.pdf', 'done')",
        ).lastrowid
        temp_db.conn.execute(
            "INSERT INTO payments (contract_id, payment_date, amount, direction) "
            "VALUES (?, '2026-01-15', 25.5, 'expense')",
            (cid,),
        )
    event, = get_calendar_events(temp_db)
    assert event["extendedProps"]["currency"] is None
    assert "25,5 (валюта не указана)" in event["title"]


def test_payment_terms_and_currency_are_verified_against_original_text():
    from modules.ai_extractor import _confirm_payment_terms, _json_to_metadata

    source = "Цена 1000 руб. Оплата 100 € ежемесячно до 5-го числа."
    metadata = _json_to_metadata({
        "payment_amount": 100,
        "payment_terms": "Оплата 100 € ежемесячно до 5-го числа.",
    })
    _confirm_payment_terms(metadata, source)
    assert metadata.payment_terms in source
    assert metadata.payment_currency == "EUR"

    metadata.payment_terms = "Оплата 100 € ежемесячно до 20-го числа."
    _confirm_payment_terms(metadata, source)
    assert metadata.payment_terms is None

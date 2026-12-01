from pathlib import Path
from types import SimpleNamespace

from config import Config
from modules.database import Database
from modules.field_review import below_review_threshold, check_fields
from modules.models import ContractMetadata, FileInfo, ProcessingResult, ValidationResult


def test_review_quotes_match_the_source_for_conflicting_fields():
    source = (
        "Поставщик ООО «Фактическое имя».\n"
        "Срок действия с 01.02.2026 по 17.12.2026.\n"
        "Общая стоимость договора 40 000 евро, аванс 4 000 евро."
    )
    metadata = ContractMetadata(
        counterparty="ООО Другой поставщик", date_end="2026-02-01", amount="4 000 EUR",
    )
    checks, confirmed = check_fields(metadata, source)
    findings = {finding.field: finding for finding in checks}

    assert set(findings) == {"date_end", "amount", "counterparty"}
    assert confirmed == []
    assert "17.12.2026" in findings["date_end"].excerpt
    assert "40 000 евро" in findings["amount"].excerpt
    assert "ООО «Фактическое имя»" in findings["counterparty"].excerpt
    assert all(finding.excerpt in source for finding in findings.values())


def test_review_recognizes_end_of_range_currency_and_company_form():
    metadata = ContractMetadata(counterparty="ООО Лес", date_end="2026-12-17", amount="40 000 EUR")
    source = (
        "Поставщик — Общество с ограниченной ответственностью «Лес».\n"
        "Договор действует с 01.02.2026 по «17» декабря 2026 года.\n"
        "Общая стоимость договора с НДС составляет 40 000 евро, аванс 4 000 евро."
    )

    findings, confirmed = check_fields(metadata, source)

    assert findings == []
    assert confirmed == ["date_end", "amount", "counterparty"]


def test_review_does_not_confirm_start_date_or_unit_price_as_total():
    source = (
        "Исполнитель — ООО «Лес».\n"
        "Срок действия начинается с 15.01.2026.\n"
        "Стоимость услуг составляет 2 000 рублей в месяц."
    )
    metadata = ContractMetadata(counterparty="ООО Лес", date_end="2026-01-15", amount="2 000 руб.")
    checks, confirmed = check_fields(metadata, source)
    findings = {finding.field: finding for finding in checks}

    assert set(findings) == {"date_end", "amount"}
    assert confirmed == ["counterparty"]
    assert "начинается" in findings["date_end"].excerpt
    assert "в месяц" in findings["amount"].excerpt


def test_review_does_not_confirm_own_organization_as_counterparty():
    source = (
        "Стороны: ООО «Архив» и ООО «Лес». Экземпляр для нашей организации ООО «Архив».\n"
        "Последним днём действия договора является 17 декабря 2026 года.\n"
        "Итого по договору: 40 000 евро."
    )
    metadata = ContractMetadata(counterparty="ООО Архив", date_end="2026-12-17", amount="40 000 EUR")

    [finding], confirmed = check_fields(metadata, source)

    assert finding.field == "counterparty"
    assert finding.excerpt == "для нашей организации ООО «Архив»"
    assert confirmed == ["date_end", "amount"]


def test_review_handles_open_ended_terms_and_unavailable_excerpt():
    source = "Стороны согласовали порядок работы. Договор действует бессрочно."
    findings, confirmed = check_fields(ContractMetadata(counterparty="ООО Лес"), source)

    assert [finding.field for finding in findings] == ["counterparty"]
    assert confirmed == ["date_end"]
    assert findings[0].excerpt is None
    assert "не найдено" in findings[0].reason
    assert check_fields(ContractMetadata(is_template=True), source) == ([], [])


def test_review_does_not_confirm_a_price_cap_or_a_mixed_expiry_clause():
    source = (
        "Поставщик ООО «Лес».\n"
        "Договор действует до полного исполнения, но не позднее 17.12.2026.\n"
        "Общая стоимость договора не должна превышать 40 000 евро."
    )
    metadata = ContractMetadata(counterparty="ООО Лес", amount="40 000 EUR")

    checks, confirmed = check_fields(metadata, source)

    assert [finding.field for finding in checks] == ["date_end", "amount"]
    assert all(finding.excerpt in source for finding in checks)
    assert confirmed == ["counterparty"]


def test_review_attention_queue_and_card_share_persisted_findings(tmp_path, monkeypatch):
    from app.components import registry_table

    db = Database(tmp_path / "review.db")
    monkeypatch.setattr(registry_table, "_client_manager", SimpleNamespace(get_db=lambda _: db))
    monkeypatch.setattr(registry_table, "load_runtime_config", lambda: Config(confidence_low=0.5))
    metadata = ContractMetadata(counterparty="ООО Лес", amount="1 000 EUR")
    quote = "Цена договора составляет 1 000 рублей."
    source = f"ООО «Лес». {quote}"
    findings, confirmed = check_fields(metadata, source)

    try:
        contract_id = db.save_result(ProcessingResult(
            file_info=FileInfo(Path("agreement.pdf"), "agreement.pdf", ".pdf", 1, "hash"),
            metadata=metadata,
            validation=ValidationResult("warning", score=None, findings=findings, confirmed_fields=confirmed),
            full_text=source,
            status="done",
        ))
        row = db.get_contract_by_id(contract_id)
        assert row["validation_findings"][0]["excerpt"] == quote
        assert row["validation_confirmed_fields"] == ["counterparty"]
        assert registry_table._fetch_counts("client", 30)["attention"] == 1
        [attention] = registry_table._fetch_rows("client", "attention", "", 30)
        assert "Сумма договора" in attention["review_summary"]
        assert quote in attention["review_tooltip"]

        db.conn.execute("UPDATE contracts SET validation_findings = NULL WHERE id = ?", (contract_id,))
        db.conn.commit()
        assert db.get_contract_by_id(contract_id)["validation_findings"] == []
        assert registry_table._fetch_rows("client", "attention", "", 30) == []
    finally:
        db.close()


def test_review_confidence_boundary_is_strict_and_legacy_absence_is_unmeasured():
    assert below_review_threshold(None, 0.499, 0.5)
    assert below_review_threshold(0.0, 0.8, 0.5)
    assert not below_review_threshold(None, 0.5, 0.5)
    assert not below_review_threshold(None, 0.0, 0.5)
    assert not below_review_threshold(None, None, 0.5)
    assert not below_review_threshold(0.0, 0.8, 0.0)

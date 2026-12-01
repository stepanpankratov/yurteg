"""Тесты версионирования документов (Phase 2).

LIFE-03: Два варианта одного договора связываются; несвязанные — нет
LIFE-04: Redline .docx открывается без ошибок, содержит w:ins/w:del

Wave 0: тест-скелеты созданы до реализации (RED стадия).
Assertions дополняются после 02-03 (version_service) и 02-04 (diff/redline).
"""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from services import version_service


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


def test_auto_version_linking(temp_db):
    """LIFE-03: Два договора связываются как версии через link_versions; несвязанный — нет."""
    from services.version_service import link_versions, get_version_group

    db = temp_db
    conn = db.conn

    # Добавить два договора одного контрагента и типа
    conn.execute(
        "INSERT INTO contracts (filename, original_path, status, counterparty, contract_type) "
        "VALUES ('nda_v1.pdf', '/tmp/n1.pdf', 'done', 'Альфа', 'NDA')"
    )
    conn.execute(
        "INSERT INTO contracts (filename, original_path, status, counterparty, contract_type) "
        "VALUES ('nda_v2.pdf', '/tmp/n2.pdf', 'done', 'Альфа', 'NDA')"
    )
    # Добавить несвязанный договор
    conn.execute(
        "INSERT INTO contracts (filename, original_path, status, counterparty, contract_type) "
        "VALUES ('other.pdf', '/tmp/o.pdf', 'done', 'Бета', 'Поставка')"
    )
    conn.commit()

    cid1 = conn.execute("SELECT id FROM contracts WHERE filename='nda_v1.pdf'").fetchone()[0]
    cid2 = conn.execute("SELECT id FROM contracts WHERE filename='nda_v2.pdf'").fetchone()[0]

    # Связываем: cid1 — первая версия (group_id=None → group_id=cid1)
    group_id = link_versions(db, cid1, group_id=None)
    # cid2 — вторая версия в той же группе
    link_versions(db, cid2, group_id=group_id)

    versions = get_version_group(db, cid1)
    linked_ids = {v.contract_id for v in versions}
    assert cid1 in linked_ids, "cid1 должен быть в своей группе версий"
    assert cid2 in linked_ids, "cid2 должен быть связан с той же группой"

    cid_other = conn.execute("SELECT id FROM contracts WHERE filename='other.pdf'").fetchone()[0]
    versions_other = get_version_group(db, cid_other)
    assert len(versions_other) == 0, "Несвязанный договор не должен попасть ни в какую группу"


def test_redline_generation():
    """LIFE-04: generate_redline_docx возвращает валидный .docx с w:del/w:ins."""
    from services.version_service import generate_redline_docx
    import zipfile
    import io

    old_text = "Договор действует один год. Сумма составляет 100 000 рублей."
    new_text = "Договор действует два года. Сумма составляет 150 000 рублей."

    docx_bytes = generate_redline_docx(old_text, new_text, title="Тест редлайна")

    assert isinstance(docx_bytes, bytes), "Должны вернуться bytes"
    assert docx_bytes[:2] == b"PK", "Файл должен быть валидным ZIP/docx"
    assert len(docx_bytes) > 1000, f"Слишком маленький файл: {len(docx_bytes)} байт"

    # Проверить наличие w:del или w:ins в document.xml
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
    assert "w:del" in doc_xml or "w:ins" in doc_xml, \
        "document.xml должен содержать track changes (w:del или w:ins)"


def _insert_contract(
    db,
    filename,
    *,
    number="№ 71/26",
    parties=("ООО Альфа", "ООО Вега"),
    contract_type="Договор аренды",
    date_signed=None,
    date_start=None,
    full_text=None,
):
    with db.conn:
        cursor = db.conn.execute(
            """INSERT INTO contracts (filename, original_path, status, contract_type,
                                      contract_number, parties, date_signed, date_start, full_text)
               VALUES (?, ?, 'done', ?, ?, ?, ?, ?, ?)""",
            (filename, filename, contract_type, number, json.dumps(parties), date_signed, date_start, full_text),
        )
    return cursor.lastrowid


def test_exact_version_requires_parties_and_type_without_embeddings(temp_db, monkeypatch):
    matching = _insert_contract(temp_db, "matching.pdf")
    wrong_type = _insert_contract(temp_db, "supply.pdf", contract_type="Договор поставки")
    different_parties = _insert_contract(temp_db, "different.pdf", parties=("ООО Альфа", "ООО Бета"))
    current = _insert_contract(
        temp_db, "current.pdf", number="71 / 26", parties=("ООО «Вега»", 'ООО "АЛЬФА"'),
    )
    for contract_id in (matching, wrong_type, different_parties):
        version_service.link_versions(temp_db, contract_id, None)
    embedding = Mock(side_effect=AssertionError("Exact matching must avoid embeddings"))
    monkeypatch.setattr(version_service, "compute_embedding", embedding)

    assert version_service.find_version_match(temp_db, current, "Текст договора") == matching
    embedding.assert_not_called()


def test_version_placeholders_and_unmatched_parties_do_not_link(temp_db, monkeypatch):
    old_contract = _insert_contract(temp_db, "old.pdf", number="б/н")
    wrong_parties = _insert_contract(temp_db, "other.pdf", parties=("ООО Бета", "ООО Гамма"), full_text="Другой текст")
    current = _insert_contract(temp_db, "current.pdf", number="Б/Н")
    version_service.link_versions(temp_db, old_contract, None)
    version_service.link_versions(temp_db, wrong_parties, None)
    embedding = Mock(side_effect=AssertionError("No candidate has eligible text"))
    monkeypatch.setattr(version_service, "compute_embedding", embedding)

    assert version_service.find_version_match(temp_db, current, "Текст") is None
    embedding.assert_not_called()


def test_version_matching_rejects_multiple_groups_with_exact_number(temp_db, monkeypatch):
    for filename in ("first.pdf", "second.pdf"):
        version_service.link_versions(temp_db, _insert_contract(temp_db, filename), None)
    current = _insert_contract(temp_db, "current.pdf")
    embedding = Mock(side_effect=AssertionError("Ambiguous exact matching must avoid embeddings"))
    monkeypatch.setattr(version_service, "compute_embedding", embedding)

    assert version_service.find_version_match(temp_db, current, "Текст") is None
    embedding.assert_not_called()


def test_semantic_version_matching_requires_one_matching_group(temp_db, monkeypatch):
    def embedding(text: str) -> np.ndarray:
        return np.array([0.0, 1.0] if text == "Другой текст" else [1.0, 0.0])

    monkeypatch.setattr(version_service, "compute_embedding", embedding)
    first = _insert_contract(temp_db, "first.pdf", number="48/26", full_text="Первая версия")
    unrelated = _insert_contract(temp_db, "other.pdf", number="49/26", full_text="Другой текст")
    current = _insert_contract(temp_db, "current.pdf", full_text="Вторая версия")
    version_service.link_versions(temp_db, first, None)
    version_service.link_versions(temp_db, unrelated, None)

    assert version_service.find_version_match(temp_db, current, "Вторая версия") == first

    competing = _insert_contract(temp_db, "competing.pdf", number="52/26", full_text="Другой подходящий договор")
    version_service.link_versions(temp_db, competing, None)

    assert version_service.find_version_match(temp_db, current, "Вторая версия") is None


def test_versions_use_document_dates_in_legacy_groups(temp_db):
    latest = _insert_contract(temp_db, "latest.pdf", date_signed="2026-03-01")
    older = _insert_contract(temp_db, "older.pdf", date_signed="2026-02-31", date_start="2026-02-05")
    undated = _insert_contract(temp_db, "undated.pdf")
    group_id = version_service.link_versions(temp_db, latest, None)
    version_service.link_versions(temp_db, undated, group_id)
    version_service.link_versions(temp_db, older, group_id)
    assert version_service.link_versions(temp_db, older, None) == group_id
    expected_order = [(older, 1), (latest, 2), (undated, 3)]
    stored = temp_db.conn.execute(
        "SELECT contract_id, version_number FROM document_versions ORDER BY version_number"
    ).fetchall()
    assert [tuple(row) for row in stored] == expected_order

    # Старые базы могли нумеровать версии по порядку импорта.
    with temp_db.conn:
        temp_db.conn.execute("UPDATE document_versions SET version_number = id")
    versions = version_service.get_version_group(temp_db, latest)
    assert [(item.contract_id, item.version_number) for item in versions] == expected_order

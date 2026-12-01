from docx import Document

import controller as controller_module
from config import Config
from controller import Controller
from modules.database import Database
from modules.models import ContractMetadata


def _write_document(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    document.add_paragraph(text)
    document.save(path)


def test_reprocessing_failure_keeps_successful_result(tmp_path, monkeypatch):
    original = tmp_path / "input" / "contract.docx"
    _write_document(original, "Договор поставки для проекта Альфа. Оплатить 100 рублей до 5 февраля 2026 года.")
    database_path = tmp_path / "registry.db"
    output_path = tmp_path / "output"
    controller = Controller(Config())
    monkeypatch.setattr(
        controller_module,
        "extract_metadata",
        lambda *_args, **_kwargs: ContractMetadata(
            contract_type="Договор поставки", amount="100 руб.",
            payment_amount=100, payment_currency="RUB", payment_direction="expense",
            payment_frequency="once", payment_terms="Оплатить 100 рублей до 5 февраля 2026 года",
        ),
    )

    def import_document():
        return controller.process_archive(
            (original,), force_reprocess=True,
            output_dir_override=output_path, db_path_override=database_path,
        )

    try:
        assert import_document()["done"] == 1
        assert import_document()["done"] == 1

        def broken_model(*_args, **_kwargs):
            raise RuntimeError("model stopped")

        monkeypatch.setattr(controller_module, "extract_metadata", broken_model)
        assert import_document()["errors"] == 1
    finally:
        controller.close()

    db = Database(database_path)
    try:
        row = db.conn.execute("SELECT id, original_path, status, amount FROM contracts").fetchone()
        assert row["original_path"] == str(original)
        assert row["status"] == "done"
        assert row["amount"] == "100 руб."
        assert db.conn.execute(
            "SELECT error_message FROM processing_errors WHERE contract_id = ?", (row["id"],)
        ).fetchone()[0] == "model stopped"
        assert tuple(db.conn.execute(
            "SELECT payment_date, amount, currency FROM payments WHERE contract_id = ?", (row["id"],)
        ).fetchone()) == ("2026-02-05", 100, "RUB")
        assert len(list(output_path.rglob("*.docx"))) == 1
    finally:
        db.close()


def test_selected_documents_can_share_a_name(tmp_path, monkeypatch):
    paths = tuple(tmp_path / name / "contract.docx" for name in ("one", "two"))
    for path in paths:
        _write_document(path, f"Текст договора для проекта {path.parent.name}")
    database_path = tmp_path / "registry.db"
    monkeypatch.setattr(
        controller_module,
        "extract_metadata",
        lambda *_args, **_kwargs: ContractMetadata(contract_type="Договор поставки"),
    )
    controller = Controller(Config())
    try:
        stats = controller.process_archive(
            (*paths, paths[0]), output_dir_override=tmp_path / "output", db_path_override=database_path,
        )
    finally:
        controller.close()

    assert (stats["done"], stats["skipped"]) == (2, 1)
    db = Database(database_path)
    try:
        assert {row[0] for row in db.conn.execute("SELECT original_path FROM contracts")} == {str(path) for path in paths}
    finally:
        db.close()

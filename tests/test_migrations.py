"""Тесты версионированных миграций схемы БД (FUND-01)."""
import sqlite3
from pathlib import Path

import pytest

from modules.database import Database


@pytest.fixture
def tmp_db(tmp_path) -> Path:
    """Путь к временной БД (файл не создан)."""
    return tmp_path / "test.db"


def test_fresh_db(tmp_db):
    """Создание на пустом месте — нет ошибок, schema_migrations существует."""
    db = Database(tmp_db)
    db.close()
    conn = sqlite3.connect(str(tmp_db))
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    )
    assert cursor.fetchone() is not None, "Таблица schema_migrations не создана"
    conn.close()


def test_v04_upgrade_preserves_rows(tmp_db):
    """Апгрейд с v0.4-базы: существующие строки сохраняются, новые столбцы добавлены."""
    # Создать v0.4-like базу: без schema_migrations, без review_status/lawyer_comment
    conn = sqlite3.connect(str(tmp_db))
    conn.execute("""
        CREATE TABLE contracts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_path TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT UNIQUE,
            status TEXT DEFAULT 'pending'
        )
    """)
    conn.execute(
        "INSERT INTO contracts (original_path, filename, file_hash, status) "
        "VALUES ('test.pdf', 'test.pdf', 'abc123', 'done')"
    )
    conn.commit()
    conn.close()

    # Открыть через Database — должна применить миграцию
    db = Database(tmp_db)
    db.close()

    conn = sqlite3.connect(str(tmp_db))
    row = conn.execute("SELECT * FROM contracts WHERE file_hash='abc123'").fetchone()
    assert row is not None, "Строка потеряна при миграции"

    # Новые столбцы добавлены
    cols = {d[1] for d in conn.execute("PRAGMA table_info(contracts)").fetchall()}
    assert "review_status" in cols, "review_status не добавлен"
    assert "lawyer_comment" in cols, "lawyer_comment не добавлен"
    conn.close()


def test_backup_created(tmp_db):
    """На непустой БД перед миграцией создаётся backup-файл."""
    # Создать непустую БД (без schema_migrations — триггер для backup)
    conn = sqlite3.connect(str(tmp_db))
    conn.execute("""
        CREATE TABLE contracts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_path TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_hash TEXT UNIQUE,
            status TEXT DEFAULT 'pending'
        )
    """)
    conn.execute(
        "INSERT INTO contracts (original_path, filename, file_hash, status) "
        "VALUES ('x.pdf', 'x.pdf', 'deadbeef', 'done')"
    )
    conn.commit()
    conn.close()

    db = Database(tmp_db)
    db.close()

    backups = list(tmp_db.parent.glob(f"{tmp_db.stem}_backup_*.sqlite"))
    assert len(backups) >= 1, f"Backup не создан. Файлы в папке: {list(tmp_db.parent.iterdir())}"
    backup = sqlite3.connect(backups[0])
    try:
        assert backup.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        assert backup.execute("SELECT filename FROM contracts").fetchone()[0] == "x.pdf"
    finally:
        backup.close()


def test_idempotent(tmp_db):
    """Открыть БД дважды — в schema_migrations ровно одна запись version=1."""
    db = Database(tmp_db)
    db.close()
    db2 = Database(tmp_db)
    db2.close()

    conn = sqlite3.connect(str(tmp_db))
    count = conn.execute(
        "SELECT COUNT(*) FROM schema_migrations WHERE version=1"
    ).fetchone()[0]
    conn.close()
    assert count == 1, f"Ожидалась 1 запись v1 в schema_migrations, найдено {count}"


def test_failed_migration_rolls_back_schema_and_version(tmp_db, monkeypatch):
    import modules.database as database

    db = Database(tmp_db)
    db.close()

    def broken_migration(connection):
        connection.execute("ALTER TABLE contracts ADD COLUMN incomplete TEXT")
        raise sqlite3.OperationalError("simulated migration failure")

    version = len(database._MIGRATIONS) + 1
    monkeypatch.setattr(database, "_MIGRATIONS", (*database._MIGRATIONS, broken_migration))
    with pytest.raises(sqlite3.OperationalError, match="simulated migration failure"):
        Database(tmp_db)

    conn = sqlite3.connect(tmp_db)
    try:
        assert "incomplete" not in {row[1] for row in conn.execute("PRAGMA table_info(contracts)")}
        assert conn.execute("SELECT 1 FROM schema_migrations WHERE version = ?", (version,)).fetchone() is None
    finally:
        conn.close()


def test_full_text_search_tracks_updates_and_deletes(tmp_db):
    db = Database(tmp_db)
    try:
        with db.conn:
            cursor = db.conn.execute(
                "INSERT INTO contracts (original_path, filename, full_text) VALUES (?, ?, ?)",
                ("/test.docx", "test.docx", "Стороны согласовали ежемесячную предоплату за услуги"),
            )
            contract_id = cursor.lastrowid
        assert "предоплату" in db.search_contract_text("ЕЖЕМЕСЯЧНУЮ ПРЕДОПЛАТУ")[contract_id]

        with db.conn:
            db.conn.execute("UPDATE contracts SET full_text = ? WHERE id = ?", ("Оплата после акта", contract_id))
        assert not db.search_contract_text("предоплату")
        assert contract_id in db.search_contract_text("после акта")

        db.delete_contract(contract_id)
        assert not db.search_contract_text("после акта")
    finally:
        db.close()

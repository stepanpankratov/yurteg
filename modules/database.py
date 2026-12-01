"""Модуль работы с SQLite.

Хранит метаданные всех обработанных файлов. Обеспечивает
резюмируемость: при повторном запуске пропускает уже обработанные файлы.
"""
import json
import logging
import re
import sqlite3
import threading
import time
from contextlib import closing, nullcontext
from dataclasses import asdict
from pathlib import Path

from modules.models import ProcessingResult

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS contracts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    original_path TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_hash TEXT UNIQUE,
    status TEXT DEFAULT 'pending',
    error_message TEXT,

    -- Метаданные
    contract_type TEXT,
    counterparty TEXT,
    subject TEXT,
    date_signed TEXT,
    date_start TEXT,
    date_end TEXT,
    amount TEXT,
    special_conditions TEXT,  -- JSON array
    parties TEXT,             -- JSON array
    confidence REAL,

    -- Валидация
    validation_status TEXT,
    validation_warnings TEXT,  -- JSON array
    validation_score REAL,

    -- Системные
    organized_path TEXT,
    processed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    model_used TEXT
);
"""

_PROCESSING_ERRORS_SCHEMA = """
CREATE TABLE IF NOT EXISTS processing_errors (
    id INTEGER PRIMARY KEY,
    contract_id INTEGER NOT NULL REFERENCES contracts(id) ON DELETE CASCADE,
    error_message TEXT,
    attempted_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_file_hash ON contracts(file_hash)",
    "CREATE INDEX IF NOT EXISTS idx_status ON contracts(status)",
    "CREATE INDEX IF NOT EXISTS idx_contract_type ON contracts(contract_type)",
]


def _backup_database(db_path: Path, conn: sqlite3.Connection) -> Path:
    backup = db_path.with_name(f"{db_path.stem}_backup_{time.time_ns()}.sqlite")
    try:
        with closing(sqlite3.connect(backup)) as destination:
            conn.backup(destination)
    except sqlite3.Error:
        backup.unlink(missing_ok=True)
        raise
    logger.info("DB backup создан: %s", backup)
    return backup


def _add_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, definition in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")


def _migrate_v1_review_columns(conn: sqlite3.Connection) -> None:
    _add_columns(conn, "contracts", {"review_status": "TEXT DEFAULT 'not_reviewed'", "lawyer_comment": "TEXT DEFAULT ''"})


def _migrate_v2_lifecycle_columns(conn: sqlite3.Connection) -> None:
    _add_columns(conn, "contracts", {"manual_status": 'TEXT', "warning_days": 'INTEGER'})


def _migrate_v3_embeddings(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS embeddings (
            contract_id INTEGER NOT NULL REFERENCES contracts(id) ON DELETE CASCADE,
            vector BLOB NOT NULL,
            model_version TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (contract_id)
        )
    """)


def _migrate_v4_document_versions(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS document_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            contract_group_id INTEGER NOT NULL,
            contract_id INTEGER NOT NULL REFERENCES contracts(id),
            version_number INTEGER NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            linked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            link_method TEXT NOT NULL
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_versions_group ON document_versions(contract_group_id)"
    )


def _migrate_v5_payments(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS payments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            contract_id INTEGER NOT NULL REFERENCES contracts(id) ON DELETE CASCADE,
            payment_date TEXT NOT NULL,
            amount REAL NOT NULL,
            direction TEXT NOT NULL,
            is_periodic INTEGER DEFAULT 0,
            frequency TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_payments_date ON payments(payment_date)"
    )


def _migrate_v6_templates(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS templates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            contract_type TEXT NOT NULL,
            name TEXT NOT NULL,
            original_path TEXT,
            content_text TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_active INTEGER DEFAULT 1
        )
    """)


def _migrate_v7_payment_columns(conn: sqlite3.Connection) -> None:
    _add_columns(conn, "contracts", {"payment_amount": 'REAL', "payment_frequency": 'TEXT', "payment_direction": 'TEXT'})


def _migrate_v8_template_embeddings(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS template_embeddings (
            template_id   INTEGER NOT NULL REFERENCES templates(id) ON DELETE CASCADE,
            file_hash     TEXT NOT NULL,
            vector        BLOB NOT NULL,
            model_version TEXT NOT NULL,
            created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (template_id)
        )
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_tmpl_emb_hash ON template_embeddings(file_hash)"
    )


def _migrate_v9_full_text(conn: sqlite3.Connection) -> None:
    _add_columns(conn, "contracts", {"full_text": 'TEXT'})


def _migrate_v10_contract_number(conn: sqlite3.Connection) -> None:
    _add_columns(conn, "contracts", {"contract_number": 'TEXT'})


def _migrate_v11_was_truncated(conn: sqlite3.Connection) -> None:
    _add_columns(conn, "contracts", {"was_truncated": 'INTEGER DEFAULT 0'})


_LEGACY_MIGRATIONS = (
    _migrate_v1_review_columns,
    _migrate_v2_lifecycle_columns,
    _migrate_v3_embeddings,
    _migrate_v4_document_versions,
    _migrate_v5_payments,
    _migrate_v6_templates,
    _migrate_v7_payment_columns,
    _migrate_v8_template_embeddings,
    _migrate_v9_full_text,
    _migrate_v10_contract_number,
    _migrate_v11_was_truncated,
)


def _migrate_v12_payment_evidence(conn: sqlite3.Connection) -> None:
    # Repair databases whose previous migration runner suppressed a DDL error.
    _add_columns(conn, "contracts", {
        "error_message": "TEXT",
        "contract_type": "TEXT",
        "counterparty": "TEXT",
        "subject": "TEXT",
        "date_signed": "TEXT",
        "date_start": "TEXT",
        "date_end": "TEXT",
        "amount": "TEXT",
        "special_conditions": "TEXT",
        "parties": "TEXT",
        "confidence": "REAL",
        "validation_status": "TEXT",
        "validation_warnings": "TEXT",
        "validation_score": "REAL",
        "organized_path": "TEXT",
        "processed_at": "TIMESTAMP",
        "model_used": "TEXT",
        "payment_terms": "TEXT",
        "payment_currency": "TEXT",
    })
    for migrate in _LEGACY_MIGRATIONS:
        migrate(conn)
    _add_columns(conn, "payments", {"currency": "TEXT"})


def _migrate_v13_document_search(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE VIRTUAL TABLE IF NOT EXISTS contract_search
        USING fts5(full_text, content='contracts', content_rowid='id', tokenize='unicode61')
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS contract_search_insert AFTER INSERT ON contracts BEGIN
            INSERT INTO contract_search (rowid, full_text) VALUES (NEW.id, NEW.full_text);
        END
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS contract_search_update AFTER UPDATE OF full_text ON contracts BEGIN
            INSERT INTO contract_search (contract_search, rowid, full_text)
            VALUES ('delete', OLD.id, OLD.full_text);
            INSERT INTO contract_search (rowid, full_text) VALUES (NEW.id, NEW.full_text);
        END
    """)
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS contract_search_delete AFTER DELETE ON contracts BEGIN
            INSERT INTO contract_search (contract_search, rowid, full_text)
            VALUES ('delete', OLD.id, OLD.full_text);
        END
    """)
    conn.execute("INSERT INTO contract_search (contract_search) VALUES ('rebuild')")


def _migrate_v14_field_review(conn: sqlite3.Connection) -> None:
    _add_columns(conn, "contracts", {
        "validation_findings": "TEXT",
        "validation_confirmed_fields": "TEXT",
    })


_MIGRATIONS = (
    *_LEGACY_MIGRATIONS, _migrate_v12_payment_evidence, _migrate_v13_document_search,
    _migrate_v14_field_review,
)


def decode_json_array(raw: str | None) -> list:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table_name,)
    ).fetchone() is not None


def _applied_migrations(conn: sqlite3.Connection) -> set[int]:
    if not _table_exists(conn, "schema_migrations"):
        return set()
    return {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}


def _run_migrations(db_path: Path, conn: sqlite3.Connection) -> None:
    if _table_exists(conn, "contracts") and set(range(1, len(_MIGRATIONS) + 1)) - _applied_migrations(conn):
        _backup_database(db_path, conn)

    conn.execute("BEGIN IMMEDIATE")
    with conn:
        conn.execute(_SCHEMA)
        conn.execute(_PROCESSING_ERRORS_SCHEMA)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
        """)
        applied = _applied_migrations(conn)
        for version, migrate in enumerate(_MIGRATIONS, start=1):
            if version in applied:
                continue
            migrate(conn)
            conn.execute("INSERT INTO schema_migrations (version) VALUES (?)", (version,))
        for index_sql in _INDEXES:
            conn.execute(index_sql)


class Database:
    """CRUD-обёртка над SQLite для хранения результатов обработки."""

    def __init__(self, db_path: Path) -> None:
        """Создаёт/открывает БД. Автоматически создаёт таблицы если их нет."""
        self.db_path = db_path
        self.lock = threading.RLock()
        db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.row_factory = sqlite3.Row
        try:
            _run_migrations(self.db_path, self.conn)
        except Exception:
            self.conn.close()
            raise

        logger.info("БД открыта: %s", db_path)

    def is_processed(self, file_hash: str) -> bool:
        """True если файл с таким хешем уже обработан (status=done)."""
        with self.lock:
            cursor = self.conn.execute(
                "SELECT 1 FROM contracts WHERE file_hash = ? AND status = 'done'",
                (file_hash,),
            )
            return cursor.fetchone() is not None

    def search_contract_text(self, search: str) -> dict[int, str]:
        """Find a phrase in extracted text and return its surrounding words."""
        words = re.findall(r"[^\W_]+", search)
        if not words:
            return {}
        phrase = '"' + " ".join(words) + '"'
        with self.lock:
            return dict(self.conn.execute(
                "SELECT rowid, snippet(contract_search, 0, '', '', ' … ', 24) "
                "FROM contract_search WHERE contract_search MATCH ?",
                (phrase,),
            ).fetchall())

    def save_result(self, result: ProcessingResult, *, commit: bool = True) -> int:
        """Save the result by hash and record failures without replacing a successful card."""
        m = result.metadata
        v = result.validation

        data = (
            str(result.file_info.path),
            result.file_info.filename,
            result.file_info.file_hash,
            result.status,
            result.error_message,
            m.contract_type if m else None,
            m.counterparty if m else None,
            m.subject if m else None,
            m.date_signed if m else None,
            m.date_start if m else None,
            m.date_end if m else None,
            m.amount if m else None,
            json.dumps(m.special_conditions or [], ensure_ascii=False) if m else None,
            json.dumps(m.parties or [], ensure_ascii=False) if m else None,
            m.confidence if m else None,
            v.status if v else None,
            json.dumps(v.warnings, ensure_ascii=False) if v else None,
            v.score if v else None,
            json.dumps([asdict(finding) for finding in v.findings], ensure_ascii=False) if v else None,
            json.dumps(v.confirmed_fields) if v else None,
            str(result.organized_path) if result.organized_path else None,
            result.model_used,
            m.payment_amount if m else None,
            m.payment_frequency if m else None,
            m.payment_direction if m else None,
            m.payment_terms if m else None,
            m.payment_currency if m else None,
            result.full_text,
            m.contract_number if m else None,
            1 if (result.text and result.text.was_truncated) else 0,
        )

        with self.lock, (self.conn if commit else nullcontext()):
            self.conn.execute(
                """
                INSERT INTO contracts
                (original_path, filename, file_hash, status, error_message,
                 contract_type, counterparty, subject, date_signed, date_start, date_end,
                 amount, special_conditions, parties, confidence,
                 validation_status, validation_warnings, validation_score, validation_findings, validation_confirmed_fields,
                 organized_path, model_used,
                 payment_amount, payment_frequency, payment_direction, payment_terms, payment_currency,
                 full_text, contract_number, was_truncated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_hash) DO UPDATE SET
                  original_path = excluded.original_path,
                  filename = excluded.filename,
                  status = excluded.status,
                  error_message = excluded.error_message,
                  contract_type = excluded.contract_type,
                  counterparty = excluded.counterparty,
                  subject = excluded.subject,
                  date_signed = excluded.date_signed,
                  date_start = excluded.date_start,
                  date_end = excluded.date_end,
                  amount = excluded.amount,
                  special_conditions = excluded.special_conditions,
                  parties = excluded.parties,
                  confidence = excluded.confidence,
                  validation_status = excluded.validation_status,
                  validation_warnings = excluded.validation_warnings,
                  validation_score = excluded.validation_score,
                  validation_findings = excluded.validation_findings,
                  validation_confirmed_fields = excluded.validation_confirmed_fields,
                  organized_path = excluded.organized_path,
                  model_used = excluded.model_used,
                  payment_amount = excluded.payment_amount,
                  payment_frequency = excluded.payment_frequency,
                  payment_direction = excluded.payment_direction,
                  payment_terms = excluded.payment_terms,
                  payment_currency = excluded.payment_currency,
                  full_text = excluded.full_text,
                  contract_number = excluded.contract_number,
                  was_truncated = excluded.was_truncated,
                  processed_at = CURRENT_TIMESTAMP
                WHERE excluded.status = 'done' OR contracts.status IS NOT 'done'
                """,
                data,
            )
            contract_id = self.conn.execute(
                "SELECT id FROM contracts WHERE file_hash = ?", (result.file_info.file_hash,)
            ).fetchone()[0]
            if result.status == "error":
                self.conn.execute(
                    "INSERT INTO processing_errors (contract_id, error_message) VALUES (?, ?)",
                    (contract_id, result.error_message),
                )
        logger.debug("Сохранён: %s (статус=%s)", result.file_info.filename, result.status)
        return contract_id

    def get_contract_by_id(self, contract_id: int) -> dict | None:
        """Возвращает один контракт по ID с десериализованными JSON-полями."""
        with self.lock:
            row = self.conn.execute(
                "SELECT * FROM contracts WHERE id = ?", (contract_id,)
            ).fetchone()
        if row is None:
            return None
        d = dict(row)
        for field in (
            "special_conditions", "parties", "validation_warnings", "validation_findings", "validation_confirmed_fields",
        ):
            d[field] = decode_json_array(d.get(field))
        d.setdefault("review_status", "not_reviewed")
        d.setdefault("lawyer_comment", "")
        d.setdefault("manual_status", None)
        return d

    def get_contract_id_by_hash(self, file_hash: str) -> int | None:
        """Возвращает ID контракта по хешу файла."""
        with self.lock:
            row = self.conn.execute(
                "SELECT id FROM contracts WHERE file_hash = ?", (file_hash,)
            ).fetchone()
        return row[0] if row else None

    def get_all_results(self) -> list[dict]:
        """Возвращает все записи как list[dict] с десериализованными JSON-полями.
        Никогда не возвращает sqlite3.Row — safe для прямого использования в UI."""
        with self.lock:
            cursor = self.conn.execute(
                "SELECT * FROM contracts ORDER BY processed_at"
            )
            rows = cursor.fetchall()
        results = []
        for row in rows:
            d = dict(row)
            for field in (
                "special_conditions", "parties", "validation_warnings", "validation_findings", "validation_confirmed_fields",
            ):
                d[field] = decode_json_array(d.get(field))
            # Гарантируем наличие полей v0.3
            d.setdefault("review_status", "not_reviewed")
            d.setdefault("lawyer_comment", "")
            results.append(d)
        return results

    def clear_all(self) -> None:
        """Удаляет все записи. Используется при принудительной переобработке."""
        with self.lock:
            self.conn.execute("DELETE FROM payments")
            self.conn.execute("DELETE FROM document_versions")
            self.conn.execute("DELETE FROM embeddings")
            self.conn.execute("DELETE FROM contracts")
            self.conn.commit()
        logger.info("БД очищена для переобработки")

    def delete_contract(self, contract_id: int) -> bool:
        """Удаляет договор и связанные записи в derived-таблицах."""
        with self.lock:
            exists = self.conn.execute(
                "SELECT 1 FROM contracts WHERE id = ?",
                (contract_id,),
            ).fetchone()
            if exists is None:
                return False
            self.conn.execute("DELETE FROM payments WHERE contract_id = ?", (contract_id,))
            self.conn.execute("DELETE FROM document_versions WHERE contract_id = ?", (contract_id,))
            self.conn.execute("DELETE FROM embeddings WHERE contract_id = ?", (contract_id,))
            self.conn.execute("DELETE FROM contracts WHERE id = ?", (contract_id,))
            self.conn.commit()
        logger.info("Удалён договор id=%d и связанные записи", contract_id)
        return True

    def update_review(self, file_hash: str, review_status: str, comment: str) -> None:
        """Обновляет пометку юриста для файла."""
        with self.lock:
            self.conn.execute(
                "UPDATE contracts SET review_status=?, lawyer_comment=? WHERE file_hash=?",
                (review_status, comment, file_hash),
            )
            self.conn.commit()
        logger.debug("Пометка обновлена: %s → %s", file_hash[:8], review_status)

    def get_stats(self) -> dict:
        """Статистика: {total, done, error, pending}."""
        with self.lock:
            cursor = self.conn.execute(
                """
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) as done,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) as error,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) as pending
                FROM contracts
                """
            )
            row = cursor.fetchone()
        return {
            "total": row["total"] or 0,
            "done": row["done"] or 0,
            "error": row["error"] or 0,
            "pending": row["pending"] or 0,
        }

    def close(self) -> None:
        """Закрывает соединение."""
        self.conn.close()
        logger.info("БД закрыта")

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *args) -> None:
        self.close()

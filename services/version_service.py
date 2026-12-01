"""Сервис версионирования документов.

Использует sentence-transformers MiniLM-L12-v2 для семантического
сравнения текстов договоров. Вектора кэшируются в SQLite (embeddings table).

Не импортирует streamlit — вызывается из controller и main.py.
"""
import io
import json
import logging
import threading
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from modules.models import ContractMetadata

import numpy as np

from modules.database import Database
from modules.models import DocumentVersion
from runtime_paths import find_offline_asset
from services.redline_service import generate_redline_docx  # noqa: F401 — re-export

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
VERSION_LINK_THRESHOLD = 0.85    # sim >= 0.85 → версия того же договора
TEMPLATE_MATCH_THRESHOLD = 0.92  # sim >= 0.92 → тот же шаблон с другими реквизитами

_model = None
_model_lock = threading.Lock()


def get_embedding_model():
    """Загружает модель один раз (lazy singleton). Thread-safe."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                weights = find_offline_asset("minilm", "model.safetensors")
                if weights is None:
                    raise FileNotFoundError("Локальная модель MiniLM не найдена. Установите сборку с моделями.")
                from sentence_transformers import SentenceTransformer
                logger.info("Загрузка embedding-модели %s...", EMBEDDING_MODEL)
                _model = SentenceTransformer(
                    str(weights.parent),
                    local_files_only=True,
                    trust_remote_code=False,
                    model_kwargs={"use_safetensors": True},
                )
                logger.info("Embedding-модель загружена")
    return _model


def compute_embedding(text: str) -> np.ndarray:
    """Вычисляет 384-мерный вектор для текста. Передаёт полный текст — модель усечёт до max_seq_length."""
    model = get_embedding_model()
    return model.encode(text, normalize_embeddings=True)


def _store_embedding(conn, contract_id: int, vector: np.ndarray) -> None:
    buf = io.BytesIO()
    np.save(buf, vector)
    conn.execute(
        "INSERT OR REPLACE INTO embeddings (contract_id, vector, model_version) VALUES (?,?,?)",
        (contract_id, buf.getvalue(), EMBEDDING_MODEL),
    )
    conn.commit()


def _load_embedding(conn, contract_id: int) -> Optional[np.ndarray]:
    row = conn.execute(
        "SELECT vector, model_version FROM embeddings WHERE contract_id=?",
        (contract_id,),
    ).fetchone()
    if row is None or len(row) < 2:
        return None
    # Если модель изменилась — вернуть None для пересчёта
    if row[1] != EMBEDDING_MODEL:
        return None
    return np.load(io.BytesIO(row[0]))


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def ensure_embedding(db: Database, contract_id: int, text: str) -> np.ndarray:
    """Возвращает кэшированный вектор или вычисляет и сохраняет новый. Thread-safe."""
    with db.lock:
        cached = _load_embedding(db.conn, contract_id)
        if cached is not None:
            return cached
    vector = compute_embedding(text)
    with db.lock:
        cached = _load_embedding(db.conn, contract_id)
        if cached is not None:
            return cached
        _store_embedding(db.conn, contract_id, vector)
    return vector


def _match_key(value: str | None) -> str:
    return " ".join(value.casefold().split()) if isinstance(value, str) else ""


def _number_key(value: str | None) -> str:
    number = _match_key(value).removeprefix("№")
    alphanumeric = "".join(character for character in number if character.isalnum())
    if alphanumeric in {"", "бн", "безномера", "bn", "na", "нет", "none", "null"}:
        return ""
    return number.replace(" ", "")


_PARTY_QUOTES = str.maketrans("", "", '«»„“”"')


def _party_keys(values: object) -> set[str]:
    if not isinstance(values, list):
        return set()
    return {
        key
        for value in values
        if isinstance(value, str) and (key := _match_key(value.translate(_PARTY_QUOTES)))
    }


def _stored_party_keys(value: str | None) -> set[str]:
    try:
        return _party_keys(json.loads(value)) if value else set()
    except (ValueError, TypeError):
        return set()


def find_version_match(
    db: Database,
    contract_id: int,
    text: str,
    contract_number: Optional[str] = None,
    parties: Optional[list[str]] = None,
    contract_type: Optional[str] = None,
    counterparty: Optional[str] = None,
) -> Optional[int]:
    """Находит единственную группу с теми же сторонами и типом договора.

    Сначала проверяет номер, затем сходство текстов. При конкурирующих
    совпадениях возвращает None. Параметр counterparty сохранён для старых вызовов.
    """
    with db.lock:
        current = db.conn.execute(
            "SELECT contract_type, parties, contract_number FROM contracts WHERE id = ?", (contract_id,),
        ).fetchone()
        if current is None:
            return None

        type_key = _match_key(contract_type or current["contract_type"])
        party_keys = _stored_party_keys(current["parties"]) if parties is None else _party_keys(parties)
        if not type_key or not party_keys:
            return None

        candidates = db.conn.execute(
            """
            SELECT c.id, dv.contract_group_id, c.contract_number, c.parties, c.contract_type
            FROM contracts c
            JOIN document_versions dv ON dv.contract_id = c.id
            WHERE c.id != ? AND c.status = 'done'
            """,
            (contract_id,),
        ).fetchall()

    candidates = [
        (candidate_id, group_id, _number_key(candidate_number))
        for candidate_id, group_id, candidate_number, stored_parties, candidate_type in candidates
        if _match_key(candidate_type) == type_key and _stored_party_keys(stored_parties) == party_keys
    ]
    number_key = _number_key(contract_number if contract_number is not None else current["contract_number"])
    if number_key:
        exact_groups = {group_id for _, group_id, number in candidates if number == number_key}
        if exact_groups:
            return next(iter(exact_groups)) if len(exact_groups) == 1 else None

    if not text.strip():
        return None

    matching_groups: set[int] = set()
    new_vector = None
    for candidate_id, group_id, _ in candidates:
        if group_id in matching_groups:
            continue
        try:
            with db.lock:
                candidate_vector = _load_embedding(db.conn, candidate_id)
                candidate_text = None
                if candidate_vector is None:
                    row = db.conn.execute("SELECT full_text FROM contracts WHERE id = ?", (candidate_id,)).fetchone()
                    candidate_text = row[0] if row is not None else None
            if candidate_vector is None:
                if not candidate_text or not candidate_text.strip():
                    continue
                candidate_vector = ensure_embedding(db, candidate_id, candidate_text)
            if new_vector is None:
                new_vector = ensure_embedding(db, contract_id, text)
            similarity = _cosine_sim(new_vector, candidate_vector)
        except Exception:
            logger.warning("Не удалось вычислить векторы для подбора версии", exc_info=True)
            return None
        if similarity >= VERSION_LINK_THRESHOLD:
            matching_groups.add(group_id)
            if len(matching_groups) > 1:
                return None

    return next(iter(matching_groups), None)


def _group_rows_in_document_order(db: Database, group_id: int):
    """Возвращает группу в порядке дат документов. Вызывающая сторона держит db.lock."""
    return db.conn.execute(
        """SELECT dv.id, dv.contract_group_id, dv.contract_id, dv.version_number,
                  dv.link_method, dv.created_at, dv.linked_at,
                  CASE
                      WHEN date(c.date_signed, '+0 days') = c.date_signed THEN c.date_signed
                      WHEN date(c.date_start, '+0 days') = c.date_start THEN c.date_start
                  END AS document_date
           FROM document_versions dv
           JOIN contracts c ON c.id = dv.contract_id
           WHERE dv.contract_group_id = ?
           ORDER BY document_date IS NULL, document_date, c.filename COLLATE NOCASE,
                    c.file_hash, c.id, dv.id""",
        (group_id,),
    ).fetchall()


def link_versions(
    db: Database,
    contract_id: int,
    group_id: Optional[int],
    link_method: str = "auto_embedding",
) -> int:
    """Связывает документ с группой версий или создаёт новую группу.

    Returns: contract_group_id (существующий или новый)
    """
    with db.lock, db.conn:
        db.conn.execute(
            """INSERT INTO document_versions
               (contract_group_id, contract_id, version_number, link_method)
               SELECT ?, ?, 1, ?
               WHERE NOT EXISTS (SELECT 1 FROM document_versions WHERE contract_id = ?)""",
            (contract_id if group_id is None else group_id, contract_id, link_method, contract_id),
        )
        effective_group_id = db.conn.execute(
            "SELECT contract_group_id FROM document_versions WHERE contract_id = ? ORDER BY id LIMIT 1",
            (contract_id,),
        ).fetchone()[0]
        ordered_rows = _group_rows_in_document_order(db, effective_group_id)
        db.conn.executemany(
            "UPDATE document_versions SET version_number = ? WHERE id = ?",
            [(number, row["id"]) for number, row in enumerate(ordered_rows, 1) if number != row["version_number"]],
        )

    return effective_group_id


def diff_versions(
    meta_old: "ContractMetadata",
    meta_new: "ContractMetadata",
) -> list[dict]:
    """Сравнивает метаданные двух версий договора.

    Returns: список изменений, каждое:
        {"field": "Контрагент", "old": "...", "new": "...", "changed": True/False}
    """
    from dataclasses import asdict
    from modules.models import ContractMetadata  # noqa: F401 (type hint import)

    _DIFF_FIELDS = [
        ("contract_type",     "Тип договора"),
        ("counterparty",      "Контрагент"),
        ("subject",           "Предмет"),
        ("date_signed",       "Дата подписания"),
        ("date_start",        "Дата начала"),
        ("date_end",          "Дата окончания"),
        ("amount",            "Сумма"),
        ("payment_amount",    "Сумма платежа"),
        ("payment_frequency", "Периодичность"),
        ("payment_direction", "Направление платежа"),
    ]

    old_d = asdict(meta_old)
    new_d = asdict(meta_new)
    result = []
    for field_key, field_label in _DIFF_FIELDS:
        old_val = str(old_d.get(field_key) or "—")
        new_val = str(new_d.get(field_key) or "—")
        result.append({
            "field": field_label,
            "old": old_val,
            "new": new_val,
            "changed": old_val != new_val,
        })
    return result



def get_version_group(db: Database, contract_id: int) -> list[DocumentVersion]:
    """Возвращает все версии договора в порядке дат, в том числе из старых баз."""
    with db.lock:
        # Найти group_id для этого contract_id
        row = db.conn.execute(
            "SELECT contract_group_id FROM document_versions WHERE contract_id = ? ORDER BY id LIMIT 1",
            (contract_id,),
        ).fetchone()
        if row is None:
            return []
        rows = _group_rows_in_document_order(db, row[0])

    return [
        DocumentVersion(
            id=r[0], contract_group_id=r[1], contract_id=r[2],
            version_number=number, link_method=r[4],
            created_at=r[5], linked_at=r[6],
        )
        for number, r in enumerate(rows, 1)
    ]

"""Контроллер пайплайна обработки.

Извлекает текст, запрашивает метаданные у локальной модели и сохраняет
результат в реестре. Запросы к модели выполняются параллельно.
"""
import logging
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from config import Config
from modules.ai_extractor import extract_metadata
from modules.database import Database
from modules.extractor import extract_text
from modules.field_review import check_fields
from modules.models import ContractMetadata, ProcessingResult, ValidationResult
from modules.organizer import organize_file, prepare_output_directory
from modules.scanner import scan_directory, scan_files
from providers import get_provider
from services.client_manager import ClientManager
from services.payment_service import payment_review_reason, save_payments
from services.version_service import find_version_match, link_versions

logger = logging.getLogger(__name__)


class Controller:
    """Оркестратор пайплайна обработки архива договоров."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._provider = get_provider(config)

    def close(self) -> None:
        """Закрывает соединение с локальной моделью."""
        self._provider.close()

    def process_archive(
        self,
        source_dir: Path | tuple[Path, ...],
        grouping: str = "both",
        force_reprocess: bool = False,
        on_progress: Optional[Callable[[int, int, str], None]] = None,
        on_file_done: Optional[Callable[[ProcessingResult], None]] = None,
        output_dir_override: Optional[Path] = None,
        db_path_override: Optional[Path] = None,
    ) -> dict:
        """Обрабатывает весь архив.

        Args:
            source_dir: папка или выбранные документы
            grouping: режим группировки ("type" | "counterparty" | "both")
            force_reprocess: игнорировать кэш и обработать все файлы заново
            on_progress: callback(current, total, message) для UI
            on_file_done: callback(result) после обработки каждого файла
            output_dir_override: выбранная выходная папка

        Returns:
            dict: {total, done, errors, skipped, output_dir, report_path}
                  report_path: None (Excel reporter удалён в v0.9)
        """
        selected_files = source_dir if isinstance(source_dir, tuple) else None
        if selected_files is not None:
            if not selected_files:
                raise ValueError("Выберите хотя бы один документ")
            source_dir = selected_files[0].parent

        if output_dir_override:
            output_dir = output_dir_override
            output_dir.mkdir(parents=True, exist_ok=True)
        else:
            output_dir = prepare_output_directory(source_dir, self.config, selected_files)
        _notify(on_progress, 0, 0, f"Выходная папка: {output_dir}")

        # 2. Инициализировать БД
        db = Database(db_path_override or (output_dir / "yurteg.db"))

        try:
            stats = self._run_pipeline(
                source_dir, output_dir, db, grouping, force_reprocess,
                on_progress, on_file_done, selected_files,
            )
        finally:
            db.close()

        return stats

    def _run_pipeline(
        self,
        source_dir: Path,
        output_dir: Path,
        db: Database,
        grouping: str,
        force_reprocess: bool,
        on_progress: Optional[Callable],
        on_file_done: Optional[Callable],
        selected_files: tuple[Path, ...] | None = None,
    ) -> dict:
        """Основная логика пайплайна.

        Этапы:
          A) Извлечение текста
          B) Запросы к локальной модели через ThreadPoolExecutor
          C) Организация файла и запись в SQLite
        """
        # 3. Сканировать файлы
        _notify(on_progress, 0, 0, "Сканирование файлов...")
        files = (
            scan_files(selected_files, self.config) if selected_files is not None
            else scan_directory(source_dir, self.config)
        )
        total = len(files)
        _notify(on_progress, 0, total, f"Найдено {total} файлов")

        if total == 0:
            return {
                "total": 0, "done": 0, "errors": 0, "skipped": 0,
                "output_dir": output_dir, "report_path": None,
            }

        unique_files = {}
        for file in files:
            unique_files.setdefault(file.file_hash, file)
        new_files = [
            file for file in unique_files.values()
            if force_reprocess or not db.is_processed(file.file_hash)
        ]
        skipped = total - len(new_files)
        if skipped:
            _notify(on_progress, skipped, total, f"Пропущено {skipped} повторов")

        done = 0
        errors = 0
        remaining = iter(new_files)
        _notify(on_progress, skipped, total, "AI-анализ договоров...")

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            futures = {}

            def submit_next() -> None:
                file = next(remaining, None)
                if file is not None:
                    result = ProcessingResult(file_info=file, status="processing")
                    futures[executor.submit(self._analyze_document, result)] = result

            for _ in range(self.config.max_workers):
                submit_next()
            while futures:
                completed, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in completed:
                    result = futures.pop(future)
                    submit_next()
                    created_copy = None
                    try:
                        metadata = future.result()
                        result.metadata = metadata
                        warnings = []
                        if not metadata.contract_type:
                            warnings.append("Проверьте тип документа")
                        if payment_warning := payment_review_reason(metadata):
                            warnings.append(payment_warning)
                        findings, confirmed_fields = check_fields(metadata, result.full_text or "")
                        score = metadata.confidence or None
                        needs_review = warnings or findings or (score is not None and score < self.config.confidence_low)
                        if needs_review or confirmed_fields:
                            result.validation = ValidationResult(
                                status="warning" if needs_review else "ok",
                                warnings=warnings,
                                score=score,
                                findings=findings,
                                confirmed_fields=confirmed_fields,
                            )
                        result.model_used = self.config.active_model
                        if result.text and len(result.full_text or "") > 30_000:
                            result.text.was_truncated = True

                        previous_id = db.get_contract_id_by_hash(result.file_info.file_hash)
                        previous = db.get_contract_by_id(previous_id) if previous_id else None
                        old_path = previous.get("organized_path") if previous else None
                        if old_path and Path(old_path).is_file():
                            result.organized_path = Path(old_path)
                        else:
                            created_copy = organize_file(result, output_dir, grouping)
                            result.organized_path = created_copy

                        result.status = "done"
                        result.processed_at = datetime.now()
                        with db.lock, db.conn:
                            contract_id = db.save_result(result, commit=False)
                            save_payments(db, contract_id, metadata, commit=False)
                        done += 1

                    except Exception as e:
                        logger.error("AI ошибка: %s — %s", result.file_info.filename, e, exc_info=True)
                        result.status = "error"
                        result.error_message = str(e)
                        if created_copy is not None:
                            try:
                                created_copy.unlink()
                            except OSError:
                                logger.warning("Не удалось удалить копию после сбоя: %s", created_copy)
                        result.organized_path = None
                        db.save_result(result)
                        errors += 1

                    # Версионирование: связываем с предыдущей версией если есть (non-blocking)
                    if result.status == "done" and result.metadata and result.text:
                        try:
                            group_id = find_version_match(
                                db, contract_id, result.text.text,
                                contract_number=result.metadata.contract_number,
                                parties=result.metadata.parties,
                                contract_type=result.metadata.contract_type,
                            )
                            link_versions(db, contract_id, group_id, link_method="auto_embedding")
                        except Exception as _ve:
                            logger.warning(
                                "Версионирование не удалось для %s: %s",
                                result.file_info.filename, _ve,
                            )

                    if on_file_done:
                        on_file_done(result)
                    _notify(on_progress, skipped + done + errors, total,
                            f"Обработка: {result.file_info.filename}")

        report_path = None  # Excel reporter удалён в v0.9

        stats = {
            "total": total,
            "done": done,
            "errors": errors,
            "skipped": skipped,
            "output_dir": output_dir,
            "report_path": report_path,
        }
        _notify(on_progress, total, total,
                f"Готово! Обработано: {done}, ошибок: {errors}, "
                f"пропущено: {skipped}")
        return stats


    def _analyze_document(self, result: ProcessingResult) -> ContractMetadata:
        text = extract_text(result.file_info)
        result.text = text
        result.full_text = text.text
        if text.extraction_method == "failed" or not text.text.strip():
            raise ValueError("Не удалось извлечь текст")
        if text.is_scanned:
            raise ValueError("Сканированный PDF — требует OCR")
        return extract_metadata(text.text, self.config, provider=self._provider)


def auto_bind_results(
    results: list[ProcessingResult],
    client_manager: ClientManager,
) -> dict:
    """Автопривязка обработанных документов к клиентам по имени контрагента.

    Для каждого успешно обработанного документа с заполненным полем counterparty
    вызывает client_manager.find_client_by_counterparty() и группирует результаты.

    Returns:
        {
            "bindings": {"Client A": ["file1.pdf", "file2.pdf"], ...},
            "unmatched": ["file3.pdf", ...],
            "total": int,
            "success": int,
        }
    """
    bindings: dict[str, list[str]] = {}
    unmatched: list[str] = []

    for result in results:
        if not (result.status == "done" and result.metadata and result.metadata.counterparty):
            continue
        matched_client = client_manager.find_client_by_counterparty(
            result.metadata.counterparty
        )
        filename = result.file_info.filename
        if matched_client:
            bindings.setdefault(matched_client, []).append(filename)
        else:
            unmatched.append(filename)

    return {
        "bindings": bindings,
        "unmatched": unmatched,
        "total": len(results),
        "success": sum(1 for r in results if r.status == "done"),
    }


def move_record_to_client(
    record_id: int,
    from_db: Database,
    to_db: Database,
) -> bool:
    """Копирует запись договора из одной клиентской БД в другую.

    Используется при подтверждении автопривязки пользователем.
    После успешной вставки удаляет запись из исходной БД.

    Returns:
        True если запись скопирована и удалена, False если запись не найдена.
    """
    try:
        row = from_db.conn.execute(
            "SELECT * FROM contracts WHERE id = ?", (record_id,)
        ).fetchone()
        if not row:
            logger.warning("move_record_to_client: запись %d не найдена", record_id)
            return False
        cols = row.keys()
        data = {k: row[k] for k in cols if k != "id"}
        placeholders = ", ".join(["?"] * len(data))
        columns = ", ".join(data.keys())
        to_db.conn.execute("BEGIN")
        to_db.conn.execute(
            f"INSERT OR IGNORE INTO contracts ({columns}) VALUES ({placeholders})",
            list(data.values()),
        )
        inserted = to_db.conn.execute(
            "SELECT id FROM contracts WHERE file_hash = ?",
            (data["file_hash"],),
        ).fetchone()
        if inserted is None:
            raise RuntimeError("Не удалось записать запись в целевую БД")
        from_db.conn.execute("BEGIN")
        from_db.conn.execute("DELETE FROM contracts WHERE id = ?", (record_id,))
        from_db.conn.commit()
        to_db.conn.commit()
        logger.info(
            "Запись %d перемещена из %s в %s",
            record_id, from_db.db_path.name, to_db.db_path.name,
        )
        return True
    except Exception as exc:
        try:
            from_db.conn.rollback()
        except Exception:
            pass
        try:
            to_db.conn.rollback()
        except Exception:
            pass
        logger.error("move_record_to_client ошибка: %s", exc, exc_info=True)
        return False


def _notify(
    callback: Optional[Callable], current: int, total: int, message: str,
) -> None:
    """Вызывает callback и логирует сообщение."""
    if callback:
        callback(current, total, message)
    logger.info(message)

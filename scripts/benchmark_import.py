"""Measure local import and reimport with an isolated registry."""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import fields
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any

from config import Config
from modules.models import ContractMetadata, ProcessingResult
from services.llama_server import get_llama_manager
from services.pipeline_service import process_archive
from services.version_service import get_embedding_model

_METADATA_FIELDS = {field.name for field in fields(ContractMetadata)}


def _read_golden(path: Path) -> dict[str, dict[str, Any]]:
    golden: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                relative_path = PurePosixPath(row["path"])
                expected = row["fields"]
                if relative_path.is_absolute() or ".." in relative_path.parts:
                    raise ValueError("path должен быть относительным путём внутри каталога")
                if not isinstance(expected, dict) or not expected:
                    raise ValueError("fields должен содержать ожидаемые значения")
                unknown = sorted(expected.keys() - _METADATA_FIELDS)
                if unknown:
                    raise ValueError(f"неизвестные поля метаданных {', '.join(unknown)}")
                key = relative_path.as_posix()
                if key in golden:
                    raise ValueError("повторный путь в разметке")
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path.name}, строка {line_number}: {exc}") from exc
            golden[key] = expected
    return golden


def _measure_import(
    selected: tuple[Path, ...],
    input_dir: Path,
    config: Config,
    output_dir: Path,
    golden: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    first_card: float | None = None
    scores: dict[str, dict[str, int]] = {}
    observed = 0

    def on_file_done(result: ProcessingResult) -> None:
        nonlocal first_card, observed
        if first_card is None and result.status == "done":
            first_card = time.perf_counter() - started
        if golden is None:
            return
        path = result.file_info.path.relative_to(input_dir).as_posix()
        if path not in golden:
            return
        observed += 1
        for field, expected in golden[path].items():
            value = getattr(result.metadata, field, None) if result.status == "done" else None
            counter = scores.setdefault(field, {
                "correct": 0, "missing": 0, "false_positive": 0, "different": 0,
            })
            if isinstance(expected, str) and isinstance(value, str):
                expected = " ".join(expected.casefold().split())
                value = " ".join(value.casefold().split())
            if result.status != "done":
                counter["missing"] += 1
            elif value == expected:
                counter["correct"] += 1
            elif value is None:
                counter["missing"] += 1
            elif expected is None:
                counter["false_positive"] += 1
            else:
                counter["different"] += 1

    result = process_archive(
        selected,
        config,
        on_file_done=on_file_done,
        output_dir_override=output_dir,
        db_path_override=output_dir / "registry.db",
    )
    elapsed = time.perf_counter() - started
    summary = {
        "seconds": round(elapsed, 3),
        "first_card_seconds": round(first_card, 3) if first_card is not None else None,
        "files_per_minute": round(result["total"] * 60 / elapsed, 2),
        "cards_per_minute": round(result["done"] * 60 / elapsed, 2),
        **{key: result[key] for key in ("total", "done", "errors", "skipped")},
    }
    if golden is not None:
        summary["quality"] = {
            "labeled_files": len(golden),
            "observed_files": observed,
            "unobserved_files": len(golden) - observed,
            "fields": scores,
        }
    return summary


def benchmark(
    input_dir: Path,
    config: Config,
    *,
    limit: int | None,
    golden_path: Path | None,
    parallel_slots: int = 1,
) -> dict[str, Any]:
    input_dir = input_dir.resolve(strict=True)
    if not input_dir.is_dir():
        raise ValueError("Укажите каталог документов")
    candidates = sorted(
        path
        for path in input_dir.rglob("*")
        if path.suffix.lower() in config.supported_extensions and path.is_file()
        and not path.is_symlink()
        and not any(
            part.startswith(".") or part == config.output_folder_name
            for part in path.relative_to(input_dir).parts[:-1]
        )
    )
    selected = tuple(candidates[:limit])
    if not selected:
        raise ValueError("В каталоге нет поддерживаемых документов")

    golden = None
    if golden_path is not None:
        labels = _read_golden(golden_path)
        paths = {path.relative_to(input_dir).as_posix() for path in selected}
        golden = {key: value for key, value in labels.items() if key in paths}
        if not golden:
            raise ValueError("Среди выбранных документов нет файлов с разметкой")

    manager = get_llama_manager(config.llama_server_port, parallel_slots=parallel_slots)
    try:
        started = time.perf_counter()
        manager.start()
        local_model_seconds = time.perf_counter() - started
        started = time.perf_counter()
        get_embedding_model()
        embedding_model_seconds = time.perf_counter() - started

        with TemporaryDirectory(prefix="yurteg-benchmark-") as temp_dir:
            output_dir = Path(temp_dir)
            warm_import = _measure_import(selected, input_dir, config, output_dir, golden)
            reimport = _measure_import(selected, input_dir, config, output_dir)
    finally:
        manager.stop()

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "model": config.active_model,
        "workers": config.max_workers,
        "llama_slots": parallel_slots,
        "limit": limit,
        "selected_files": len(selected),
        "startup": {
            "llama_server_seconds": round(local_model_seconds, 3),
            "minilm_seconds": round(embedding_model_seconds, 3),
        },
        "warm_import": warm_import,
        "reimport": reimport,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.benchmark_import",
        description="Измеряет локальный импорт в пустой временный реестр и повторный импорт.",
        epilog='Строка golden JSONL: {"path": "docs/contract.pdf", '
               '"fields": {"date_end": "2027-01-31", "amount": null}}. '
               'Строковые значения сравниваются без учёта регистра и повторных пробелов.',
    )
    parser.add_argument("input_dir", type=Path, help="каталог документов PDF и DOCX")
    parser.add_argument("--limit", type=int, help="предельное число файлов, например 100 или 500")
    parser.add_argument("--golden", type=Path, help="JSONL с ожидаемыми метаданными")
    parser.add_argument("--workers", type=int, default=Config.max_workers)
    parser.add_argument("--slots", type=int, choices=(1, 2), default=1)
    parser.add_argument("--port", type=int, default=18080, help="локальный порт сервера модели")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным")
    if args.workers < 1:
        parser.error("--workers должен быть положительным")
    if not 1 <= args.port <= 65535:
        parser.error("--port должен быть в диапазоне от 1 до 65535")

    logging.basicConfig(level=logging.WARNING)
    try:
        summary = benchmark(
            args.input_dir,
            Config(max_workers=args.workers, llama_server_port=args.port),
            limit=args.limit,
            golden_path=args.golden,
            parallel_slots=args.slots,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

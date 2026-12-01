"""Measure local import and reimport with an isolated registry."""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from dataclasses import fields, replace
from functools import wraps
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any
from unittest.mock import patch

import controller
from config import Config
from modules import ai_extractor
from modules.models import ContractMetadata, ProcessingResult
from modules.postprocessor import _money_values
from providers.llama_server import LlamaServerProvider
from scripts.benchmark_profiles import COMPACT_SYSTEM_PROMPT, COMPACT_USER_PROMPT, extract_known_fields
from services.llama_server import LlamaServerManager
from services.pipeline_service import process_archive
from services.version_service import get_embedding_model

_METADATA_FIELDS = {field.name for field in fields(ContractMetadata)}


def _llama_clock() -> float:
    if hasattr(time, "CLOCK_MONOTONIC"):
        return time.clock_gettime(time.CLOCK_MONOTONIC)
    return time.perf_counter()


@contextmanager
def _measure_stages(profile: str):
    stages = Counter()
    lock = Lock()
    original_analyze = controller.extract_metadata
    original_client_init = LlamaServerProvider.__init__

    def measure(function, stage):
        @wraps(function)
        def timed(*args, **kwargs):
            started = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                with lock:
                    stages[f"{stage}_calls"] += 1
                    stages[f"{stage}_seconds"] += time.perf_counter() - started
        return timed

    def analyze(text: str, config: Config, **kwargs) -> ContractMetadata:
        if profile == "rules" and (metadata := extract_known_fields(text, config)) is not None:
            with lock:
                stages["rules_hits"] += 1
            return metadata
        return original_analyze(text, config, **kwargs)

    def request_started(request) -> None:
        request.extensions["yurteg_benchmark_started"] = time.perf_counter(), _llama_clock()

    def response_received(response) -> None:
        response.read()
        started, llama_started = response.request.extensions["yurteg_benchmark_started"]
        elapsed = time.perf_counter() - started
        # On macOS, llama.cpp's clock includes system sleep while perf_counter pauses.
        interrupted = _llama_clock() - llama_started - elapsed > 0.1
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        timings = payload.get("timings") or {}
        prompt = timings.get("prompt_ms", 0) / 1000
        generation = timings.get("predicted_ms", 0) / 1000
        with lock:
            stages["llama_http_responses"] += 1
            stages["llama_http_seconds"] += elapsed
            if interrupted:
                stages["llama_interrupted_responses"] += 1
            elif timings:
                stages["llama_timing_responses"] += 1
                stages["llama_prompt_seconds"] += prompt
                stages["llama_generation_seconds"] += generation
                stages["llama_queue_and_overhead_seconds"] += max(0, elapsed - prompt - generation)
            stages["llama_prompt_tokens"] += (payload.get("usage") or {}).get("prompt_tokens", 0)

    def init_client(instance, config):
        original_client_init(instance, config)
        instance._client.event_hooks["request"].append(request_started)
        instance._client.event_hooks["response"].append(response_received)

    prompt_overrides = {
        "SYSTEM_PROMPT": COMPACT_SYSTEM_PROMPT,
        "USER_PROMPT_TEMPLATE": COMPACT_USER_PROMPT,
    } if profile == "compact" else {}
    with (
        patch.object(controller, "extract_text", measure(controller.extract_text, "extract_text")),
        patch.object(controller, "extract_metadata", measure(analyze, "analyze")),
        patch.object(LlamaServerProvider, "__init__", init_client),
        patch.multiple(ai_extractor, **prompt_overrides) if prompt_overrides else nullcontext(),
    ):
        yield stages


def _peak_memory() -> dict[str, int]:
    if sys.platform == "win32":
        return {}
    import resource

    unit = 1 if sys.platform == "darwin" else 1024
    return {
        "python_peak_bytes": unit * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "child_peak_bytes": unit * resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }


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
    *,
    profile: str = "full",
    progress: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    first_card: float | None = None
    scores: dict[str, dict[str, int]] = {}
    observed = 0
    corrections = 0
    reported = -1

    def on_progress(done: int, total: int, _message: str) -> None:
        nonlocal reported
        if total and done != reported and (done % 10 == 0 or done == total):
            reported = done
            print(f"{done}/{total} за {time.perf_counter() - started:.1f} с", file=sys.stderr, flush=True)

    def on_file_done(result: ProcessingResult) -> None:
        nonlocal first_card, observed, corrections
        if first_card is None and result.status == "done":
            first_card = time.perf_counter() - started
        if golden is None:
            return
        path = result.file_info.path.relative_to(input_dir).as_posix()
        if path not in golden:
            return
        observed += 1
        needs_correction = False
        for field, expected in golden[path].items():
            value = getattr(result.metadata, field, None) if result.status == "done" else None
            counter = scores.setdefault(field, {
                "correct": 0, "missing": 0, "false_positive": 0, "different": 0,
            })
            if field == "amount" and isinstance(expected, str) and isinstance(value, str) and _money_values(expected):
                expected, value = _money_values(expected), _money_values(value)
            elif isinstance(expected, str) and isinstance(value, str):
                expected = " ".join(expected.casefold().split())
                value = " ".join(value.casefold().split())
            if result.status != "done" or (value is None and expected is not None):
                outcome = "missing"
            elif value == expected:
                outcome = "correct"
            elif expected is None:
                outcome = "false_positive"
            else:
                outcome = "different"
            counter[outcome] += 1
            needs_correction |= outcome != "correct"
        corrections += needs_correction

    with _measure_stages(profile) as stages:
        result = process_archive(
            selected,
            config,
            on_file_done=on_file_done,
            on_progress=on_progress if progress else None,
            output_dir_override=output_dir,
            db_path_override=output_dir / "registry.db",
        )
    elapsed = time.perf_counter() - started
    summary = {
        "seconds": round(elapsed, 3),
        "first_card_seconds": round(first_card, 3) if first_card is not None else None,
        "files_per_minute": round(result["total"] * 60 / elapsed, 2),
        "cards_per_minute": round(result["done"] * 60 / elapsed, 2),
        "stage_totals": {key: round(value, 3) for key, value in stages.items()},
        "extra_llama_responses": max(0, stages["llama_http_responses"] - stages["analyze_calls"] + stages["rules_hits"]),
        **{key: result[key] for key in ("total", "done", "errors", "skipped")},
    }
    if golden is not None:
        summary["quality"] = {
            "labeled_files": len(golden),
            "observed_files": observed,
            "unobserved_files": len(golden) - observed,
            "documents_requiring_corrections": corrections,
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
    profile: str = "full",
    model_path: Path | None = None,
    progress: bool = False,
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

    manager = LlamaServerManager(config.llama_server_port, parallel_slots=parallel_slots, model_path=model_path)
    try:
        started = time.perf_counter()
        manager.start()
        local_model_seconds = time.perf_counter() - started
        config = replace(config, llama_server_port=manager.port, llama_model_filename=manager.ensure_model().name)
        started = time.perf_counter()
        get_embedding_model()
        embedding_model_seconds = time.perf_counter() - started

        with TemporaryDirectory(prefix="yurteg-benchmark-") as temp_dir:
            output_dir = Path(temp_dir)
            warm_import = _measure_import(selected, input_dir, config, output_dir, golden, profile=profile, progress=progress)
            reimport = _measure_import(selected, input_dir, config, output_dir, profile=profile, progress=progress)
    finally:
        manager.stop()

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "model": config.active_model,
        "profile": profile,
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
        "memory": _peak_memory(),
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
    parser.add_argument("--profile", choices=("full", "compact", "rules"), default="full")
    parser.add_argument("--model-file", type=Path, help="локальный GGUF для сравнения моделей")
    parser.add_argument("--progress", action="store_true", help="сообщать ход замера в stderr")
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
            profile=args.profile,
            model_path=args.model_file,
            progress=args.progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

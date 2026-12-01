"""Helpers for desktop startup flow decisions."""

from __future__ import annotations


def should_start_llama_on_startup(settings: dict) -> bool:
    """Return True when regular startup should own llama-server boot."""
    return bool(settings.get("first_run_completed"))


def verify_offline_install() -> None:
    """Run a local import and compare embeddings without opening the desktop UI."""
    from importlib.util import find_spec
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from docx import Document

    from config import Config
    from services.llama_server import get_llama_manager
    from services.pipeline_service import process_archive
    from services.version_service import compute_embedding

    for module in ("app.components.header", "app.pages.registry", "app.pages.document", "app.pages.settings"):
        if find_spec(module) is None:
            raise RuntimeError(f"Missing desktop module: {module}")

    config = Config(max_workers=1)
    manager = get_llama_manager(config.llama_server_port)
    try:
        manager.start()
        with TemporaryDirectory(prefix="yurteg-offline-check-") as directory:
            path = Path(directory)
            source = path / "documents"
            source.mkdir()
            document = Document()
            document.add_paragraph("Договор оказания услуг № 17 от 10 января 2026 года.")
            document.add_paragraph("ООО Тест и ООО Пример договорились об оказании услуг.")
            document.add_paragraph("Цена договора составляет 15 000 рублей.")
            document.save(source / "sample.docx")
            result = process_archive(source, config, output_dir_override=path / "output")
            if result["done"] != 1 or result["errors"]:
                raise RuntimeError(f"Local import failed: {result}")
        if compute_embedding("Договор оказания услуг").shape != (384,):
            raise RuntimeError("Unexpected MiniLM embedding dimensions")
    finally:
        manager.stop()
    print("Offline runtime: DOCX import and MiniLM embeddings verified", flush=True)

"""AppState dataclass — единственный источник правды для UI-состояния.

Per D-04: AppState dataclass в app/state.py.
Per D-05: app.storage.client['state'] для хранения (per-connection, in-memory).
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlsplit


@dataclass
class AppState:
    """Typed UI state — замена 45 st.session_state ключей из Streamlit."""

    # Processing
    source_dir: str = ""
    output_dir: Optional[Path] = None
    report_path: Optional[Path] = None
    show_results: bool = False
    force_reprocess: bool = False
    processing: bool = False
    processing_time: Optional[float] = None
    upload_dir: Optional[Path] = None

    # Settings cache (canonical source: ~/.yurteg/settings.json, bridged in main.py root())
    warning_days_threshold: int = 30

    # Navigation
    current_client: str = "Основной реестр"
    filtered_doc_ids: list = field(default_factory=list)
    refresh_page: Callable[[], None] | None = None
    upload_button: object | None = None

    # Filters
    filter_search: str = ""

    # Calendar toggle (Phase 13)
    calendar_visible: bool = False

    # Split panel (UI Overhaul)
    split_panel_doc_id: Optional[int] = None

    # Bulk actions (UI Overhaul)
    selected_doc_ids: list = field(default_factory=list)
    bulk_mode: bool = False

    def show_registry(self) -> None:
        from nicegui import ui

        path = ui.context.client.sub_pages_router.current_path
        if self.refresh_page is not None and urlsplit(path).path == "/":
            self.refresh_page()
        else:
            ui.navigate.to("/")


def get_state() -> AppState:
    """Return per-connection AppState from app.storage.client (D-05)."""
    from nicegui import app
    if 'state' not in app.storage.client:
        app.storage.client['state'] = AppState()
    return app.storage.client['state']

"""Страница настроек локальной модели, обработки и напоминаний."""
import logging
from decimal import Decimal
from math import ceil
from pathlib import Path
from typing import Callable

from nicegui import run, ui

from app.styles import (
    TEXT_HEADING, TEXT_SECONDARY,
    APPLE_CARD_COMPACT,
)
from config import Config, is_demo_mode, load_runtime_config, save_setting
from services.llama_server import get_llama_manager

logger = logging.getLogger(__name__)

# ── Вспомогательная функция для строки настроек ───────────────────────────────

def _settings_row(label: str, description: str = "", *, control_fn=None) -> None:
    """Render a single settings row: label+description left, control right."""
    with ui.row().classes("w-full items-center justify-between py-4 border-b border-slate-100"):
        with ui.column().classes("gap-0.5 flex-1 min-w-0"):
            ui.label(label).classes("text-sm text-slate-900")
            if description:
                ui.label(description).classes("text-xs text-slate-400")
        if control_fn:
            control_fn()


def _render_summary_cards(
    cfg: Config,
    model_path: Path | None,
    demo_mode: bool,
    switch_fn: Callable[[str], None],
) -> None:
    """Рендерит компактные summary-карточки над sidebar layout."""
    model_status = "Модель установлена" if model_path else "Файл модели отсутствует"
    if demo_mode:
        model_status = "Демо-режим"
    ai_detail_color = "text-slate-500" if model_path or demo_mode else "text-amber-600"

    cards_data = [
        {
            "icon": "smart_toy", "icon_bg": "var(--yt-color-accent-subtle)", "icon_color": "var(--yt-color-accent)",
            "title": "ИИ-помощник",
            "detail": model_status, "detail_color": ai_detail_color, "section": "ИИ",
        },
        {
            "icon": "tune", "icon_bg": "var(--yt-p-slate-100)", "icon_color": "var(--yt-color-text-secondary)",
            "title": "Обработка",
            "detail": f"Порог уверенности {cfg.confidence_low:.0%}", "detail_color": "text-slate-500",
            "section": "Обработка",
        },
        {
            "icon": "notifications_none", "icon_bg": "#fef3c7", "icon_color": "var(--yt-p-amber-600)",
            "title": "Уведомления",
            "detail": f"За {cfg.warning_days_threshold} дн. до истечения", "detail_color": "text-slate-500",
            "section": "Уведомления",
        },
    ]

    _CARD_BASE = APPLE_CARD_COMPACT + " flex-1 cursor-pointer transition-colors duration-150"
    _CARD_ACTIVE_ADD = "border-indigo-200 bg-indigo-50/50"
    _CARD_ACTIVE_REMOVE = "border-slate-200 bg-white"

    with ui.row().classes("gap-3 px-6 py-4 w-full"):
        for card in cards_data:
            card_el = ui.card().classes(
                _CARD_BASE
            ).style("padding:14px").on(
                "click", lambda s=card["section"]: switch_fn(s)
            )
            with card_el:
                with ui.row().classes("items-center gap-3"):
                    # Icon in colored rounded square (Material Icon)
                    ui.html(
                        f'<div style="width:32px;height:32px;border-radius:8px;'
                        f'background:{card["icon_bg"]};display:flex;'
                        f'align-items:center;justify-content:center;'
                        f'flex-shrink:0"><span class="material-icons" style="'
                        f'font-size:18px;color:{card["icon_color"]}">'
                        f'{card["icon"]}</span></div>'
                    )
                    with ui.column().classes("gap-0"):
                        ui.label(card["title"]).classes(
                            "font-semibold text-slate-900"
                        ).style("font-size:13px")
                        ui.label(card["detail"]).classes(
                            card["detail_color"]
                        ).style("font-size:11px")


def _section_header(icon: str, title: str, description: str, *, section_id: str = "") -> None:
    """Render a section header with icon, title, and description."""
    row = ui.row().classes("items-center gap-3 mb-4")
    if section_id:
        row.props(f'id="settings-section-{section_id}"')
    with row:
        ui.icon(icon).style("font-size:22px; color:var(--yt-color-accent);")
        with ui.column().classes("gap-0"):
            ui.label(title).classes(TEXT_HEADING)
            ui.label(description).classes(TEXT_SECONDARY)


def _save_preference(key: str, value: int | float) -> None:
    if not is_demo_mode():
        save_setting(key, value)


def _render_data_settings() -> None:
    from app.state import get_state
    from services.client_manager import ClientManager

    ui.element("div").classes("w-full border-t border-slate-200 my-6")
    _section_header("storage", "Данные", "Управление реестром и онбордингом", section_id="data")

    def _onboarding_control():
        def _reset_onboarding():
            save_setting("first_run_completed", False)
            save_setting("tour_completed", False)
            save_setting("first_processing_done", False)
            save_setting("trust_prompt_dismissed", False)
            ui.run_javascript("window.location.assign('/')")

        ui.button("Показать", on_click=_reset_onboarding).props(
            "flat dense no-caps"
        ).classes("text-indigo-600 text-sm")

    def _demo_control():
        async def _load_demo():
            from app.demo_data import insert_demo_contracts

            db = ClientManager().get_db(get_state().current_client)
            count = await run.io_bound(insert_demo_contracts, db)
            if count > 0:
                ui.notify(f"Загружено {count} тестовых документов", type="positive")
            else:
                ui.notify("Тестовые данные уже загружены", type="info")

        ui.button("Загрузить", on_click=_load_demo).props(
            "flat dense no-caps"
        ).classes("text-indigo-600 text-sm")

    def _clear_control():
        def _confirm_clear():
            client_name = get_state().current_client

            async def _clear():
                db = ClientManager().get_db(client_name)
                await run.io_bound(db.clear_all)
                dialog.close()
                ui.notify("Реестр очищен", type="info")

            with ui.dialog() as dialog, ui.card().classes("p-6"):
                ui.label(f"Очистить реестр «{client_name}»?").classes("text-base font-semibold")
                ui.label("Все записи этого реестра будут удалены.").classes("text-sm text-slate-500")
                with ui.row().classes("justify-end gap-2 w-full"):
                    ui.button("Отмена", on_click=dialog.close).props("flat dense no-caps")
                    ui.button("Удалить записи", on_click=_clear, color="negative").props("no-caps")
            dialog.on("hide", dialog.delete)
            dialog.open()

        ui.button("Очистить", on_click=_confirm_clear).props(
            "flat dense no-caps"
        ).classes("text-red-500 text-sm")

    with ui.column().classes("w-full gap-0 mt-2"):
        _settings_row("Онбординг", "Показать приветственный экран заново", control_fn=_onboarding_control)
        _settings_row("Тестовые документы", "Добавить 10 демо-договоров в реестр", control_fn=_demo_control)
        _settings_row("Очистить реестр", "Удалить записи текущего пространства", control_fn=_clear_control)


def build() -> None:
    """Рендерит страницу настроек с вертикальной прокруткой."""
    cfg = load_runtime_config()
    demo_mode = is_demo_mode()
    model_path = None
    if not demo_mode:
        manager = get_llama_manager(cfg.llama_server_port)
        try:
            model_path = manager.ensure_model()
        except FileNotFoundError:
            pass

    section_ids = {
        "ИИ": "settings-section-ai",
        "Обработка": "settings-section-processing",
        "Уведомления": "settings-section-notifications",
    }

    def _switch(section: str) -> None:
        dom_id = section_ids[section]
        ui.run_javascript(
            f'document.getElementById("{dom_id}")?.scrollIntoView({{behavior:"smooth",block:"start"}})'
        )

    _render_summary_cards(cfg, model_path, demo_mode, _switch)
    with ui.column().classes("w-full max-w-3xl mx-auto px-6 py-4 gap-0"):
        _section_header("smart_toy", "Модель ИИ", "Извлечение метаданных из документов", section_id="ai")

        with ui.column().classes("w-full gap-0 mt-2"):
            model_description = "Обработка отключена в демо-режиме" if demo_mode else "Работает на этом устройстве"
            _settings_row("Qwen 2.5", model_description)

            if not demo_mode:
                def _model_status():
                    if model_path:
                        ui.label(model_path.name).classes("text-xs text-slate-500")
                    else:
                        ui.label("Файл модели отсутствует").classes("text-xs text-amber-700")

                _settings_row("Файл модели", control_fn=_model_status)

                def _check_control():
                    async def _check():
                        check_btn.props(add="loading")
                        try:
                            running = await run.io_bound(manager.is_running)
                        except Exception:
                            logger.exception("Ошибка при проверке локальной модели")
                            running = False
                        finally:
                            check_btn.props(remove="loading")
                        result_label.set_text("Работает" if running else "Недоступна")
                        result_label.classes(replace=f"text-xs {'text-green-600' if running else 'text-red-500'}")

                    with ui.row().classes("items-center gap-2"):
                        check_btn = ui.button("Проверить", on_click=_check).props(
                            "flat dense no-caps"
                        ).classes("text-indigo-600 text-sm")
                        result_label = ui.label("").classes("text-xs")

                _settings_row("Статус", control_fn=_check_control)

        ui.element("div").classes("w-full border-t border-slate-200 my-6")
        _section_header("tune", "Обработка", "Параметры извлечения метаданных", section_id="processing")

        with ui.column().classes("w-full gap-0 mt-2"):
            def _confidence_control():
                max_percent = ceil(Decimal(str(cfg.confidence_high)) * 100) - 1
                inp = ui.number(
                    value=int(Decimal(str(cfg.confidence_low)) * 100),
                    min=0, max=max_percent, step=1,
                ).props("dense outlined suffix='%'").classes("w-24")

                def _change(event):
                    if event.value is not None and 0 <= event.value <= max_percent:
                        _save_preference("confidence_low", event.value / 100)

                inp.on_value_change(_change)
                if demo_mode:
                    inp.disable()

            _settings_row(
                "Порог уверенности",
                "Документы ниже порога будут помечены для проверки",
                control_fn=_confidence_control,
            )

            def _workers_control():
                inp = ui.number(value=cfg.max_workers, min=1, max=10, step=1).props(
                    "dense outlined"
                ).classes("w-24")

                def _change(event):
                    if event.value is not None and 1 <= event.value <= 10:
                        _save_preference("max_workers", int(event.value))

                inp.on_value_change(_change)
                if demo_mode:
                    inp.disable()

            _settings_row(
                "Параллельные потоки",
                "Сколько документов обрабатывать одновременно",
                control_fn=_workers_control,
            )

        ui.element("div").classes("w-full border-t border-slate-200 my-6")
        _section_header("notifications_none", "Уведомления", "Напоминания о сроках в реестре", section_id="notifications")

        with ui.column().classes("w-full gap-0 mt-2"):
            def _threshold_control():
                inp = ui.number(value=cfg.warning_days_threshold, min=1, max=90, step=1).props(
                    "dense outlined suffix='дней'"
                ).classes("w-28")

                def _change(event):
                    if event.value is not None and 1 <= event.value <= 90:
                        _save_preference("warning_days_threshold", int(event.value))

                inp.on_value_change(_change)
                if demo_mode:
                    inp.disable()

            _settings_row("Порог напоминания", "За сколько дней до истечения предупреждать", control_fn=_threshold_control)

        if not demo_mode:
            _render_data_settings()

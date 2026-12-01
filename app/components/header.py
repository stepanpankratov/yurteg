"""Persistent header component — dark chrome band visual anchor.

Per D-12: Минималистичный текстовый header без иконок у табов.
Per D-13: Слева — лого «ЮрТэг», центр — табы «Реестр · Шаблоны · ⚙», справа — клиент.
Per D-14: Header persistent — остаётся при навигации между sub_pages.
Per D-20: Профиль → dropdown с клиентами + «Добавить клиента».
Per D-21: При переключении — сброс фильтров, перезагрузка реестра.
Per D-22: ClientManager.list_clients() для списка клиентов.
Per D-01/D-02: Кнопка «+ Загрузить» рядом с табами, видна на любой странице.
Phase 14-02: Dark chrome header, лого-марка «Ю» indigo квадрат, filled indigo CTA, active tab indicator.
"""
from typing import Callable, Optional

from nicegui import run, ui

from app.components.process import pick_folder
from app.state import AppState
from config import is_demo_mode, save_setting
from services.client_manager import ClientManager

# Module-level singletons
_cm = ClientManager()


def render_header(state: AppState, on_upload: Optional[Callable] = None) -> None:
    """Render persistent top navigation header.

    Args:
        state: AppState — для флага processing.
        on_upload: async callback(source_dir: Path) — вызывается после выбора папки.
                   Если None — папка выбирается, но pipeline не запускается.
    """
    with ui.header().classes(
        "px-6 py-0 flex items-center gap-6 h-14"
    ).style("background: #0f172a; border-bottom: 1px solid #334155; box-shadow: 0 1px 3px rgb(0 0 0 / 0.2);"):

        # Left: logo mark — indigo rect «Юр» + wordmark «Тэг»
        with ui.row().classes("items-center gap-2 shrink-0 cursor-pointer").on("click", lambda: ui.navigate.to("/")):
            ui.html(
                '<div style="display:flex;align-items:center;justify-content:center;'
                'width:32px;height:28px;background:#4f46e5;border-radius:8px;'
                'color:white;font-size:0.8rem;font-weight:700;letter-spacing:-0.02em;'
                'flex-shrink:0;line-height:1;">Юр</div>'
            )
            ui.label("Тэг").classes("text-base font-semibold text-white tracking-tight")

        # Center: text-link nav tabs with active indicator
        with ui.row().classes("gap-6 flex-1 justify-center").props("data-tour=nav"):
            _nav_link("Реестр", "/")
            _nav_link("Шаблоны", "/templates")
            _nav_link("Настройки", "/settings")

        # Upload CTA — filled indigo (NOT flat, NOT Quasar color prop — avoids !important)
        async def _on_upload_click() -> None:
            if is_demo_mode():
                return
            import logging as _log
            _log.getLogger("header").info(">>> UPLOAD CLICK: processing=%s, on_upload=%s", state.processing, on_upload is not None)
            if state.processing:
                _log.getLogger("header").warning(">>> UPLOAD BLOCKED: state.processing=True")
                return
            source_dir = await pick_folder()
            _log.getLogger("header").info(">>> UPLOAD pick_folder result: %s", source_dir)
            if source_dir and on_upload:
                await on_upload(source_dir)

        upload_btn = ui.button(
            "+ Загрузить документы",
            on_click=_on_upload_click,
        ).classes(
            "px-4 py-1.5 bg-indigo-600 text-white text-sm font-semibold rounded-lg"
            " hover:bg-indigo-700 transition-colors duration-150 shrink-0"
        ).props("no-caps").props("data-tour=upload")

        # Демо-режим: загрузка отключена — данные предзагружены, модели нет.
        if is_demo_mode():
            upload_btn.set_enabled(False)
            upload_btn.tooltip("Демонстрационный режим — документы предзагружены")

        # Сохраняем ссылку на кнопку для start_pipeline (ui_refs['upload_btn'])
        state.upload_button = upload_btn

        # «? Гид» — subtle restart button (ONBR-02)
        def _restart_tour() -> None:
            import logging as _log
            _log.getLogger("header").info(">>> GUIDE CLICK: restarting tour")
            save_setting("tour_completed", False)
            from app.components.onboarding.tour import start_tour_via_js

            async def _on_tour_done():
                save_setting("tour_completed", True)

            start_tour_via_js(_on_tour_done)

        ui.button(
            icon="help_outline",
            on_click=_restart_tour,
        ).props('flat round dense id=tour-guide-btn aria-label="Запустить тур по приложению"').classes(
            "text-slate-400 hover:text-slate-200 transition-colors duration-150"
        ).tooltip("Пройти гид-тур")

        # Right: client dropdown (D-20)
        with ui.row().classes("shrink-0 items-center gap-1").props("data-tour=workspace"):
            profile_btn = ui.button(
                f"{state.current_client}",
                on_click=lambda: client_menu.open(),
            ).props('flat no-caps icon-right="expand_more" aria-label="Рабочее пространство"').classes(
                "text-sm text-slate-400 hover:text-slate-200 transition-colors duration-150"
            )

            client_menu = ui.menu()
            _refresh_client_menu(state, _cm, profile_btn, client_menu)

    # Active tab indicator JS — runs on page load and SPA navigation
    ui.add_body_html("""
<script>
(function() {
  function updateNav() {
    var path = window.location.pathname;
    document.querySelectorAll('a[data-path]').forEach(function(el) {
      var elPath = el.getAttribute('data-path');
      var isActive = (path === elPath);
      el.style.color = isActive ? '#ffffff' : '';
      el.style.borderBottomColor = isActive ? '#4f46e5' : 'transparent';
      el.style.fontWeight = isActive ? '600' : '500';
    });
  }
  updateNav();
  window.addEventListener('popstate', updateNav);
  window.addEventListener('hashchange', updateNav);
  document.addEventListener('nicegui:navigate', updateNav);
  // Intercept pushState/replaceState for SPA navigation
  var _push = history.pushState;
  history.pushState = function() {
    _push.apply(history, arguments);
    updateNav();
  };
  var _replace = history.replaceState;
  history.replaceState = function() {
    _replace.apply(history, arguments);
    updateNav();
  };
})();
</script>
""")


def _switch_client(state: AppState, name: str, btn, menu) -> None:
    """Переключает активного клиента и перезагружает реестр (D-21)."""
    state.current_client = name
    state.filter_search = ""
    state.filtered_doc_ids.clear()
    state.selected_doc_ids.clear()
    state.bulk_mode = False
    state.split_panel_doc_id = None
    state.calendar_visible = False
    btn.text = name
    if menu:
        menu.close()
    state.show_registry()


def _refresh_client_menu(state: AppState, manager: ClientManager, button, menu) -> None:
    menu.clear()
    with menu:
        for name in manager.list_clients():
            ui.menu_item(name, on_click=lambda n=name: _switch_client(state, n, button, menu))
        if not is_demo_mode():
            ui.separator()
            ui.menu_item("+ Новое пространство", on_click=lambda: _show_add_dialog(state, manager, button, menu))


_WORKSPACE_COLORS = [
    ("#4f46e5", "indigo"), ("#0891b2", "cyan"), ("#059669", "green"), ("#d97706", "amber"),
    ("#dc2626", "red"), ("#7c3aed", "violet"), ("#db2777", "pink"), ("#64748b", "slate"),
]


def _show_add_dialog(state: AppState, cm: ClientManager, btn, menu) -> None:
    """Диалог добавления нового клиента — редизайн по спеке 2026-03-25."""
    menu.close()

    selected_color = {"hex": "#4f46e5"}  # default indigo

    with ui.dialog().props("no-backdrop-dismiss") as dlg, ui.card().classes(
        "p-0 overflow-hidden rounded-xl shadow-xl"
    ).style("width:520px; max-height:90vh;"):
        # White header with close button
        with ui.element("div").classes("px-6 pt-5 pb-2"):
            with ui.row().classes("w-full justify-between items-start"):
                with ui.column().classes("gap-0"):
                    ui.html('<span style="font-size:1.1rem;font-weight:600;color:#1e293b;">Новое пространство</span>')
                    ui.html('<span style="font-size:0.8rem;color:#94a3b8;margin-top:2px;">Создайте отдельный реестр для клиента или проекта</span>')
                ui.button(icon="close", on_click=dlg.close).props("flat dense round").style(
                    "color:#94a3b8; min-width:32px; min-height:32px;"
                )

        # Feature cards (CSS Grid for equal height)
        with ui.element("div").classes("px-6 py-3"):
            with ui.element("div").style(
                "display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; width:100%;"
            ):
                for icon, title, desc in [
                    ("folder", "Свой реестр", "Документы не смешиваются"),
                    ("notifications", "Свои сроки", "Напоминания отдельно"),
                    ("description", "Свои шаблоны", "Набор под тип клиента"),
                ]:
                    with ui.element("div").style(
                        "background:#f8fafc; border-radius:8px; padding:12px;"
                        " display:flex; flex-direction:column; gap:4px;"
                    ):
                        ui.icon(icon).style("font-size:20px; color:#4f46e5;")
                        ui.html(f'<span style="font-size:0.8rem;font-weight:600;color:#1e293b;">{title}</span>')
                        ui.html(f'<span style="font-size:0.7rem;color:#94a3b8;">{desc}</span>')

        # Name input
        with ui.column().classes("px-6 py-2 gap-3"):
            name_input = ui.input(
                placeholder="Например: ООО «Ромашка»"
            ).props('outlined dense label="Название" aria-label="Название рабочего пространства"').classes("w-full").style("font-size:0.875rem;")

            # Color picker
            ui.html('<span style="font-size:0.75rem;font-weight:500;color:#94a3b8;text-transform:uppercase;letter-spacing:0.05em;">Цвет в меню</span>')
            color_dots = ui.row().classes("gap-2")
            preview_dot = None
            preview_name = None

            def _select_color(hex_val: str, dot_elements: list):
                selected_color["hex"] = hex_val
                for d, h in dot_elements:
                    if h == hex_val:
                        d.style(f"background:{h}; width:28px; height:28px; border-radius:50%; cursor:pointer; border:2px solid #1e293b; transition:all 150ms;")
                    else:
                        d.style(f"background:{h}; width:28px; height:28px; border-radius:50%; cursor:pointer; border:2px solid transparent; transition:all 150ms;")
                if preview_dot:
                    preview_dot.style(f"width:10px; height:10px; border-radius:50%; background:{hex_val};")

            dot_elements = []
            with color_dots:
                for hex_val, _name in _WORKSPACE_COLORS:
                    border = "2px solid #1e293b" if hex_val == selected_color["hex"] else "2px solid transparent"
                    dot = ui.element("div").style(
                        f"background:{hex_val}; width:28px; height:28px; border-radius:50%;"
                        f" cursor:pointer; border:{border}; transition:all 150ms;"
                    )
                    dot_elements.append((dot, hex_val))
                    dot.on("click", lambda _, h=hex_val: _select_color(h, dot_elements))

            # Preview
            with ui.element("div").style(
                "background:#f8fafc; border-radius:8px; padding:10px 14px;"
                " display:flex; align-items:center; gap:8px; margin-top:4px;"
            ):
                ui.html('<span style="font-size:0.7rem;color:#94a3b8;">Так будет в меню:</span>')
                preview_dot = ui.element("div").style(
                    f"width:10px; height:10px; border-radius:50%; background:{selected_color['hex']};"
                )
                preview_name = ui.label("Новое пространство").style("font-size:0.8rem; color:#1e293b; font-weight:500;")
                name_input.on("change", lambda e: preview_name.set_text(e.value.strip() or "Новое пространство"))

        # Actions
        with ui.row().classes("px-6 py-4 gap-2 justify-end w-full"):
            ui.button("Отмена", on_click=dlg.close).props("flat no-caps").classes(
                "text-slate-500 text-sm"
            )

            async def _add() -> None:
                if is_demo_mode():
                    return
                n = name_input.value.strip()
                if n:
                    await run.io_bound(cm.add_client, n)
                    _refresh_client_menu(state, cm, btn, menu)
                    _switch_client(state, n, btn, None)
                    dlg.close()

            ui.button("Создать", on_click=_add).props("no-caps").classes(
                "px-4 py-1.5 bg-indigo-600 text-white text-sm font-semibold rounded-lg"
                " hover:bg-indigo-700 transition-colors duration-150"
            )

    dlg.open()


def _nav_link(label: str, path: str, aria_label: str = "") -> None:
    """Render nav link with active indicator for dark header."""
    link = ui.link(label, path).classes(
        "text-sm font-medium no-underline pb-1 transition-colors duration-150"
        " text-slate-300 hover:text-white"
        " border-b-2 border-transparent"
    ).props(f'data-path="{path}"')
    if aria_label:
        link.props(f'aria-label="{aria_label}"')

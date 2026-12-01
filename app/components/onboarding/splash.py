"""Check packaged models during first launch."""

import logging

from nicegui import run, ui

from app.styles import BTN_ACCENT_FILLED, TEXT_EYEBROW, TEXT_HERO, TEXT_HERO_SUB
from config import load_runtime_config, save_setting
from services.llama_server import get_llama_manager
from services.version_service import get_embedding_model

logger = logging.getLogger(__name__)


def render_splash() -> None:
    with ui.element('div').classes('hero-zone').style(
        'min-height: 100vh; display: flex; align-items: center; justify-content: center;'
    ):
        with ui.column().classes('max-w-xl w-full mx-auto px-8 gap-8'):
            ui.label('ЮрТэг').classes('hero-enter ' + TEXT_EYEBROW)
            ui.label('Подготовка локальных моделей').classes('hero-enter ' + TEXT_HERO)
            ui.label('ЮрТэг извлекает данные из PDF и DOCX на этом компьютере.').classes(
                'hero-enter ' + TEXT_HERO_SUB
            )
            status = ui.label('Проверка локальных файлов…').classes('text-sm text-slate-300')
            progress = ui.linear_progress(value=0).props('color=indigo track-color=grey-8')

            def open_registry() -> None:
                save_setting('first_run_completed', True)
                ui.navigate.to('/')

            async def prepare() -> None:
                retry.disable()
                open_button.disable()
                progress.set_value(0)
                try:
                    config = load_runtime_config()
                    manager = get_llama_manager(config.llama_server_port)
                    status.set_text('Запуск модели извлечения данных…')
                    await run.io_bound(manager.start)
                    progress.set_value(0.5)
                    status.set_text('Подготовка модели сравнения документов…')
                    await run.io_bound(get_embedding_model)
                    progress.set_value(1)
                    status.set_text('Локальные модели готовы')
                except FileNotFoundError as exc:
                    status.set_text(str(exc))
                    retry.enable()
                except Exception:
                    logger.exception('Ошибка запуска локальных моделей')
                    status.set_text('Локальные модели не запустились. Подробности в журнале приложения.')
                    retry.enable()
                finally:
                    open_button.enable()

            with ui.row().classes('w-full justify-between items-center'):
                retry = ui.button('Повторить проверку', on_click=prepare).props('flat no-caps').classes(
                    'text-slate-300 text-sm'
                )
                retry.disable()
                open_button = ui.button('Открыть реестр', on_click=open_registry).props('no-caps').classes(
                    BTN_ACCENT_FILLED
                )
                open_button.disable()
            ui.timer(0, prepare, once=True)

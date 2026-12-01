"""Тесты для централизованных настроек (config.py) и методов сервисов.

Покрывает:
- load_settings() / save_setting() в config.py
- локальные настройки и режим только чтения для демо
- delete_template() / update_template() в services/review_service.py
"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from modules.database import Database
from services import review_service
from services.review_service import (
    add_template,
    delete_template,
    list_templates,
    update_template,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_db(tmp_path: Path) -> Database:
    """Создаёт in-memory Database с нужной схемой."""
    db = Database(tmp_path / "test.db")
    return db


# ---------------------------------------------------------------------------
# Settings persistence tests (config.py)
# ---------------------------------------------------------------------------

class TestLoadSettings:
    def test_returns_empty_dict_when_file_missing(self, tmp_path: Path, monkeypatch):
        """load_settings() возвращает {} если settings.json не существует."""
        import config as cfg_module
        monkeypatch.setattr(cfg_module, "_SETTINGS_FILE", tmp_path / "nonexistent.json")
        result = cfg_module.load_settings()
        assert result == {}

    def test_save_and_load_string(self, tmp_path: Path, monkeypatch):
        """save_setting() сохраняет строку, load_settings() её возвращает."""
        import config as cfg_module
        settings_file = tmp_path / "settings.json"
        monkeypatch.setattr(cfg_module, "_SETTINGS_FILE", settings_file)

        cfg_module.save_setting("validation_mode", "selective")
        result = cfg_module.load_settings()
        assert result == {"validation_mode": "selective"}

    def test_save_and_load_integer(self, tmp_path: Path, monkeypatch):
        """save_setting() сохраняет целое число."""
        import config as cfg_module
        settings_file = tmp_path / "settings.json"
        monkeypatch.setattr(cfg_module, "_SETTINGS_FILE", settings_file)

        cfg_module.save_setting("warning_days", 45)
        result = cfg_module.load_settings()
        assert result["warning_days"] == 45

    def test_save_and_load_list(self, tmp_path: Path, monkeypatch):
        """save_setting() сохраняет список."""
        import config as cfg_module
        settings_file = tmp_path / "settings.json"
        monkeypatch.setattr(cfg_module, "_SETTINGS_FILE", settings_file)

        cfg_module.save_setting("dismissed_alert_ids", [1, 2])
        result = cfg_module.load_settings()
        assert result["dismissed_alert_ids"] == [1, 2]

    def test_save_merges_not_overwrites(self, tmp_path: Path, monkeypatch):
        """Повторный save_setting() не затирает предыдущие ключи."""
        import config as cfg_module
        settings_file = tmp_path / "settings.json"
        monkeypatch.setattr(cfg_module, "_SETTINGS_FILE", settings_file)

        cfg_module.save_setting("key_a", "value_a")
        cfg_module.save_setting("key_b", "value_b")
        result = cfg_module.load_settings()
        assert result["key_a"] == "value_a"
        assert result["key_b"] == "value_b"


# ---------------------------------------------------------------------------
# Template CRUD tests (services/review_service.py)
# ---------------------------------------------------------------------------

class TestTemplateCrud:
    def test_delete_template_soft_deletes(self, tmp_path: Path):
        """delete_template() устанавливает is_active=0, шаблон пропадает из list_templates()."""
        db = _make_db(tmp_path)
        tmpl_id = add_template(db, "Аренда", "Эталон аренды", "Текст шаблона аренды")
        assert len(list_templates(db)) == 1

        result = delete_template(db, tmpl_id)
        assert result is True
        assert list_templates(db) == []

    def test_delete_template_returns_false_for_missing(self, tmp_path: Path):
        """delete_template() возвращает False если шаблон не найден."""
        db = _make_db(tmp_path)
        result = delete_template(db, 9999)
        assert result is False

    def test_delete_template_returns_false_for_already_deleted(self, tmp_path: Path):
        """delete_template() на уже удалённом шаблоне возвращает False."""
        db = _make_db(tmp_path)
        tmpl_id = add_template(db, "Услуги", "Эталон", "Текст")
        delete_template(db, tmpl_id)
        result = delete_template(db, tmpl_id)
        assert result is False

    def test_update_template_changes_name_and_type(self, tmp_path: Path):
        """update_template() обновляет name и contract_type."""
        db = _make_db(tmp_path)
        tmpl_id = add_template(db, "Услуги", "Старое название", "Текст")

        result = update_template(db, tmpl_id, name="Новое название", contract_type="Аренда")
        assert result is True

        templates = list_templates(db)
        assert len(templates) == 1
        assert templates[0].name == "Новое название"
        assert templates[0].contract_type == "Аренда"

    def test_update_template_returns_false_for_missing(self, tmp_path: Path):
        """update_template() возвращает False если шаблон не найден."""
        db = _make_db(tmp_path)
        result = update_template(db, 9999, name="Что-то", contract_type="Аренда")
        assert result is False

    def test_match_template_leaves_weak_typed_match_to_manual_choice(self, tmp_path: Path, monkeypatch):
        db = _make_db(tmp_path)
        try:
            weak_id = add_template(db, "Аренда", "Эталон аренды", "Дальний шаблон")
            vectors = {
                "Условия договора": np.array([1.0, 0.0]),
                "Дальний шаблон": np.array([0.0, 1.0]),
                "Подходящий шаблон": np.array([1.0, 0.0]),
            }
            monkeypatch.setattr(review_service, "compute_embedding", vectors.__getitem__)

            assert review_service.match_template(db, "Условия договора", "Аренда") is None
            assert [template.id for template in list_templates(db)] == [weak_id]

            strong_id = add_template(db, "Аренда", "Другой эталон аренды", "Подходящий шаблон")
            matched = review_service.match_template(db, "Условия договора", "Аренда")
            assert matched is not None and matched.id == strong_id
        finally:
            db.close()


# ---------------------------------------------------------------------------
# Settings UI regression tests
# ---------------------------------------------------------------------------

def test_demo_settings_are_read_only(tmp_path: Path, monkeypatch):
    from nicegui import ui
    from nicegui.testing import user_simulation

    import config
    from app.pages import settings

    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(config, "_SETTINGS_FILE", tmp_path / "settings.json")
    config.save_setting("warning_days_threshold", 30)

    async def simulate():
        async with user_simulation(settings.build) as user:
            client = await user.open("/")
            await user.should_see("Напоминания о сроках в реестре")
            for label in ("Очистить", "Загрузить", "Показать"):
                await user.should_not_see(kind=ui.button, content=label)
            controls = user.find(ui.number).elements
            assert all(not control.enabled for control in controls)
            with client:
                for control in controls:
                    control.set_value(20)
            assert config.load_settings() == {"warning_days_threshold": 30}

    asyncio.run(simulate())


def test_confidence_settings_save_zero_and_keep_runtime_config_valid(tmp_path: Path, monkeypatch):
    from nicegui import ui
    from nicegui.testing import user_simulation

    import config
    from app.pages import settings

    monkeypatch.delenv("DEMO_MODE", raising=False)
    monkeypatch.setattr(config, "_SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(settings, "get_llama_manager", lambda _: SimpleNamespace(
        ensure_model=lambda: tmp_path / "model.gguf",
    ))

    async def simulate():
        async with user_simulation(settings.build) as user:
            client = await user.open("/")
            confidence_control = next(
                control for control in user.find(ui.number).elements if control.props.get("suffix") == "%"
            )
            assert confidence_control.props["max"] == 79
            with client:
                confidence_control.set_value(0)
            assert config.load_runtime_config().confidence_low == 0
            with client:
                confidence_control.set_value(80)
            assert config.load_runtime_config().confidence_low == 0

    asyncio.run(simulate())


def test_registry_cleanup_waits_for_confirmation_and_uses_named_workspace(tmp_path: Path, monkeypatch):
    from nicegui import ui
    from nicegui.testing import user_simulation

    import config
    from app.pages import settings
    from app.state import get_state
    from services.client_manager import ClientManager

    cleared = []

    def get_db(_manager, client_name):
        return SimpleNamespace(clear_all=lambda: cleared.append(client_name))

    monkeypatch.delenv("DEMO_MODE", raising=False)
    monkeypatch.setattr(config, "_SETTINGS_FILE", tmp_path / "settings.json")
    monkeypatch.setattr(settings, "get_llama_manager", lambda _: SimpleNamespace(
        ensure_model=lambda: tmp_path / "model.gguf",
    ))
    monkeypatch.setattr(ClientManager, "get_db", get_db)

    async def simulate():
        async with user_simulation(settings.build) as user:
            client = await user.open("/")
            with client:
                get_state().current_client = "Первое пространство"
            user.find(kind=ui.button, content="Очистить").click()
            await user.should_see("Очистить реестр «Первое пространство»?")
            assert cleared == []
            with client:
                get_state().current_client = "Второе пространство"
            user.find(kind=ui.button, content="Удалить записи").click()
            await user.should_see("Реестр очищен")
            assert cleared == ["Первое пространство"]

    asyncio.run(simulate())

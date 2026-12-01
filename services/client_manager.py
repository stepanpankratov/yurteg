"""Управление мультиклиентскими реестрами. Каждый клиент = отдельный .db файл."""
import atexit
import json
import logging
import re
import threading
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

from config import is_demo_mode
from modules.database import Database

logger = logging.getLogger(__name__)


class ClientManager:
    """Управление мультиклиентскими реестрами. Каждый клиент = отдельный .db файл."""

    DEFAULT_CLIENT = "Основной реестр"
    _catalog_lock = threading.Lock()
    _db_cache: dict[Path, Database] = {}
    _db_cache_lock = threading.Lock()
    _atexit_registered = False

    def __init__(self, data_dir: Optional[Path] = None):
        default_dir = Path.home() / ".yurteg"
        if is_demo_mode():
            default_dir /= "demo"
        self._data_dir = data_dir or default_dir
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._meta_file = self._data_dir / "clients.json"
        if not ClientManager._atexit_registered:
            atexit.register(ClientManager.close_all)
            ClientManager._atexit_registered = True

    def _load(self) -> dict[str, Path]:
        if self._meta_file.exists():
            try:
                data = json.loads(self._meta_file.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("Invalid client catalog")
                return {name: Path(p) for name, p in data.items()}
            except (TypeError, ValueError):
                logger.warning("Corrupted clients.json, starting fresh")
        return {self.DEFAULT_CLIENT: self._data_dir / "yurteg.db"}

    def _save(self, clients: dict[str, Path]) -> None:
        data = {name: str(path) for name, path in clients.items()}
        with NamedTemporaryFile(dir=self._data_dir, mode="w", encoding="utf-8", delete=False) as file:
            path = Path(file.name)
            try:
                json.dump(data, file, ensure_ascii=False, indent=2)
                file.close()
                path.replace(self._meta_file)
            finally:
                path.unlink(missing_ok=True)

    def list_clients(self) -> list[str]:
        with self._catalog_lock:
            return list(self._load())

    def get_db_path(self, name: str) -> Path:
        with self._catalog_lock:
            clients = self._load()
        if name not in clients:
            raise KeyError(f"Client not found: {name}")
        return clients[name]

    def get_db(self, name: str) -> Database:
        db_path = self.get_db_path(name)
        with self._db_cache_lock:
            db = self._db_cache.get(db_path)
            if db is None:
                db = Database(db_path)
                self._db_cache[db_path] = db
            return db

    @classmethod
    def close_all(cls) -> None:
        """Закрывает все кэшированные sqlite-соединения."""
        with cls._db_cache_lock:
            for db in cls._db_cache.values():
                db.close()
            cls._db_cache.clear()

    def add_client(self, name: str) -> Path:
        with self._catalog_lock:
            clients = self._load()
            if name in clients:
                return clients[name]
            slug = re.sub(r'[^\w\s-]', '', name.lower()).strip()
            slug = re.sub(r'\s+', '_', slug) or "client"
            path = self._data_dir / f"client_{slug}.db"
            existing_paths = set(clients.values())
            counter = 1
            while path.exists() or path in existing_paths:
                path = self._data_dir / f"client_{slug}_{counter}.db"
                counter += 1
            clients[name] = path
            self._save(clients)
            return path

    def remove_client(self, name: str) -> bool:
        if name == self.DEFAULT_CLIENT:
            return False  # Cannot remove default
        with self._catalog_lock:
            clients = self._load()
            if name not in clients:
                return False
            del clients[name]
            self._save(clients)
            return True

    def find_client_by_counterparty(
        self, counterparty: str, threshold: int = 85
    ) -> Optional[str]:
        """Fuzzy match counterparty name against client names.

        Uses rapidfuzz token_sort_ratio — handles word reordering:
        'ООО Рога и Копыта' matches 'Рога и Копыта ООО'.
        Returns client name or None if no match above threshold.
        """
        if not counterparty:
            return None
        try:
            from rapidfuzz import process, fuzz
        except ImportError:
            logger.warning("rapidfuzz not installed, fuzzy matching disabled")
            return None

        client_names = [name for name in self.list_clients() if name != self.DEFAULT_CLIENT]
        if not client_names:
            return None

        result = process.extractOne(
            counterparty,
            client_names,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=threshold,
        )
        return result[0] if result else None

"""Manage the packaged llama-server process on the loopback interface."""

import atexit
import http.client
import logging
import os
import platform
import socket
import subprocess
import threading
import time
from pathlib import Path

from runtime_paths import find_offline_asset

logger = logging.getLogger(__name__)

YURTEG_DIR = Path.home() / ".yurteg"
MODEL_FILENAME = "yurteg-v3-Q4_K_M.gguf"
DEFAULT_PORT = 8080
LOOPBACK = "127.0.0.1"
STARTUP_TIMEOUT = 30.0

_BINARY_NAME = "llama-server.exe" if platform.system() == "Windows" else "llama-server"


def _healthcheck(port: int) -> bool:
    connection = http.client.HTTPConnection(LOOPBACK, port=port, timeout=2)
    try:
        connection.request("GET", "/health")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def _port_available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind((LOOPBACK, port))
        except OSError:
            return False
        return True


class LlamaServerManager:
    """Start and stop a local model using prepared assets."""

    def __init__(
        self, port: int = DEFAULT_PORT, *, parallel_slots: int = 1, model_path: Path | None = None,
    ) -> None:
        if parallel_slots not in (1, 2):
            raise ValueError("Локальная модель поддерживает один или два слота")
        self._port = port
        self._configured_port = port
        self._parallel_slots = parallel_slots
        self._model_path = model_path
        self._process: subprocess.Popen | None = None
        self._yurteg_dir = YURTEG_DIR
        self._lock = threading.RLock()
        self._registered_shutdown = False

    @property
    def port(self) -> int:
        return self._port

    @property
    def base_url(self) -> str:
        return f"http://{LOOPBACK}:{self.port}/v1"

    def _find_asset(self, directory: str, name: str) -> Path:
        prepared = find_offline_asset(directory, name, data_dir=self._yurteg_dir)
        if prepared is not None:
            return prepared
        existing = self._yurteg_dir / name
        if existing.is_file():
            return existing
        raise FileNotFoundError(f"Локальный файл {name} не найден. Установите сборку с моделями.")

    def ensure_model(self) -> Path:
        """Resolve the local GGUF model."""
        if self._model_path is not None:
            path = self._model_path.resolve(strict=True)
            if not path.is_file() or path.suffix.lower() != ".gguf":
                raise ValueError(f"Ожидался файл GGUF: {path}")
            return path
        return self._find_asset("qwen", MODEL_FILENAME)

    def ensure_server_binary(self) -> Path:
        """Resolve the local llama-server executable."""
        return self._find_asset("llama", _BINARY_NAME)

    def has_local_runtime_assets(self) -> bool:
        try:
            self.ensure_model()
            self.ensure_server_binary()
        except FileNotFoundError:
            return False
        return True

    def start(self) -> None:
        """Start llama-server once and wait for its health endpoint."""
        with self._lock:
            if self.is_running():
                return
            self.stop()
            model_path = self.ensure_model()
            binary_path = self.ensure_server_binary()
            command = [
                str(binary_path),
                "-m", str(model_path),
                "-c", str(4096 * self._parallel_slots),
                "--parallel", str(self._parallel_slots),
                "-n", "512",
                "--temp", "0.05",
                "--min-p", "0.05",
                "--top-p", "1.0",
                "--repeat-penalty", "1.1",
                "--host", LOOPBACK,
            ]
            max_port = min(self._configured_port + 2, 65535)
            ports = range(self._configured_port, max_port + 1)
            port = next((candidate for candidate in ports if _port_available(candidate)), None)
            if port is None:
                raise RuntimeError(f"Порты {self._configured_port}–{max_port} заняты.")

            command += ["--port", str(port)]
            ready = self._start_process(command, binary_path.parent, port)
            if not ready and platform.system() == "Darwin":
                logger.warning("Повторный запуск локальной модели на CPU")
                ready = self._start_process(
                    command + ["--device", "none", "--n-gpu-layers", "0"], binary_path.parent, port,
                )
            if not ready:
                raise RuntimeError(f"Локальный llama-server недоступен на порту {port}.")
            self._port = port
            if not self._registered_shutdown:
                atexit.register(self.stop)
                self._registered_shutdown = True
            logger.info("llama-server запущен на порту %d", port)

    def _start_process(self, command: list[str], cwd: Path, port: int) -> bool:
        # Upstream accepts model download URLs and RPC servers through LLAMA_ARG_*.
        environment = {key: value for key, value in os.environ.items() if not key.startswith("LLAMA_")}
        process = subprocess.Popen(
            command, cwd=cwd, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self._process = process
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline and process.poll() is None:
            if _healthcheck(port) and process.poll() is None:
                return True
            time.sleep(0.25)
        self.stop()
        return False

    def stop(self) -> None:
        """Stop the owned process if it is still running."""
        with self._lock:
            process = self._process
            self._process = None
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

    def is_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None and _healthcheck(self._port)


_manager: LlamaServerManager | None = None
_manager_lock = threading.Lock()


def get_llama_manager(port: int = DEFAULT_PORT, *, parallel_slots: int = 1) -> LlamaServerManager:
    """Return the manager shared by startup, onboarding and local health checks."""
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = LlamaServerManager(port=port, parallel_slots=parallel_slots)
        return _manager


def resolve_llama_port(configured_port: int) -> int:
    """Use the managed endpoint when the desktop has started it."""
    with _manager_lock:
        manager = _manager
    return manager.port if manager is not None else configured_port

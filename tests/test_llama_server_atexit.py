"""Regression tests for the managed local llama-server process."""

from unittest.mock import MagicMock, Mock

import pytest

from services import llama_server


@pytest.fixture
def prepared_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(llama_server, "YURTEG_DIR", tmp_path)
    monkeypatch.setattr(llama_server, "find_offline_asset", lambda *parts, **kwargs: None)
    (tmp_path / llama_server.MODEL_FILENAME).write_text("model")
    (tmp_path / llama_server._BINARY_NAME).write_text("runtime")
    monkeypatch.setattr(llama_server, "_manager", None)
    register = Mock()
    monkeypatch.setattr(llama_server.atexit, "register", register)
    return register


def test_uses_available_port_and_registers_shutdown_once(monkeypatch, prepared_runtime):
    monkeypatch.setenv("LLAMA_ARG_RPC", "rpc.example.invalid:50052")
    monkeypatch.setenv("LLAMA_ARG_HF_REPO", "external/model")
    monkeypatch.setattr(llama_server, "_port_available", lambda port: port == 19091)
    monkeypatch.setattr(llama_server, "_healthcheck", lambda port: port == 19091)
    child = MagicMock()
    child.poll.return_value = None
    spawn = Mock(return_value=child)
    monkeypatch.setattr(llama_server.subprocess, "Popen", spawn)
    manager = llama_server.get_llama_manager(19090)

    manager.start()
    manager.start()
    assert spawn.call_count == 1
    assert manager.is_running()
    assert llama_server.resolve_llama_port(19090) == 19091
    command = spawn.call_args.args[0]
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert "LLAMA_ARG_RPC" not in spawn.call_args.kwargs["env"]
    assert "LLAMA_ARG_HF_REPO" not in spawn.call_args.kwargs["env"]

    manager.stop()
    manager.start()
    prepared_runtime.assert_called_once_with(manager.stop)


def test_failed_local_start_is_reported(monkeypatch, prepared_runtime):
    monkeypatch.setattr(llama_server, "_port_available", lambda port: True)
    monkeypatch.setattr(llama_server, "_healthcheck", lambda port: False)
    child = MagicMock()
    child.poll.return_value = 1
    monkeypatch.setattr(llama_server.subprocess, "Popen", Mock(return_value=child))
    manager = llama_server.get_llama_manager(19090)

    with pytest.raises(RuntimeError, match="llama-server"):
        manager.start()
    assert not manager.is_running()
    prepared_runtime.assert_not_called()


def test_retries_using_cpu_when_macos_gpu_cannot_load(monkeypatch, prepared_runtime):
    monkeypatch.setattr(llama_server, "_port_available", lambda port: True)
    monkeypatch.setattr(llama_server, "_healthcheck", lambda port: True)
    monkeypatch.setattr(llama_server.platform, "system", lambda: "Darwin")
    failed = MagicMock()
    failed.poll.return_value = 1
    cpu = MagicMock()
    cpu.poll.return_value = None
    spawn = Mock(side_effect=[failed, cpu])
    monkeypatch.setattr(llama_server.subprocess, "Popen", spawn)
    manager = llama_server.get_llama_manager(19090)

    manager.start()
    assert manager.is_running()
    assert spawn.call_args.args[0][-4:] == ["--device", "none", "--n-gpu-layers", "0"]

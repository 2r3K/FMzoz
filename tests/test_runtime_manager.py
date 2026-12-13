"""V2.0.0 DLC 引擎导入、校验、持久化与路径丢失测试。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.core.runtime_manager import (
    QUANTIZE_NAME,
    RuntimeManager,
    validate_engine_dir,
)


def _manager(tmp_path: Path) -> RuntimeManager:
    return RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json"
    )


DEFAULT_MANIFEST = {
    "name": "FMzoz Engine DLC",
    "version": "2.0.0-test",
    "components": ["llama.cpp", "python_runtime"],
}


def _engine_dir(
    tmp_path: Path,
    *,
    exe: bool = True,
    python_runtime: bool = False,
    heavy: bool = False,
    manifest: dict | None = None,
    write_manifest: bool = True,
) -> Path:
    engine = tmp_path / "FMzozEngine"
    engine.mkdir(parents=True, exist_ok=True)
    if exe:
        (engine / QUANTIZE_NAME).write_bytes(b"MZfake")
    if python_runtime:
        (engine / "python_runtime").mkdir(exist_ok=True)
        (engine / "python_runtime" / "python.exe").write_bytes(b"MZpy")
    if heavy:
        (engine / "python_env").mkdir(exist_ok=True)
        (engine / "python_env" / "python.exe").write_bytes(b"MZpy")
        (engine / "trainer_worker.py").write_text(
            "print('heavy worker')\n", encoding="utf-8"
        )
    if write_manifest:
        (engine / "runtime_manifest.json").write_text(
            json.dumps(manifest or DEFAULT_MANIFEST), encoding="utf-8"
        )
    return engine


def test_missing_state_reports_not_installed(tmp_path: Path) -> None:
    status = _manager(tmp_path).detect()

    assert status.installed is False
    assert status.ready is False
    assert "尚未导入" in status.reason


def test_import_engine_dir_persists_absolute_path(
    tmp_path: Path,
) -> None:
    engine = _engine_dir(
        tmp_path,
        manifest={
            "name": "FMzoz Engine DLC",
            "version": "2.0.0",
            "components": ["torch", "llama.cpp"],
        },
    )
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(engine) is True
    assert manager.last_error == ""
    state = json.loads(manager.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "installed"
    assert Path(state["engine_dir"]) == engine.resolve()
    assert state["version"] == "2.0.0"

    restored = RuntimeManager(state_path=manager.state_path)
    status = restored.detect()
    assert status.installed is True
    assert status.ready is True
    assert status.version == "2.0.0"
    assert status.engine_dir == engine.resolve()
    assert status.llama_quantize == (
        engine / QUANTIZE_NAME
    ).resolve()
    assert "torch" in status.components


def test_python_runtime_only_is_accepted(tmp_path: Path) -> None:
    engine = _engine_dir(tmp_path, exe=False, python_runtime=True)
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(engine) is True
    status = manager.detect()
    assert status.ready is True
    assert status.python_runtime == engine / "python_runtime"
    assert status.llama_quantize is None


def test_missing_core_components_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "EmptyEngine"
    empty.mkdir()
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(empty) is False
    assert "缺少核心组件" in manager.last_error
    assert not manager.state_path.exists()
    status = manager.detect()
    assert status.installed is False


def test_drive_root_is_rejected_with_hint(tmp_path: Path) -> None:
    root = Path(tmp_path.anchor)
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(root) is False
    assert "请选择解压后的引擎包文件夹" in manager.last_error
    assert not manager.state_path.exists()


def test_deleted_engine_path_resets_state(tmp_path: Path) -> None:
    engine = _engine_dir(tmp_path)
    manager = _manager(tmp_path)
    manager.import_engine_dir(engine)
    assert manager.state_path.is_file()

    import shutil

    shutil.rmtree(engine)

    status = manager.detect()
    assert status.installed is False
    assert status.ready is False
    assert "已被删除" in status.reason
    assert manager.state_path.is_file()
    state = json.loads(manager.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "path_missing"
    # 再次进入实验室 / 重启后提示仍然存在，不会变成普通“未导入”。
    assert "已被删除" in manager.detect().reason
    restarted = RuntimeManager(state_path=manager.state_path)
    assert "已被删除" in restarted.detect().reason


def test_unload_engine_keeps_dlc_files(tmp_path: Path) -> None:
    engine = _engine_dir(tmp_path)
    manager = _manager(tmp_path)
    manager.import_engine_dir(engine)
    assert manager.is_ready() is True

    assert manager.unload_engine() is True

    status = manager.detect()
    assert status.installed is False
    assert status.ready is False
    assert "已卸载" in status.reason
    assert manager.state_path.is_file()
    state = json.loads(manager.state_path.read_text(encoding="utf-8"))
    assert state["status"] == "not_installed"
    assert "engine_dir" not in state
    assert (engine / QUANTIZE_NAME).is_file()


def test_clear_import_keeps_dlc_files(tmp_path: Path) -> None:
    engine = _engine_dir(tmp_path)
    manager = _manager(tmp_path)
    manager.import_engine_dir(engine)

    manager.clear_import()

    assert manager.is_ready() is False
    assert not manager.state_path.exists()
    assert (engine / QUANTIZE_NAME).is_file()


def test_corrupt_state_is_reported(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    manager.state_path.parent.mkdir(parents=True)
    manager.state_path.write_text("{broken", encoding="utf-8")

    status = manager.detect()
    assert status.installed is False
    assert "不可读" in status.reason


def test_missing_manifest_is_rejected(tmp_path: Path) -> None:
    engine = _engine_dir(tmp_path, write_manifest=False)
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(engine) is False
    assert "runtime_manifest.json" in manager.last_error
    assert not manager.state_path.exists()


def test_invalid_manifest_is_rejected(tmp_path: Path) -> None:
    engine = _engine_dir(
        tmp_path,
        manifest={"components": ["llama.cpp"]},
    )
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(engine) is False
    assert "缺少 version" in manager.last_error
    assert not manager.state_path.exists()


def test_empty_components_are_rejected(tmp_path: Path) -> None:
    engine = _engine_dir(
        tmp_path,
        manifest={"version": "2.0.0", "components": []},
    )
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(engine) is False
    assert "components 不能为空" in manager.last_error


def test_validate_engine_dir_accepts_nested_runtime(
    tmp_path: Path,
) -> None:
    engine = tmp_path / "NestedDLC"
    (engine / "runtime").mkdir(parents=True)
    (engine / "runtime" / QUANTIZE_NAME).write_bytes(b"MZ")
    (engine / "runtime_manifest.json").write_text(
        json.dumps(DEFAULT_MANIFEST), encoding="utf-8"
    )

    result = validate_engine_dir(engine)

    assert result.valid is True
    assert result.llama_quantize == (
        engine / "runtime" / QUANTIZE_NAME
    )


def test_heavy_training_dlc_is_detected_and_checked(
    tmp_path: Path,
) -> None:
    engine = _engine_dir(tmp_path, exe=False, heavy=True)
    calls: list[list[str]] = []

    def fake_runner(command, **kwargs):
        calls.append(list(command))
        return SimpleNamespace(
            returncode=0, stdout="True\n", stderr=""
        )

    manager = RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json",
        subprocess_runner=fake_runner,
    )
    assert manager.import_engine_dir(engine) is True

    status = manager.detect()
    assert status.heavy_training is True
    assert status.heavy_verified is True
    assert status.cuda_available is True
    assert status.python_env == engine / "python_env"
    assert status.trainer_worker == engine / "trainer_worker.py"
    assert calls
    command = calls[0]
    assert command[0] == str(engine / "python_env" / "python.exe")
    assert command[1] == "-c"
    assert "import torch" in command[2]
    assert "import transformers" in command[2]
    assert "torch.cuda.is_available()" in command[2]

    state = json.loads(manager.state_path.read_text(encoding="utf-8"))
    assert state["heavy_training"] is True
    assert state["heavy_verified"] is True
    assert state["cuda_available"] is True


def test_heavy_worker_inside_python_env_is_accepted(
    tmp_path: Path,
) -> None:
    engine = _engine_dir(tmp_path, exe=False, heavy=True)
    root_worker = engine / "trainer_worker.py"
    root_worker.unlink()
    nested_worker = engine / "python_env" / "heavy_worker.py"
    nested_worker.write_text("print('heavy')\n", encoding="utf-8")

    def fake_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=0, stdout="True\n", stderr=""
        )

    manager = RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json",
        subprocess_runner=fake_runner,
    )
    assert manager.import_engine_dir(engine) is True
    status = manager.detect()
    assert status.heavy_training is True
    assert status.trainer_worker == nested_worker
    assert status.heavy_verified is True


def test_missing_worker_is_auto_copied(tmp_path: Path) -> None:
    engine = _engine_dir(tmp_path, exe=False, heavy=False)
    (engine / "python_env").mkdir()
    (engine / "python_env" / "python.exe").write_bytes(b"MZpy")

    def fake_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=0, stdout="True\n", stderr=""
        )

    manager = RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json",
        subprocess_runner=fake_runner,
    )
    assert manager.import_engine_dir(engine) is True
    assert (engine / "trainer_worker.py").is_file()
    assert manager.detect().heavy_training is True
    assert any("自动补齐" in line for line in manager.last_debug)


def test_failed_import_prints_debug_paths(tmp_path: Path) -> None:
    empty = tmp_path / "EmptyEngine"
    empty.mkdir()
    manager = _manager(tmp_path)

    assert manager.import_engine_dir(empty) is False
    debug = manager.last_debug_text
    assert debug.startswith("[DEBUG] DLC path:")
    assert "[DEBUG] python_env:" in debug
    assert "worker:" in debug
    assert "校验失败" in debug


def test_heavy_environment_failure_is_recorded(
    tmp_path: Path,
) -> None:
    engine = _engine_dir(tmp_path, exe=False, heavy=True)

    def failing_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="ModuleNotFoundError: No module named 'torch'\n",
        )

    manager = RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json",
        subprocess_runner=failing_runner,
    )
    assert manager.import_engine_dir(engine) is True

    status = manager.detect()
    assert status.heavy_training is True
    assert status.heavy_verified is False
    assert "torch" in status.heavy_message
    assert "环境校验失败" in status.reason
    assert manager.last_heavy_status is not None
    assert manager.last_heavy_status.available is False

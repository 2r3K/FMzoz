"""V2.1.0 DLC 导入 UI、错误提示与真实量化联动测试。"""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.quantizer import QuantizableModel, QuantizerEngine  # noqa: E402
from src.core.runtime_manager import (  # noqa: E402
    QUANTIZE_NAME,
    RuntimeManager,
)
from src.ui.widgets.lab_panel import (  # noqa: E402
    ALL_IN_ONE_READY_BANNER,
    HEAVY_FAILED_BANNER,
    HEAVY_READY_BANNER,
    RUNTIME_BUTTON_TEXT,
    RUNTIME_COMPONENT_HINT,
    RUNTIME_HELP_TEXT,
    RUNTIME_IMPORT_ERROR,
    RUNTIME_INSTALLED_TEXT,
    RUNTIME_MISSING_BANNER,
    RUNTIME_PATH_LOST_BANNER,
    RUNTIME_READY_BANNER,
    RUNTIME_UNLOAD_TEXT,
    LabPanel,
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeLibrary:
    def __init__(self, root: Path) -> None:
        self._root = root
        self.manual_dirs = ()

    def library_root(self) -> Path:
        return self._root

    def scan_all(self):
        return []


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _engine_dir(tmp_path: Path, name: str = "FMzozEngine") -> Path:
    engine = tmp_path / name
    engine.mkdir(parents=True, exist_ok=True)
    (engine / QUANTIZE_NAME).write_bytes(b"MZfake")
    (engine / "runtime_manifest.json").write_text(
        json.dumps(
            {
                "name": "FMzoz Test Engine DLC",
                "version": "2.1.0-test",
                "components": ["llama.cpp", "python_runtime"],
            }
        ),
        encoding="utf-8",
    )
    return engine


def _manager(tmp_path: Path, runner=None) -> RuntimeManager:
    return RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json",
        subprocess_runner=runner,
    )


def _heavy_engine_dir(tmp_path: Path) -> Path:
    engine = _engine_dir(tmp_path, name="HeavyEngineDLC")
    (engine / "python_env").mkdir()
    (engine / "python_env" / "python.exe").write_bytes(b"MZpy")
    (engine / "trainer_worker.py").write_text(
        "print('heavy')\n", encoding="utf-8"
    )
    return engine


def _all_in_one_engine_dir(tmp_path: Path) -> Path:
    engine = _engine_dir(tmp_path, name="AllInOneEngineDLC")
    (engine / "python_env").mkdir(exist_ok=True)
    (engine / "python_env" / "python.exe").write_bytes(b"MZpy")
    (engine / "heavy_worker.py").write_text(
        "print('worker')\n", encoding="utf-8"
    )
    (engine / "heavy_task.py").write_text(
        "print('tasks')\n", encoding="utf-8"
    )
    (engine / "runtime_manifest.json").write_text(
        json.dumps(
            {
                "name": "FMzoz All-in-One Test DLC",
                "version": "2.3.1-test",
                "type": "all_in_one",
                "capabilities": ["quantize", "train"],
                "components": [
                    "llama-quantize.exe",
                    "llama.cpp",
                    "python_env",
                    "heavy_worker.py",
                    "heavy_task.py",
                ],
            }
        ),
        encoding="utf-8",
    )
    return engine


def _hardware() -> HardwareInfo:
    return HardwareInfo(
        ram_total_gb=64.0,
        vram_total_gb=24.0,
        has_cuda=True,
        has_nvidia_gpu=True,
        gpu_name="RTX 4090",
    )


def _panel(tmp_path: Path, manager: RuntimeManager) -> LabPanel:
    root = tmp_path / "models"
    root.mkdir(exist_ok=True)
    return LabPanel(
        FakeLibrary(root),
        quantizer=QuantizerEngine(duration_seconds=0.0),
        hardware=_hardware(),
        runtime_manager=manager,
    )


def test_import_button_helper_and_ready_state(
    app: QApplication, tmp_path: Path
) -> None:
    manager = _manager(tmp_path)
    panel = _panel(tmp_path, manager)
    engine = _engine_dir(tmp_path)
    app.processEvents()

    assert panel.runtime_button.text() == RUNTIME_BUTTON_TEXT
    assert panel.runtime_button.isEnabled() is True
    assert panel.runtime_help_label.text() == RUNTIME_HELP_TEXT
    assert "重型训练引擎（约数 GB）以 DLC 形式独立提供" in (
        panel.runtime_help_label.text()
    )
    assert panel.capability_label.text() == RUNTIME_MISSING_BANNER
    assert panel.mode_badge.text() == "ENGINE MISSING · TIER HIGH"

    assert panel.import_runtime_dir(str(engine)) is True
    app.processEvents()

    assert manager.is_ready() is True
    assert panel.capability_label.text() == RUNTIME_READY_BANNER
    assert panel.runtime_button.text() == RUNTIME_INSTALLED_TEXT
    assert panel.runtime_button.isEnabled() is False
    assert "导入成功" in panel.runtime_status_label.text()
    assert panel.runtime_manifest_label.isHidden() is False
    manifest_text = panel.runtime_manifest_label.text()
    assert "2.1.0-test" in manifest_text
    assert "llama.cpp" in manifest_text
    assert "python_runtime" in manifest_text
    assert "真实 GGUF 量化" in manifest_text
    assert "Python 转换/训练环境" in manifest_text
    state = json.loads(manager.state_path.read_text(encoding="utf-8"))
    assert Path(state["engine_dir"]) == engine.resolve()
    panel.close()


def test_low_tier_import_succeeds_but_banner_stays_demo(
    app: QApplication, tmp_path: Path
) -> None:
    manager = _manager(tmp_path)
    root = tmp_path / "models"
    root.mkdir(exist_ok=True)
    panel = LabPanel(
        FakeLibrary(root),
        quantizer=QuantizerEngine(duration_seconds=0.0),
        hardware=HardwareInfo(
            ram_total_gb=16.0,
            vram_total_gb=4.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 3050 Ti",
        ),
        runtime_manager=manager,
    )
    engine = _engine_dir(tmp_path)
    app.processEvents()

    assert panel.import_runtime_dir(str(engine)) is True
    app.processEvents()

    assert manager.is_ready() is True
    assert panel.runtime_button.text() == RUNTIME_INSTALLED_TEXT
    assert "导入成功" in panel.runtime_status_label.text()
    assert "演示模拟模式" in panel.capability_label.text()
    assert panel.mode_badge.text() == "DEMO MODE · TIER LOW"
    panel.close()


def test_invalid_engine_shows_import_error(
    app: QApplication, tmp_path: Path, monkeypatch
) -> None:
    captured: list[str] = []

    def fake_warning(parent, title, text):
        captured.append(text)

    monkeypatch.setattr(QMessageBox, "warning", fake_warning)
    manager = _manager(tmp_path)
    panel = _panel(tmp_path, manager)
    empty = tmp_path / "EmptyEngine"
    empty.mkdir()

    assert panel.import_runtime_dir(str(empty)) is False
    app.processEvents()

    assert captured == [RUNTIME_IMPORT_ERROR]
    assert "缺少核心组件" in manager.last_error
    assert panel.capability_label.text() == RUNTIME_MISSING_BANNER
    assert panel.runtime_button.text() == RUNTIME_BUTTON_TEXT
    assert "[DEBUG] DLC path:" in panel.runtime_status_label.text()
    assert "worker:" in panel.runtime_status_label.text()
    assert not manager.state_path.exists()
    panel.close()


def test_drive_root_is_rejected_with_folder_hint(
    app: QApplication, tmp_path: Path, monkeypatch
) -> None:
    captured: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda parent, title, text: captured.append(text),
    )
    manager = _manager(tmp_path)
    panel = _panel(tmp_path, manager)

    assert panel.import_runtime_dir(str(Path(tmp_path.anchor))) is False
    app.processEvents()

    assert captured == ["请选择解压后的引擎包文件夹"]
    assert "请选择解压后的引擎包文件夹" in manager.last_error
    panel.close()


def test_deleted_engine_path_downgrades_ui(
    app: QApplication, tmp_path: Path
) -> None:
    manager = _manager(tmp_path)
    panel = _panel(tmp_path, manager)
    engine = _engine_dir(tmp_path)
    assert panel.import_runtime_dir(str(engine)) is True
    assert panel.capability_label.text() == RUNTIME_READY_BANNER

    shutil.rmtree(engine)
    panel.on_shown()
    app.processEvents()

    assert panel.capability_label.text() == RUNTIME_PATH_LOST_BANNER
    assert "路径已失效" in panel.capability_label.text()
    assert manager.is_ready() is False
    assert manager.state_path.is_file()
    assert "原引擎路径已被删除" in panel.runtime_status_label.text()
    assert panel.runtime_button.isEnabled() is True
    assert panel.runtime_button.text() == RUNTIME_BUTTON_TEXT
    assert panel.runtime_unload_button.isHidden() is True
    panel.close()


def test_unload_requires_confirmation_and_keeps_dlc(
    app: QApplication, tmp_path: Path, monkeypatch
) -> None:
    manager = _manager(tmp_path)
    panel = _panel(tmp_path, manager)
    engine = _engine_dir(tmp_path)
    assert panel.import_runtime_dir(str(engine)) is True
    app.processEvents()
    assert panel.runtime_unload_button.isHidden() is False
    assert panel.runtime_unload_button.text() == RUNTIME_UNLOAD_TEXT

    answers = [QMessageBox.StandardButton.No]
    questions: list[str] = []

    def fake_question(parent, title, text, *args, **kwargs):
        questions.append(text)
        return answers.pop(0)

    monkeypatch.setattr(QMessageBox, "question", fake_question)
    panel.unload_runtime_pack()
    app.processEvents()
    assert manager.is_ready() is True
    assert panel.runtime_unload_button.isHidden() is False

    answers.append(QMessageBox.StandardButton.Yes)
    panel.unload_runtime_pack()
    app.processEvents()

    assert questions
    assert "您的 DLC 文件不会被删除" in questions[0]
    assert manager.is_ready() is False
    assert manager.detect().reason.startswith("真实引擎已卸载")
    assert panel.runtime_unload_button.isHidden() is True
    assert panel.runtime_button.text() == RUNTIME_BUTTON_TEXT
    assert panel.runtime_manifest_label.isHidden() is True
    assert panel.capability_label.text() == RUNTIME_MISSING_BANNER
    assert (engine / QUANTIZE_NAME).is_file()
    panel.close()


def test_real_quantization_uses_imported_dlc_executable(
    app: QApplication, tmp_path: Path
) -> None:
    manager = _manager(tmp_path)
    engine = _engine_dir(tmp_path)
    manager.import_engine_dir(engine)
    model = _write(
        tmp_path / "models" / "model-f16.gguf", b"GGUF-f16"
    )
    calls: list[list[str]] = []

    def fake_runner(command, **kwargs):
        calls.append(list(command))
        Path(command[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[2]).write_bytes(b"GGUF" + b"\x00" * 4092)
        return SimpleNamespace(
            returncode=0,
            stdout="llama_model_quantize: done",
            stderr="",
        )

    panel = LabPanel(
        FakeLibrary(tmp_path / "models"),
        quantizer=QuantizerEngine(
            duration_seconds=0.0, subprocess_runner=fake_runner
        ),
        hardware=_hardware(),
        runtime_manager=manager,
    )
    panel.show_quantizer()
    panel.scan_models()
    app.processEvents()
    assert panel.model_combo.count() == 2
    panel.model_combo.setCurrentIndex(
        panel.model_combo.findData(str(model))
    )
    output = tmp_path / "quantized-output"
    panel.output_edit.setText(str(output))
    app.processEvents()

    panel.start_button.click()
    _wait(app, lambda: panel._worker is None, timeout=5.0)

    result = panel.last_output
    assert result == output / "model-f16-Q4_K_M.gguf"
    assert result.read_bytes() == b"GGUF" + b"\x00" * 4092
    assert calls
    assert calls[0][0] == str(engine / QUANTIZE_NAME)
    log = panel.log_edit.toPlainText()
    assert "真实引擎 DLC 工具链" in log
    assert "真实模式" in log
    assert "真实量化完成" in log
    panel.close()


def test_heavy_training_dlc_without_quantize_tool_fails_explicitly(
    app: QApplication, tmp_path: Path
) -> None:
    def fake_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=0, stdout="True\n", stderr=""
        )

    manager = _manager(tmp_path, fake_runner)
    panel = _panel(tmp_path, manager)
    engine = _heavy_engine_dir(tmp_path)
    (engine / QUANTIZE_NAME).unlink()
    assert panel.import_runtime_dir(str(engine)) is True
    app.processEvents()

    model = QuantizableModel(
        name="model-f16",
        path=_write(
            tmp_path / "models" / "model-f16.gguf",
            b"GGUF-f16" + b"\x00" * 4092,
        ),
        size_bytes=4096,
        file_format=".gguf",
        modified_at=datetime.now(),
    )
    panel._selected_model = model
    panel.output_edit.setText(str(tmp_path / "quantized-output"))
    panel.start_quantization()
    app.processEvents()

    log = panel.log_edit.toPlainText()
    assert panel._worker is None
    assert "缺少 llama-quantize.exe" in log
    assert "不会伪造成功" in log
    assert "真实量化完成" not in log
    assert panel.success_label.text().startswith("❌")
    assert panel.success_label.isHidden() is False
    panel.close()


def test_heavy_training_dlc_shows_ready_banner(
    app: QApplication, tmp_path: Path
) -> None:
    def fake_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=0, stdout="True\n", stderr=""
        )

    manager = _manager(tmp_path, fake_runner)
    panel = _panel(tmp_path, manager)
    engine = _heavy_engine_dir(tmp_path)
    app.processEvents()

    assert panel.runtime_component_hint.text() == RUNTIME_COMPONENT_HINT
    assert "训练版约数 GB" in panel.runtime_component_hint.text()
    assert panel.import_runtime_dir(str(engine)) is True
    app.processEvents()

    status = manager.detect()
    assert status.heavy_training is True
    assert status.heavy_verified is True
    assert status.cuda_available is True
    assert panel.capability_label.text() == HEAVY_READY_BANNER
    assert panel.mode_badge.text() == "HEAVY MODE · TIER HIGH"
    assert "重型训练 DLC" in panel.capability_detail_label.text()
    assert "CUDA=True" in panel.capability_detail_label.text()
    panel.close()


def test_heavy_environment_failure_shows_warning(
    app: QApplication, tmp_path: Path, monkeypatch
) -> None:
    captured: list[str] = []

    def fake_warning(parent, title, text):
        captured.append(text)

    def failing_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="ModuleNotFoundError: No module named 'torch'\n",
        )

    monkeypatch.setattr(QMessageBox, "warning", fake_warning)
    manager = _manager(tmp_path, failing_runner)
    panel = _panel(tmp_path, manager)
    engine = _heavy_engine_dir(tmp_path)
    app.processEvents()

    assert panel.import_runtime_dir(str(engine)) is True
    app.processEvents()

    assert manager.detect().heavy_verified is False
    assert panel.capability_label.text() == HEAVY_FAILED_BANNER
    assert panel.runtime_button.text().startswith("📂 重新导入")
    assert captured and "重型训练环境校验失败" in captured[0]
    assert "torch" in captured[0]
    panel.close()


def test_all_in_one_dlc_shows_all_components_and_banner(
    app: QApplication, tmp_path: Path
) -> None:
    def fake_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=0, stdout="True\n", stderr=""
        )

    manager = _manager(tmp_path, fake_runner)
    panel = _panel(tmp_path, manager)
    engine = _all_in_one_engine_dir(tmp_path)
    app.processEvents()

    assert panel.import_runtime_dir(str(engine)) is True
    app.processEvents()

    status = manager.detect()
    assert status.all_in_one is True
    assert status.llama_quantize == engine / QUANTIZE_NAME
    assert status.heavy_training is True
    assert status.heavy_verified is True
    assert panel.capability_label.text() == ALL_IN_ONE_READY_BANNER
    assert panel.mode_badge.text() == "ALL-IN-ONE · TIER HIGH"
    manifest_text = panel.runtime_manifest_label.text()
    assert "全能 DLC" in manifest_text
    for component in (
        "llama-quantize.exe",
        "python_env",
        "heavy_worker.py",
        "heavy_task.py",
    ):
        assert component in manifest_text
    panel.close()


def test_all_in_one_missing_component_shows_specific_error(
    app: QApplication, tmp_path: Path, monkeypatch
) -> None:
    captured: list[tuple[str, str]] = []

    def fake_warning(parent, title, text):
        captured.append((title, text))

    monkeypatch.setattr(QMessageBox, "warning", fake_warning)
    manager = _manager(tmp_path, lambda command, **kwargs: SimpleNamespace(
        returncode=0, stdout="True\n", stderr=""
    ))
    panel = _panel(tmp_path, manager)
    engine = _all_in_one_engine_dir(tmp_path)
    (engine / QUANTIZE_NAME).unlink()
    app.processEvents()

    assert panel.import_runtime_dir(str(engine)) is False
    app.processEvents()

    assert captured
    assert "全能 DLC 缺少核心组件" in captured[0][1]
    assert "llama-quantize.exe" in captured[0][1]
    panel.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待 DLC / 量化任务结束超时")

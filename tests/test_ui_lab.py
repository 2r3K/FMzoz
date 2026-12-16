"""V2.1.0 实验室 UI、扫描与模拟量化流程测试。"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.config import AppConfig, ConfigManager  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.quantizer import QuantizerEngine  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402
from src.ui.widgets.lab_panel import LabPanel, RUNTIME_MISSING_BANNER  # noqa: E402
from tests.lab_helpers import wait_for_lab_scan  # noqa: E402
from tests.runtime_helpers import install_ready_runtime  # noqa: E402
from tests.weight_helpers import write_fake_weight  # noqa: E402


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


class SlowLibrary(FakeLibrary):
    def scan_all(self):
        import time

        time.sleep(0.25)
        return []


def test_model_scan_shows_progress_bar(
    app: QApplication, tmp_path: Path
) -> None:
    panel = LabPanel(
        SlowLibrary(tmp_path / "models"),
        quantizer=QuantizerEngine(duration_seconds=0.0),
    )
    panel.show_distiller()
    app.processEvents()

    assert panel.scan_progress.isHidden() is False
    assert panel.scan_loading_label.isHidden() is False
    assert "扫描" in panel.scan_loading_label.text()
    assert "扫描" in panel.scan_progress.format()

    wait_for_lab_scan(app, panel)
    app.processEvents()
    assert panel.scan_progress.isHidden() is True
    assert panel.scan_loading_label.isHidden() is True
    panel.close()


def _write_model(path: Path, size: int = 2048) -> Path:
    return write_fake_weight(path, size)


def test_lab_entrance_requires_manual_scan(
    app: QApplication, tmp_path: Path
) -> None:
    model = _write_model(
        tmp_path / "models" / "Qwen2.5-14B-BF16" / "model.safetensors"
    )
    panel = LabPanel(
        FakeLibrary(model.parent.parent),
        quantizer=QuantizerEngine(duration_seconds=0.0),
    )

    assert panel.page_stack.currentWidget() is panel.entry_page
    assert panel.model_combo.count() == 1
    assert "尚未扫描" in panel.scan_status_label.text()
    assert "实验性功能" in panel.warning_label.text()
    assert "演示模拟模式" in panel.capability_label.text()
    assert panel.mode_badge.text() == "DEMO MODE · TIER LOW"

    panel.open_quantizer_button.click()
    app.processEvents()
    assert panel.page_stack.currentWidget() is panel.quantizer_page
    assert panel.model_combo.count() == 1
    assert panel.options_frame.isHidden() is True
    assert panel.input_dir_edit.text().endswith("models")

    panel.scan_button.click()
    app.processEvents()
    assert panel.model_combo.count() == 2
    assert panel.model_combo.itemText(1).startswith(
        "Qwen2.5-14B-BF16"
    )
    assert panel.model_combo.itemData(1) == str(model)
    assert panel.model_combo.currentIndex() == 0
    assert panel.options_frame.isHidden() is True
    panel.close()


def test_quantizer_scans_only_selected_input_dir(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    first = _write_model(root / "A" / "model.safetensors")
    _write_model(root / "B" / "model.safetensors")
    panel = LabPanel(
        FakeLibrary(root),
        quantizer=QuantizerEngine(duration_seconds=0.0),
    )
    panel.show_quantizer()
    panel.input_dir_edit.setText(str(first.parent))
    panel.scan_button.click()
    app.processEvents()

    assert panel.model_combo.count() == 2
    assert panel.model_combo.itemData(1) == str(first)
    assert "model.safetensors" in panel.model_combo.itemText(1)
    panel.close()


def test_quantizer_refuses_drive_root_as_input(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    _write_model(root / "demo" / "model.safetensors")
    panel = LabPanel(
        FakeLibrary(root),
        quantizer=QuantizerEngine(duration_seconds=0.0),
    )
    panel.input_dir_edit.setText(tmp_path.anchor)
    panel.scan_button.click()
    app.processEvents()

    assert "不能是磁盘根目录" in panel.scan_status_label.text()
    assert panel.model_combo.count() == 1
    panel.close()


def test_selecting_model_shows_options_and_saves_gguf(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    model_path = _write_model(
        root / "DeepSeek-R1-7B-FP16" / "model.safetensors"
    )
    panel = LabPanel(
        FakeLibrary(root),
        quantizer=QuantizerEngine(duration_seconds=0.0),
    )
    panel.show_quantizer()
    panel.scan_button.click()
    app.processEvents()
    assert panel.model_combo.count() == 2

    panel.model_combo.setCurrentIndex(
        panel.model_combo.findData(str(model_path))
    )
    app.processEvents()
    assert panel.selected_model is not None
    assert panel.options_frame.isHidden() is False
    assert panel.format_combo.currentData() == "Q4_K_M"
    assert panel.output_edit.text().endswith("quantized")

    output_dir = tmp_path / "quantized_output"
    panel.output_edit.setText(str(output_dir))
    panel.start_button.click()
    _wait(app, lambda: panel.last_output is not None and panel._worker is None)

    result = panel.last_output
    assert result is not None
    assert result == output_dir / "DeepSeek-R1-7B-FP16-Q4_K_M.gguf"
    assert result.is_file()
    assert result.stat().st_size == 64 * 1024
    assert panel.progress_bar.value() == 100
    assert panel.percent_label.text() == "100%"
    assert panel.success_label.isHidden() is False
    assert "量化成功" in panel.success_label.text()
    log = panel.log_edit.toPlainText()
    assert "正在加载模型权重..." in log
    assert "正在计算张量缩放因子..." in log
    assert "正在执行 Q4_K_M 矩阵压缩..." in log
    assert "正在写入 GGUF 文件头..." in log
    assert "已使用安全模拟模式" in log
    assert "量化成功" in log
    panel.close()


def test_capability_banner_switches_after_hardware_scan(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    panel = LabPanel(
        FakeLibrary(root),
        quantizer=QuantizerEngine(duration_seconds=0.0),
    )
    assert "演示模拟模式" in panel.capability_label.text()

    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=64.0,
            vram_total_gb=24.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 4090",
        )
    )
    app.processEvents()

    assert "真实执行模式" not in panel.capability_label.text()
    assert panel.capability_label.text() == RUNTIME_MISSING_BANNER
    assert panel.capability.can_run("real_quantize") is True
    assert panel.mode_badge.text() == "ENGINE MISSING · TIER HIGH"

    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=32.0,
            vram_total_gb=8.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 4060",
        )
    )
    assert "部分功能可用" not in panel.capability_label.text()
    assert panel.capability_label.text() == RUNTIME_MISSING_BANNER
    assert panel.capability.can_run("lora_finetune") is True
    assert panel.capability.can_run("real_quantize") is False
    assert panel.mode_badge.text() == "PARTIAL · TIER MID"
    panel.close()


def test_high_tier_triggers_real_framework(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    model_path = _write_model(root / "demo" / "model.safetensors")
    high = HardwareInfo(
        ram_total_gb=64.0,
        vram_total_gb=24.0,
        has_cuda=True,
        has_nvidia_gpu=True,
        gpu_name="RTX 4090",
    )
    panel = LabPanel(
        FakeLibrary(root),
        hardware=high,
        quantizer=QuantizerEngine(
            duration_seconds=0.0,
            llama_quantize_path=tmp_path / "missing-tool.exe",
        ),
        runtime_manager=install_ready_runtime(tmp_path),
    )
    panel.show_quantizer()
    panel.scan_button.click()
    app.processEvents()
    panel.model_combo.setCurrentIndex(
        panel.model_combo.findData(str(model_path))
    )
    panel.output_edit.setText(str(tmp_path / "out"))
    panel.start_button.click()
    _wait(app, lambda: panel._worker is None)

    log = panel.log_edit.toPlainText()
    assert "真实执行" in log
    assert "真实量化需要 GGUF 输入" in log
    assert panel.last_output is None
    assert "真实模式" in panel.scan_status_label.text() or (
        "失败" in panel.scan_status_label.text()
    )
    panel.close()


def test_lab_shutdown_cancels_running_mock(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    model_path = _write_model(root / "demo" / "model.safetensors")
    panel = LabPanel(
        FakeLibrary(root),
        quantizer=QuantizerEngine(duration_seconds=10.0),
    )
    panel.show_quantizer()
    panel.scan_button.click()
    app.processEvents()
    panel.model_combo.setCurrentIndex(
        panel.model_combo.findData(str(model_path))
    )
    panel.output_edit.setText(str(tmp_path / "out"))
    panel.start_button.click()
    _wait(app, lambda: panel._worker is not None and panel._worker.isRunning())

    assert panel.shutdown(timeout_ms=3000) is True
    assert panel.last_output is None
    assert not (tmp_path / "out" / "demo-Q4_K_M.gguf").exists()
    panel.close()


def test_quantization_finished_refreshes_model_lists(
    app: QApplication, tmp_path: Path, monkeypatch
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    window = MainWindow(auto_scan=False, config_manager=manager)
    calls: list[str] = []
    monkeypatch.setattr(
        window.library_panel,
        "refresh",
        lambda: calls.append("library"),
    )
    monkeypatch.setattr(
        window.chat_panel,
        "refresh_models",
        lambda: calls.append("chat"),
    )
    monkeypatch.setattr(
        window.tools_panel,
        "refresh_models",
        lambda: calls.append("tools"),
    )
    window._on_quantization_finished(
        str(tmp_path / "model-Q4_K_M.gguf")
    )
    assert calls == ["library", "chat", "tools"]
    window.close()


def test_main_window_has_lab_nav(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(
        AppConfig(
            model_save_path=str(tmp_path / "models"),
            first_run_tip_shown=True,
        )
    )
    window = MainWindow(auto_scan=False, config_manager=manager)

    window.nav_lab.click()
    app.processEvents()

    assert window.nav_lab.isChecked() is True
    assert window._content_stack.currentWidget() is window.lab_panel
    assert "实验室" in window.status_label.text()
    assert window.lab_panel.model_combo.count() == 1
    window.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待实验室后台任务结束超时")

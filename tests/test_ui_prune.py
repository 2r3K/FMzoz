"""V2.1.0 实验室模型剪枝 UI、滑块联动与终端日志测试。"""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.pruner import HIGH_SPARSITY_WARNING  # noqa: E402
from src.core.quantizer import QuantizerEngine  # noqa: E402
from src.ui.widgets.lab_panel import LabPanel  # noqa: E402
from tests.lab_helpers import wait_for_lab_scan  # noqa: E402
from tests.runtime_helpers import install_ready_runtime  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeLibrary:
    def __init__(self, root: Path, models: list[SimpleNamespace]) -> None:
        self._root = root
        self._models = models
        self.manual_dirs = ()

    def library_root(self) -> Path:
        return self._root

    def scan_all(self):
        return list(self._models)


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _setup(tmp_path: Path, *, runtime_ready: bool = False):
    models = tmp_path / "models"
    model = _write(models / "Qwen2.5-7B-Instruct.gguf", b"m" * 4096)
    output = tmp_path / "pruned"
    library = FakeLibrary(
        models,
        [SimpleNamespace(name="Qwen2.5-7B-Instruct", path=model)],
    )
    panel = LabPanel(
        library,
        quantizer=QuantizerEngine(duration_seconds=0.0),
        prune_duration_seconds=0.0,
        runtime_manager=(
            install_ready_runtime(tmp_path) if runtime_ready else None
        ),
    )
    return panel, model, output


def test_prune_entry_slider_and_high_sparsity_warning(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, output = _setup(tmp_path)

    assert panel.open_prune_button.text() == "✂️ 模型剪枝"
    panel.show_pruner()
    wait_for_lab_scan(app, panel)
    app.processEvents()
    assert panel.page_stack.currentWidget() is panel.pruner_page
    assert panel.prune_model_combo.count() >= 2
    panel.prune_model_combo.setCurrentIndex(
        panel.prune_model_combo.findData(str(model))
    )
    panel.prune_output_edit.setText(str(output))
    app.processEvents()
    assert panel.prune_start_button.isEnabled() is True
    assert panel.prune_sparsity_slider.value() == 50
    assert panel.prune_sparsity_label.text() == "50%"
    assert panel.prune_warning_label.isHidden() is True

    panel.prune_sparsity_slider.setValue(90)
    app.processEvents()
    assert panel.prune_sparsity_label.text() == "90%"
    assert panel.prune_warning_label.isHidden() is False
    assert panel.prune_warning_label.text() == HIGH_SPARSITY_WARNING
    assert "变成智障" in panel.prune_warning_label.text()

    panel.prune_sparsity_slider.setValue(80)
    app.processEvents()
    assert panel.prune_warning_label.isHidden() is True
    panel.close()


def test_mock_pruning_streams_logs_and_writes_file(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, output = _setup(tmp_path)
    panel.show_pruner()
    wait_for_lab_scan(app, panel)
    panel.prune_model_combo.setCurrentIndex(
        panel.prune_model_combo.findData(str(model))
    )
    panel.prune_output_edit.setText(str(output))
    panel.prune_method_combo.setCurrentIndex(
        panel.prune_method_combo.findData("l1_norm")
    )
    panel.prune_sparsity_slider.setValue(50)
    app.processEvents()
    assert panel.prune_start_button.isEnabled() is True

    panel.prune_start_button.click()
    _wait(
        app,
        lambda: panel.prune_last_output is not None
        and panel._prune_worker is None,
    )

    result = panel.prune_last_output
    assert result is not None
    assert result == output / "Qwen2.5-7B-Instruct-sparsity-50.gguf"
    assert result.is_file()
    assert result.stat().st_size == 48 * 1024
    assert panel.prune_progress.value() == 100
    assert panel.prune_percent.text() == "100%"
    assert panel.prune_success_label.isHidden() is False
    assert "剪枝成功" in panel.prune_success_label.text()
    log = panel.prune_log_edit.toPlainText()
    assert "Analyzing weight distribution of 291 layers" in log
    assert "Applying L1 Norm pruning with 50% sparsity" in log
    assert "Removed 1,245,678,912 parameters" in log
    assert "Accuracy degradation may occur" in log
    assert "Pruning complete" in log
    panel.close()


def test_high_tier_without_heavy_dlc_keeps_mock_pruning(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, output = _setup(tmp_path, runtime_ready=True)
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=64.0,
            vram_total_gb=24.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 4090",
        )
    )
    panel.show_pruner()
    wait_for_lab_scan(app, panel)
    panel.prune_model_combo.setCurrentIndex(
        panel.prune_model_combo.findData(str(model))
    )
    panel.prune_output_edit.setText(str(output))
    panel.prune_sparsity_slider.setValue(30)
    app.processEvents()

    panel.prune_start_button.click()
    _wait(
        app,
        lambda: panel.prune_last_output is not None
        and panel._prune_worker is None,
    )

    result = panel.prune_last_output
    assert result is not None
    assert result.is_file()
    assert result.suffix == ".gguf"
    log = panel.prune_log_edit.toPlainText()
    assert "Pruning complete" in log
    assert "失败" not in panel.prune_success_label.text()
    panel.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待剪枝后台任务结束超时")

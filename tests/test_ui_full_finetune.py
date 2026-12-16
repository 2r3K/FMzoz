"""V2.1.0 全量微调 UI：红色警告、默认参数、Mock 日志与真实模式测试。"""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.fine_tuner import FULL_FINETUNE_WARNING  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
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
    dataset = tmp_path / "dataset"
    _write(dataset / "train.jsonl", b'{"text": "hello"}\n')
    output = tmp_path / "full-ft"
    library = FakeLibrary(
        models,
        [SimpleNamespace(name="Qwen2.5-7B-Instruct", path=model)],
    )
    panel = LabPanel(
        library,
        quantizer=QuantizerEngine(duration_seconds=0.0),
        full_duration_seconds=0.0,
        runtime_manager=(
            install_ready_runtime(tmp_path) if runtime_ready else None
        ),
    )
    return panel, model, dataset, output


def test_full_entry_red_warning_and_default_parameters(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, dataset, output = _setup(tmp_path)

    assert panel.open_full_button.text() == "🧠 全量微调"
    panel.show_full_finetuner()
    wait_for_lab_scan(app, panel)
    app.processEvents()
    assert panel.page_stack.currentWidget() is panel.full_page
    assert panel.full_warning_label.isHidden() is False
    assert panel.full_warning_label.objectName() == "labFullWarning"
    assert panel.full_warning_label.text() == FULL_FINETUNE_WARNING
    assert "80GB 以上显存" in panel.full_warning_label.text()
    assert "内存溢出或死机" in panel.full_warning_label.text()
    assert panel.full_lr_combo.currentText() == "2e-5"
    assert panel.full_epochs_spin.value() == 3
    assert panel.full_start_button.isEnabled() is False

    panel.full_model_combo.setCurrentIndex(
        panel.full_model_combo.findData(str(model))
    )
    panel.full_dataset_edit.setText(str(dataset))
    panel.full_output_edit.setText(str(output))
    app.processEvents()
    assert panel.full_start_button.isEnabled() is True
    assert panel.full_start_button.text() == "🔥 开始全量微调"
    panel.close()


def test_mock_full_finetune_logs_start_with_hardware_probe(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, dataset, output = _setup(tmp_path)
    panel.show_full_finetuner()
    wait_for_lab_scan(app, panel)
    panel.full_model_combo.setCurrentIndex(
        panel.full_model_combo.findData(str(model))
    )
    panel.full_dataset_edit.setText(str(dataset))
    panel.full_output_edit.setText(str(output))
    panel.full_lr_combo.setCurrentIndex(
        panel.full_lr_combo.findData(2e-5)
    )
    panel.full_epochs_spin.setValue(3)
    app.processEvents()

    panel.full_start_button.click()
    _wait(
        app,
        lambda: panel.full_last_output is not None
        and panel._full_worker is None,
    )

    result = panel.full_last_output
    assert result is not None
    assert result == output / "Qwen2.5-7B-Instruct-full-ft.gguf"
    assert result.is_file()
    assert result.stat().st_size == 64 * 1024
    assert panel.full_progress.value() == 100
    assert panel.full_percent.text() == "100%"
    assert panel.full_success_label.isHidden() is False
    assert "全量微调完成" in panel.full_success_label.text()

    log = panel.full_log_edit.toPlainText()
    lines = log.splitlines()
    assert lines[0] == "正在检测硬件能力..."
    assert "[WARN] VRAM insufficient, entering MOCK mode." in log
    assert (
        "[INFO] Initializing full parameter updates for 7B model..." in log
    )
    assert (
        "[WARN] Full fine-tuning requires ~56GB VRAM for weights + "
        "gradients + optimizer states." in log
    )
    assert "[INFO] Epoch 1/3 | Loss: 1.245 | LR: 2e-5" in log
    assert "[WARN] Simulating highly intensive matrix multiplications..." in log
    assert log.splitlines()[-1].endswith(
        "[INFO] Full fine-tuning simulated successfully. "
        "Real training requires cloud A100/H100 clusters."
    )
    panel.close()


def test_high_tier_without_heavy_dlc_keeps_mock_full_finetune(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, dataset, output = _setup(
        tmp_path, runtime_ready=True
    )
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=64.0,
            vram_total_gb=80.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="NVIDIA A100 80GB",
        )
    )
    panel.show_full_finetuner()
    wait_for_lab_scan(app, panel)
    panel.full_model_combo.setCurrentIndex(
        panel.full_model_combo.findData(str(model))
    )
    panel.full_dataset_edit.setText(str(dataset))
    panel.full_output_edit.setText(str(output))
    app.processEvents()

    panel.full_start_button.click()
    _wait(
        app,
        lambda: panel.full_last_output is not None
        and panel._full_worker is None,
    )

    result = panel.full_last_output
    assert result is not None
    assert result.is_file()
    assert result.suffix == ".gguf"
    log = panel.full_log_edit.toPlainText()
    assert "MOCK mode" in log
    assert "Full fine-tuning simulated successfully" in log
    assert "失败" not in panel.full_success_label.text()
    panel.close()


def test_missing_dataset_files_blocks_start(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, _dataset, output = _setup(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    panel.show_full_finetuner()
    wait_for_lab_scan(app, panel)
    panel.full_model_combo.setCurrentIndex(
        panel.full_model_combo.findData(str(model))
    )
    panel.full_dataset_edit.setText(str(empty))
    panel.full_output_edit.setText(str(output))
    app.processEvents()

    assert panel.full_error_label.isHidden() is False
    assert "未找到 .jsonl" in panel.full_error_label.text()
    assert panel.full_start_button.isEnabled() is False
    panel.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待全量微调后台任务结束超时")

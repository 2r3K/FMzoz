"""V2.1.0 实验室模型蒸馏 UI、防呆与日志流测试。"""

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
    teacher = _write(models / "Qwen2.5-7B-Instruct.gguf", b"t" * 4096)
    student = _write(models / "Qwen2.5-1.5B-Instruct.gguf", b"s" * 2048)
    dataset = tmp_path / "dataset"
    _write(dataset / "train.jsonl", b'{"text": "hello"}\n')
    output = tmp_path / "distilled"
    library = FakeLibrary(
        models,
        [
            SimpleNamespace(name="Qwen2.5-7B-Instruct", path=teacher),
            SimpleNamespace(name="Qwen2.5-1.5B-Instruct", path=student),
        ],
    )
    panel = LabPanel(
        library,
        quantizer=QuantizerEngine(duration_seconds=0.0),
        distill_duration_seconds=0.0,
        runtime_manager=(
            install_ready_runtime(tmp_path) if runtime_ready else None
        ),
    )
    return panel, teacher, student, dataset, output


def _select(panel: LabPanel, teacher: Path, student: Path) -> None:
    panel.teacher_combo.setCurrentIndex(
        panel.teacher_combo.findData(str(teacher))
    )
    panel.student_combo.setCurrentIndex(
        panel.student_combo.findData(str(student))
    )


def test_distill_entry_and_teacher_student_guard(
    app: QApplication, tmp_path: Path
) -> None:
    panel, teacher, student, dataset, output = _setup(tmp_path)

    assert panel.open_distill_button.text() == "⚗️ 模型蒸馏"
    panel.show_distiller()
    wait_for_lab_scan(app, panel)
    app.processEvents()
    assert panel.page_stack.currentWidget() is panel.distiller_page
    assert panel.teacher_combo.count() >= 2
    assert panel.student_combo.count() >= 2

    _select(panel, student, teacher)
    panel.dataset_edit.setText(str(dataset))
    panel.distill_output_edit.setText(str(output))
    app.processEvents()

    assert panel.distill_error_label.isHidden() is False
    assert "教师模型参数应大于学生模型" in panel.distill_error_label.text()
    assert panel.distill_start_button.isEnabled() is False

    _select(panel, teacher, student)
    app.processEvents()
    assert panel.distill_error_label.isHidden() is True
    assert panel.distill_start_button.isEnabled() is True
    panel.close()


def test_mock_distillation_streams_logs_and_writes_file(
    app: QApplication, tmp_path: Path
) -> None:
    panel, teacher, student, dataset, output = _setup(tmp_path)
    panel.show_distiller()
    wait_for_lab_scan(app, panel)
    _select(panel, teacher, student)
    panel.dataset_edit.setText(str(dataset))
    panel.distill_output_edit.setText(str(output))
    panel.strategy_combo.setCurrentIndex(
        panel.strategy_combo.findData("feature_alignment")
    )
    app.processEvents()
    assert panel.distill_start_button.isEnabled() is True

    panel.distill_start_button.click()
    _wait(
        app,
        lambda: panel.distill_last_output is not None
        and panel._distill_worker is None,
    )

    result = panel.distill_last_output
    assert result is not None
    assert result == output / (
        "Qwen2.5-1.5B-Instruct-distilled-feature_alignment.gguf"
    )
    assert result.is_file()
    assert result.stat().st_size == 48 * 1024
    assert panel.distill_progress.value() == 100
    assert panel.distill_percent.text() == "100%"
    assert panel.distill_success_label.isHidden() is False
    assert "蒸馏成功" in panel.distill_success_label.text()
    log = panel.distill_log_edit.toPlainText()
    assert "Loading dataset... found" in log
    assert "Initializing teacher model" in log
    assert "CUDA Out of Memory detected" in log
    assert "Epoch 1/3 | Loss:" in log
    assert "Epoch 3/3 | Loss:" in log
    assert "Distillation complete" in log
    panel.close()


def test_high_tier_without_heavy_dlc_keeps_mock_distillation(
    app: QApplication, tmp_path: Path
) -> None:
    panel, teacher, student, dataset, output = _setup(
        tmp_path, runtime_ready=True
    )
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=64.0,
            vram_total_gb=24.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 4090",
        )
    )
    panel.show_distiller()
    wait_for_lab_scan(app, panel)
    _select(panel, teacher, student)
    panel.dataset_edit.setText(str(dataset))
    panel.distill_output_edit.setText(str(output))
    app.processEvents()

    panel.distill_start_button.click()
    _wait(
        app,
        lambda: panel.distill_last_output is not None
        and panel._distill_worker is None,
    )

    result = panel.distill_last_output
    assert result is not None
    assert result.is_file()
    assert result.suffix == ".gguf"
    log = panel.distill_log_edit.toPlainText()
    assert "CUDA Out of Memory detected" in log
    assert "Distillation complete" in log
    assert "失败" not in panel.distill_success_label.text()
    panel.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待蒸馏后台任务结束超时")

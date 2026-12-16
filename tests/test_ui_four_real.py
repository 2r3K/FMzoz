"""V2.3.0 四个实验室页面的真实模式 UI 集成测试。

使用假 heavy_worker.py 验证：重型 DLC 就绪且硬件达标时，
蒸馏/剪枝/全量微调/向量微调页面会以 Real 模式启动子进程、
流式显示日志并校验产物，而不是回退 Mock。
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.capability import (  # noqa: E402
    FEATURE_DISTILL,
    FEATURE_FULL_FINETUNE,
    FEATURE_PRUNE,
    FEATURE_VECTOR_FINETUNE,
)
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.quantizer import QuantizerEngine  # noqa: E402
from src.ui.widgets.lab_panel import (  # noqa: E402
    DISTILL_MODE_REAL,
    EMBEDDING_MODE_REAL,
    FULL_MODE_REAL,
    PRUNE_MODE_REAL,
    LabPanel,
)
from tests.lab_helpers import wait_for_lab_scan  # noqa: E402
from tests.test_heavy_four_tasks import _worker_body  # noqa: E402
from tests.test_ui_instruction_real import FakeHeavyRuntime  # noqa: E402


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


def _write_model_dir(root: Path, name: str, *, embedding: bool = False) -> Path:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        '{"model_type": "qwen2"}', encoding="utf-8"
    )
    (path / "pytorch_model.bin").write_bytes(b"base-weights")
    if embedding:
        (path / "modules.json").write_text("[]", encoding="utf-8")
    return path


def _dlc(tmp_path: Path) -> Path:
    root = tmp_path / "HeavyDLC"
    (root / "python_env").mkdir(parents=True, exist_ok=True)
    (root / "heavy_worker.py").write_text(_worker_body(), encoding="utf-8")
    return root


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    root.mkdir(exist_ok=True)
    (root / "train.jsonl").write_text(
        '{"text": "hello"}\n{"text": "world"}\n', encoding="utf-8"
    )
    return root


def _panel(tmp_path: Path, dlc: Path) -> LabPanel:
    panel = LabPanel(
        FakeLibrary(tmp_path / "models"),
        quantizer=QuantizerEngine(duration_seconds=0.0),
        distill_duration_seconds=0.0,
        prune_duration_seconds=0.0,
        full_duration_seconds=0.0,
        embedding_duration_seconds=0.0,
        runtime_manager=FakeHeavyRuntime(dlc),
        worker_python_executable=sys.executable,
    )
    return panel


def _wait(app: QApplication, predicate, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待四个真实训练 UI 任务结束超时")


def _high_hardware() -> HardwareInfo:
    return HardwareInfo(
        ram_total_gb=64.0,
        vram_total_gb=24.0,
        has_cuda=True,
        has_nvidia_gpu=True,
        gpu_name="RTX 4090",
    )


def test_real_distillation_from_ui(app: QApplication, tmp_path: Path) -> None:
    dlc = _dlc(tmp_path)
    teacher = _write_model_dir(tmp_path / "models", "teacher-7B")
    student = _write_model_dir(tmp_path / "models", "student-1B")
    dataset = _dataset(tmp_path)
    output = tmp_path / "distill-output"
    panel = _panel(tmp_path, dlc)
    panel.set_hardware(_high_hardware())
    panel.show_distiller()
    wait_for_lab_scan(app, panel)
    panel.teacher_combo.addItem("teacher-7B", str(teacher))
    panel.student_combo.addItem("student-1B", str(student))
    panel.teacher_combo.setCurrentIndex(
        panel.teacher_combo.findData(str(teacher))
    )
    panel.student_combo.setCurrentIndex(
        panel.student_combo.findData(str(student))
    )
    panel.dataset_edit.setText(str(dataset))
    panel.distill_output_edit.setText(str(output))
    app.processEvents()

    panel.distill_start_button.click()
    _wait(
        app,
        lambda: panel.distill_last_output is not None
        and panel._distill_worker is None,
    )

    assert panel._distill_mode == DISTILL_MODE_REAL
    assert panel.distill_last_output == output
    assert (output / "config.json").is_file()
    log = panel.distill_log_edit.toPlainText()
    assert "正在启动真实模型蒸馏…" in log
    assert "step=2/2" in log
    assert "loss=0.987654" in log
    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == "distill"
    assert received["teacher_model_path"] == str(teacher)
    assert received["student_model_path"] == str(student)
    panel.close()


def test_real_pruning_from_ui(app: QApplication, tmp_path: Path) -> None:
    dlc = _dlc(tmp_path)
    model = _write_model_dir(tmp_path / "models", "base-1B")
    output = tmp_path / "prune-output"
    panel = _panel(tmp_path, dlc)
    panel.set_hardware(_high_hardware())
    panel.show_pruner()
    wait_for_lab_scan(app, panel)
    panel.prune_model_combo.addItem("base-1B", str(model))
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

    assert panel._prune_mode == PRUNE_MODE_REAL
    assert panel.prune_last_output == output
    assert (output / "config.json").is_file()
    log = panel.prune_log_edit.toPlainText()
    assert "正在启动真实模型剪枝…" in log
    assert "step=2/2" in log
    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == "prune"
    assert received["pruning_method"] == "l1_norm"
    assert received["target_sparsity"] == "0.3"
    panel.close()


def test_real_full_finetune_from_ui(app: QApplication, tmp_path: Path) -> None:
    dlc = _dlc(tmp_path)
    model = _write_model_dir(tmp_path / "models", "base-1B")
    dataset = _dataset(tmp_path)
    output = tmp_path / "full-output"
    panel = _panel(tmp_path, dlc)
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
    panel.full_model_combo.addItem("base-1B", str(model))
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

    assert panel._full_mode == FULL_MODE_REAL
    assert panel.full_last_output == output
    assert (output / "config.json").is_file()
    log = panel.full_log_edit.toPlainText()
    assert "正在启动真实全量微调…" in log
    assert "step=2/2" in log
    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == "full_finetune"
    assert received["model_path"] == str(model)
    panel.close()


def test_real_embedding_from_ui(app: QApplication, tmp_path: Path) -> None:
    dlc = _dlc(tmp_path)
    model = _write_model_dir(
        tmp_path / "models", "bge-small", embedding=True
    )
    dataset = _dataset(tmp_path)
    output = tmp_path / "embedding-output"
    panel = _panel(tmp_path, dlc)
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=32.0,
            vram_total_gb=8.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 4060",
        )
    )
    panel.show_embedding_finetuner()
    wait_for_lab_scan(app, panel)
    panel.embedding_model_combo.addItem("bge-small", str(model))
    panel.embedding_model_combo.setCurrentIndex(
        panel.embedding_model_combo.findData(str(model))
    )
    panel.embedding_dataset_edit.setText(str(dataset))
    panel.embedding_output_edit.setText(str(output))
    app.processEvents()

    panel.embedding_start_button.click()
    _wait(
        app,
        lambda: panel.embedding_last_output is not None
        and panel._embedding_worker is None,
    )

    assert panel._embedding_mode == EMBEDDING_MODE_REAL
    assert panel.embedding_last_output == output
    assert (output / "modules.json").is_file()
    log = panel.embedding_log_edit.toPlainText()
    assert "正在启动真实向量微调…" in log
    assert "step=2/2" in log
    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == "embedding"
    assert received["base_embedding_model"] == str(model)
    panel.close()


@pytest.mark.parametrize(
    "feature_name,feature_label",
    [
        (FEATURE_DISTILL, "模型蒸馏"),
        (FEATURE_PRUNE, "模型剪枝"),
        (FEATURE_FULL_FINETUNE, "全量微调"),
        (FEATURE_VECTOR_FINETUNE, "向量微调"),
    ],
)
def test_force_real_low_spec_reuses_single_confirm(
    app: QApplication,
    tmp_path: Path,
    feature_name: str,
    feature_label: str,
) -> None:
    del app
    dlc = _dlc(tmp_path)
    panel = _panel(tmp_path, dlc)
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=8.0,
            vram_total_gb=2.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="GTX 1050",
        )
    )
    panel.set_force_real(True)
    prompts: list[str] = []

    def decline(feature: str) -> bool:
        prompts.append(feature)
        return False

    panel._confirm_force_real = decline
    mode = panel._select_worker_mode(
        feature_name=feature_name,
        feature_label=feature_label,
        runtime=panel._runtime_manager.detect(),
    )

    assert mode is None
    assert prompts == [feature_label]
    panel.close()


def test_ui_emergency_brake_marks_failure_and_restores_buttons(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "src.core.heavy_runner.DEFAULT_STALL_TIMEOUT_SECONDS", 0.5
    )
    dlc = _dlc(tmp_path)
    (dlc / "heavy_worker.py").write_text(
        "import time\n"
        "print('蒸馏已启动', flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    teacher = _write_model_dir(tmp_path / "models", "teacher-7B")
    student = _write_model_dir(tmp_path / "models", "student-1B")
    dataset = _dataset(tmp_path)
    output = tmp_path / "emergency-distill-output"
    panel = _panel(tmp_path, dlc)
    panel.set_hardware(_high_hardware())
    panel.show_distiller()
    wait_for_lab_scan(app, panel)
    panel.teacher_combo.addItem("teacher-7B", str(teacher))
    panel.student_combo.addItem("student-1B", str(student))
    panel.teacher_combo.setCurrentIndex(
        panel.teacher_combo.findData(str(teacher))
    )
    panel.student_combo.setCurrentIndex(
        panel.student_combo.findData(str(student))
    )
    panel.dataset_edit.setText(str(dataset))
    panel.distill_output_edit.setText(str(output))
    app.processEvents()

    panel.distill_start_button.click()
    _wait(
        app,
        lambda: panel._distill_worker is None
        and "任务因疑似卡死已被紧急制动中断"
        in panel.distill_success_label.text(),
    )

    assert "蒸馏失败" in panel.distill_success_label.text()
    assert "检测到任务超过" in panel.distill_log_edit.toPlainText()
    assert panel.distill_start_button.isEnabled() is True
    assert not any(
        getattr(thread, "name", "") == "fmzoz-stall-watchdog"
        and thread.is_alive()
        for thread in threading.enumerate()
    )
    assert not (output / "config.json").exists()
    panel.close()

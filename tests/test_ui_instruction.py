"""V2.1.0 指令微调 UI：LoRA 参数、引导文案、日志流与六按钮首页测试。"""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.fine_tuner import INSTRUCTION_FINETUNE_GUIDE  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.quantizer import QuantizerEngine  # noqa: E402
from src.ui.widgets.lab_panel import LAB_TAGLINE, LabPanel  # noqa: E402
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
    model = _write(
        models / "Qwen2.5-7B-Instruct.gguf", b"m" * 4096
    )
    dataset = tmp_path / "instructions"
    _write(
        dataset / "train.jsonl",
        b'{"instruction": "hello", "output": "hi"}\n',
    )
    output = tmp_path / "instruction-ft"
    library = FakeLibrary(
        models,
        [SimpleNamespace(name="Qwen2.5-7B-Instruct", path=model)],
    )
    panel = LabPanel(
        library,
        quantizer=QuantizerEngine(duration_seconds=0.0),
        instruction_duration_seconds=0.0,
        runtime_manager=(
            install_ready_runtime(tmp_path) if runtime_ready else None
        ),
    )
    return panel, model, dataset, output


def test_six_lab_buttons_and_instruction_defaults(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, dataset, output = _setup(tmp_path)

    assert [
        panel.open_quantizer_button.text(),
        panel.open_distill_button.text(),
        panel.open_prune_button.text(),
        panel.open_full_button.text(),
        panel.open_embedding_button.text(),
        panel.open_instruction_button.text(),
    ] == [
        "⚗️ 模型量化器",
        "⚗️ 模型蒸馏",
        "✂️ 模型剪枝",
        "🧠 全量微调",
        "📐 向量微调",
        "📝 指令微调",
    ]
    assert panel.hero_tagline.text() == LAB_TAGLINE
    assert "全生命周期管理" in panel.hero_tagline.text()
    assert "一站式闭环" in panel.hero_tagline.text()

    panel.show_instruction_finetuner()
    wait_for_lab_scan(app, panel)
    app.processEvents()
    assert panel.page_stack.currentWidget() is panel.instruction_page
    assert panel.instruction_guide_label.isHidden() is False
    assert panel.instruction_guide_label.text() == INSTRUCTION_FINETUNE_GUIDE
    assert "能让模型听懂你的指令" in panel.instruction_guide_label.text()
    assert "仅需 8GB 显存" in panel.instruction_guide_label.text()

    assert [
        panel.instruction_rank_combo.itemData(i)
        for i in range(panel.instruction_rank_combo.count())
    ] == [8, 16, 32, 64]
    assert panel.instruction_rank_combo.currentText() == "16"
    assert panel.instruction_lr_combo.currentText() == "1e-4"
    assert panel.instruction_epochs_spin.value() == 3
    assert panel.instruction_start_button.isEnabled() is False

    panel.instruction_model_combo.setCurrentIndex(
        panel.instruction_model_combo.findData(str(model))
    )
    panel.instruction_dataset_edit.setText(str(dataset))
    panel.instruction_output_edit.setText(str(output))
    app.processEvents()
    assert panel.instruction_start_button.isEnabled() is True
    assert (
        panel.instruction_start_button.text() == "📝 开始指令微调"
    )
    panel.close()


def test_mock_instruction_streams_logs_and_writes_gguf(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, dataset, output = _setup(tmp_path)
    panel.show_instruction_finetuner()
    wait_for_lab_scan(app, panel)
    panel.instruction_model_combo.setCurrentIndex(
        panel.instruction_model_combo.findData(str(model))
    )
    panel.instruction_dataset_edit.setText(str(dataset))
    panel.instruction_output_edit.setText(str(output))
    panel.instruction_rank_combo.setCurrentIndex(
        panel.instruction_rank_combo.findData(32)
    )
    panel.instruction_lr_combo.setCurrentIndex(
        panel.instruction_lr_combo.findData(1e-4)
    )
    panel.instruction_epochs_spin.setValue(3)
    app.processEvents()

    panel.instruction_start_button.click()
    _wait(
        app,
        lambda: panel.instruction_last_output is not None
        and panel._instruction_worker is None,
    )

    result = panel.instruction_last_output
    assert result is not None
    assert result == output / (
        "qwen2.5-7b-instruct-instruct-lora-r32.gguf"
    )
    assert result.is_file()
    assert result.stat().st_size == 64 * 1024
    assert panel.instruction_progress.value() == 100
    assert panel.instruction_percent.text() == "100%"
    assert panel.instruction_success_label.isHidden() is False
    assert "指令微调完成" in panel.instruction_success_label.text()

    log = panel.instruction_log_edit.toPlainText()
    assert "Instruction fine-tuning mode: 演示模拟" in log
    assert (
        "Formatting instruction dataset into prompt-completion pairs..."
        in log
    )
    assert "Injecting LoRA adapters with rank=32..." in log
    assert (
        "Trainable params: 43M || All params: 7.6B || "
        "Trainable%: 0.57%" in log
    )
    assert (
        "Epoch 1/3 | CrossEntropy Loss: 0.825 | LR: 1e-4" in log
    )
    assert "Saving instruction-tuned model to " in log
    assert log.splitlines()[-1].endswith(
        "[INFO] Instruction fine-tuning simulated successfully. "
        "Adapter ready for local assistant deployment."
    )
    panel.close()


def test_mid_tier_without_heavy_dlc_falls_back_to_mock(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, dataset, output = _setup(
        tmp_path, runtime_ready=True
    )
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=32.0,
            vram_total_gb=8.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 4060",
        )
    )
    panel.show_instruction_finetuner()
    wait_for_lab_scan(app, panel)
    panel.instruction_model_combo.setCurrentIndex(
        panel.instruction_model_combo.findData(str(model))
    )
    panel.instruction_dataset_edit.setText(str(dataset))
    panel.instruction_output_edit.setText(str(output))
    app.processEvents()
    assert panel.instruction_mode_badge.text() == "REAL MODE · TIER MID"

    panel.instruction_start_button.click()
    _wait(app, lambda: panel._instruction_worker is None)

    assert panel.instruction_last_output is not None
    assert panel.instruction_last_output.is_file()
    log = panel.instruction_log_edit.toPlainText()
    assert "演示模拟" in log
    assert "Formatting instruction dataset" in log
    assert panel.instruction_success_label.isHidden() is False
    assert "指令微调完成" in panel.instruction_success_label.text()
    assert "模拟" in panel.instruction_success_label.text()
    panel.close()


def test_empty_instruction_dataset_blocks_start(
    app: QApplication, tmp_path: Path
) -> None:
    panel, model, _dataset, output = _setup(tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    panel.show_instruction_finetuner()
    wait_for_lab_scan(app, panel)
    panel.instruction_model_combo.setCurrentIndex(
        panel.instruction_model_combo.findData(str(model))
    )
    panel.instruction_dataset_edit.setText(str(empty))
    panel.instruction_output_edit.setText(str(output))
    app.processEvents()

    assert panel.instruction_error_label.isHidden() is False
    assert "未找到 .jsonl" in panel.instruction_error_label.text()
    assert panel.instruction_start_button.isEnabled() is False
    panel.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待指令微调后台任务结束超时")

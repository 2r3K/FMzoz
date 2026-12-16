"""V2.2.0 指令微调 UI 真实模式：低配确认、流式日志与成功提示。"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.config import AppConfig, ConfigManager  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.quantizer import QuantizerEngine  # noqa: E402
from src.core.runtime_manager import RuntimeStatus  # noqa: E402
from src.ui.widgets.lab_panel import (  # noqa: E402
    FORCE_REAL_CONFIRM_TEXT,
    FORCE_REAL_CONTINUE_TEXT,
    LAB_FORCE_REAL_BANNER,
    LabPanel,
)
from tests.test_instruction_lora_real import (  # noqa: E402
    _dataset,
    _dlc,
    _model_dir,
    _worker_body,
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


class FakeHeavyRuntime:
    def __init__(self, dlc: Path) -> None:
        self._dlc = dlc
        self._status = RuntimeStatus(
            installed=True,
            ready=False,
            state_path=dlc / "state.json",
            engine_dir=dlc,
            version="2.2.0-test",
            reason="重型训练 DLC 已就绪",
            llama_quantize=None,
            components=("python_env", "heavy_worker.py"),
            heavy_training=True,
            heavy_verified=True,
            cuda_available=True,
            python_env=dlc / "python_env",
            trainer_worker=dlc / "heavy_worker.py",
        )

    def detect(self) -> RuntimeStatus:
        return self._status


def _wait(app: QApplication, predicate, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待真实指令微调 UI 任务结束超时")


def test_force_real_instruction_confirms_then_streams_lora_logs(
    app: QApplication, tmp_path: Path
) -> None:
    dlc = _dlc(tmp_path, _worker_body())
    model = _model_dir(tmp_path)
    dataset = _dataset(tmp_path)
    output = tmp_path / "lora-output"
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(AppConfig(lab_force_real=True))
    panel = LabPanel(
        FakeLibrary(tmp_path / "models"),
        quantizer=QuantizerEngine(duration_seconds=0.0),
        config_manager=manager,
        runtime_manager=FakeHeavyRuntime(dlc),
        instruction_python_executable=sys.executable,
    )
    panel.set_hardware(
        HardwareInfo(
            ram_total_gb=16.0,
            vram_total_gb=4.0,
            has_cuda=True,
            has_nvidia_gpu=True,
            gpu_name="RTX 3050 Ti",
        )
    )
    prompts: list[str] = []

    def fake_confirm(feature_label: str) -> bool:
        prompts.append(feature_label)
        return True

    panel._confirm_force_real = fake_confirm
    panel.show_instruction_finetuner()
    wait_for_scan = time.time() + 5
    while time.time() < wait_for_scan:
        app.processEvents()
        if panel._scan_worker is None:
            break
        time.sleep(0.01)
    panel.instruction_model_combo.addItem(
        "Qwen2-1.5B · 1.5B", str(model)
    )
    panel.instruction_model_combo.setCurrentIndex(
        panel.instruction_model_combo.findData(str(model))
    )
    panel.instruction_dataset_edit.setText(str(dataset))
    panel.instruction_output_edit.setText(str(output))
    panel.instruction_rank_combo.setCurrentIndex(
        panel.instruction_rank_combo.findData(16)
    )
    panel.instruction_lr_combo.setCurrentIndex(
        panel.instruction_lr_combo.findData(1e-4)
    )
    panel.instruction_epochs_spin.setValue(2)
    panel.instruction_4bit_checkbox.setChecked(True)
    app.processEvents()

    assert panel.force_real_enabled is True
    assert panel.capability_label.text() == LAB_FORCE_REAL_BANNER
    assert panel.instruction_mode_badge.text() == "FORCED REAL · TIER LOW"
    assert panel.instruction_start_button.isEnabled() is True

    panel.instruction_start_button.click()
    _wait(
        app,
        lambda: panel._instruction_worker is None
        and panel.instruction_last_output is not None,
    )

    assert prompts == ["指令微调"]
    result = panel.instruction_last_output
    assert result is not None
    assert result == output
    assert (output / "adapter_config.json").is_file()
    assert (output / "adapter_model.safetensors").is_file()
    assert panel.instruction_progress.value() == 100
    assert panel.instruction_success_label.isHidden() is False
    assert "指令微调完成" in panel.instruction_success_label.text()
    assert "真实" in panel.instruction_success_label.text()

    log = panel.instruction_log_edit.toPlainText()
    lines = [line for line in log.splitlines() if line.strip()]
    assert lines[0].endswith("正在启动真实指令微调（LoRA）…")
    assert "loss=1.234567" in log
    assert "loss=0.987654" in log
    assert "step=2/2" in log
    assert "LoRA adapter 已保存" in log
    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == "instruction"
    assert received["load_in_4bit"] is True
    assert received["lora_rank"] == "16"
    panel.close()


def test_force_real_instruction_confirm_dialog_text(
    app: QApplication, tmp_path: Path
) -> None:
    dlc = _dlc(tmp_path, _worker_body())
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(AppConfig(lab_force_real=True))
    panel = LabPanel(
        FakeLibrary(tmp_path / "models"),
        quantizer=QuantizerEngine(duration_seconds=0.0),
        config_manager=manager,
        runtime_manager=FakeHeavyRuntime(dlc),
    )
    box, continue_button = panel._build_force_real_dialog("指令微调")
    assert box.text() == FORCE_REAL_CONFIRM_TEXT
    assert continue_button.text() == FORCE_REAL_CONTINUE_TEXT
    assert "指令微调" in box.informativeText()
    assert {button.text() for button in box.buttons()} >= {
        FORCE_REAL_CONTINUE_TEXT,
        "取消",
    }
    box.deleteLater()
    panel.close()

"""V2.1.1 强制真实模式 UI、确认框与组件缺失错误测试。"""

from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from src.core.capability import FEATURE_DISTILL  # noqa: E402
from src.core.config import AppConfig, ConfigManager  # noqa: E402
from src.core.quantizer import (  # noqa: E402
    MODE_REAL,
    QuantizableModel,
    QuantizerEngine,
)
from src.core.runtime_manager import RuntimeManager  # noqa: E402
from src.ui.widgets.lab_panel import (  # noqa: E402
    FORCE_REAL_CONFIRM_TEXT,
    FORCE_REAL_CONTINUE_TEXT,
    FORCE_REAL_EMERGENCY_HINT,
    FORCE_REAL_MISSING_HEAVY,
    FORCE_REAL_MISSING_QUANTIZE,
    LAB_FORCE_REAL_BANNER,
    LabPanel,
)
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


def _panel(
    tmp_path: Path,
    *,
    force_real: bool,
    runtime_manager: RuntimeManager | None = None,
    engine: QuantizerEngine | None = None,
) -> LabPanel:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(AppConfig(lab_force_real=force_real))
    return LabPanel(
        FakeLibrary(tmp_path / "models"),
        quantizer=engine or QuantizerEngine(duration_seconds=0.0),
        runtime_manager=runtime_manager,
        config_manager=manager,
    )


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待强制真实任务结束超时")


def _selected_gguf_panel(
    tmp_path: Path, app: QApplication, *, force_real: bool = True
):
    root = tmp_path / "models"
    model_path = write_fake_weight(root / "Qwen2.5-7B" / "model-f16.gguf", 4096)

    def fake_runner(command, **kwargs):
        Path(command[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[2]).write_bytes(b"GGUF" + b"\x00" * 4092)
        return SimpleNamespace(
            returncode=0, stdout="llama_model_quantize: done", stderr=""
        )

    manager = install_ready_runtime(tmp_path)
    panel = _panel(
        tmp_path,
        force_real=force_real,
        runtime_manager=manager,
        engine=QuantizerEngine(
            duration_seconds=0.0, subprocess_runner=fake_runner
        ),
    )
    panel.show_quantizer()
    panel.input_dir_edit.setText(str(model_path.parent))
    panel.scan_models()
    panel.model_combo.setCurrentIndex(
        panel.model_combo.findData(str(model_path))
    )
    app.processEvents()
    return panel, model_path


def test_force_real_banner_and_low_tier_confirmation_then_real_quantize(
    app: QApplication, tmp_path: Path
) -> None:
    panel, _model = _selected_gguf_panel(tmp_path, app)
    assert panel.force_real_enabled is True
    assert panel.capability_label.text() == LAB_FORCE_REAL_BANNER
    assert "FORCED REAL" in panel.mode_badge.text()

    answers = [False, True]
    prompts: list[str] = []

    def fake_confirm(feature_label: str) -> bool:
        prompts.append(feature_label)
        return answers.pop(0)

    panel._confirm_force_real = fake_confirm
    panel.output_edit.setText(str(tmp_path / "q4-output"))
    panel.start_button.click()
    app.processEvents()

    assert prompts == ["模型量化器"]
    assert panel._worker is None
    assert panel.last_output is None

    panel.start_button.click()
    _wait(
        app,
        lambda: panel.last_output is not None and panel._worker is None,
    )

    assert prompts == ["模型量化器", "模型量化器"]
    assert panel._active_mode == MODE_REAL
    assert panel.last_output is not None
    assert panel.last_output.is_file()
    assert panel.last_output.read_bytes() == b"GGUF" + b"\x00" * 4092
    log = panel.log_edit.toPlainText()
    assert "真实模式" in log
    assert "真实量化完成" in log
    panel.close()


def test_force_real_confirm_dialog_has_required_text_and_buttons(
    app: QApplication, tmp_path: Path
) -> None:
    panel = _panel(tmp_path, force_real=True)
    box, continue_button = panel._build_force_real_dialog("模型量化器")

    assert box.text() == FORCE_REAL_CONFIRM_TEXT
    assert FORCE_REAL_EMERGENCY_HINT in box.informativeText()
    button_texts = {button.text() for button in box.buttons()}
    assert {FORCE_REAL_CONTINUE_TEXT, "取消"} <= button_texts
    assert continue_button.text() == FORCE_REAL_CONTINUE_TEXT
    box.deleteLater()

    panel.set_emergency_brake(False)
    box_off, _ = panel._build_force_real_dialog("模型量化器")
    assert FORCE_REAL_EMERGENCY_HINT not in box_off.informativeText()
    box_off.deleteLater()
    panel.close()


def test_force_real_missing_quantize_component_shows_error(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda parent, title, text: messages.append((title, text)),
    )
    model_file = write_fake_weight(tmp_path / "models" / "model-f16.gguf", 4096)
    manager = RuntimeManager(state_path=tmp_path / "missing-runtime.json")
    panel = _panel(tmp_path, force_real=True, runtime_manager=manager)
    panel._selected_model = QuantizableModel(
        name="model-f16",
        path=model_file,
        size_bytes=4096,
        file_format=".gguf",
        modified_at=datetime.now(),
    )
    panel.output_edit.setText(str(tmp_path / "out"))

    panel.start_quantization()
    app.processEvents()

    assert messages
    assert messages[0][0] == "无法执行真实量化"
    assert FORCE_REAL_MISSING_QUANTIZE in messages[0][1]
    assert panel._worker is None
    assert panel.last_output is None
    panel.close()


def test_force_real_missing_heavy_component_shows_error(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages: list[tuple[str, str]] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda parent, title, text: messages.append((title, text)),
    )
    panel = _panel(tmp_path, force_real=True)
    runtime = RuntimeManager(
        state_path=tmp_path / "missing-runtime.json"
    ).detect()

    mode = panel._start_real_or_mock(
        feature_name=FEATURE_DISTILL,
        feature_label="模型蒸馏",
        runtime=runtime,
        component="heavy",
    )
    app.processEvents()

    assert mode is None
    assert messages
    assert FORCE_REAL_MISSING_HEAVY in messages[0][1]
    panel.close()

r"""加载前检查弹窗测试。"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDialog, QLabel  # noqa: E402

from src.core.fit_check import FitReport  # noqa: E402
from src.ui.widgets.fit_dialog import LoadFitDialog, ask_load_anyway  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def _report() -> FitReport:
    return FitReport(
        status="insufficient",
        model_name="DeepSeek-7B-Original",
        model_size_gb=14.19,
        backend="CPU",
        block_count=32,
        gpu_layers=0,
        ram_need_gb=15.25,
        vram_need_gb=0.0,
        ram_available_gb=9.96,
        vram_available_gb=0.0,
        reason="预计需要内存 15.2 GB，当前可用 10.0 GB。",
        backend_note="当前 llama.cpp 是 CPU-only 构建。",
    )


def test_dialog_exposes_continue_and_exit(app: QApplication) -> None:
    dialog = LoadFitDialog(_report())

    assert dialog.exit_button.text() == "退出加载"
    assert dialog.continue_button.text() == "继续加载"
    title = dialog.findChild(QLabel, "fitDialogTitle")
    note = dialog.findChild(QLabel, "fitDialogNote")
    buffer_warning = dialog.findChild(QLabel, "fitDialogBufferWarning")
    assert title is not None and "很可能跑不动" in title.text()
    assert note is not None and "CPU-only" in note.text()
    assert buffer_warning is not None
    assert "可用内存低于" in buffer_warning.text()
    assert f"{dialog.report.ram_need_gb + 2:.1f} GB" in buffer_warning.text()
    assert "15.2 GB" in dialog.metric_labels["ram"].text()

    dialog.exit_button.click()
    assert dialog.result() == QDialog.DialogCode.Rejected


def test_continue_button_accepts(app: QApplication) -> None:
    dialog = LoadFitDialog(_report())

    dialog.continue_button.click()

    assert dialog.result() == QDialog.DialogCode.Accepted


def test_ask_load_anyway_maps_dialog_result(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        LoadFitDialog, "exec", lambda self: QDialog.DialogCode.Accepted
    )
    assert ask_load_anyway(None, _report()) is True

    monkeypatch.setattr(
        LoadFitDialog, "exec", lambda self: QDialog.DialogCode.Rejected
    )
    assert ask_load_anyway(None, _report()) is False

r"""V2.1.0 推荐页搜索与刷新动画测试（offscreen）。"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QThread, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import src.ui.main_window as main_window_module  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.recommender import ModelRecommender  # noqa: E402
from src.core.storage import StorageDecision  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def _hardware() -> HardwareInfo:
    return HardwareInfo(
        cpu_name="i5-11400H",
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        gpu_name="RTX 3050 Ti",
        vram_total_gb=4.0,
        vram_available_gb=3.0,
        has_cuda=True,
        cpu_physical_cores=6,
        cpu_logical_cores=12,
    )


def _window() -> MainWindow:
    window = MainWindow(auto_scan=False)
    hardware = _hardware()
    window._on_hardware_ready(hardware)
    window._on_storage_ready(
        StorageDecision(
            base_path=Path("D:/AI_Base/fmzoz_models"),
            use_non_system_drive=True,
            needs_confirmation=False,
            needs_warning=False,
            reason="测试",
        )
    )
    window._on_plan_ready(ModelRecommender().plan(hardware))
    return window


def test_default_shows_five_smart_recommendations(app: QApplication) -> None:
    window = _window()

    assert len(window.cards) == 5
    assert window.count_label.text() == "5 个推荐"
    assert window.search_edit.placeholderText()

    window.close()


def test_search_qwen_filters_full_catalog(app: QApplication) -> None:
    window = _window()

    window.search_edit.setText("Qwen")

    assert len(window.cards) >= 8
    assert all("qwen" in card.recommendation.model_name.lower() for card in window.cards)
    assert all(card.recommendation.role == "search" for card in window.cards)
    assert "个搜索结果" in window.count_label.text()
    assert "Qwen" in window.summary_label.text()

    window.search_edit.setText("Code")
    names = " ".join(card.recommendation.model_name for card in window.cards)
    assert "Coder" in names
    assert "CodeGemma" in names
    assert "CodeQwen" in names

    window.close()


def test_search_empty_and_clear_restores_recommendations(app: QApplication) -> None:
    window = _window()

    window.search_edit.setText("model-that-does-not-exist")
    assert window.cards == ()
    assert window.count_label.text() == "0 个搜索结果"
    empty = window._cards_layout.itemAt(0).widget()
    assert empty is not None
    assert empty.objectName() == "searchEmpty"

    window.search_edit.clear()
    assert len(window.cards) == 5
    assert window.count_label.text() == "5 个推荐"

    window.close()


def test_search_keeps_filter_after_refresh_plan(app: QApplication) -> None:
    window = _window()
    window.search_edit.setText("Llama")

    # 模拟一次扫描完成（不启动线程），搜索条件不应丢失
    window._on_plan_ready(ModelRecommender().plan(_hardware()))

    assert window.cards
    assert all("llama" in card.recommendation.model_name.lower() for card in window.cards)
    window.close()


class _SlowScanWorker(QThread):
    hardware_ready = Signal(object)
    storage_ready = Signal(object)
    plan_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, parent=None, *, storage=None) -> None:
        super().__init__(parent)
        self.gate = threading.Event()

    def run(self) -> None:
        self.gate.wait(5)


def test_refresh_button_spins_while_scanning(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_window_module, "ScanWorker", _SlowScanWorker)
    window = MainWindow(auto_scan=False)

    window.start_scan()
    app.processEvents()

    worker = window._worker
    assert worker is not None
    assert window.refresh_spinner.spinning is True
    assert window.refresh_button.isEnabled() is False
    assert window.refresh_button.text() == "扫描中…"
    assert window.search_edit.isEnabled() is False

    worker.gate.set()
    _wait(app, lambda: not worker.isRunning())
    app.processEvents()

    assert window.refresh_spinner.spinning is False
    assert window.refresh_button.isEnabled() is True
    assert window.refresh_button.text() == "刷新"
    window.close()


def _wait(app: QApplication, predicate, timeout: float = 3.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待刷新线程结束超时")

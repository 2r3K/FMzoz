r"""本地模型库 UI 测试（offscreen，不访问网络、不碰真实模型目录）。"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

import src.ui.widgets.library_panel as library_ui  # noqa: E402
from src.core.config import ConfigManager  # noqa: E402
from src.core.library import LocalModelManager  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402
from src.ui.widgets.library_panel import EMPTY_TEXT  # noqa: E402
from tests.weight_helpers import write_fake_weight  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def _window(tmp_path: Path) -> tuple[MainWindow, LocalModelManager, Path]:
    root = tmp_path / "models"
    manager = LocalModelManager(base_dir=root)
    window = MainWindow(auto_scan=False, library_manager=manager)
    return window, manager, root


def _write(path: Path, size: int) -> Path:
    return write_fake_weight(path, size)


def _wait(app: QApplication, predicate, timeout: float = 4.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待模型库扫描超时")


def _show_library(app: QApplication, window: MainWindow):
    window.show_library()
    panel = window.library_panel
    _wait(app, lambda: not panel.is_scanning)
    return panel


class SlowLibraryManager(LocalModelManager):
    def __init__(self, *, gate: threading.Event, **kwargs) -> None:
        super().__init__(**kwargs)
        self._gate = gate

    def scan_all(self):
        self._gate.wait(5)
        return super().scan_all()


def test_nav_switches_and_empty_state(
    app: QApplication, tmp_path: Path
) -> None:
    window, _, root = _window(tmp_path)

    assert window._content_stack.currentWidget() is window._recommend_page
    assert window.nav_recommend.isChecked()

    window.nav_library.click()
    _wait(app, lambda: not window.library_panel.is_scanning)

    assert window._content_stack.currentWidget() is window.library_panel
    assert window.nav_library.isChecked()
    assert window.nav_recommend.isChecked() is False
    assert window.library_panel.empty_label is not None
    assert window.library_panel.empty_label.text() == EMPTY_TEXT
    assert str(root) in window.library_panel.path_label.text()
    assert "本地模型库" in window.status_label.text()

    window.nav_recommend.click()
    assert window._content_stack.currentWidget() is window._recommend_page
    assert window.nav_recommend.isChecked()
    window.close()


def test_library_switch_does_not_block_on_slow_scan(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    _write(root / "Qwen-Q4_K_M" / "qwen.gguf", 100)
    gate = threading.Event()
    manager = SlowLibraryManager(base_dir=root, gate=gate)
    window = MainWindow(auto_scan=False, library_manager=manager)

    started = time.perf_counter()
    window.show_library()
    elapsed = time.perf_counter() - started
    app.processEvents()
    panel = window.library_panel

    assert elapsed < 1.0, f"切换模型库被扫描阻塞了 {elapsed:.2f}s"
    assert panel.is_scanning is True
    assert panel._busy_overlay.isHidden() is False
    assert panel._busy_progress.minimum() == 0
    assert panel._busy_progress.maximum() == 0
    assert panel.refresh_button.isEnabled() is False
    assert panel.import_button.isEnabled() is False

    # 扫描中再次切回模型库，不叠加第二次全盘扫描。
    window.show_library()
    app.processEvents()
    assert panel.is_scanning is True

    gate.set()
    _wait(app, lambda: not panel.is_scanning and len(panel.cards) == 1)

    assert panel._busy_overlay.isHidden() is True
    assert panel.refresh_button.isEnabled() is True
    assert panel.import_button.isEnabled() is True
    window.close()


def test_library_lists_models(
    app: QApplication, tmp_path: Path
) -> None:
    window, _, root = _window(tmp_path)
    _write(root / "Qwen2.5-7B-Instruct-Q4_K_M" / "qwen.gguf", 4096)
    _write(root / "Qwen2.5-1.5B-Instruct-Q4_K_M" / "qwen-tiny.gguf", 800)

    panel = _show_library(app, window)

    assert len(panel.cards) == 2
    assert panel.count_label.text() == "2 个模型"
    names = {card.model.name for card in panel.cards}
    assert names == {"Qwen2.5-7B-Instruct", "Qwen2.5-1.5B-Instruct"}
    assert all(card.open_button.text() == "打开文件夹" for card in panel.cards)
    assert all(card.delete_button.text() == "删除" for card in panel.cards)
    window.close()


def test_library_filters_corrupt_and_auxiliary_gguf(
    app: QApplication, tmp_path: Path
) -> None:
    window, _, root = _window(tmp_path)
    _write(root / "Qwen2.5-7B-Instruct-Q4_K_M" / "qwen.gguf", 4096)
    (root / "corrupt.gguf").write_bytes(b"not-gguf")
    _write(root / "llama.cpp" / "ggml-vocab-qwen2.gguf", 4096)
    _write(root / "qwen2-vl" / "mmproj-Qwen2-VL-Q8_0.gguf", 4096)

    panel = _show_library(app, window)

    assert len(panel.cards) == 1
    assert panel.cards[0].model.path.name == "qwen.gguf"
    assert panel.count_label.text() == "1 个模型"
    window.close()


def test_switching_back_refreshes_new_files(
    app: QApplication, tmp_path: Path
) -> None:
    window, _, root = _window(tmp_path)
    panel = _show_library(app, window)
    assert panel.cards == ()

    path = _write(root / "Qwen2.5-3B-Instruct-Q4_K_M" / "qwen.gguf", 100)
    window.show_recommendations()
    panel = _show_library(app, window)

    assert len(panel.cards) == 1
    assert panel.cards[0].model.path == path.resolve()
    window.close()


def test_open_folder_uses_startfile(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, _, root = _window(tmp_path)
    path = _write(root / "Qwen-Q4_K_M" / "qwen.gguf", 100)
    panel = _show_library(app, window)
    opened: list[str] = []
    monkeypatch.setattr(
        library_ui.os,
        "startfile",
        lambda target: opened.append(target),
        raising=False,
    )

    panel.cards[0].open_button.click()

    assert opened == [str(path.parent.resolve())]
    window.close()


def test_delete_requires_confirmation(
    app: QApplication, tmp_path: Path
) -> None:
    window, _, root = _window(tmp_path)
    path = _write(root / "Qwen-Q4_K_M" / "qwen.gguf", 100)
    panel = _show_library(app, window)
    panel._ask_delete = lambda model: False

    panel.cards[0].delete_button.click()

    assert path.exists()
    assert len(panel.cards) == 1
    window.close()


def test_delete_confirmed_removes_model_and_refreshes(
    app: QApplication, tmp_path: Path
) -> None:
    window, manager, root = _window(tmp_path)
    path = _write(root / "Qwen-Q4_K_M" / "qwen.gguf", 100)
    panel = _show_library(app, window)
    panel._ask_delete = lambda model: True

    panel.cards[0].delete_button.click()
    _wait(app, lambda: not panel.is_scanning and panel.cards == ())

    assert not path.exists()
    assert panel.cards == ()
    assert manager.scan() == []
    assert panel.empty_label is not None
    assert panel.empty_label.text() == EMPTY_TEXT
    window.close()


def test_import_directory_scans_and_persists_config(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "default_models"
    config = ConfigManager(tmp_path / "settings.json")
    manager = LocalModelManager(base_dir=root, config=config)
    external = tmp_path / "imported_models"
    model = _write(external / "Yi-1.5-6B-Chat-Q4_K_M" / "yi.gguf", 512)
    window = MainWindow(auto_scan=False, library_manager=manager)
    panel = window.library_panel
    monkeypatch.setattr(
        library_ui.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: str(external),
    )

    window.show_library()
    _wait(app, lambda: not panel.is_scanning)
    assert panel.cards == ()
    assert panel.import_button.text() == "导入本地模型"

    panel.import_button.click()
    _wait(app, lambda: not panel.is_scanning and len(panel.cards) == 1)

    assert len(panel.cards) == 1
    assert panel.cards[0].model.path == model.resolve()
    assert manager.manual_dirs == (external.resolve(),)
    assert config.load().manual_scan_dirs == [str(external.resolve())]
    assert model.exists(), "导入目录不能移动用户原文件"
    assert "已导入 1 个" in panel.manual_label.text()
    assert str(external.resolve()) in panel.manual_label.toolTip()
    assert panel.count_label.text() == "1 个模型"
    window.close()

"""V2.1.0 工具集 / 文档翻译 UI 测试（offscreen，不访问网络）。"""

from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QMimeData, QPoint, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402

from src.core.library import LocalModel, LocalModelManager  # noqa: E402
from src.core.config import AppConfig, ConfigManager  # noqa: E402
from src.core.translation import (  # noqa: E402
    NO_MODEL_MESSAGE,
    TRANSLATION_SYSTEM_PROMPT,
    UNSUPPORTED_FILE_MESSAGE,
)
from src.ui.main_window import MainWindow  # noqa: E402
from src.ui.widgets.tools_panel import DropZone, ToolsPanel  # noqa: E402
from tests.weight_helpers import write_fake_weight  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeManager:
    def __init__(self, models=None) -> None:
        self.models = list(models or [])

    def scan_all(self):
        return list(self.models)


class FakeEngine:
    def __init__(self, *, loaded: bool = False) -> None:
        self.is_loaded = loaded
        self.info = None
        self.calls: list[dict] = []
        self.closed = False
        self.stopped = False

    def load(self, path: str):
        self.is_loaded = True
        self.info = SimpleNamespace(
            model_path=str(Path(path).resolve()),
            model_name=Path(path).stem,
            plan=SimpleNamespace(describe=lambda: "CPU 模式"),
            load_seconds=0.12,
        )
        return self.info

    def unload(self) -> None:
        self.is_loaded = False
        self.info = None

    def generate(self, prompt: str, stream: bool = True, **kwargs):
        self.calls.append({"prompt": prompt, "stream": stream, **kwargs})
        chunk = kwargs["messages"][0]["content"]
        return f"译[{len(chunk)}]"

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class FakeCloudEngine:
    def __init__(self, base_url: str, api_key: str, model_name: str) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.calls: list[dict] = []
        self.closed = False

    def generate(self, prompt: str = "", **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return "云端译文"

    def close(self) -> None:
        self.closed = True


def _model(tmp_path: Path) -> LocalModel:
    path = tmp_path / "qwen.gguf"
    path.write_bytes(b"GGUF")
    return LocalModel(
        name="Qwen2.5-7B-Instruct",
        path=path,
        size_bytes=4 * 1024 ** 3,
        modified_at=datetime(2026, 1, 1),
        quant="Q4_K_M",
    )


def _panel(engine: FakeEngine, models=()) -> ToolsPanel:
    panel = ToolsPanel(manager=FakeManager(), engine=engine)
    panel._apply_models(list(models))
    return panel


def test_tools_scan_filters_corrupt_and_auxiliary_gguf(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    write_fake_weight(root / "Qwen2.5-7B-Instruct-Q4_K_M" / "qwen.gguf", 2048)
    (root / "corrupt.gguf").write_bytes(b"not-gguf")
    write_fake_weight(
        root / "llama.cpp" / "ggml-vocab-qwen2.gguf", 2048
    )
    write_fake_weight(
        root / "qwen2-vl" / "mmproj-Qwen2-VL-Q8_0.gguf", 2048
    )
    panel = ToolsPanel(
        manager=LocalModelManager(base_dir=root),
        engine=FakeEngine(),
    )
    panel.refresh_models()
    _wait(
        app,
        lambda: not panel._scanning_models
        and panel._scan_worker is None,
    )

    assert panel.model_combo.count() == 1
    assert panel.model_count_label.text() == "1 个模型"
    panel.close()


def test_tools_navigation_switches_to_workbench(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)

    assert window.nav_tools.text() == "工具集"
    window.nav_tools.click()
    app.processEvents()

    assert window.nav_tools.isChecked() is True
    assert window._content_stack.currentWidget() is window.tools_panel
    assert "工具集" in window.status_label.text()
    window.close()


def test_drop_zone_accepts_drag_and_emits_file(app: QApplication, tmp_path: Path) -> None:
    source = tmp_path / "sample.txt"
    source.write_text("hello", encoding="utf-8")
    zone = DropZone()
    seen: list[str] = []
    zone.file_dropped.connect(seen.append)

    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(source))])
    drag = QDragEnterEvent(
        QPoint(8, 8),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    zone.dragEnterEvent(drag)
    assert drag.isAccepted() is True
    assert zone.property("dragActive") is True

    drop = QDropEvent(
        QPointF(8, 8),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    zone.dropEvent(drop)
    assert len(seen) == 1
    assert Path(seen[0]) == source
    assert drop.isAccepted() is True


def test_drop_zone_double_click_requests_browse(app: QApplication) -> None:
    zone = DropZone()
    seen: list[bool] = []
    zone.browse_requested.connect(lambda: seen.append(True))

    event = QMouseEvent(
        QEvent.Type.MouseButtonDblClick,
        QPointF(10, 10),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    zone.mouseDoubleClickEvent(event)

    assert seen == [True]


def test_unsupported_file_shows_exact_message(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda parent, title, message: messages.append(str(message)) or None,
    )
    panel = _panel(FakeEngine(loaded=True))
    target = tmp_path / "manual.docx"
    target.write_bytes(b"not a text file")

    assert panel._accept_file(target) is False
    assert messages[-1] == UNSUPPORTED_FILE_MESSAGE
    assert panel._selected_file is None
    panel.close()


def test_text_file_without_model_shows_load_prompt(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda parent, title, message: messages.append(str(message)) or None,
    )
    panel = _panel(FakeEngine(loaded=False))
    target = tmp_path / "note.txt"
    target.write_text("hello", encoding="utf-8")

    assert panel._accept_file(target) is False
    assert messages[-1] == NO_MODEL_MESSAGE
    assert panel._selected_file is None
    panel.close()


def test_translate_click_without_model_shows_message(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda parent, title, message: messages.append(str(message)) or None,
    )
    panel = _panel(FakeEngine(loaded=False))

    panel._on_translate_clicked()

    assert messages[-1] == NO_MODEL_MESSAGE
    panel.close()


def test_translation_chunks_and_saves_result(
    app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    engine = FakeEngine(loaded=True)
    panel = _panel(engine)
    source = tmp_path / "long.txt"
    source.write_text("A" * 1200, encoding="utf-8")
    target = tmp_path / "long_translated.txt"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(target), "文本文件 (*.txt)"),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda parent, title, message: None,
    )

    assert panel._accept_file(source) is True
    assert len(panel._chunks) == 2
    panel._on_translate_clicked()
    _wait(app, lambda: panel._translation_result != "" and not panel._translating)

    assert target.is_file()
    assert target.read_text(encoding="utf-8")
    assert len(engine.calls) == 2
    assert all(
        call["system_prompt"] == TRANSLATION_SYSTEM_PROMPT
        for call in engine.calls
    )
    assert all(call["stream"] is False for call in engine.calls)
    assert panel.translation_status_label.text().startswith("翻译完成")
    panel.close()


def test_model_load_updates_controls(
    app: QApplication, tmp_path: Path
) -> None:
    engine = FakeEngine(loaded=False)
    panel = _panel(engine, [_model(tmp_path)])

    panel._on_load_clicked()
    _wait(app, lambda: engine.is_loaded and not panel._loading)

    assert panel._loaded_path is not None
    assert "已加载" in panel.load_status_label.text()
    assert panel.unload_button.isEnabled() is True
    panel.close()


def test_tools_cloud_mode_translates_with_cloud_engine(
    app: QApplication,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(
        AppConfig(
            cloud_api_base="https://api.example.com/v1",
            cloud_api_key="sk-secret",
            cloud_selected_model="model-a",
        )
    )
    panel = ToolsPanel(
        manager=FakeManager(),
        engine=FakeEngine(loaded=False),
        config_manager=manager,
    )
    fake = FakeCloudEngine(
        "https://api.example.com/v1", "sk-secret", "model-a"
    )
    panel._cloud_engine = fake
    panel.engine_mode_combo.setCurrentIndex(
        panel.engine_mode_combo.findData("cloud")
    )
    assert panel.local_model_row.isHidden() is True
    assert panel.cloud_model_row.isHidden() is False
    assert panel.cloud_model_combo.currentData() == "model-a"

    source = tmp_path / "cloud.txt"
    source.write_text("hello", encoding="utf-8")
    target = tmp_path / "cloud_translated.txt"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (str(target), "文本文件 (*.txt)"),
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    assert panel._accept_file(source) is True
    panel._on_translate_clicked()
    _wait(app, lambda: panel._translation_result != "" and not panel._translating)

    assert target.read_text(encoding="utf-8") == "云端译文"
    assert fake.calls
    assert fake.calls[0]["system_prompt"] == TRANSLATION_SYSTEM_PROMPT
    panel.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待工具集后台线程结束超时")

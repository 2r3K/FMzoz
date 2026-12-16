"""V2.1.0.x 云端对话接入测试（Mock CloudEngine，不访问网络）。"""

from __future__ import annotations

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.config import AppConfig, ConfigManager  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402
from src.ui.widgets.chat_panel import ChatPanel  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeLocalEngine:
    is_loaded = False

    def close(self) -> None:
        pass


class FakeCloudEngine:
    def __init__(self, base_url: str, api_key: str, model_name: str) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.messages: list[list[dict]] = []
        self.cancelled = False
        self.closed = False

    def stream_generate(self, messages, **kwargs):
        self.messages.append([dict(message) for message in messages])
        yield "你"
        yield "好"

    def generate(self, *args, **kwargs):
        return "你好"

    def cancel(self) -> None:
        self.cancelled = True

    def close(self) -> None:
        self.closed = True


def test_chat_cloud_mode_uses_cloud_engine_and_streams_bubble(
    app: QApplication, tmp_path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(
        AppConfig(
            cloud_api_base="https://api.example.com/v1",
            cloud_api_key="sk-secret",
            cloud_selected_model="model-a",
        )
    )
    panel = ChatPanel(
        engine=FakeLocalEngine(),
        config_manager=manager,
    )
    fake = FakeCloudEngine(
        "https://api.example.com/v1", "sk-secret", "model-a"
    )
    panel._cloud_engine = fake

    panel.engine_mode_combo.setCurrentIndex(
        panel.engine_mode_combo.findData("cloud")
    )
    app.processEvents()

    assert panel.local_model_row.isHidden() is True
    assert panel.cloud_model_row.isHidden() is False
    assert panel.cloud_model_combo.currentData() == "model-a"
    assert panel.input_edit.isEnabled() is True

    panel.input_edit.setPlainText("hello")
    panel._on_send_clicked()
    _wait(app, lambda: not panel._generating)

    assert fake.messages
    assert fake.messages[0][0]["role"] == "system"
    assert panel._history[-1]["role"] == "assistant"
    assert panel._history[-1]["content"] == "你好"
    panel.close()


def test_main_window_cloud_settings_reach_chat_and_tools(
    app: QApplication, tmp_path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(
        AppConfig(
            cloud_api_base="https://api.example.com/v1",
            cloud_api_key="sk-secret",
            cloud_selected_model="model-a",
        )
    )
    window = MainWindow(auto_scan=False, config_manager=manager)

    assert window.chat_panel.cloud_model_combo.currentData() == "model-a"
    assert window.tools_panel.cloud_model_combo.currentData() == "model-a"
    window.close()


def _wait(app: QApplication, predicate, timeout: float = 5.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待云端对话线程结束超时")

r"""本地对话 UI 测试：用假引擎验证状态流转，不加载真实模型。"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.engine import InferencePlan  # noqa: E402
from src.core.config import AppConfig, ConfigManager  # noqa: E402
from src.core.fit_check import FitReport  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.library import LocalModelManager  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402
import src.ui.widgets.chat_panel as chat_panel_module  # noqa: E402
from tests.weight_helpers import write_fake_weight  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeEngine:
    def __init__(
        self,
        *,
        chunks: list[str] | None = None,
        load_gate: threading.Event | None = None,
        generate_gate: threading.Event | None = None,
        fail_load: bool = False,
        fail_generate: bool = False,
    ) -> None:
        self.chunks = chunks or ["**你好**", "，世界"]
        self.load_gate = load_gate
        self.generate_gate = generate_gate
        self.fail_load = fail_load
        self.fail_generate = fail_generate
        self.is_loaded = False
        self.closed = False
        self.stop_called = 0
        self.unload_called = 0
        self.loaded_path: Path | None = None
        self.generate_calls: list[dict] = []
        self.hardware = None
        self._stop = False

    def set_hardware(self, hardware) -> None:
        self.hardware = hardware

    def load(self, path):
        if self.load_gate is not None:
            self.load_gate.wait(5)
        if self.fail_load:
            raise RuntimeError("模拟加载失败：显存不足")
        self.loaded_path = Path(path)
        self.is_loaded = True
        plan = InferencePlan(
            n_gpu_layers=20,
            n_ctx=4096,
            n_threads=6,
            n_batch=512,
            backend="GPU",
            gpu_offload=True,
            block_count=32,
            model_size_gb=4.4,
            vram_gb=4.0,
            reason="模拟参数",
        )
        return SimpleNamespace(
            model_path=self.loaded_path,
            model_name=self.loaded_path.stem,
            plan=plan,
            load_seconds=0.12,
            backend_supported=True,
        )

    def generate(self, prompt, stream=True, *, messages=None, max_tokens=512, system_prompt=None):
        self.generate_calls.append(
            {
                "prompt": prompt,
                "messages": list(messages or []),
                "max_tokens": max_tokens,
                "system_prompt": system_prompt,
            }
        )
        self._stop = False
        if self.fail_generate:
            raise RuntimeError("模拟生成失败")
        for chunk in self.chunks:
            if self.generate_gate is not None:
                self.generate_gate.wait(5)
            if self._stop:
                break
            yield chunk

    def stop(self) -> None:
        self.stop_called += 1
        self._stop = True

    def unload(self) -> None:
        self.unload_called += 1
        self.is_loaded = False

    def close(self) -> None:
        self.closed = True
        self.is_loaded = False


def _write_model(root: Path, name: str = "Qwen2.5-1.5B-Instruct-Q4_K_M") -> Path:
    folder = root / name
    return write_fake_weight(folder / "qwen.gguf", 1024)


class SlowManager(LocalModelManager):
    """测试用：让 scan_all 卡在事件上，验证切页不被同步阻塞。"""

    def __init__(self, *, gate: threading.Event, **kwargs) -> None:
        super().__init__(**kwargs)
        self._gate = gate

    def scan_all(self):
        self._gate.wait(5)
        return super().scan_all()


def _window(
    tmp_path: Path,
    engine: FakeEngine | None = None,
    config_manager=None,
) -> tuple[MainWindow, Path]:
    root = tmp_path / "models"
    _write_model(root)
    manager = LocalModelManager(base_dir=root)
    window = MainWindow(
        auto_scan=False,
        library_manager=manager,
        chat_engine=engine or FakeEngine(),
        config_manager=config_manager,
    )
    return window, root


def _wait(app: QApplication, predicate, timeout: float = 4.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待 UI 状态超时")


def _open_chat(app: QApplication, window: MainWindow):
    window.show_chat()
    panel = window.chat_panel
    _wait(app, lambda: not panel.is_scanning_models)
    return panel


def test_nav_opens_chat_and_lists_models(app: QApplication, tmp_path: Path) -> None:
    window, root = _window(tmp_path)
    (root / "corrupt.gguf").write_bytes(b"not-gguf")
    write_fake_weight(
        root / "llama.cpp" / "ggml-vocab-qwen2.gguf", 1024
    )

    window.nav_chat.click()
    _wait(app, lambda: not window.chat_panel.is_scanning_models)

    assert window._content_stack.currentWidget() is window.chat_panel
    assert window.nav_chat.isChecked()
    assert window.chat_panel.model_combo.count() == 1
    assert "Qwen2.5-1.5B-Instruct" in window.chat_panel.model_combo.currentText()
    assert str(root) in str(window.chat_panel._manager.library_root())
    assert "对话体验" in window.status_label.text()
    window.close()


def test_switch_to_chat_does_not_block_on_slow_scan(
    app: QApplication, tmp_path: Path
) -> None:
    root = tmp_path / "models"
    _write_model(root)
    gate = threading.Event()
    manager = SlowManager(base_dir=root, gate=gate)
    window = MainWindow(
        auto_scan=False,
        library_manager=manager,
        chat_engine=FakeEngine(),
    )

    started = time.perf_counter()
    window.show_chat()
    elapsed = time.perf_counter() - started
    app.processEvents()

    panel = window.chat_panel
    assert elapsed < 1.0, f"切换对话页被扫描阻塞了 {elapsed:.2f}s"
    assert panel.is_scanning_models is True
    assert panel._busy_overlay.isHidden() is False
    assert panel._busy_progress.minimum() == 0
    assert panel._busy_progress.maximum() == 0
    assert panel.model_combo.isEnabled() is False
    assert panel.load_button.isEnabled() is False

    # 扫描中再次切回页面只等待当前扫描，不应排队第二次全盘扫描。
    window.show_chat()
    app.processEvents()
    assert panel._scan_pending is False

    gate.set()
    _wait(app, lambda: not panel.is_scanning_models and panel.model_combo.count() == 1)

    assert panel._busy_overlay.isHidden() is True
    assert panel.model_combo.isEnabled() is True

    # 再次切回对话页时直接复用缓存，不应再出现中央进度层。
    window.show_chat()
    app.processEvents()
    assert panel.is_scanning_models is False
    assert panel._busy_overlay.isHidden() is True
    window.close()


def test_main_window_has_pixel_icon(app: QApplication, tmp_path: Path) -> None:
    window, _ = _window(tmp_path)

    icon = window.windowIcon()
    assert icon.isNull() is False
    assert icon.availableSizes(), "窗口图标应包含至少一个尺寸"
    window.close()


def test_empty_library_disables_load(app: QApplication, tmp_path: Path) -> None:
    manager = LocalModelManager(base_dir=tmp_path / "empty")
    window = MainWindow(auto_scan=False, library_manager=manager, chat_engine=FakeEngine())

    window.show_chat()
    panel = window.chat_panel
    _wait(app, lambda: not panel.is_scanning_models)

    assert panel.model_combo.isEnabled() is False
    assert panel.load_button.isEnabled() is False
    assert "请先" in panel.load_status_label.text()
    assert panel.spinner.spinning is False
    window.close()


def test_load_shows_spinner_and_loading_text(
    app: QApplication, tmp_path: Path
) -> None:
    gate = threading.Event()
    engine = FakeEngine(load_gate=gate)
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)

    panel.load_button.click()
    app.processEvents()

    assert panel.is_loading is True
    assert panel.spinner.spinning is True
    assert panel._busy_overlay.isHidden() is False
    assert "正在将模型加载到显卡/内存" in panel.load_status_label.text()
    assert panel.model_combo.isEnabled() is False
    assert panel.send_button.isEnabled() is False

    gate.set()
    _wait(app, lambda: not panel.is_loading and panel._loaded_path is not None)

    assert panel.spinner.spinning is False
    assert panel._busy_overlay.isHidden() is True
    assert "已加载" in panel.load_status_label.text()
    assert "GPU" in panel.load_status_label.text()
    assert "20/32" in panel.load_status_label.text()
    assert panel.input_edit.isEnabled() is True
    assert panel.unload_button.isEnabled() is True
    assert panel.load_button.isEnabled() is False
    window.close()


def test_send_streams_and_renders_markdown(
    app: QApplication, tmp_path: Path
) -> None:
    gate = threading.Event()
    engine = FakeEngine(chunks=["**你好**", "，世界"], generate_gate=gate)
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)
    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)

    panel.input_edit.setPlainText("打个招呼")
    panel.send_button.click()
    app.processEvents()

    assert panel.is_generating is True
    assert panel.send_button.isEnabled() is False
    assert panel.stop_button.isHidden() is False
    assert "正在生成" in window.status_label.text()

    gate.set()
    _wait(app, lambda: not panel.is_generating)

    assert len(panel.messages) == 2
    user, assistant = panel.messages
    assert user.role == "user"
    assert user.text() == "打个招呼"
    assert assistant.role == "assistant"
    assert assistant.text() == "你好，世界"
    assert "font-weight" in assistant._browser.toHtml()  # noqa: SLF001
    assert panel._history[-1] == {"role": "assistant", "content": "**你好**，世界"}
    assert panel.send_button.isEnabled() is False  # 输入框已清空
    request = engine.generate_calls[0]
    assert request["max_tokens"] == chat_panel_module.MAX_ANSWER_TOKENS
    assert request["max_tokens"] <= 256
    assert "3 句话" in request["messages"][0]["content"]
    window.close()


def test_stop_button_cancels_generation(
    app: QApplication, tmp_path: Path
) -> None:
    gate = threading.Event()
    engine = FakeEngine(chunks=["第一段", "第二段"], generate_gate=gate)
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)
    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)

    panel.input_edit.setPlainText("继续")
    panel.send_button.click()
    app.processEvents()
    assert panel.is_generating is True

    panel.stop_button.click()
    app.processEvents()
    assert engine.stop_called == 1

    gate.set()
    _wait(app, lambda: not panel.is_generating)
    assert "已停止生成" in window.status_label.text()
    assert panel.stop_button.isHidden() is True
    window.close()


def test_load_failure_is_visible(app: QApplication, tmp_path: Path) -> None:
    engine = FakeEngine(fail_load=True)
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)

    panel._on_load_clicked()
    _wait(app, lambda: not panel.is_loading)

    assert panel.spinner.spinning is False
    assert panel.error_banner.isHidden() is False
    assert "显存不足" in panel.error_banner.text()
    assert panel.load_status_label.text() == "模型加载失败"
    assert panel.send_button.isEnabled() is False
    window.close()


def test_generation_failure_is_visible(app: QApplication, tmp_path: Path) -> None:
    engine = FakeEngine(fail_generate=True)
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)
    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)

    panel.input_edit.setPlainText("会失败")
    panel.send_button.click()
    _wait(app, lambda: not panel.is_generating)

    assert panel.error_banner.isHidden() is False
    assert "模拟生成失败" in panel.error_banner.text()
    assert panel.messages[-1].role == "error"
    window.close()


def test_unload_resets_state_and_clears_history(
    app: QApplication, tmp_path: Path
) -> None:
    engine = FakeEngine()
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)
    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)

    panel.unload_button.click()
    app.processEvents()

    assert engine.unload_called == 1
    assert panel._loaded_path is None
    assert panel._history == []
    assert panel.send_button.isEnabled() is False
    assert "尚未加载" in panel.load_status_label.text()
    window.close()


def test_hardware_is_forwarded_to_engine(
    app: QApplication, tmp_path: Path
) -> None:
    engine = FakeEngine()
    window, _ = _window(tmp_path, engine)
    hardware = HardwareInfo(
        cpu_name="i5",
        ram_total_gb=16,
        ram_available_gb=8,
        gpu_name="RTX",
        vram_total_gb=4,
        vram_available_gb=3,
        has_cuda=True,
    )
    window._on_hardware_ready(hardware)
    assert engine.hardware is hardware
    window.close()


def test_enter_sends_shift_enter_does_not(app: QApplication, tmp_path: Path) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    window, _ = _window(tmp_path)
    panel = _open_chat(app, window)
    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)
    panel.input_edit.setFocus()
    panel.input_edit.setPlainText("测试")

    QTest.keyClick(panel.input_edit, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    app.processEvents()
    assert panel.is_generating is False
    assert "\n" in panel.input_edit.toPlainText()

    QTest.keyClick(panel.input_edit, Qt.Key.Key_Return)
    _wait(app, lambda: not panel.is_generating)
    assert len(panel.messages) == 2
    window.close()


def _fit_warning() -> FitReport:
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
    )


def test_load_warning_can_cancel(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine()
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)

    monkeypatch.setattr(panel, "_assess_load_fit", lambda _model: _fit_warning())
    monkeypatch.setattr(
        chat_panel_module, "ask_load_anyway", lambda _parent, _report: False
    )
    panel._on_load_clicked()
    app.processEvents()

    assert panel.is_loading is False
    assert panel.spinner.spinning is False
    assert engine.loaded_path is None
    assert panel.load_status_label.text() == "已取消加载"
    assert "已取消加载" in window.status_label.text()
    window.close()


def test_persona_switch_and_custom_prompt_persist(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ConfigManager(tmp_path / "settings.json")
    window, _ = _window(tmp_path, FakeEngine(), config)
    panel = _open_chat(app, window)

    doctor = panel.persona_combo.findData("doctor")
    panel.persona_combo.setCurrentIndex(doctor)
    app.processEvents()

    assert panel.persona_key == "doctor"
    assert "医生咨询中" in panel.title_label.text()
    assert "医生咨询中" in panel._welcome_title.text()
    assert "全科医生" in panel.persona_system_prompt
    assert config.load().persona_key == "doctor"

    monkeypatch.setattr(
        chat_panel_module,
        "ask_persona_prompt",
        lambda *args, **kwargs: ("你是一个擅长讲故事的童话作家。", True),
    )
    custom = panel.persona_combo.findData("custom")
    panel.persona_combo.setCurrentIndex(custom)
    app.processEvents()

    assert panel.persona_key == "custom"
    assert "自定义角色中" in panel.title_label.text()
    assert panel.persona_system_prompt == "你是一个擅长讲故事的童话作家。"
    assert config.load().persona_key == "custom"
    assert config.load().custom_persona_prompt == "你是一个擅长讲故事的童话作家。"
    window.close()


def test_knowledge_injection_appends_retrieved_context(
    app: QApplication,
    tmp_path: Path,
) -> None:
    docs = tmp_path / "kb"
    docs.mkdir()
    (docs / "health.txt").write_text(
        "失眠可以先固定起床时间，睡前一小时不看手机。"
        "如果持续两周以上，建议到睡眠门诊评估。",
        encoding="utf-8",
    )
    config = ConfigManager(tmp_path / "settings.json")
    config.save(AppConfig(knowledge_dirs=[str(docs)]))
    engine = FakeEngine()
    window, _ = _window(tmp_path, engine, config)
    panel = _open_chat(app, window)
    _wait(app, lambda: panel.knowledge_enabled, timeout=5.0)

    assert "已加载 1 个知识库" in panel.knowledge_hint.text()
    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)
    panel.input_edit.setPlainText("失眠应该怎么办？")
    panel.send_button.click()
    _wait(app, lambda: bool(engine.generate_calls))

    call = engine.generate_calls[-1]
    assert "请基于以下本地知识库内容回答用户的问题" in call["prompt"]
    assert "失眠可以先固定起床时间" in call["prompt"]
    user_message = [
        item for item in call["messages"] if item.get("role") == "user"
    ][-1]
    assert "[知识库内容]" in user_message["content"]
    assert "[用户问题]：失眠应该怎么办？" in user_message["content"]
    window.close()


def test_knowledge_button_updates_hint(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docs = tmp_path / "kb"
    docs.mkdir()
    (docs / "note.md").write_text("本地知识库测试内容。", encoding="utf-8")
    config = ConfigManager(tmp_path / "settings.json")
    window, _ = _window(tmp_path, FakeEngine(), config)
    panel = _open_chat(app, window)
    assert "未启用" in panel.knowledge_hint.text()

    monkeypatch.setattr(
        chat_panel_module,
        "ask_knowledge_dirs",
        lambda *args, **kwargs: ([str(docs)], True),
    )
    panel.knowledge_button.click()
    _wait(app, lambda: panel.knowledge_enabled, timeout=5.0)

    assert "已加载 1 个知识库" in panel.knowledge_hint.text()
    assert config.load().knowledge_dirs == [str(docs)]
    window.close()


def test_persona_system_prompt_passed_to_generation(
    app: QApplication,
    tmp_path: Path,
) -> None:
    engine = FakeEngine()
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)

    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)
    doctor = panel.persona_combo.findData("doctor")
    panel.persona_combo.setCurrentIndex(doctor)
    panel.input_edit.setPlainText("最近总是失眠怎么办？")
    panel.send_button.click()
    _wait(app, lambda: bool(engine.generate_calls))

    call = engine.generate_calls[-1]
    assert "全科医生" in call["system_prompt"]
    assert call["messages"][0]["role"] == "system"
    window.close()


def test_load_warning_can_continue(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine()
    window, _ = _window(tmp_path, engine)
    panel = _open_chat(app, window)

    monkeypatch.setattr(panel, "_assess_load_fit", lambda _model: _fit_warning())
    monkeypatch.setattr(
        chat_panel_module, "ask_load_anyway", lambda _parent, _report: True
    )
    panel._on_load_clicked()
    _wait(app, lambda: panel._loaded_path is not None)

    assert engine.loaded_path is not None
    assert "已加载" in panel.load_status_label.text()
    window.close()

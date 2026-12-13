r"""本地对话页面（Qt Widgets）。

设计要点
========
- **绝不阻塞主线程**：加载模型用 :class:`_ChatLoadWorker`，推理用
  :class:`_ChatGenerateWorker`，二者都是 QThread；UI 只接收信号。
- **模型列表来自 LocalModelManager**：每次进入页面 / 点击刷新都重新扫描，
  用户下载完新模型后无需重启。
- **气泡**：用户靠右、AI 靠左；AI 完成流式输出后用 ``QTextBrowser``
  的 Markdown 渲染，流式过程中先显示纯文本避免频繁重排。
- **加载动画**：自绘转圈 ``LoadingSpinner`` + 明确的
  “正在将模型加载到显卡/内存...” 文案。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PySide6.QtCore import QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ...core.config import ConfigManager, DEFAULT_CLOUD_API_BASE
from ...core.cloud_engine import CloudEngine, CloudEngineError
from ...core.engine import EngineInfo, LocalEngine
from ...core.fit_check import FitReport, assess_model_fit
from ...core.hardware import HardwareInfo
from ...core.knowledge import LocalKnowledgeBase, build_rag_prompt
from ...core.library import LocalModel, LocalModelManager
from ...core.personas import (
    CUSTOM_PERSONA_KEY,
    DEFAULT_PERSONA_KEY,
    PERSONAS,
    Persona,
    get_persona,
)
from .fit_dialog import ask_load_anyway
from .knowledge_dialog import ask_knowledge_dirs
from .persona_dialog import ask_persona_prompt

__all__ = [
    "ChatInput",
    "ChatPanel",
    "LoadingSpinner",
    "MessageBubble",
    "SYSTEM_PROMPT",
]

SYSTEM_PROMPT = (
    "你是 FMzoz 内置的本地 AI 对话模型。默认用简洁、准确的中文回答："
    "先给结论，通常控制在 3 句话以内；需要列举时最多 5 个要点。"
    "只有用户明确要求“详细说明/展开/写长文”时才展开。"
    "不确定时直接说明，不要编造事实，也不要重复用户的问题。"
)
LOADING_TEXT = "正在将模型加载到显卡/内存..."
MAX_BUBBLE_HEIGHT = 420
MAX_HISTORY_MESSAGES = 12
MAX_HISTORY_CHARS = 12_000
MAX_ANSWER_TOKENS = 256


class ChatInput(QPlainTextEdit):
    """Enter 发送、Shift+Enter 换行的输入框。"""

    send_requested = Signal()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.send_requested.emit()
                event.accept()
                return
        super().keyPressEvent(event)


class LoadingSpinner(QWidget):
    """轻量自绘转圈，不依赖 GIF / QMovie。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(22, 22)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(70)
        self._timer.timeout.connect(self._advance)
        self.hide()

    @property
    def spinning(self) -> bool:
        return self._timer.isActive()

    def start(self) -> None:
        self._angle = 0
        self.show()
        self._timer.start()
        self.update()

    def stop(self) -> None:
        self._timer.stop()
        self.hide()
        self.update()

    def _advance(self) -> None:
        self._angle = (self._angle + 28) % 360
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(3, 3, self.width() - 6, self.height() - 6)
        background = QPen(QColor("#2b3444"), 2.6)
        background.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(background)
        painter.drawArc(rect, 0, 360 * 16)
        foreground = QPen(QColor("#5aa0ff"), 2.6)
        foreground.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(foreground)
        painter.drawArc(rect, int(self._angle * 16), int(100 * 16))
        painter.end()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(22, 22)


class MessageBubble(QFrame):
    """一条对话气泡；AI 气泡支持 Markdown。"""

    def __init__(
        self,
        role: str,
        text: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self.setObjectName("chatBubble")
        self.setProperty("role", role)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 9, 14, 11)
        layout.setSpacing(4)

        self.role_label = QLabel("你" if role == "user" else "AI")
        self.role_label.setObjectName("chatRole")
        self.role_label.setProperty("role", role)
        layout.addWidget(self.role_label)

        self._browser: QTextBrowser | None = None
        self._label: QLabel | None = None
        if role == "assistant":
            self._browser = QTextBrowser(self)
            self._browser.setObjectName("chatMarkdown")
            self._browser.setFrameShape(QFrame.Shape.NoFrame)
            self._browser.setOpenExternalLinks(True)
            self._browser.setReadOnly(True)
            self._browser.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded
            )
            self._browser.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            self._browser.document().setDocumentMargin(0)
            self._browser.document().documentLayout().documentSizeChanged.connect(
                self._fit_height
            )
            layout.addWidget(self._browser, 1)
        else:
            self._label = QLabel(self)
            self._label.setObjectName("chatText")
            self._label.setWordWrap(True)
            self._label.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            layout.addWidget(self._label)

        self.set_text(text, markdown=False)

    # ---------- 文本 ----------

    def text(self) -> str:
        if self._browser is not None:
            return self._browser.toPlainText()
        return self._label.text() if self._label is not None else ""

    def set_text(self, text: str, *, markdown: bool = False) -> None:
        if self._browser is not None:
            if markdown:
                self._browser.setMarkdown(text)
            else:
                self._browser.setPlainText(text)
        elif self._label is not None:
            self._label.setText(text)
        self._fit_height()

    def set_error(self, text: str) -> None:
        self.role = "error"
        self.setProperty("role", "error")
        self.role_label.setText("错误")
        self.set_text(text, markdown=False)
        self.style().unpolish(self)
        self.style().polish(self)
        self.updateGeometry()

    def set_max_width(self, width: int) -> None:
        limit = max(240, int(width))
        self.setMaximumWidth(limit)
        self.setMinimumWidth(min(240, limit))

    # ---------- 高度 ----------

    def _fit_height(self) -> None:
        if self._browser is None:
            return
        document = self._browser.document()
        document.setTextWidth(max(80, self._browser.viewport().width()))
        height = int(math.ceil(document.size().height())) + 6
        self._browser.setFixedHeight(
            max(28, min(MAX_BUBBLE_HEIGHT, height))
        )
        self.updateGeometry()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._fit_height()


class _ChatLoadWorker(QThread):
    """后台加载模型，避免 Qt 主线程被 llama.cpp 初始化卡死。"""

    loaded = Signal(object)  # EngineInfo
    failed = Signal(str)

    def __init__(self, engine: Any, path: str, parent=None) -> None:
        super().__init__(parent)
        self._engine = engine
        self._path = path

    def run(self) -> None:
        try:
            info = self._engine.load(self._path)
        except Exception as exc:  # noqa: BLE001 - 所有错误都要回到 UI
            self.failed.emit(str(exc))
            return
        self.loaded.emit(info)


class _ModelScanWorker(QThread):
    """后台扫描本地模型目录，避免切页时 os.walk 阻塞主线程。"""

    models_ready = Signal(object)  # list[LocalModel]
    failed = Signal(str)

    def __init__(self, manager: LocalModelManager, parent=None) -> None:
        super().__init__(parent)
        self._manager = manager

    def run(self) -> None:
        try:
            models = list(self._manager.scan_all())
        except Exception as exc:  # noqa: BLE001 - 磁盘异常回到 UI 显示
            self.failed.emit(str(exc))
            return
        self.models_ready.emit(models)


class _ChatGenerateWorker(QThread):
    """后台流式推理；每生成一小段就通过信号回主线程。"""

    chunk = Signal(str)
    completed = Signal(str)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        engine: Any,
        prompt: str,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 512,
        system_prompt: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._prompt = prompt
        self._messages = list(messages)
        self._max_tokens = max_tokens
        self._system_prompt = system_prompt
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True
        stop = getattr(self._engine, "stop", None)
        if callable(stop):
            stop()

    def run(self) -> None:
        parts: list[str] = []
        try:
            output = self._engine.generate(
                self._prompt,
                stream=True,
                messages=self._messages,
                max_tokens=self._max_tokens,
                system_prompt=self._system_prompt,
            )
            for piece in output:
                if self._stop_requested:
                    break
                if not piece:
                    continue
                parts.append(piece)
                self.chunk.emit(piece)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return

        text = "".join(parts)
        if self._stop_requested:
            self.cancelled.emit(text)
        else:
            self.completed.emit(text)


class _CloudGenerateWorker(QThread):
    """后台调用云端 SSE，流式信号与本地生成 worker 保持一致。"""

    chunk = Signal(str)
    completed = Signal(str)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        engine: CloudEngine,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int = 1024,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._messages = [dict(message) for message in messages]
        self._max_tokens = max(1, int(max_tokens))
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True
        self._engine.cancel()

    def run(self) -> None:
        parts: list[str] = []
        try:
            for piece in self._engine.stream_generate(
                self._messages, max_tokens=self._max_tokens
            ):
                if self._stop_requested:
                    break
                if not piece:
                    continue
                parts.append(piece)
                self.chunk.emit(piece)
        except CloudEngineError as exc:
            if self._stop_requested:
                self.cancelled.emit("".join(parts))
                return
            self.failed.emit(str(exc))
            return
        except Exception:  # noqa: BLE001 - 任何异常都不能让线程崩掉 UI
            if self._stop_requested:
                self.cancelled.emit("".join(parts))
                return
            self.failed.emit("云端生成失败，请检查网络或 API 配置后重试")
            return

        text = "".join(parts)
        if self._stop_requested:
            self.cancelled.emit(text)
        else:
            self.completed.emit(text)


class _KnowledgeLoadWorker(QThread):
    """后台扫描知识库，避免大文件夹阻塞对话页。"""

    loaded = Signal(object, object)
    failed = Signal(str)

    def __init__(self, folders: Sequence[str], parent=None) -> None:
        super().__init__(parent)
        self._folders = list(folders)

    def run(self) -> None:
        try:
            knowledge = LocalKnowledgeBase(self._folders)
            result = knowledge.load()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return
        self.loaded.emit(knowledge, result)


class ChatPanel(QWidget):
    """本地对话页面。"""

    status_message = Signal(str)

    def __init__(
        self,
        manager: LocalModelManager | None = None,
        parent: QWidget | None = None,
        *,
        hardware: HardwareInfo | None = None,
        engine: Any | None = None,
        engine_factory: Callable[..., Any] | None = None,
        config_manager: ConfigManager | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager or LocalModelManager()
        self._hardware = hardware
        self._engine = engine
        self._engine_factory = engine_factory or (
            lambda **kwargs: LocalEngine(**kwargs)
        )
        self._config_manager = config_manager
        self._persona_key = DEFAULT_PERSONA_KEY
        self._custom_persona_prompt = ""
        self._persona: Persona = PERSONAS[DEFAULT_PERSONA_KEY]
        self._knowledge = LocalKnowledgeBase()
        self._knowledge_dirs: list[str] = []
        self._knowledge_worker: _KnowledgeLoadWorker | None = None
        self._knowledge_loading = False
        self._knowledge_pending_dirs: list[str] | None = None
        self._knowledge_loaded_dirs: tuple[str, ...] = ()
        self._last_rag_hits = 0

        self._models: list[LocalModel] = []
        self._bubbles: list[MessageBubble] = []
        self._rows: list[QWidget] = []
        self._history: list[dict[str, str]] = []
        self._loaded_path: Path | None = None
        self._load_worker: _ChatLoadWorker | None = None
        self._generate_worker: _ChatGenerateWorker | None = None
        self._scan_worker: _ModelScanWorker | None = None
        self._scanning_models = False
        self._scan_pending = False
        self._models_dirty = True
        self._loading = False
        self._generating = False
        self._active_assistant: MessageBubble | None = None
        self._assistant_buffer = ""
        self._stream_buffer = ""
        self._engine_mode = "local"
        self._cloud_base = DEFAULT_CLOUD_API_BASE
        self._cloud_key = ""
        self._cloud_model = ""
        self._cloud_models: list[str] = []
        self._cloud_engine: CloudEngine | None = None

        self._flush_timer = QTimer(self)
        self._flush_timer.setInterval(70)
        self._flush_timer.timeout.connect(self._flush_stream)

        self.setObjectName("chatPanel")
        self._load_persona_config()
        self._load_knowledge_config()
        self._build_ui()
        self._apply_persona_ui()
        self._apply_knowledge_ui()
        self._load_cloud_config()

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = QHBoxLayout()
        self.title_label = QLabel("对话体验")
        self.title_label.setObjectName("mainTitle")
        header.addWidget(self.title_label)
        self.subtitle_label = QLabel("本地 GGUF · 数据不出机")
        self.subtitle_label.setObjectName("summaryLabel")
        header.addWidget(self.subtitle_label)
        header.addStretch(1)
        self.model_count_label = QLabel("0 个模型")
        self.model_count_label.setObjectName("summaryLabel")
        header.addWidget(self.model_count_label)
        root.addLayout(header)

        root.addWidget(self._build_loader())
        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        scroll = QScrollArea(self)
        scroll.setObjectName("chatScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll = scroll

        self._content = QWidget()
        self._content.setObjectName("scrollContent")
        self._chat_layout = QVBoxLayout(self._content)
        self._chat_layout.setContentsMargins(4, 6, 12, 8)
        self._chat_layout.setSpacing(10)
        self._chat_layout.addStretch(1)
        scroll.setWidget(self._content)
        root.addWidget(scroll, 1)

        self._build_welcome()
        root.addWidget(self._build_composer())
        self._busy_overlay = self._build_busy_overlay()

    # ------------------------------------------------------------------
    # 人设
    # ------------------------------------------------------------------

    def _load_persona_config(self) -> None:
        if self._config_manager is None:
            return
        try:
            config = self._config_manager.load()
        except Exception:  # noqa: BLE001 - 配置异常不能阻塞对话页
            return
        key = config.persona_key or DEFAULT_PERSONA_KEY
        prompt = (config.custom_persona_prompt or "").strip()
        if key == CUSTOM_PERSONA_KEY and not prompt:
            key = DEFAULT_PERSONA_KEY
        self._persona_key = key
        self._custom_persona_prompt = prompt
        self._persona = get_persona(key, prompt)

    def _apply_persona_ui(self) -> None:
        index = self.persona_combo.findData(self._persona_key)
        if index >= 0:
            blocked = self.persona_combo.blockSignals(True)
            self.persona_combo.setCurrentIndex(index)
            self.persona_combo.blockSignals(blocked)

        self.title_label.setText(self._persona.title)
        self._welcome_title.setText(self._persona.welcome_title)
        self.input_edit.setPlaceholderText(self._persona.placeholder)
        if self._persona_key == CUSTOM_PERSONA_KEY:
            prompt = self._custom_persona_prompt.replace("\n", " ")
            self.persona_hint.setText(f"自定义：{prompt[:52]}")
        elif self._persona_key == DEFAULT_PERSONA_KEY:
            self.persona_hint.setText("默认 · 简明扼要")
        else:
            self.persona_hint.setText(f"当前：{self._persona.label} · 已注入角色提示词")
        self.persona_edit_button.setVisible(
            self._persona_key == CUSTOM_PERSONA_KEY
        )

    def _on_persona_changed(self, _index: int) -> None:
        key = str(self.persona_combo.currentData() or DEFAULT_PERSONA_KEY)
        prompt = self._custom_persona_prompt
        if key == CUSTOM_PERSONA_KEY:
            text, accepted = ask_persona_prompt(self, prompt)
            if not accepted:
                self._select_persona_key(self._persona_key)
                return
            text = text.strip()
            if not text:
                QMessageBox.information(
                    self, "自定义角色", "提示词不能为空，已保留原人设。"
                )
                self._select_persona_key(self._persona_key)
                return
            prompt = text

        self._persona_key = key
        self._custom_persona_prompt = prompt
        self._persona = get_persona(key, prompt)
        self._apply_persona_ui()
        self._save_persona_config()
        self.status_message.emit(f"人设已切换：{self._persona.label}")

    def _on_edit_persona_clicked(self) -> None:
        if self._persona_key != CUSTOM_PERSONA_KEY:
            return
        text, accepted = ask_persona_prompt(
            self,
            self._custom_persona_prompt,
        )
        if not accepted:
            return
        text = text.strip()
        if not text:
            QMessageBox.information(
                self, "自定义角色", "提示词不能为空，已保留原提示词。"
            )
            return
        self._custom_persona_prompt = text
        self._persona = get_persona(CUSTOM_PERSONA_KEY, text)
        self._apply_persona_ui()
        self._save_persona_config()
        self.status_message.emit("自定义人设已更新")

    def _select_persona_key(self, key: str) -> None:
        index = self.persona_combo.findData(key)
        if index < 0:
            return
        blocked = self.persona_combo.blockSignals(True)
        self.persona_combo.setCurrentIndex(index)
        self.persona_combo.blockSignals(blocked)

    def _save_persona_config(self) -> None:
        if self._config_manager is None:
            return
        try:
            config = self._config_manager.load()
            config.persona_key = self._persona_key
            config.custom_persona_prompt = self._custom_persona_prompt
            self._config_manager.save(config)
        except Exception as exc:  # noqa: BLE001 - 人设保存失败不影响本轮对话
            self.status_message.emit(f"人设已切换，但保存配置失败：{exc}")

    @property
    def persona_key(self) -> str:
        return self._persona_key

    @property
    def persona_system_prompt(self) -> str:
        if self._persona_key == DEFAULT_PERSONA_KEY:
            return ""
        return self._persona.system_prompt

    @property
    def custom_persona_prompt(self) -> str:
        return self._custom_persona_prompt

    # ------------------------------------------------------------------
    # 本地知识库
    # ------------------------------------------------------------------

    def _load_knowledge_config(self) -> None:
        if self._config_manager is None:
            return
        try:
            config = self._config_manager.load()
        except Exception:  # noqa: BLE001
            return
        self._knowledge_dirs = list(config.knowledge_dirs[:10])
        self._knowledge = LocalKnowledgeBase(self._knowledge_dirs)

    def _apply_knowledge_ui(self) -> None:
        if not self._knowledge_dirs:
            text = "未启用 · 点击选择资料文件夹"
        elif self._knowledge_loading:
            text = "正在解析本地知识库…"
        elif self._knowledge.chunk_count:
            text = (
                f"已加载 {len(self._knowledge_dirs)} 个知识库 · "
                f"{self._knowledge.chunk_count} 个片段"
            )
            result = self._knowledge.result
            if result.skipped_files:
                text += f"（跳过 {result.skipped_files} 个不支持文件）"
        else:
            text = (
                f"已选择 {len(self._knowledge_dirs)} 个文件夹 · "
                "未找到可读文本"
            )
        self.knowledge_hint.setText(text)
        self.knowledge_hint.setToolTip(text)
        self.knowledge_button.setEnabled(not self._knowledge_loading)

    def _on_knowledge_clicked(self) -> None:
        dirs, accepted = ask_knowledge_dirs(self, self._knowledge_dirs)
        if not accepted:
            return
        dirs = list(dirs[:10])
        if dirs == self._knowledge_dirs and (
            not dirs or self._knowledge.chunk_count
        ):
            return
        self._knowledge_dirs = dirs
        self._save_knowledge_config()
        if not dirs:
            self._knowledge = LocalKnowledgeBase()
            self._knowledge_loaded_dirs = ()
            self._knowledge_loading = False
            self._apply_knowledge_ui()
            self.status_message.emit("本地知识库已关闭")
            return
        self._start_knowledge_load()

    def _start_knowledge_load(self) -> None:
        if self._knowledge_loading:
            return
        if not self._knowledge_dirs:
            self._knowledge = LocalKnowledgeBase()
            self._knowledge_loaded_dirs = ()
            self._apply_knowledge_ui()
            return
        self._knowledge_loading = True
        self._knowledge_pending_dirs = None
        self._apply_knowledge_ui()
        self.status_message.emit("正在后台解析本地知识库…")

        worker = _KnowledgeLoadWorker(self._knowledge_dirs, self)
        worker.loaded.connect(self._on_knowledge_loaded)
        worker.failed.connect(self._on_knowledge_failed)
        worker.finished.connect(self._on_knowledge_worker_finished)
        self._knowledge_worker = worker
        worker.start()

    def _on_knowledge_loaded(self, knowledge, result) -> None:
        self._knowledge = knowledge
        self._knowledge_loaded_dirs = tuple(
            result.folders or knowledge.folders
        )
        self._knowledge_loading = False
        self._apply_knowledge_ui()
        if result.chunks:
            self.status_message.emit(
                f"本地知识库就绪：{result.files} 个文件 / {result.chunks} 个片段"
            )
        else:
            self.status_message.emit(
                "知识库未找到可读文本；目前仅支持 .txt、.md、.pdf"
            )
        if result.errors:
            self.status_message.emit(
                f"知识库解析完成，{len(result.errors)} 个文件读取失败"
            )

    def _on_knowledge_failed(self, message: str) -> None:
        self._knowledge_loading = False
        self._apply_knowledge_ui()
        self.status_message.emit(f"知识库解析失败：{message}")

    def _on_knowledge_worker_finished(self) -> None:
        if self._knowledge_worker is not None:
            self._knowledge_worker.deleteLater()
            self._knowledge_worker = None
        self.knowledge_button.setEnabled(True)

    def _ensure_knowledge_loaded(self) -> None:
        if not self._knowledge_dirs or self._knowledge_loading:
            return
        if self._knowledge_loaded_dirs == tuple(self._knowledge_dirs):
            return
        self._start_knowledge_load()

    def _save_knowledge_config(self) -> None:
        if self._config_manager is None:
            return
        try:
            config = self._config_manager.load()
            config.knowledge_dirs = list(self._knowledge_dirs[:10])
            self._config_manager.save(config)
        except Exception as exc:  # noqa: BLE001
            self.status_message.emit(f"知识库设置保存失败：{exc}")

    @property
    def knowledge_dirs(self) -> tuple[str, ...]:
        return tuple(self._knowledge_dirs)

    @property
    def knowledge_enabled(self) -> bool:
        return bool(self._knowledge_dirs) and self._knowledge.chunk_count > 0

    @property
    def knowledge_chunk_count(self) -> int:
        return self._knowledge.chunk_count

    def _build_busy_overlay(self) -> QFrame:
        """覆盖在对话页中央的加载层：扫描模型 / 加载模型时显示。"""
        overlay = QFrame(self)
        overlay.setObjectName("chatBusyOverlay")
        overlay.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        overlay.hide()

        outer = QVBoxLayout(overlay)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(0)
        outer.addStretch(1)

        card = QFrame(overlay)
        card.setObjectName("chatBusyCard")
        card.setFixedWidth(380)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 18, 22, 18)
        card_layout.setSpacing(12)

        title_row = QHBoxLayout()
        title_row.setSpacing(10)
        self._busy_spinner = LoadingSpinner(card)
        title_row.addWidget(self._busy_spinner, 0)
        self._busy_title = QLabel("正在扫描本地模型…")
        self._busy_title.setObjectName("chatBusyTitle")
        title_row.addWidget(self._busy_title, 1)
        card_layout.addLayout(title_row)

        self._busy_progress = QProgressBar(card)
        self._busy_progress.setObjectName("chatBusyProgress")
        self._busy_progress.setRange(0, 0)  # 不确定进度：持续滚动的进度条
        self._busy_progress.setTextVisible(False)
        self._busy_progress.setFixedHeight(8)
        card_layout.addWidget(self._busy_progress)

        self._busy_hint = QLabel("正在读取模型目录，模型较多时可能需要几秒")
        self._busy_hint.setObjectName("chatBusyHint")
        self._busy_hint.setWordWrap(True)
        card_layout.addWidget(self._busy_hint)

        outer.addWidget(card, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(1)
        return overlay

    def _show_busy(self, title: str, hint: str) -> None:
        self._busy_title.setText(title)
        self._busy_hint.setText(hint)
        self._busy_overlay.setGeometry(self.rect())
        self._busy_overlay.raise_()
        self._busy_overlay.show()
        self._busy_spinner.start()

    def _hide_busy(self) -> None:
        self._busy_spinner.stop()
        self._busy_overlay.hide()

    def _build_loader(self) -> QWidget:
        frame = QFrame(self)
        frame.setObjectName("chatLoader")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 13, 16, 12)
        layout.setSpacing(8)

        mode_row = QHBoxLayout()
        mode_row.setSpacing(8)
        mode_label = QLabel("引擎")
        mode_label.setObjectName("chatFieldLabel")
        mode_row.addWidget(mode_label)
        self.engine_mode_combo = QComboBox()
        self.engine_mode_combo.setObjectName("chatEngineModeCombo")
        self.engine_mode_combo.addItem("本地 GGUF", "local")
        self.engine_mode_combo.addItem("云端 API", "cloud")
        self.engine_mode_combo.setFixedWidth(150)
        self.engine_mode_combo.setFixedHeight(30)
        self.engine_mode_combo.currentIndexChanged.connect(
            self._on_engine_mode_changed
        )
        mode_row.addWidget(self.engine_mode_combo)
        self.engine_mode_hint = QLabel("本地推理 · 数据不出机")
        self.engine_mode_hint.setObjectName("chatModeHint")
        mode_row.addWidget(self.engine_mode_hint, 1)
        layout.addLayout(mode_row)

        self.local_model_row = QWidget(frame)
        local_layout = QHBoxLayout(self.local_model_row)
        local_layout.setContentsMargins(0, 0, 0, 0)
        local_layout.setSpacing(8)

        label = QLabel("模型")
        label.setObjectName("chatFieldLabel")
        local_layout.addWidget(label)

        self.model_combo = QComboBox()
        self.model_combo.setObjectName("chatCombo")
        self.model_combo.setMinimumWidth(280)
        self.model_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        local_layout.addWidget(self.model_combo, 1)

        self.refresh_button = QPushButton("刷新")
        self.refresh_button.setObjectName("chatSecondaryButton")
        self.refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_button.setFixedHeight(32)
        self.refresh_button.clicked.connect(self.refresh_models)
        local_layout.addWidget(self.refresh_button)

        self.load_button = QPushButton("加载模型")
        self.load_button.setObjectName("chatPrimaryButton")
        self.load_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_button.setFixedHeight(34)
        self.load_button.clicked.connect(self._on_load_clicked)
        local_layout.addWidget(self.load_button)

        self.unload_button = QPushButton("卸载")
        self.unload_button.setObjectName("chatSecondaryButton")
        self.unload_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.unload_button.setFixedHeight(32)
        self.unload_button.clicked.connect(self._on_unload_clicked)
        local_layout.addWidget(self.unload_button)
        layout.addWidget(self.local_model_row)

        self.cloud_model_row = QWidget(frame)
        cloud_layout = QHBoxLayout(self.cloud_model_row)
        cloud_layout.setContentsMargins(0, 0, 0, 0)
        cloud_layout.setSpacing(8)
        cloud_label = QLabel("云端模型")
        cloud_label.setObjectName("chatFieldLabel")
        cloud_layout.addWidget(cloud_label)
        self.cloud_model_combo = QComboBox()
        self.cloud_model_combo.setObjectName("chatCombo")
        self.cloud_model_combo.setMinimumWidth(280)
        self.cloud_model_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.cloud_model_combo.currentIndexChanged.connect(
            self._on_cloud_model_changed
        )
        cloud_layout.addWidget(self.cloud_model_combo, 1)
        self.cloud_status_label = QLabel("请先在设置中配置云端 API")
        self.cloud_status_label.setObjectName("chatCloudStatus")
        self.cloud_status_label.setWordWrap(True)
        cloud_layout.addWidget(self.cloud_status_label)
        self.cloud_model_row.hide()
        layout.addWidget(self.cloud_model_row)

        persona_row = QHBoxLayout()
        persona_row.setSpacing(8)
        persona_label = QLabel("人设")
        persona_label.setObjectName("chatFieldLabel")
        persona_row.addWidget(persona_label)
        self.persona_combo = QComboBox()
        self.persona_combo.setObjectName("chatPersonaCombo")
        self.persona_combo.setMinimumWidth(150)
        self.persona_combo.setFixedHeight(32)
        for key, persona in PERSONAS.items():
            self.persona_combo.addItem(f"{persona.icon} {persona.label}", key)
        self.persona_combo.currentIndexChanged.connect(
            self._on_persona_changed
        )
        persona_row.addWidget(self.persona_combo)
        self.persona_edit_button = QPushButton("编辑")
        self.persona_edit_button.setObjectName("chatSecondaryButton")
        self.persona_edit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.persona_edit_button.setFixedHeight(32)
        self.persona_edit_button.clicked.connect(self._on_edit_persona_clicked)
        persona_row.addWidget(self.persona_edit_button)
        self.persona_hint = QLabel("")
        self.persona_hint.setObjectName("chatPersonaHint")
        self.persona_hint.setWordWrap(True)
        persona_row.addWidget(self.persona_hint, 1)
        layout.addLayout(persona_row)

        knowledge_row = QHBoxLayout()
        knowledge_row.setSpacing(8)
        self.knowledge_button = QPushButton("📁 本地知识库")
        self.knowledge_button.setObjectName("chatSecondaryButton")
        self.knowledge_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.knowledge_button.setFixedHeight(32)
        self.knowledge_button.clicked.connect(self._on_knowledge_clicked)
        knowledge_row.addWidget(self.knowledge_button)
        self.knowledge_hint = QLabel("未启用")
        self.knowledge_hint.setObjectName("chatKnowledgeHint")
        self.knowledge_hint.setWordWrap(True)
        knowledge_row.addWidget(self.knowledge_hint, 1)
        layout.addLayout(knowledge_row)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.spinner = LoadingSpinner(frame)
        status_row.addWidget(self.spinner)
        self.load_status_label = QLabel("尚未加载模型")
        self.load_status_label.setObjectName("chatLoadStatus")
        self.load_status_label.setWordWrap(True)
        status_row.addWidget(self.load_status_label, 1)
        self.plan_label = QLabel("")
        self.plan_label.setObjectName("chatPlan")
        self.plan_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        status_row.addWidget(self.plan_label)
        layout.addLayout(status_row)
        return frame

    def _build_welcome(self) -> None:
        self._welcome = QWidget(self._content)
        self._welcome.setObjectName("chatWelcomeBox")
        layout = QVBoxLayout(self._welcome)
        layout.setContentsMargins(0, 36, 0, 18)
        layout.setSpacing(9)
        icon = QLabel("💬")
        icon.setObjectName("chatWelcomeIcon")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)
        title = QLabel("和本地模型聊点什么")
        title.setObjectName("chatWelcomeTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        self._welcome_title = title
        hint = QLabel(
            "在上方选择 GGUF 模型并点击「加载模型」。\n"
            "加载完成后即可对话；所有推理都在本机完成，不会上传对话内容。"
        )
        hint.setObjectName("chatWelcomeHint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self._chat_layout.insertWidget(0, self._welcome, 1)
        # insertWidget 的 stretch 不会让欢迎页独占；额外拉伸由 layout 末尾提供

    def _build_composer(self) -> QWidget:
        frame = QFrame(self)
        frame.setObjectName("chatComposer")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(14, 11, 14, 10)
        layout.setSpacing(7)

        self.input_edit = ChatInput()
        self.input_edit.setObjectName("chatInput")
        self.input_edit.setPlaceholderText(
            "输入问题…（Enter 发送，Shift+Enter 换行）"
        )
        self.input_edit.setFixedHeight(78)
        self.input_edit.textChanged.connect(self._update_controls)
        self.input_edit.send_requested.connect(self._on_send_clicked)
        layout.addWidget(self.input_edit)

        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        self.composer_hint = QLabel("Enter 发送 · Shift+Enter 换行 · 推理在本地完成")
        self.composer_hint.setObjectName("chatHint")
        bottom.addWidget(self.composer_hint, 1)

        self.stop_button = QPushButton("停止")
        self.stop_button.setObjectName("chatSecondaryButton")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.setFixedHeight(34)
        self.stop_button.clicked.connect(self._on_stop_clicked)
        self.stop_button.hide()
        bottom.addWidget(self.stop_button)

        self.send_button = QPushButton("发送")
        self.send_button.setObjectName("chatPrimaryButton")
        self.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_button.setFixedHeight(34)
        self.send_button.setFixedWidth(92)
        self.send_button.clicked.connect(self._on_send_clicked)
        bottom.addWidget(self.send_button)
        layout.addLayout(bottom)
        return frame

    # ------------------------------------------------------------------
    # 对外
    # ------------------------------------------------------------------

    @property
    def messages(self) -> tuple[MessageBubble, ...]:
        return tuple(self._bubbles)

    @property
    def loaded_model(self) -> Path | None:
        return self._loaded_path

    @property
    def is_loading(self) -> bool:
        return self._loading

    @property
    def is_generating(self) -> bool:
        return self._generating

    @property
    def is_scanning_models(self) -> bool:
        return self._scanning_models or self._scan_pending

    def invalidate_models(self) -> None:
        """模型目录可能变了：下次进入对话页时再后台扫描，避免隐藏页空转。"""
        self._models_dirty = True

    def set_hardware(self, hardware: HardwareInfo | None) -> None:
        self._hardware = hardware
        if self._engine is not None:
            setter = getattr(self._engine, "set_hardware", None)
            if callable(setter):
                setter(hardware)

    def get_engine(self) -> Any:
        """供工具集共享同一个推理引擎，避免同时加载两份模型。"""
        return self._get_engine()

    def sync_engine_state(self) -> None:
        """工具集可能加载/卸载了共享引擎，进入对话页时同步状态。"""
        engine = self._engine
        if engine is None:
            return
        try:
            loaded = bool(engine.is_loaded)
        except Exception:  # noqa: BLE001
            return
        if not loaded:
            if self._loaded_path is not None:
                self._loaded_path = None
                self._history.clear()
                self._clear_bubbles()
            self._update_controls()
            return
        info = getattr(engine, "info", None)
        path = getattr(info, "model_path", None)
        if path is None:
            return
        new_path = Path(str(path))
        if self._loaded_path != new_path:
            self._history.clear()
            self._clear_bubbles()
        self._loaded_path = new_path
        index = self.model_combo.findData(str(self._loaded_path))
        if index >= 0:
            blocked = self.model_combo.blockSignals(True)
            self.model_combo.setCurrentIndex(index)
            self.model_combo.blockSignals(blocked)
        name = getattr(info, "model_name", self._loaded_path.stem)
        plan = getattr(info, "plan", None)
        describe = getattr(plan, "describe", None)
        self.load_status_label.setText(
            f"已加载：{name} · {describe() if callable(describe) else ''}".rstrip(
                " ·"
            )
        )
        self._update_controls()

    def on_shown(self) -> None:
        """进入页面时按需扫描模型目录，已缓存且未变更则直接复用。"""
        if self._engine_mode == "cloud":
            self._load_cloud_config()
            self._update_controls()
            self.input_edit.setFocus()
            return
        self.sync_engine_state()
        if self._scanning_models:
            # 已经有一次扫描在跑：直接等它完成，避免来回切页叠加第二次扫描。
            self._update_controls()
        elif self._models_dirty or not self._models:
            self.refresh_models()
        else:
            self._update_controls()
        self._ensure_knowledge_loaded()
        self.input_edit.setFocus()

    def refresh_models(self) -> None:
        """后台扫描 LocalModelManager，扫描期间显示中央进度条。"""
        self.error_banner.hide()
        if self._loading or self._generating:
            # 加载/生成期间不启动 os.walk，避免和推理线程争磁盘和内存。
            self._models_dirty = True
            return
        if self._scanning_models:
            # 连续切页 / 设置保存时不要启动第二个 os.walk，合并成一次重扫。
            self._scan_pending = True
            self._models_dirty = True
            return

        self._models_dirty = False
        self._scanning_models = True
        self._scan_pending = False
        self.model_count_label.setText("扫描中…")
        self._show_busy(
            "正在扫描本地模型…",
            "正在读取模型目录，模型较多时可能需要几秒",
        )
        self.status_message.emit("对话体验 · 正在扫描本地模型…")
        self._update_controls()

        worker = _ModelScanWorker(self._manager, self)
        worker.models_ready.connect(self._on_models_ready)
        worker.failed.connect(self._on_models_failed)
        worker.finished.connect(self._on_models_scan_finished)
        self._scan_worker = worker
        worker.start()

    def _on_models_ready(self, models: object) -> None:
        self._scanning_models = False
        self._models_dirty = False
        self._hide_busy()
        self._apply_models(list(models or []))
        self._update_controls()
        self.status_message.emit(f"对话体验 · 已扫描 {len(self._models)} 个模型")

    def _on_models_failed(self, message: str) -> None:
        self._scanning_models = False
        self._models_dirty = True
        self._hide_busy()
        self._models = []
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("读取本地模型失败", None)
        self.model_combo.blockSignals(False)
        self.model_count_label.setText("扫描失败")
        self._show_error(f"读取本地模型失败：{message}")
        self._update_controls()

    def _on_models_scan_finished(self) -> None:
        worker = self._scan_worker
        if worker is not None:
            worker.deleteLater()
        self._scan_worker = None
        if self._scan_pending:
            self._scan_pending = False
            # 立即启动下一次扫描，避免出现“看似结束、随后又弹进度条”的空窗。
            self.refresh_models()

    def _apply_models(self, models: list[LocalModel]) -> None:
        self._models = models
        if self._engine_mode != "cloud":
            self.model_count_label.setText(f"{len(models)} 个模型")

        current = self.model_combo.currentData()
        if self._loaded_path is not None:
            current = str(self._loaded_path)
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        if not models:
            self.model_combo.addItem("暂无本地 GGUF 模型", None)
            self.model_combo.setEnabled(False)
            if not self._loading:
                self.load_status_label.setText("请先在「硬件与推荐」下载一个 GGUF 模型")
        else:
            self.model_combo.setEnabled(not (self._loading or self._generating))
            for model in models:
                label = f"{model.name}"
                if model.quant:
                    label += f"  ·  {model.quant}"
                label += f"  ·  {model.size_text}"
                self.model_combo.addItem(label, str(model.path))
            index = self.model_combo.findData(current)
            self.model_combo.setCurrentIndex(index if index >= 0 else 0)
        self.model_combo.blockSignals(False)
        self._on_model_changed()
        self._update_controls()

    # ------------------------------------------------------------------
    # 控件状态
    # ------------------------------------------------------------------

    def _selected_model(self) -> LocalModel | None:
        path = self.model_combo.currentData()
        if not path:
            return None
        for model in self._models:
            if str(model.path) == str(path):
                return model
        return None

    def _engine_loaded(self) -> bool:
        engine = self._engine
        if engine is None:
            return False
        try:
            return bool(engine.is_loaded)
        except Exception:  # noqa: BLE001
            return False

    # ------------------------------------------------------------------
    # 云端 API
    # ------------------------------------------------------------------

    def _load_cloud_config(self) -> None:
        base = DEFAULT_CLOUD_API_BASE
        key = ""
        model = ""
        if self._config_manager is not None:
            try:
                config = self._config_manager.load()
                # 自定义槽位允许暂未填写地址，不能回退到 DeepSeek 默认值，
                # 否则用户会在不知情时请求到错误的服务商。
                base = config.cloud_api_base
                key = config.cloud_api_key
                model = config.cloud_selected_model
            except Exception:  # noqa: BLE001 - 配置异常时保留默认值
                pass
        self._cloud_base = base
        self._cloud_key = key
        self._cloud_model = model
        self._apply_cloud_models(self._cloud_models)

    def set_cloud_models(self, models: object) -> None:
        """由设置页拉取成功后同步云端模型列表。"""
        items = [str(item) for item in (models or []) if str(item).strip()]
        self._apply_cloud_models(items)

    def reload_cloud_config(self) -> None:
        """设置保存后重新读取 Base/Key/模型。"""
        self._load_cloud_config()
        self._update_controls()

    def _apply_cloud_models(self, models: list[str]) -> None:
        current = self.cloud_model_combo.currentData() or self._cloud_model
        items = list(dict.fromkeys(str(item) for item in models if str(item).strip()))
        if not items and self._cloud_model:
            items = [self._cloud_model]
        self._cloud_models = items
        self.cloud_model_combo.blockSignals(True)
        self.cloud_model_combo.clear()
        if not items:
            self.cloud_model_combo.addItem("请先在设置中拉取云端模型", None)
            self.cloud_model_combo.setEnabled(False)
        else:
            for model in items:
                self.cloud_model_combo.addItem(model, model)
            index = self.cloud_model_combo.findData(current)
            if index < 0:
                index = self.cloud_model_combo.findData(self._cloud_model)
            self.cloud_model_combo.setCurrentIndex(index if index >= 0 else 0)
            self.cloud_model_combo.setEnabled(True)
        self.cloud_model_combo.blockSignals(False)
        selected = self.cloud_model_combo.currentData()
        self._cloud_model = str(selected or "")
        self._update_cloud_status()
        self._update_controls()

    def _update_cloud_status(self) -> None:
        if not self._cloud_base:
            text = "尚未配置 API Base URL"
        elif not self._cloud_key:
            text = "尚未配置 API Key"
        elif not self._cloud_model:
            text = "尚未选择云端模型"
        else:
            text = f"云端：{self._cloud_model} · OpenAI 兼容"
        self.cloud_status_label.setText(text)

    def _cloud_ready(self) -> bool:
        return bool(self._cloud_base and self._cloud_key and self._cloud_model)

    def _get_cloud_engine(self) -> CloudEngine:
        if not self._cloud_ready():
            raise CloudEngineError("请先在设置中配置云端 API 并选择模型")
        current = self._cloud_engine
        if (
            current is not None
            and current.base_url == self._cloud_base.rstrip("/")
            and current.api_key == self._cloud_key
            and current.model_name == self._cloud_model
        ):
            return current
        if current is not None:
            current.close()
        self._cloud_engine = CloudEngine(
            self._cloud_base,
            self._cloud_key,
            self._cloud_model,
        )
        return self._cloud_engine

    def _on_engine_mode_changed(self, _index: int = -1) -> None:
        cloud = self.engine_mode_combo.currentData() == "cloud"
        self._engine_mode = "cloud" if cloud else "local"
        self.local_model_row.setVisible(not cloud)
        self.cloud_model_row.setVisible(cloud)
        self.engine_mode_hint.setText(
            "云端 API · 需要网络" if cloud else "本地推理 · 数据不出机"
        )
        self.subtitle_label.setText(
            "云端 API · 需要网络" if cloud else "本地 GGUF · 数据不出机"
        )
        self.model_count_label.setText(
            "云端 API" if cloud else f"{len(self._models)} 个模型"
        )
        self.composer_hint.setText(
            "Enter 发送 · Shift+Enter 换行 · 推理在云端完成"
            if cloud
            else "Enter 发送 · Shift+Enter 换行 · 推理在本地完成"
        )
        if cloud:
            self.load_status_label.setText("云端 API 模式：无需加载本地模型")
            self.plan_label.setText("")
            self._apply_cloud_models(self._cloud_models)
            self.status_message.emit("对话引擎已切换：云端 API")
        else:
            self.load_status_label.setText(
                "已加载模型" if self._engine_loaded() else "尚未加载模型"
            )
            self.sync_engine_state()
            self.status_message.emit("对话引擎已切换：本地 GGUF")
        self._update_controls()

    def _on_cloud_model_changed(self, _index: int = -1) -> None:
        self._cloud_model = str(self.cloud_model_combo.currentData() or "")
        self._update_cloud_status()
        self._update_controls()

    def _on_model_changed(self, _index: int = -1) -> None:
        model = self._selected_model()
        if model is None:
            self.load_button.setEnabled(False)
            self.load_button.setText("加载模型")
            return
        loaded = self._engine_loaded()
        same = self._loaded_path is not None and model.path == self._loaded_path
        self.load_button.setText("已加载" if same else ("切换模型" if loaded else "加载模型"))
        self._update_controls()

    def _update_controls(self) -> None:
        busy = self._loading or self._generating or self._scanning_models
        cloud = self._engine_mode == "cloud"
        self.engine_mode_combo.setEnabled(not busy)

        if cloud:
            ready = self._cloud_ready()
            self.cloud_model_combo.setEnabled(bool(self._cloud_models) and not busy)
            self.model_combo.setEnabled(False)
            self.refresh_button.setEnabled(False)
            self.load_button.setEnabled(False)
            self.unload_button.setEnabled(False)
            self.input_edit.setEnabled(ready and not busy)
            self.send_button.setEnabled(
                ready and not busy and bool(self.input_edit.toPlainText().strip())
            )
        else:
            loaded = self._engine_loaded()
            model = self._selected_model()
            self.model_combo.setEnabled(bool(self._models) and not busy)
            self.refresh_button.setEnabled(not busy)
            self.unload_button.setEnabled(loaded and not busy)
            same = (
                loaded
                and model is not None
                and self._loaded_path is not None
                and model.path == self._loaded_path
            )
            self.load_button.setEnabled(
                (not busy) and (not loaded or not same) and model is not None
            )
            if same:
                self.load_button.setText("已加载")
            elif loaded:
                self.load_button.setText("切换模型")
            else:
                self.load_button.setText("加载模型")
            self.input_edit.setEnabled(loaded and not busy)
            self.send_button.setEnabled(
                loaded and not busy and bool(self.input_edit.toPlainText().strip())
            )

        self.send_button.setText("生成中…" if self._generating else "发送")
        self.stop_button.setVisible(self._generating)
        self.stop_button.setEnabled(self._generating)

    def _show_error(self, message: str) -> None:
        self.error_banner.setText(f"⚠️ {message}")
        self.error_banner.show()
        self.status_message.emit(message)

    # ------------------------------------------------------------------
    # 加载 / 卸载
    # ------------------------------------------------------------------

    def _get_engine(self) -> Any:
        if self._engine is None:
            self._engine = self._engine_factory(hardware=self._hardware)
        return self._engine

    def _on_load_clicked(self) -> None:
        if self._loading or self._generating:
            return
        model = self._selected_model()
        if model is None:
            self.load_status_label.setText("请先选择一个本地 GGUF 模型")
            return
        engine = self._get_engine()
        if self._engine_loaded() and self._loaded_path == model.path:
            self.load_status_label.setText("模型已经加载")
            return

        report = self._assess_load_fit(model)
        if report.status == "unknown":
            self.status_message.emit(f"加载前检查跳过：{report.reason}")
        if report.needs_confirmation:
            self.load_status_label.setText(
                f"加载前检查：{report.status_label}"
            )
            self.status_message.emit(
                f"加载前检查：{report.status_label}，等待用户确认"
            )
            if not ask_load_anyway(self, report):
                self.load_status_label.setText("已取消加载")
                self.status_message.emit(f"已取消加载：{model.name}")
                return
            self.status_message.emit(
                f"用户选择继续加载：{model.name}（{report.status_label}）"
            )

        self.error_banner.hide()
        self.plan_label.setText("")
        self.load_status_label.setText(LOADING_TEXT)
        self.spinner.start()
        self._show_busy(
            "正在加载模型…",
            "正在把权重分配到显卡/内存，视模型大小可能需要几十秒",
        )
        self._loading = True
        self._update_controls()
        self.status_message.emit(f"正在加载模型：{model.name}")

        worker = _ChatLoadWorker(engine, str(model.path), self)
        worker.loaded.connect(self._on_loaded)
        worker.failed.connect(self._on_load_failed)
        worker.finished.connect(self._on_load_thread_finished)
        self._load_worker = worker
        worker.start()

    def _assess_load_fit(self, model: LocalModel) -> FitReport:
        """加载前评估资源；预检本身失败时放行，不让用户卡在弹窗前。"""
        try:
            return assess_model_fit(
                model.path,
                self._hardware,
                model_name=model.name,
            )
        except Exception as exc:  # noqa: BLE001 - 预检失败不应阻止加载
            self.status_message.emit(f"加载前检查未完成，直接尝试加载：{exc}")
            return FitReport(
                status="unknown",
                model_name=model.name,
                model_size_gb=model.size_gb,
                backend="未知",
                block_count=0,
                gpu_layers=0,
                ram_need_gb=0.0,
                vram_need_gb=0.0,
                ram_available_gb=0.0,
                vram_available_gb=0.0,
                reason=f"加载前检查失败：{exc}",
            )

    def _on_loaded(self, info: EngineInfo) -> None:
        self._loading = False
        self._hide_busy()
        self.spinner.stop()
        self._loaded_path = Path(info.model_path)
        self._history.clear()
        self._clear_bubbles()
        self.load_status_label.setText(
            f"已加载：{info.model_name} · {info.plan.describe()}"
        )
        seconds = f"加载耗时 {info.load_seconds:.2f}s"
        self.plan_label.setText(seconds)
        self.plan_label.setToolTip(info.plan.reason)
        self.error_banner.hide()
        self._update_controls()
        self.input_edit.setFocus()
        self.status_message.emit(
            f"模型加载完成：{info.model_name} · {info.plan.describe()}"
        )

    def _on_load_failed(self, message: str) -> None:
        self._loading = False
        self._hide_busy()
        self.spinner.stop()
        if not self._engine_loaded():
            self._loaded_path = None
        self.load_status_label.setText("模型加载失败")
        self._update_controls()
        self._show_error(message)

    def _on_load_thread_finished(self) -> None:
        worker = self._load_worker
        if worker is not None:
            worker.deleteLater()
        self._load_worker = None
        if not self._scanning_models and not self._loading:
            self._hide_busy()
        self._update_controls()

    def _on_unload_clicked(self) -> None:
        if self._generating or self._loading:
            return
        engine = self._engine
        if engine is None:
            return
        unload = getattr(engine, "unload", None)
        if callable(unload):
            try:
                unload()
            except Exception as exc:  # noqa: BLE001
                self._show_error(f"卸载模型失败：{exc}")
                return
        self._loaded_path = None
        self._history.clear()
        self._clear_bubbles()
        self.spinner.stop()
        self.plan_label.setText("")
        self.load_status_label.setText("尚未加载模型")
        self._update_controls()
        self.status_message.emit("模型已卸载")

    # ------------------------------------------------------------------
    # 发送 / 生成
    # ------------------------------------------------------------------

    def _build_request_messages(self, rag_context: str = "") -> list[dict[str, str]]:
        """系统提示 + 最近若干轮，限制字符数避免撑爆上下文。"""
        selected: list[dict[str, str]] = []
        total = 0
        for message in reversed(self._history):
            content = message.get("content", "")
            if total + len(content) > MAX_HISTORY_CHARS and selected:
                break
            selected.append(dict(message))
            total += len(content)
            if len(selected) >= MAX_HISTORY_MESSAGES:
                break
        selected.reverse()
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *selected]
        if rag_context:
            for index in range(len(messages) - 1, -1, -1):
                if messages[index].get("role") == "user":
                    messages[index] = {
                        "role": "user",
                        "content": rag_context,
                    }
                    break
        return messages

    def _on_send_clicked(self) -> None:
        if self._loading or self._generating:
            return
        cloud = self._engine_mode == "cloud"
        if cloud:
            if not self._cloud_ready():
                self._show_error("请先在设置中配置云端 API 并选择模型")
                return
        elif not self._engine_loaded():
            self._show_error("请先选择并加载模型")
            return
        text = self.input_edit.toPlainText().strip()
        if not text:
            return

        rag_context = ""
        self._last_rag_hits = 0
        if self.knowledge_enabled:
            rag_context = self._knowledge.search(text)
            if rag_context:
                self._last_rag_hits = rag_context.count("【片段")
        rag_prompt = (
            build_rag_prompt(text, rag_context) if rag_context else text
        )

        cloud_engine: CloudEngine | None = None
        if cloud:
            try:
                cloud_engine = self._get_cloud_engine()
            except CloudEngineError as exc:
                self._show_error(str(exc))
                return

        self.error_banner.hide()
        self._welcome.hide()
        self._add_bubble("user", text)
        self._history.append({"role": "user", "content": text})
        self.input_edit.clear()
        if cloud:
            request_messages = self._build_cloud_messages(
                rag_prompt if rag_context else ""
            )
        else:
            request_messages = self._build_request_messages(
                rag_prompt if rag_context else ""
            )

        self._active_assistant = self._add_bubble("assistant", "正在思考…")
        self._assistant_buffer = ""
        self._stream_buffer = ""
        self._generating = True
        self._update_controls()
        if self._last_rag_hits:
            self.status_message.emit(
                f"正在生成回答（已命中知识库 {self._last_rag_hits} 个片段）…"
            )
        else:
            self.status_message.emit("正在生成回答…")
        self._flush_timer.start()

        if cloud and cloud_engine is not None:
            worker = _CloudGenerateWorker(
                cloud_engine,
                request_messages,
                max_tokens=MAX_ANSWER_TOKENS,
                parent=self,
            )
        else:
            worker = _ChatGenerateWorker(
                self._engine,
                rag_prompt,
                request_messages,
                max_tokens=MAX_ANSWER_TOKENS,
                system_prompt=self.persona_system_prompt,
                parent=self,
            )
        worker.chunk.connect(self._on_chunk)
        worker.completed.connect(self._on_completed)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_generate_failed)
        worker.finished.connect(self._on_generate_thread_finished)
        self._generate_worker = worker
        worker.start()
        self._update_controls()

    def _build_cloud_messages(self, rag_context: str = "") -> list[dict[str, str]]:
        """把系统提示与本机人设合并成云端 chat messages。"""
        messages = self._build_request_messages(rag_context)
        persona = (self.persona_system_prompt or "").strip()
        if persona:
            if messages and messages[0].get("role") == "system":
                content = str(messages[0].get("content") or "").rstrip()
                messages[0] = {
                    "role": "system",
                    "content": f"{content}\n{persona}".strip(),
                }
            else:
                messages.insert(0, {"role": "system", "content": persona})
        return messages

    def _on_chunk(self, text: str) -> None:
        self._assistant_buffer += text

    def _flush_stream(self) -> None:
        if self._active_assistant is None:
            return
        if self._stream_buffer == self._assistant_buffer:
            return
        self._stream_buffer = self._assistant_buffer
        self._active_assistant.set_text(self._stream_buffer, markdown=False)
        self._scroll_to_bottom()

    def _on_completed(self, text: str) -> None:
        self._finish_assistant(text)
        self._generating = False
        self._flush_timer.stop()
        self._update_controls()
        if self._last_rag_hits:
            self.status_message.emit(
                f"生成完成 · 已参考知识库 {self._last_rag_hits} 个片段"
            )
        else:
            self.status_message.emit("生成完成")
        self.input_edit.setFocus()

    def _on_cancelled(self, text: str) -> None:
        self._finish_assistant(text)
        self._generating = False
        self._flush_timer.stop()
        self._update_controls()
        self.status_message.emit("已停止生成")

    def _on_generate_failed(self, message: str) -> None:
        self._generating = False
        self._flush_timer.stop()
        if self._active_assistant is not None:
            self._active_assistant.set_error(f"⚠️ {message}")
        self._active_assistant = None
        self._update_controls()
        self._show_error(message)

    def _finish_assistant(self, text: str) -> None:
        final = text if text.strip() else "（模型没有返回内容）"
        if self._active_assistant is not None:
            self._active_assistant.set_text(final, markdown=True)
            self._scroll_to_bottom()
        if text.strip():
            self._history.append({"role": "assistant", "content": text})
        self._active_assistant = None
        self._assistant_buffer = ""
        self._stream_buffer = ""

    def _on_generate_thread_finished(self) -> None:
        worker = self._generate_worker
        if worker is not None:
            worker.deleteLater()
        self._generate_worker = None
        self._update_controls()

    def _on_stop_clicked(self) -> None:
        if not self._generating or self._generate_worker is None:
            return
        self._generate_worker.request_stop()
        self.stop_button.setEnabled(False)
        self.status_message.emit("正在停止生成…")

    # ------------------------------------------------------------------
    # 消息气泡
    # ------------------------------------------------------------------

    def _add_bubble(self, role: str, text: str) -> MessageBubble:
        bubble = MessageBubble(role, text, self._content)
        bubble.set_max_width(int(self._scroll.viewport().width() * 0.78))
        row = QWidget(self._content)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)
        if role == "user":
            row_layout.addStretch(1)
            row_layout.addWidget(bubble)
        else:
            row_layout.addWidget(bubble)
            row_layout.addStretch(1)
        # 插到 stretch 之前
        self._chat_layout.insertWidget(self._chat_layout.count() - 1, row)
        self._rows.append(row)
        self._bubbles.append(bubble)
        self._scroll_to_bottom()
        return bubble

    def _clear_bubbles(self) -> None:
        for row in self._rows:
            self._chat_layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._rows.clear()
        self._bubbles.clear()
        self._welcome.show()

    def _scroll_to_bottom(self) -> None:
        bar = self._scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        overlay = getattr(self, "_busy_overlay", None)
        if overlay is not None:
            overlay.setGeometry(self.rect())
        width = int(self._scroll.viewport().width() * 0.78)
        for bubble in self._bubbles:
            bubble.set_max_width(width)
            bubble._fit_height()  # noqa: SLF001 - 同一控件内部同步布局

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def shutdown(self, timeout_ms: int = 4000) -> bool:
        """停止线程并释放模型；返回 False 表示线程还没结束，调用方应放弃关闭。"""
        if self._generate_worker is not None and self._generate_worker.isRunning():
            self._generate_worker.request_stop()
            if not self._generate_worker.wait(timeout_ms):
                return False
        if self._load_worker is not None and self._load_worker.isRunning():
            if not self._load_worker.wait(timeout_ms):
                return False
        if self._scan_worker is not None and self._scan_worker.isRunning():
            # 全盘扫描可能超过 4 秒；关闭时给后台扫描更宽的完成窗口。
            if not self._scan_worker.wait(max(10000, timeout_ms)):
                return False
        if self._knowledge_worker is not None and self._knowledge_worker.isRunning():
            if not self._knowledge_worker.wait(max(10000, timeout_ms)):
                return False
        self._hide_busy()
        engine = self._engine
        if engine is not None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001
                pass
        if self._cloud_engine is not None:
            try:
                self._cloud_engine.close()
            except Exception:  # noqa: BLE001
                pass
            self._cloud_engine = None
        return True

r"""功能工作台：精简模型加载区 + 本地文档翻译工具。

页面结构
========
- 上半部分：模型下拉框 / 刷新 / 加载 / 卸载，加载逻辑复用对话页的预检与 QThread；
- 下半部分：工具卡片；目前提供「📄 文档翻译」；
- 翻译面板：拖拽/双击选择 .txt/.md，按 1000 字符分段交给当前模型翻译，
  完成后另存为 ``<原名>_translated.txt``。

所有推理都在 QThread 中执行，主线程只收进度信号。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QTimer, Qt, QThread, Signal, Slot
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QMouseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ...core.cloud_engine import CloudEngine, CloudEngineError
from ...core.config import ConfigManager, DEFAULT_CLOUD_API_BASE
from ...core.engine import LocalEngine
from ...core.fit_check import FitReport, assess_model_fit
from ...core.hardware import HardwareInfo
from ...core.library import LocalModel, LocalModelManager
from ...core.translation import (
    NO_MODEL_MESSAGE,
    TRANSLATION_SYSTEM_PROMPT,
    TranslationError,
    UNSUPPORTED_FILE_MESSAGE,
    is_supported_text_file,
    read_text_file,
    split_text,
)
from .chat_panel import LoadingSpinner
from .fit_dialog import ask_load_anyway

__all__ = ["DropZone", "ToolsPanel"]

CHUNK_SIZE = 1000
TRANSLATION_MAX_TOKENS = 2048


class _ToolsModelScanWorker(QThread):
    """后台扫描本地模型，避免工具页打开时卡住主线程。"""

    models_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, manager: LocalModelManager, parent=None) -> None:
        super().__init__(parent)
        self._manager = manager

    def run(self) -> None:
        try:
            models = list(self._manager.scan_all())
        except Exception as exc:  # noqa: BLE001 - 扫描异常回到 UI
            self.failed.emit(str(exc))
            return
        self.models_ready.emit(models)


class _ToolsLoadWorker(QThread):
    """后台加载 GGUF；llama.cpp 初始化不能阻塞 GUI。"""

    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, engine: Any, path: str, parent=None) -> None:
        super().__init__(parent)
        self._engine = engine
        self._path = path

    def run(self) -> None:
        try:
            info = self._engine.load(self._path)
        except Exception as exc:  # noqa: BLE001 - 所有错误都回 UI
            self.failed.emit(str(exc))
            return
        self.loaded.emit(info)


class _TranslateWorker(QThread):
    """按段翻译，避免一次把整篇文档塞进上下文。"""

    progress = Signal(int, int)  # 已完成段数 / 总段数
    completed = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        engine: Any,
        chunks: list[str],
        *,
        system_prompt: str = TRANSLATION_SYSTEM_PROMPT,
        max_tokens: int = TRANSLATION_MAX_TOKENS,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._chunks = list(chunks)
        self._system_prompt = system_prompt
        self._max_tokens = max(1, int(max_tokens))
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True
        stop = getattr(self._engine, "stop", None)
        if callable(stop):
            stop()

    def run(self) -> None:
        parts: list[str] = []
        total = len(self._chunks)
        for index, chunk in enumerate(self._chunks, start=1):
            if self._stop_requested:
                return
            if not chunk.strip():
                parts.append(chunk)
                self.progress.emit(index, total)
                continue
            try:
                output = self._engine.generate(
                    "",
                    stream=False,
                    messages=[{"role": "user", "content": chunk}],
                    max_tokens=self._max_tokens,
                    temperature=0.2,
                    system_prompt=self._system_prompt,
                )
            except Exception as exc:  # noqa: BLE001 - 推理错误展示给用户
                self.failed.emit(f"第 {index}/{total} 段翻译失败：{exc}")
                return
            text = output if isinstance(output, str) else "".join(output)
            text = text.strip()
            if not text:
                self.failed.emit(f"第 {index}/{total} 段没有返回翻译结果")
                return
            parts.append(text)
            self.progress.emit(index, total)
        self.completed.emit("\n\n".join(parts))


class DropZone(QFrame):
    """可点击、双击或拖拽文件的纯文本选择区。"""

    file_dropped = Signal(str)
    browse_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("translationDropZone")
        self.setAcceptDrops(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(176)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setToolTip("点击或双击选择文件；也可以直接拖拽 .txt / .md 文件")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(7)

        icon = QLabel("📄")
        icon.setObjectName("translationDropIcon")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)

        title = QLabel("点击选择文件，或将文件拖拽到此处")
        title.setObjectName("translationDropTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        layout.addWidget(title)

        hint = QLabel("支持双击打开文件选择框")
        hint.setObjectName("translationDropHint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)

        self._single_click_timer = QTimer(self)
        self._single_click_timer.setSingleShot(True)
        self._single_click_timer.setInterval(180)
        self._single_click_timer.timeout.connect(self.browse_requested.emit)
        self._suppress_release = False

    # ---------- 拖拽 ----------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_drag_active(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self._set_drag_active(False)
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if path:
                self.file_dropped.emit(path)
                event.acceptProposedAction()
                return
        event.ignore()

    def _set_drag_active(self, active: bool) -> None:
        self.setProperty("dragActive", bool(active))
        style = self.style()
        style.unpolish(self)
        style.polish(self)
        self.update()

    # ---------- 鼠标 ----------

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._suppress_release:
                self._suppress_release = False
            else:
                self._single_click_timer.start()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._single_click_timer.stop()
            self._suppress_release = True
            self.browse_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class ToolsPanel(QWidget):
    """功能工作台页面。"""

    status_message = Signal(str)

    def __init__(
        self,
        manager: LocalModelManager | None = None,
        parent: QWidget | None = None,
        *,
        hardware: HardwareInfo | None = None,
        engine: Any | None = None,
        engine_provider: Callable[[], Any] | None = None,
        engine_factory: Callable[..., Any] | None = None,
        config_manager: ConfigManager | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager or LocalModelManager()
        self._hardware = hardware
        self._config_manager = config_manager
        self._engine = engine
        self._engine_provider = engine_provider
        self._engine_factory = engine_factory or (lambda **kw: LocalEngine(**kw))
        self._owns_engine = engine is None and engine_provider is None
        self._engine_mode = "local"
        self._cloud_base = DEFAULT_CLOUD_API_BASE
        self._cloud_key = ""
        self._cloud_model = ""
        self._cloud_models: list[str] = []
        self._cloud_engine: CloudEngine | None = None

        self._models: list[LocalModel] = []
        self._loaded_path: Path | None = None
        self._scan_worker: _ToolsModelScanWorker | None = None
        self._load_worker: _ToolsLoadWorker | None = None
        self._translate_worker: _TranslateWorker | None = None
        self._scanning_models = False
        self._scan_pending = False
        self._models_dirty = True
        self._loading = False
        self._translating = False

        self._selected_file: Path | None = None
        self._source_text = ""
        self._translation_result = ""
        self._chunks: list[str] = []

        self._build_ui()
        self._load_cloud_config()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("工具集")
        title.setObjectName("mainTitle")
        header.addWidget(title)
        subtitle = QLabel("本地模型 · 文档翻译")
        subtitle.setObjectName("summaryLabel")
        self.subtitle_label = subtitle
        header.addWidget(subtitle)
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
        scroll.setObjectName("toolsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll = scroll

        content = QWidget()
        content.setObjectName("scrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(4, 4, 12, 10)
        layout.setSpacing(12)

        tools_heading = QLabel("全部工具")
        tools_heading.setObjectName("toolsSectionTitle")
        layout.addWidget(tools_heading)

        layout.addWidget(self._build_tool_card())
        self.translation_panel = self._build_translation_panel()
        self.translation_panel.hide()
        layout.addWidget(self.translation_panel)
        layout.addStretch(1)

        scroll.setWidget(content)
        root.addWidget(scroll, 1)

    def _build_loader(self) -> QWidget:
        frame = QFrame(self)
        frame.setObjectName("chatLoader")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(16, 12, 16, 11)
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
        row = QHBoxLayout(self.local_model_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        label = QLabel("模型")
        label.setObjectName("chatFieldLabel")
        row.addWidget(label)

        self.model_combo = QComboBox()
        self.model_combo.setObjectName("chatCombo")
        self.model_combo.setMinimumWidth(280)
        self.model_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        row.addWidget(self.model_combo, 1)

        self.refresh_button = QPushButton("刷新")
        self.refresh_button.setObjectName("chatSecondaryButton")
        self.refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_button.setFixedHeight(32)
        self.refresh_button.clicked.connect(self.refresh_models)
        row.addWidget(self.refresh_button)

        self.load_button = QPushButton("加载模型")
        self.load_button.setObjectName("chatPrimaryButton")
        self.load_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_button.setFixedHeight(34)
        self.load_button.clicked.connect(self._on_load_clicked)
        row.addWidget(self.load_button)

        self.unload_button = QPushButton("卸载")
        self.unload_button.setObjectName("chatSecondaryButton")
        self.unload_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.unload_button.setFixedHeight(32)
        self.unload_button.clicked.connect(self._on_unload_clicked)
        row.addWidget(self.unload_button)
        layout.addWidget(self.local_model_row)

        self.cloud_model_row = QWidget(frame)
        cloud_row = QHBoxLayout(self.cloud_model_row)
        cloud_row.setContentsMargins(0, 0, 0, 0)
        cloud_row.setSpacing(8)
        cloud_label = QLabel("云端模型")
        cloud_label.setObjectName("chatFieldLabel")
        cloud_row.addWidget(cloud_label)
        self.cloud_model_combo = QComboBox()
        self.cloud_model_combo.setObjectName("chatCombo")
        self.cloud_model_combo.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.cloud_model_combo.currentIndexChanged.connect(
            self._on_cloud_model_changed
        )
        cloud_row.addWidget(self.cloud_model_combo, 1)
        self.cloud_status_label = QLabel("请先在设置中配置云端 API")
        self.cloud_status_label.setObjectName("chatCloudStatus")
        self.cloud_status_label.setWordWrap(True)
        cloud_row.addWidget(self.cloud_status_label)
        self.cloud_model_row.hide()
        layout.addWidget(self.cloud_model_row)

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

    def _build_tool_card(self) -> QWidget:
        card = QFrame(self)
        card.setObjectName("toolCard")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(14)

        icon = QLabel("📄")
        icon.setObjectName("toolCardIcon")
        icon.setFixedWidth(40)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon)

        text_box = QVBoxLayout()
        text_box.setSpacing(3)
        title = QLabel("文档翻译")
        title.setObjectName("toolCardTitle")
        text_box.addWidget(title)
        desc = QLabel(
            "用本地模型把 .txt / .md 文档分段翻译为中文或英文，"
            "支持拖拽与双击选择，结果另存为 _translated.txt。"
        )
        desc.setObjectName("toolCardDesc")
        desc.setWordWrap(True)
        text_box.addWidget(desc)
        layout.addLayout(text_box, 1)

        self.translate_tool_button = QPushButton("📄 文档翻译")
        self.translate_tool_button.setObjectName("toolActionButton")
        self.translate_tool_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.translate_tool_button.setFixedHeight(34)
        self.translate_tool_button.clicked.connect(self._toggle_translation_panel)
        layout.addWidget(self.translate_tool_button)
        return card

    def _build_translation_panel(self) -> QWidget:
        panel = QFrame(self)
        panel.setObjectName("translationPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(18, 15, 18, 16)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("文档翻译")
        title.setObjectName("translationPanelTitle")
        header.addWidget(title)
        badge = QLabel("TXT / MD")
        badge.setObjectName("translationBadge")
        header.addWidget(badge)
        header.addStretch(1)
        close_button = QPushButton("收起")
        close_button.setObjectName("translationSecondaryButton")
        close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        close_button.setFixedHeight(28)
        close_button.clicked.connect(self._toggle_translation_panel)
        header.addWidget(close_button)
        layout.addLayout(header)

        self.drop_zone = DropZone(panel)
        self.drop_zone.file_dropped.connect(self._accept_file)
        self.drop_zone.browse_requested.connect(self._on_browse_requested)
        layout.addWidget(self.drop_zone)

        format_hint = QLabel(
            "✅ 支持格式：.txt, .md | ❌ 不支持：.pdf, .docx, .exe 等"
        )
        format_hint.setObjectName("translationFormatHint")
        format_hint.setWordWrap(True)
        layout.addWidget(format_hint)

        self.selected_file_label = QLabel("尚未选择文件")
        self.selected_file_label.setObjectName("translationFile")
        self.selected_file_label.setWordWrap(True)
        layout.addWidget(self.selected_file_label)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("translationProgress")
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.hide()
        progress_row.addWidget(self.progress_bar, 1)
        self.progress_label = QLabel("")
        self.progress_label.setObjectName("translationProgressText")
        progress_row.addWidget(self.progress_label)
        layout.addLayout(progress_row)

        self.translation_status_label = QLabel("等待选择文件")
        self.translation_status_label.setObjectName("translationStatus")
        self.translation_status_label.setWordWrap(True)
        layout.addWidget(self.translation_status_label)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.clear_button = QPushButton("清除")
        self.clear_button.setObjectName("translationSecondaryButton")
        self.clear_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_button.setFixedHeight(32)
        self.clear_button.clicked.connect(self._clear_selection)
        actions.addWidget(self.clear_button)
        actions.addStretch(1)
        self.translate_button = QPushButton("开始翻译")
        self.translate_button.setObjectName("translationPrimaryButton")
        self.translate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.translate_button.setFixedHeight(34)
        self.translate_button.clicked.connect(self._on_translate_clicked)
        actions.addWidget(self.translate_button)
        layout.addLayout(actions)
        return panel

    # ------------------------------------------------------------------
    # 页面生命周期 / 模型扫描
    # ------------------------------------------------------------------

    def set_hardware(self, hardware: HardwareInfo | None) -> None:
        self._hardware = hardware
        if self._engine is not None:
            setter = getattr(self._engine, "set_hardware", None)
            if callable(setter):
                setter(hardware)

    def invalidate_models(self) -> None:
        self._models_dirty = True

    def on_shown(self) -> None:
        if self._engine_mode == "cloud":
            self._load_cloud_config()
            self._update_controls()
            return
        self._sync_engine_state()
        if self._scanning_models:
            self._update_controls()
        elif self._models_dirty or not self._models:
            self.refresh_models()
        else:
            self._update_controls()

    def refresh_models(self) -> None:
        self.error_banner.hide()
        if self._loading or self._translating:
            self._models_dirty = True
            return
        if self._scanning_models:
            self._scan_pending = True
            self._models_dirty = True
            return

        self._models_dirty = False
        self._scanning_models = True
        self._scan_pending = False
        self.model_count_label.setText("扫描中…")
        self.spinner.start()
        self.load_status_label.setText("正在扫描本地模型…")
        self._update_controls()
        self.status_message.emit("工具集 · 正在扫描本地模型…")

        worker = _ToolsModelScanWorker(self._manager, self)
        worker.models_ready.connect(self._on_models_ready)
        worker.failed.connect(self._on_models_failed)
        worker.finished.connect(self._on_scan_finished)
        self._scan_worker = worker
        worker.start()

    def _on_models_ready(self, models: object) -> None:
        self._scanning_models = False
        self._hide_spinner_if_idle()
        self._apply_models(list(models or []))
        self.status_message.emit(f"工具集 · 已扫描 {len(self._models)} 个模型")

    def _on_models_failed(self, message: str) -> None:
        self._scanning_models = False
        self._models_dirty = True
        self._hide_spinner_if_idle()
        self._models = []
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("读取本地模型失败", None)
        self.model_combo.blockSignals(False)
        self.model_count_label.setText("扫描失败")
        self._show_error(f"读取本地模型失败：{message}")
        self._update_controls()

    def _on_scan_finished(self) -> None:
        worker = self._scan_worker
        if worker is not None:
            worker.deleteLater()
        self._scan_worker = None
        if self._scan_pending:
            self._scan_pending = False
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
                self.load_status_label.setText(
                    "请先在「硬件与推荐」下载一个 GGUF 模型"
                )
        else:
            for model in models:
                label = model.name
                if model.quant:
                    label += f"  ·  {model.quant}"
                label += f"  ·  {model.size_text}"
                self.model_combo.addItem(label, str(model.path))
            index = self.model_combo.findData(current)
            self.model_combo.setCurrentIndex(index if index >= 0 else 0)
        self.model_combo.blockSignals(False)
        self._on_model_changed()
        self._update_controls()

    def _selected_model(self) -> LocalModel | None:
        path = self.model_combo.currentData()
        if not path:
            return None
        for model in self._models:
            if str(model.path) == str(path):
                return model
        return None

    def _get_engine(self) -> Any:
        if self._engine is None:
            if self._engine_provider is not None:
                self._engine = self._engine_provider()
            else:
                self._engine = self._engine_factory(hardware=self._hardware)
        return self._engine

    def _engine_loaded(self) -> bool:
        engine = self._engine
        if engine is None:
            try:
                if self._engine_provider is not None:
                    engine = self._engine_provider()
                    self._engine = engine
            except Exception:  # noqa: BLE001
                return False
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
        items = [str(item) for item in (models or []) if str(item).strip()]
        self._apply_cloud_models(items)

    def reload_cloud_config(self) -> None:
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
        self._cloud_model = str(self.cloud_model_combo.currentData() or "")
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

    def _model_ready(self) -> bool:
        return self._cloud_ready() if self._engine_mode == "cloud" else self._engine_loaded()

    def _model_error_message(self) -> str:
        if self._engine_mode == "cloud":
            return "请先在设置中配置云端 API 并选择模型"
        return NO_MODEL_MESSAGE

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
            self._cloud_base, self._cloud_key, self._cloud_model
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
            "云端 API · 文档翻译" if cloud else "本地模型 · 文档翻译"
        )
        self.model_count_label.setText(
            "云端 API" if cloud else f"{len(self._models)} 个模型"
        )
        if cloud:
            self._apply_cloud_models(self._cloud_models)
            self.load_status_label.setText("云端 API 模式：无需加载本地模型")
            self.status_message.emit("工具集引擎已切换：云端 API")
        else:
            self._sync_engine_state()
            self.status_message.emit("工具集引擎已切换：本地 GGUF")
        self._update_controls()

    def _on_cloud_model_changed(self, _index: int = -1) -> None:
        self._cloud_model = str(self.cloud_model_combo.currentData() or "")
        self._update_cloud_status()
        self._update_controls()

    def _get_translation_engine(self) -> Any:
        if self._engine_mode == "cloud":
            return self._get_cloud_engine()
        return self._get_engine()

    def _sync_engine_state(self) -> None:
        """与对话页共享引擎时，进入工具页同步“已加载”状态。"""
        if not self._engine_loaded():
            if self._loaded_path is not None:
                self._loaded_path = None
                self.load_status_label.setText("尚未加载模型")
                self.plan_label.setText("")
            self._update_controls()
            return

        engine = self._engine
        info = getattr(engine, "info", None) if engine is not None else None
        if info is not None and getattr(info, "model_path", None):
            path = Path(str(info.model_path))
            self._loaded_path = path
            index = self.model_combo.findData(str(path))
            if index >= 0:
                blocked = self.model_combo.blockSignals(True)
                self.model_combo.setCurrentIndex(index)
                self.model_combo.blockSignals(blocked)
            name = getattr(info, "model_name", path.stem)
            plan = getattr(info, "plan", None)
            describe = getattr(plan, "describe", None)
            self.load_status_label.setText(
                f"已加载：{name} · {describe() if callable(describe) else ''}".rstrip(
                    " ·"
                )
            )
        self._update_controls()

    def _on_model_changed(self, _index: int = -1) -> None:
        model = self._selected_model()
        loaded = self._engine_loaded()
        same = (
            loaded
            and model is not None
            and self._loaded_path is not None
            and model.path == self._loaded_path
        )
        self.load_button.setText(
            "已加载" if same else ("切换模型" if loaded else "加载模型")
        )
        self._update_controls()

    def _update_controls(self) -> None:
        busy = self._loading or self._translating or self._scanning_models
        cloud = self._engine_mode == "cloud"
        self.engine_mode_combo.setEnabled(not busy)
        if cloud:
            self.cloud_model_combo.setEnabled(bool(self._cloud_models) and not busy)
            self.model_combo.setEnabled(False)
            self.refresh_button.setEnabled(False)
            self.unload_button.setEnabled(False)
            self.load_button.setEnabled(False)
        else:
            loaded = self._engine_loaded()
            model = self._selected_model()
            same = (
                loaded
                and model is not None
                and self._loaded_path is not None
                and model.path == self._loaded_path
            )
            self.model_combo.setEnabled(bool(self._models) and not busy)
            self.refresh_button.setEnabled(not busy)
            self.unload_button.setEnabled(loaded and not busy)
            self.load_button.setEnabled(
                (not busy) and (not loaded or not same) and model is not None
            )
            self.load_button.setText(
                "已加载" if same else ("切换模型" if loaded else "加载模型")
            )
        self.translate_tool_button.setEnabled(not busy)
        self.drop_zone.setEnabled(not busy)
        self.clear_button.setEnabled(not busy)

    # ------------------------------------------------------------------
    # 加载 / 卸载
    # ------------------------------------------------------------------

    def _on_load_clicked(self) -> None:
        if self._engine_mode == "cloud":
            return
        if self._loading or self._translating:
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
        if report.needs_confirmation:
            self.load_status_label.setText(f"加载前检查：{report.status_label}")
            if not ask_load_anyway(self, report):
                self.load_status_label.setText("已取消加载")
                self.status_message.emit(f"已取消加载：{model.name}")
                return

        self.error_banner.hide()
        self.plan_label.setText("")
        self.load_status_label.setText("正在加载模型…")
        self.spinner.start()
        self._loading = True
        self._update_controls()
        self.status_message.emit(f"工具集 · 正在加载模型：{model.name}")

        worker = _ToolsLoadWorker(engine, str(model.path), self)
        worker.loaded.connect(self._on_loaded)
        worker.failed.connect(self._on_load_failed)
        worker.finished.connect(self._on_load_finished)
        self._load_worker = worker
        worker.start()

    def _assess_load_fit(self, model: LocalModel) -> FitReport:
        try:
            return assess_model_fit(
                model.path, self._hardware, model_name=model.name
            )
        except Exception as exc:  # noqa: BLE001 - 预检失败直接放行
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

    def _on_loaded(self, info: object) -> None:
        self._loading = False
        self.spinner.stop()
        path = getattr(info, "model_path", None)
        if path is not None:
            self._loaded_path = Path(str(path))
        name = getattr(info, "model_name", "模型")
        plan = getattr(info, "plan", None)
        describe = getattr(plan, "describe", None)
        self.load_status_label.setText(
            f"已加载：{name} · {describe() if callable(describe) else ''}".rstrip(
                " ·"
            )
        )
        seconds = getattr(info, "load_seconds", None)
        if seconds is not None:
            self.plan_label.setText(f"加载耗时 {float(seconds):.2f}s")
        self._update_controls()
        self.status_message.emit(f"工具集 · 模型加载完成：{name}")

    def _on_load_failed(self, message: str) -> None:
        self._loading = False
        self.spinner.stop()
        self._show_error(f"模型加载失败：{message}")
        self.load_status_label.setText("模型加载失败")
        self._update_controls()

    def _on_load_finished(self) -> None:
        worker = self._load_worker
        if worker is not None:
            worker.deleteLater()
        self._load_worker = None
        self._hide_spinner_if_idle()
        self._update_controls()

    def _on_unload_clicked(self) -> None:
        if self._loading or self._translating:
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
        self.plan_label.setText("")
        self.load_status_label.setText("尚未加载模型")
        self._update_controls()
        self.status_message.emit("工具集 · 模型已卸载")

    # ------------------------------------------------------------------
    # 翻译面板
    # ------------------------------------------------------------------

    def _toggle_translation_panel(self) -> None:
        show = self.translation_panel.isHidden()
        self.translation_panel.setVisible(show)
        self.translate_tool_button.setText(
            "收起文档翻译" if show else "📄 文档翻译"
        )
        if show:
            QTimer.singleShot(
                0,
                lambda: self._scroll.ensureWidgetVisible(
                    self.translation_panel, 0, 12
                ),
            )

    def _on_browse_requested(self) -> None:
        if not self._model_ready():
            self._warn(self._model_error_message())
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要翻译的文档",
            "",
            "纯文本 (*.txt *.md);;所有文件 (*.*)",
        )
        if path:
            self._accept_file(path)

    def _accept_file(self, path: str | Path) -> bool:
        target = Path(path)
        if not is_supported_text_file(target):
            self._warn(UNSUPPORTED_FILE_MESSAGE)
            return False
        if not self._model_ready():
            self._warn(self._model_error_message())
            return False
        try:
            text = read_text_file(target)
        except TranslationError as exc:
            self._warn(str(exc))
            return False
        if not text.strip():
            self._warn("文件内容为空，请选择包含文字的 .txt / .md 文件。")
            return False

        self._selected_file = target
        self._source_text = text
        self._translation_result = ""
        self._chunks = split_text(text, CHUNK_SIZE)
        size_kb = max(0.0, len(text.encode("utf-8")) / 1024)
        self.selected_file_label.setText(
            f"已选择：{target.name} · {size_kb:.1f} KB · {len(text):,} 字符"
        )
        self.translation_status_label.setText(
            f"准备翻译：将分 {len(self._chunks)} 段发送给本地模型"
        )
        self.progress_bar.setRange(0, max(1, len(self._chunks)))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.progress_label.setText(f"0 / {len(self._chunks)} 段")
        self.status_message.emit(f"工具集 · 已选择文档：{target.name}")
        return True

    def _clear_selection(self) -> None:
        if self._translating:
            return
        self._selected_file = None
        self._source_text = ""
        self._translation_result = ""
        self._chunks = []
        self.selected_file_label.setText("尚未选择文件")
        self.translation_status_label.setText("等待选择文件")
        self.progress_bar.hide()
        self.progress_label.setText("")

    def _on_translate_clicked(self) -> None:
        if not self._model_ready():
            self._warn(self._model_error_message())
            return
        if self._selected_file is None:
            self._warn("请先选择一个 .txt 或 .md 文件。")
            return
        if self._translating:
            return
        if not self._chunks:
            self._warn("文件内容为空，无法翻译。")
            return

        try:
            engine = self._get_translation_engine()
        except CloudEngineError as exc:
            self._warn(str(exc))
            return
        self._translating = True
        self.progress_bar.setRange(0, len(self._chunks))
        self.progress_bar.setValue(0)
        self.progress_bar.show()
        self.progress_label.setText(f"0 / {len(self._chunks)} 段")
        self.translation_status_label.setText("正在翻译，请稍候…")
        self._update_controls()
        self.status_message.emit(
            f"工具集 · 正在翻译 {self._selected_file.name}"
        )

        worker = _TranslateWorker(engine, self._chunks, parent=self)
        worker.progress.connect(self._on_translation_progress)
        worker.completed.connect(self._on_translation_completed)
        worker.failed.connect(self._on_translation_failed)
        worker.finished.connect(self._on_translation_finished)
        self._translate_worker = worker
        worker.start()

    @Slot(int, int)
    def _on_translation_progress(self, done: int, total: int) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)
        self.progress_label.setText(f"{done} / {total} 段")
        self.translation_status_label.setText(
            f"正在翻译：第 {done}/{total} 段完成"
        )

    def _on_translation_completed(self, result: str) -> None:
        self._translating = False
        self._translation_result = result
        self.progress_bar.setValue(self.progress_bar.maximum())
        self.translation_status_label.setText("翻译完成，正在等待保存…")
        self.status_message.emit("工具集 · 翻译完成")
        self._update_controls()
        self._save_translation(result)

    def _on_translation_failed(self, message: str) -> None:
        self._translating = False
        self.translation_status_label.setText(f"翻译失败：{message}")
        self._update_controls()
        self._warn(f"翻译失败：{message}")

    def _on_translation_finished(self) -> None:
        worker = self._translate_worker
        if worker is not None:
            worker.deleteLater()
        self._translate_worker = None
        self._translating = False
        self._update_controls()

    def _save_translation(self, result: str) -> None:
        if self._selected_file is None:
            return
        default = self._selected_file.with_name(
            f"{self._selected_file.stem}_translated.txt"
        )
        target, _ = QFileDialog.getSaveFileName(
            self,
            "保存翻译结果",
            str(default),
            "文本文件 (*.txt);;所有文件 (*.*)",
        )
        if not target:
            self.translation_status_label.setText("翻译完成，已取消保存")
            return
        try:
            Path(target).write_text(result, encoding="utf-8")
        except OSError as exc:
            self._warn(f"保存翻译结果失败：{exc}")
            return
        self.translation_status_label.setText(f"翻译完成，已保存：{Path(target).name}")
        self.status_message.emit(f"工具集 · 翻译结果已保存：{target}")
        QMessageBox.information(
            self,
            "翻译完成",
            f"翻译结果已保存到：\n{target}",
        )

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------

    def _warn(self, message: str) -> None:
        self.error_banner.setText(f"⚠️ {message}")
        self.error_banner.show()
        self.status_message.emit(message)
        QMessageBox.information(self, "提示", message)

    def _show_error(self, message: str) -> None:
        self.error_banner.setText(f"⚠️ {message}")
        self.error_banner.show()
        self.status_message.emit(message)

    def _hide_spinner_if_idle(self) -> None:
        if not self._loading and not self._translating and not self._scanning_models:
            self.spinner.stop()
            if self.load_status_label.text() == "正在扫描本地模型…":
                self.load_status_label.setText("等待加载模型")

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """停止翻译/加载/扫描线程；共享引擎由对话页统一关闭。"""
        if (
            self._translate_worker is not None
            and self._translate_worker.isRunning()
        ):
            self._translate_worker.request_stop()
            if not self._translate_worker.wait(timeout_ms):
                return False
        if self._load_worker is not None and self._load_worker.isRunning():
            if not self._load_worker.wait(timeout_ms):
                return False
        if self._scan_worker is not None and self._scan_worker.isRunning():
            if not self._scan_worker.wait(max(10000, timeout_ms)):
                return False
        self.spinner.stop()
        if self._cloud_engine is not None:
            try:
                self._cloud_engine.close()
            except Exception:  # noqa: BLE001
                pass
            self._cloud_engine = None
        if self._owns_engine and self._engine is not None:
            try:
                self._engine.close()
            except Exception:  # noqa: BLE001
                pass
        return True

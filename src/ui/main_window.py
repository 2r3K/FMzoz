r"""FMzoz 主窗口：真实数据 + 异步扫描 + 真实下载。

启动：加载态 → ScanWorker 后台扫描 → 信号回填硬件/存储/推荐。

下载流程（点击卡片“下载”）：
1. 若 StorageDecision.needs_confirmation / needs_warning，弹窗确认保存目录（可自定义）；
2. 若模型 requires_agreement，弹许可确认框（显示 model_license）；
3. ModelDownloader.download_async() 后台下载，进度经 Qt 信号回主线程刷新进度条；
4. 下载中按钮变“取消”，完成后变“打开文件夹”；
5. 网络/下载异常显示红色错误横幅，不崩溃。
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QGuiApplication, QIcon
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from ..core.config import DOWNLOAD_SOURCE_HF_OFFICIAL, ConfigManager
from ..core.downloader import (
    BaseDownloader,
    DownloadCancelled,
    DownloadError,
    DownloadProgress,
    DownloadResult,
    DownloaderFactory,
    LocalModelState,
)
from ..core.hardware import HardwareInfo
from ..core.library import LocalModelManager
from ..core.recommender import (
    FIT_REMOTE,
    ROLE_MATCH,
    ROLE_RECOMMENDED,
    ROLE_REMOTE,
    ModelRecommendation,
    ModelRecommender,
    RecommendationPlan,
)
from ..core.remote_fit import RemoteRisk, assess_remote_risk, smart_query
from ..core.remote_search import (
    HF_ENDPOINT,
    HF_MIRROR_ENDPOINT,
    NETWORK_ERROR_MESSAGE,
    TECH_TAGS,
    RemoteFeed,
    RemoteFeedPage,
    RemoteSearcher,
    detect_tech_tags,
    normalise_tech_tags,
    tech_tag_labels,
)
from ..core.storage import (
    STORAGE_FALLBACK_MESSAGE,
    StorageDecision,
    StorageManager,
)
from .widgets.chat_panel import ChatPanel, LoadingSpinner
from .widgets.gguf_dialog import ask_gguf_variant
from .widgets.hardware_panel import HardwarePanel
from .widgets.lab_panel import LabPanel
from .widgets.library_panel import LibraryPanel
from .widgets.model_card import ModelCard
from .widgets.settings_panel import SettingsPanel
from .widgets.tools_panel import ToolsPanel
from .workers import (
    RemoteFileWorker,
    RemoteLoadMoreWorker,
    RemoteSearchWorker,
    ScanWorker,
)

WINDOW_TITLE = "FMzoz - 本地AI模型部署工具"
WINDOW_SIZE = (1180, 760)
MIN_WINDOW_SIZE = (980, 640)

_STYLE_PATH = Path(__file__).with_name("style.qss")
_ICON_PATH = Path(__file__).resolve().parents[2] / "assets" / "icon.ico"


class _DownloadBridge(QObject):
    """把下载线程里的进度回调转发到主线程（Qt 自动排队）。"""

    progress = Signal(object)


class MainWindow(QMainWindow):
    """应用主窗口：左侧硬件、右侧推荐、底部状态栏。"""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        auto_scan: bool = True,
        downloader: BaseDownloader | None = None,
        library_manager: LocalModelManager | None = None,
        config_manager: ConfigManager | None = None,
        chat_engine: Any | None = None,
        remote_searcher_factory: Any | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        if _ICON_PATH.is_file():
            self.setWindowIcon(QIcon(str(_ICON_PATH)))
        self.resize(*WINDOW_SIZE)
        self.setMinimumSize(*MIN_WINDOW_SIZE)
        self._fit_to_screen()

        self._hardware: HardwareInfo | None = None
        self._storage: StorageDecision | None = None
        self._plan: RecommendationPlan | None = None
        self._worker: ScanWorker | None = None
        self._error_message: str | None = None
        self._cards: list[ModelCard] = []

        self._remote_searcher_factory = remote_searcher_factory
        self._remote_worker: RemoteSearchWorker | None = None
        self._remote_file_worker: RemoteFileWorker | None = None
        self._remote_load_worker: RemoteLoadMoreWorker | None = None
        self._remote_feed: RemoteFeed | None = None
        self._remote_results: list[ModelRecommendation] = []
        self._remote_query = ""
        self._remote_tech_tags: tuple[str, ...] = ()
        self._remote_searched = False
        self._remote_smart = False
        self._remote_warning = ""
        self._remote_has_more = False
        self._remote_loading_more = False
        self._remote_load_failed = False
        self._ignore_scroll_until = 0.0
        self._remote_footer = None
        self._load_more_spinner: LoadingSpinner | None = None
        self._load_more_label = None
        self._load_more_retry = None
        self._center_loading_spinner: LoadingSpinner | None = None

        self._load_more_timer = QTimer(self)
        self._load_more_timer.setSingleShot(True)
        self._load_more_timer.setInterval(180)
        self._load_more_timer.timeout.connect(self._start_load_more)

        self._config_manager = config_manager or ConfigManager()
        self._storage_manager = StorageManager(config=self._config_manager)
        self._recommender = ModelRecommender()
        self._custom_downloader = downloader is not None
        self._downloader = downloader or DownloaderFactory.create(
            config=self._config_manager, storage=self._storage_manager
        )
        self._pending_downloader_reload = False
        self._library_manager = library_manager or LocalModelManager(
            storage=self._storage_manager, config=self._config_manager
        )
        self._download_bridge = _DownloadBridge(self)
        self._download_bridge.progress.connect(self._on_download_progress)

        self._active_handle = None
        self._active_card: ModelCard | None = None
        self._active_recommendation: ModelRecommendation | None = None
        self._active_save_dir: Path | None = None
        self._active_quant: str | None = None
        self._active_files: tuple[str, ...] = ()

        self._chat_engine = chat_engine
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(200)
        self._poll_timer.timeout.connect(self._poll_download)

        self._build_ui()
        self._apply_style()
        self._set_loading_state()
        QTimer.singleShot(0, self._maybe_show_first_run_tip)

        if auto_scan:
            QTimer.singleShot(0, self.start_scan)

    # ---------- 对外 ----------

    def _fit_to_screen(self) -> None:
        """默认 1180×760；屏幕较小时收缩，避免底部状态栏跑到屏幕外。"""
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        width = min(WINDOW_SIZE[0], max(MIN_WINDOW_SIZE[0], available.width() - 40))
        height = min(WINDOW_SIZE[1], max(MIN_WINDOW_SIZE[1], available.height() - 40))
        self.resize(width, height)

    @property
    def cards(self) -> tuple[ModelCard, ...]:
        return tuple(self._cards)

    def _maybe_show_first_run_tip(self) -> None:
        """首次启动显示一次欢迎提示；显示后立即写入配置，避免反复打扰。"""
        try:
            config = self._config_manager.load()
        except Exception:  # noqa: BLE001 - 配置损坏按首次启动处理
            config = self._config_manager.defaults()
        if config.first_run_tip_shown:
            return
        self.welcome_banner.show()
        config.first_run_tip_shown = True
        try:
            self._config_manager.save(config)
        except Exception:  # noqa: BLE001 - 保存失败不阻止使用
            pass

    def _dismiss_welcome(self, open_settings: bool = False) -> None:
        self.welcome_banner.hide()
        if open_settings:
            self.show_settings()

    def start_scan(self) -> None:
        """启动后台扫描（重复调用会被忽略）。"""
        if self._worker is not None and self._worker.isRunning():
            return
        if self._active_handle is not None and not self._active_handle.done:
            self.status_label.setText("下载进行中，完成后再刷新推荐")
            return
        if self._remote_worker is not None and self._remote_worker.isRunning():
            self.status_label.setText("全网搜索进行中，请稍后再刷新推荐")
            return
        if self._remote_file_worker is not None and self._remote_file_worker.isRunning():
            self.status_label.setText("正在解析远程仓库文件，请稍后再刷新")
            return
        if self._remote_load_worker is not None and self._remote_load_worker.isRunning():
            self.status_label.setText("正在加载更多模型，请稍后再刷新")
            return

        self._set_loading_state()
        self.refresh_spinner.start()
        self.refresh_button.setEnabled(False)
        self.refresh_button.setText("扫描中…")
        self.search_edit.setEnabled(False)
        self.search_button.setEnabled(False)
        self.search_mode.setEnabled(False)
        self._set_tech_tags_enabled(False)
        worker = ScanWorker(self, storage=self._storage_manager)
        worker.hardware_ready.connect(self._on_hardware_ready)
        worker.storage_ready.connect(self._on_storage_ready)
        worker.plan_ready.connect(self._on_plan_ready)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()

    def _is_scanning(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    # ---------- 构建 ----------

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("rootWidget")
        root.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QHBoxLayout(root)
        layout.setContentsMargins(18, 18, 18, 12)
        layout.setSpacing(16)

        self.hardware_panel = HardwarePanel(parent=root)
        layout.addWidget(self.hardware_panel, 0)
        layout.addWidget(self._build_main_area(root), 1)

        self.setCentralWidget(root)
        self._build_status_bar()

    def _build_main_area(self, parent: QWidget) -> QWidget:
        panel = QWidget(parent)
        panel.setObjectName("mainPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        nav = QHBoxLayout()
        nav.setSpacing(6)
        self.nav_recommend = QPushButton("硬件与推荐")
        self.nav_library = QPushButton("本地模型库")
        self.nav_chat = QPushButton("对话体验")
        self.nav_tools = QPushButton("工具集")
        self.nav_settings = QPushButton("设置")
        self.nav_lab = QPushButton("🧪 实验室")
        for button in (
            self.nav_recommend,
            self.nav_library,
            self.nav_chat,
            self.nav_tools,
            self.nav_settings,
            self.nav_lab,
        ):
            button.setObjectName("navButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFixedHeight(36)
            nav.addWidget(button)
        nav.addStretch(1)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        self._nav_group.addButton(self.nav_recommend)
        self._nav_group.addButton(self.nav_library)
        self._nav_group.addButton(self.nav_chat)
        self._nav_group.addButton(self.nav_tools)
        self._nav_group.addButton(self.nav_settings)
        self._nav_group.addButton(self.nav_lab)
        self.nav_recommend.setChecked(True)
        self.nav_recommend.clicked.connect(lambda: self.show_recommendations())
        self.nav_library.clicked.connect(lambda: self.show_library())
        self.nav_chat.clicked.connect(lambda: self.show_chat())
        self.nav_tools.clicked.connect(lambda: self.show_tools())
        self.nav_settings.clicked.connect(lambda: self.show_settings())
        self.nav_lab.clicked.connect(lambda: self.show_lab())
        layout.addLayout(nav)

        self._content_stack = QStackedWidget(panel)
        self._content_stack.setObjectName("contentStack")
        self._recommend_page = self._build_recommendation_page(panel)
        self.library_panel = LibraryPanel(self._library_manager, parent=panel)
        self.chat_panel = ChatPanel(
            self._library_manager,
            parent=panel,
            hardware=self._hardware,
            engine=self._chat_engine,
            config_manager=self._config_manager,
        )
        self.chat_panel.status_message.connect(self._on_chat_status)
        self.tools_panel = ToolsPanel(
            self._library_manager,
            parent=panel,
            hardware=self._hardware,
            engine_provider=self.chat_panel.get_engine,
            config_manager=self._config_manager,
        )
        self.tools_panel.status_message.connect(self._on_chat_status)
        self.library_panel.models_changed.connect(
            self.chat_panel.invalidate_models
        )
        self.library_panel.models_changed.connect(
            self.tools_panel.invalidate_models
        )
        self.library_panel.status_message.connect(self._on_chat_status)
        self.settings_panel = SettingsPanel(
            self._config_manager, parent=panel
        )
        self.settings_panel.settings_saved.connect(self._on_settings_saved)
        self.settings_panel.cloud_models_ready.connect(
            self.chat_panel.set_cloud_models
        )
        self.settings_panel.cloud_models_ready.connect(
            self.tools_panel.set_cloud_models
        )
        self.lab_panel = LabPanel(
            self._library_manager,
            parent=panel,
            config_manager=self._config_manager,
            hardware=self._hardware,
        )
        self.lab_panel.status_message.connect(self._on_chat_status)
        self.lab_panel.quantization_finished.connect(
            self._on_quantization_finished
        )
        self._content_stack.addWidget(self._recommend_page)
        self._content_stack.addWidget(self.library_panel)
        self._content_stack.addWidget(self.chat_panel)
        self._content_stack.addWidget(self.tools_panel)
        self._content_stack.addWidget(self.settings_panel)
        self._content_stack.addWidget(self.lab_panel)
        self._content_stack.setCurrentWidget(self._recommend_page)
        layout.addWidget(self._content_stack, 1)
        return panel

    def _build_recommendation_page(self, parent: QWidget) -> QWidget:
        page = QWidget(parent)
        page.setObjectName("recommendPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("模型推荐")
        title.setObjectName("mainTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.count_label = QLabel("扫描中…")
        self.count_label.setObjectName("summaryLabel")
        header.addWidget(self.count_label)

        self.refresh_spinner = LoadingSpinner(page)
        header.addWidget(self.refresh_spinner)
        self.refresh_button = QPushButton("刷新")
        self.refresh_button.setObjectName("refreshButton")
        self.refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_button.setFixedHeight(32)
        self.refresh_button.setFixedWidth(86)
        self.refresh_button.clicked.connect(self.start_scan)
        header.addWidget(self.refresh_button)
        layout.addLayout(header)

        self.integrated_banner = QLabel(
            "💡 您的电脑无独立显卡，已为您切换至极速 CPU 运行模式。"
        )
        self.integrated_banner.setObjectName("integratedBanner")
        self.integrated_banner.setWordWrap(True)
        self.integrated_banner.hide()
        layout.addWidget(self.integrated_banner)

        self.welcome_banner = QFrame(page)
        self.welcome_banner.setObjectName("welcomeBanner")
        self.welcome_banner.setAttribute(
            Qt.WidgetAttribute.WA_StyledBackground, True
        )
        welcome_layout = QHBoxLayout(self.welcome_banner)
        welcome_layout.setContentsMargins(14, 10, 10, 10)
        welcome_layout.setSpacing(10)
        welcome_text = QLabel(
            "欢迎使用 FMzoz。本工具完全本地运行。"
            "如果下载慢，请去‘设置’切换下载源。"
        )
        welcome_text.setObjectName("welcomeText")
        welcome_text.setWordWrap(True)
        welcome_layout.addWidget(welcome_text, 1)
        self.welcome_settings_button = QPushButton("去设置")
        self.welcome_settings_button.setObjectName("welcomeAction")
        self.welcome_settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.welcome_settings_button.setFixedHeight(28)
        self.welcome_settings_button.clicked.connect(
            lambda: self._dismiss_welcome(open_settings=True)
        )
        welcome_layout.addWidget(self.welcome_settings_button)
        self.welcome_close_button = QPushButton("知道了")
        self.welcome_close_button.setObjectName("welcomeClose")
        self.welcome_close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.welcome_close_button.setFixedHeight(28)
        self.welcome_close_button.clicked.connect(self._dismiss_welcome)
        welcome_layout.addWidget(self.welcome_close_button)
        self.welcome_banner.hide()
        layout.addWidget(self.welcome_banner)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("modelSearch")
        self.search_edit.setPlaceholderText(
            "搜索模型 / 场景：Qwen、Code、Llama、中文写作、推理…"
        )
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedHeight(38)
        self.search_edit.textChanged.connect(self._on_search_changed)
        self.search_edit.returnPressed.connect(self._on_search_return)
        search_row.addWidget(self.search_edit, 1)

        self.search_button = QPushButton("搜索")
        self.search_button.setObjectName("remoteSearchButton")
        self.search_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.search_button.setFixedSize(76, 38)
        self.search_button.setToolTip("点击搜索，或直接按回车")
        self.search_button.clicked.connect(self._on_search_button_clicked)
        search_row.addWidget(self.search_button)

        self.search_mode = QComboBox()
        self.search_mode.setObjectName("searchModeCombo")
        self.search_mode.addItem("本地推荐", "local")
        self.search_mode.addItem("全网搜索", "remote")
        self.search_mode.addItem("全网智能匹配", "smart")
        self.search_mode.setFixedHeight(38)
        self.search_mode.setFixedWidth(138)
        self.search_mode.setCursor(Qt.CursorShape.PointingHandCursor)
        self.search_mode.setToolTip(
            "本地推荐：内置 30 个模型；全网搜索/智能匹配：实时查询 "
            "HuggingFace 与 ModelScope，可叠加技术标签"
        )
        self.search_mode.currentIndexChanged.connect(self._on_search_mode_changed)
        search_row.addWidget(self.search_mode)

        self.remote_spinner = LoadingSpinner(page)
        search_row.addWidget(self.remote_spinner)
        layout.addLayout(search_row)

        self.tech_tag_bar = QWidget(page)
        self.tech_tag_bar.setObjectName("techTagBar")
        tag_layout = QHBoxLayout(self.tech_tag_bar)
        tag_layout.setContentsMargins(2, 0, 2, 0)
        tag_layout.setSpacing(6)

        tag_caption = QLabel("技术标签")
        tag_caption.setObjectName("techTagCaption")
        tag_layout.addWidget(tag_caption, 0, Qt.AlignmentFlag.AlignVCenter)

        self._tech_tag_buttons: dict[str, QPushButton] = {}
        for tag in TECH_TAGS:
            pill = QPushButton(tag.label)
            pill.setObjectName("techTagPill")
            pill.setCheckable(True)
            pill.setFixedHeight(26)
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.setToolTip(f"增加技术条件：{tag.label}（{tag.keywords[0]}）")
            pill.toggled.connect(self._on_tech_tag_toggled)
            self._tech_tag_buttons[tag.key] = pill
            tag_layout.addWidget(pill)

        tag_hint = QLabel("可多选，选中后会与关键词组合搜索")
        tag_hint.setObjectName("techTagHint")
        tag_layout.addWidget(tag_hint, 0, Qt.AlignmentFlag.AlignVCenter)
        tag_layout.addStretch(1)
        self.tech_tag_bar.hide()
        layout.addWidget(self.tech_tag_bar)

        self.summary_label = QLabel("正在扫描硬件与存储，请稍候…")
        self.summary_label.setObjectName("summaryLabel")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.warning_banner = QLabel("")
        self.warning_banner.setObjectName("warningBanner")
        self.warning_banner.setWordWrap(True)
        self.warning_banner.hide()
        layout.addWidget(self.warning_banner)

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        layout.addWidget(self.error_banner)

        scroll = QScrollArea(page)
        scroll.setObjectName("cardScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._recommend_scroll = scroll

        self._scroll_content = QWidget()
        self._scroll_content.setObjectName("scrollContent")
        self._cards_layout = QVBoxLayout(self._scroll_content)
        self._cards_layout.setContentsMargins(0, 2, 10, 6)
        self._cards_layout.setSpacing(12)

        scroll.setWidget(self._scroll_content)
        scroll.verticalScrollBar().valueChanged.connect(
            self._on_scroll_value_changed
        )
        layout.addWidget(scroll, 1)
        return page

    # ---------- 导航 ----------

    def show_recommendations(self) -> None:
        """切回硬件与推荐页。"""
        self.nav_recommend.setChecked(True)
        self._content_stack.setCurrentWidget(self._recommend_page)
        if self._plan is not None:
            self.status_label.setText("就绪 · 扫描完成")

    def show_library(self) -> None:
        """切到本地模型库，后台重新扫描磁盘。"""
        self.nav_library.setChecked(True)
        self._content_stack.setCurrentWidget(self.library_panel)
        self.status_label.setText("就绪 · 本地模型库")
        self.library_panel.refresh()

    def show_chat(self) -> None:
        """切到本地对话页，并刷新模型下拉框。"""
        self.nav_chat.setChecked(True)
        self._content_stack.setCurrentWidget(self.chat_panel)
        # 先落“就绪”，on_shown 若启动后台扫描会用扫描状态覆盖它。
        self.status_label.setText("就绪 · 对话体验（本地推理）")
        self.chat_panel.on_shown()

    def show_tools(self) -> None:
        """切到功能工作台，并刷新模型下拉框。"""
        self.nav_tools.setChecked(True)
        self._content_stack.setCurrentWidget(self.tools_panel)
        self.status_label.setText("就绪 · 工具集（本地模型）")
        self.tools_panel.on_shown()

    @Slot(str)
    def _on_quantization_finished(self, output_path: str) -> None:
        """真实/模拟量化完成后刷新本地模型库与模型下拉框。"""
        self.library_panel.refresh()
        self.chat_panel.refresh_models()
        self.tools_panel.refresh_models()
        self.status_label.setText(
            f"实验室：量化完成，正在刷新模型库 · {output_path}"
        )

    @Slot(str)
    def _on_chat_status(self, message: str) -> None:
        """对话页状态同步到底部状态栏；下载进行中时不抢占下载提示。"""
        if self._active_handle is None:
            self.status_label.setText(message)

    def show_settings(self) -> None:
        """切到设置页。"""
        self.nav_settings.setChecked(True)
        self._content_stack.setCurrentWidget(self.settings_panel)
        self.status_label.setText("就绪 · 设置")

    def show_lab(self) -> None:
        """切到实验室；进入后不自动扫描，由用户主动点击。"""
        self.nav_lab.setChecked(True)
        self._content_stack.setCurrentWidget(self.lab_panel)
        self.status_label.setText("就绪 · 实验室（实验性）")
        self.lab_panel.on_shown()

    @Slot(object)
    def _on_settings_saved(self, config) -> None:
        """设置保存后：热重载下载源、存储路径与模型库。"""
        self.lab_panel.set_force_real(
            bool(getattr(config, "lab_force_real", False))
        )
        self.lab_panel.set_emergency_brake(
            bool(getattr(config, "lab_emergency_brake", True))
        )
        self._replace_downloader()

        try:
            self._on_storage_ready(self._storage_manager.recommend())
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(f"设置已保存，但存储路径刷新失败：{exc}")
            return

        self.status_label.setText("设置已保存")
        self.chat_panel.reload_cloud_config()
        self.tools_panel.reload_cloud_config()
        if self._content_stack.currentWidget() is self.library_panel:
            self.library_panel.refresh()
        if self._content_stack.currentWidget() is self.chat_panel:
            self.chat_panel.refresh_models()
        else:
            self.chat_panel.invalidate_models()
        if self._content_stack.currentWidget() is self.tools_panel:
            self.tools_panel.refresh_models()
        else:
            self.tools_panel.invalidate_models()
        if self._plan is not None and self._active_handle is None:
            self._render_current_results()

    def _build_downloader(self) -> BaseDownloader:
        return DownloaderFactory.create(
            config=self._config_manager, storage=self._storage_manager
        )

    def _replace_downloader(self) -> None:
        """下载源可能跨适配器（HF ↔ ModelScope），保存设置后重建实例。"""
        if self._custom_downloader:
            reload_config = getattr(self._downloader, "reload_config", None)
            if callable(reload_config):
                reload_config()
            return
        if self._active_handle is not None:
            self._pending_downloader_reload = True
            return
        try:
            new_downloader = self._build_downloader()
        except Exception:  # noqa: BLE001 - 设置已落盘，构造失败不应崩溃
            return
        old_downloader = self._downloader
        self._downloader = new_downloader
        try:
            old_downloader.close()
        except Exception:  # noqa: BLE001
            pass

    def _apply_pending_downloader(self) -> None:
        if not self._pending_downloader_reload:
            return
        self._pending_downloader_reload = False
        self._replace_downloader()

    def _build_status_bar(self) -> None:
        bar = QStatusBar(self)
        bar.setSizeGripEnabled(False)

        self.status_label = QLabel("正在扫描硬件与存储…")
        self.status_label.setObjectName("statusLabel")

        self.path_label = QLabel("存储路径：检测中…")
        self.path_label.setObjectName("statusHint")

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(220)
        self.progress_bar.setVisible(False)

        hint = QLabel("下载进度")
        hint.setObjectName("statusHint")

        bar.addWidget(self.status_label, 1)
        bar.addPermanentWidget(self.path_label)
        bar.addPermanentWidget(self.progress_bar)
        bar.addPermanentWidget(hint)
        self.setStatusBar(bar)

    # ---------- 状态切换 ----------

    def _set_loading_state(self) -> None:
        self.hardware_panel.set_hardware(None)
        self.hardware_panel.set_storage(None)
        self.integrated_banner.hide()

        self.count_label.setText("扫描中…")
        self.summary_label.setText("正在扫描硬件与存储，请稍候…")
        self.status_label.setText("正在扫描硬件与存储…")
        self.path_label.setText("存储路径：检测中…")
        self.warning_banner.hide()
        self.error_banner.hide()
        self.progress_bar.setVisible(False)
        self.remote_spinner.stop()
        self._load_more_timer.stop()

        self._clear_cards()
        self._loading_label = QLabel("正在扫描本机硬件与存储，请稍候…")
        self._loading_label.setObjectName("loadingCards")
        self._loading_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cards_layout.addWidget(self._loading_label)
        self._cards_layout.addStretch(1)

    def _clear_cards(self) -> None:
        if self._center_loading_spinner is not None:
            self._center_loading_spinner.stop()
            self._center_loading_spinner = None
        if self._load_more_spinner is not None:
            self._load_more_spinner.stop()
            self._load_more_spinner = None
        self._remote_footer = None
        self._load_more_label = None
        self._load_more_retry = None
        self._load_more_timer.stop()
        while self._cards_layout.count():
            item = self._cards_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._cards.clear()
        self._loading_label = None

    # ---------- 后台扫描结果 ----------

    @Slot(object)
    def _on_hardware_ready(self, hardware: HardwareInfo) -> None:
        self._hardware = hardware
        self.hardware_panel.set_hardware(hardware)
        self.chat_panel.set_hardware(hardware)
        self.tools_panel.set_hardware(hardware)
        self.lab_panel.set_hardware(hardware)
        if getattr(hardware, "is_integrated_or_virtual", False):
            self.integrated_banner.show()
        else:
            self.integrated_banner.hide()
        if self._storage is not None:
            self.hardware_panel.set_storage(self._storage)

    @Slot(object)
    def _on_storage_ready(self, storage: StorageDecision) -> None:
        self._storage = storage
        self.hardware_panel.set_storage(storage)
        self.settings_panel.set_effective_path(storage.base_path)
        self.library_panel.set_root_hint(storage.base_path)
        self._update_path_label()
        self._update_banner()

    @Slot(object)
    def _on_plan_ready(self, plan: RecommendationPlan) -> None:
        self._plan = plan
        self._render_current_results()
        self.status_label.setText(
            "就绪 · 搜索完成" if self._search_query else "就绪 · 扫描完成"
        )

    def _on_search_changed(self, _text: str) -> None:
        """本地模式实时过滤；全网模式只输入不发请求，点搜索或回车才搜索。"""
        if self._is_remote_mode:
            return
        if self._plan is None or self._is_scanning():
            return
        if self._active_handle is not None and not self._active_handle.done:
            return
        self._render_current_results()

    @property
    def _is_remote_mode(self) -> bool:
        return (
            hasattr(self, "search_mode")
            and self.search_mode.currentData() in {"remote", "smart"}
        )

    @property
    def _is_smart_mode(self) -> bool:
        return (
            hasattr(self, "search_mode")
            and self.search_mode.currentData() == "smart"
        )

    # ---------- 技术标签 ----------

    def selected_tech_tags(self) -> tuple[str, ...]:
        """当前勾选的技术标签 key，按 UI 顺序返回。"""
        if not hasattr(self, "_tech_tag_buttons"):
            return ()
        return tuple(
            key
            for key, button in self._tech_tag_buttons.items()
            if button.isChecked()
        )

    def _on_tech_tag_toggled(self, _checked: bool = False) -> None:
        """只更新提示，不自动发请求；用户点搜索/重新匹配时才生效。"""
        if not self._is_remote_mode:
            return
        labels = tech_tag_labels(self.selected_tech_tags())
        action = "重新匹配" if self._is_smart_mode else "搜索"
        if labels:
            self.status_label.setText(
                "已选择技术标签：" + "、".join(labels) + f" · 点击{action}生效"
            )
        else:
            self.status_label.setText(
                "全网智能匹配 · 点击重新匹配生效"
                if self._is_smart_mode
                else "全网搜索 · 点击搜索或按回车"
            )

    def _update_tech_tag_visibility(self) -> None:
        if not hasattr(self, "tech_tag_bar"):
            return
        self.tech_tag_bar.setVisible(self._is_remote_mode)

    def _set_tech_tags_enabled(self, enabled: bool) -> None:
        if not hasattr(self, "_tech_tag_buttons"):
            return
        for button in self._tech_tag_buttons.values():
            button.setEnabled(enabled)

    def _tech_tags_text(self) -> str:
        return "、".join(tech_tag_labels(self._remote_tech_tags))

    @Slot(int)
    def _on_search_mode_changed(self, _index: int) -> None:
        self._remote_smart = self._is_smart_mode
        self._remote_warning = ""
        self._load_more_timer.stop()
        self.error_banner.hide()
        self._update_tech_tag_visibility()
        if self._is_smart_mode:
            self.search_edit.clear()
            self.search_edit.setEnabled(False)
            self.search_edit.setPlaceholderText(
                "无需输入关键词：将根据您的内存/显存自动匹配 GGUF 模型"
            )
            self.search_button.setText("重新匹配")
            self._set_tech_tags_enabled(True)
            self._render_current_results()
            self.status_label.setText("全网智能匹配 · 正在分析硬件…")
            QTimer.singleShot(0, self._start_smart_search)
        elif self._is_remote_mode:
            self.search_edit.setEnabled(True)
            self.search_button.setText("搜索")
            self.search_edit.setPlaceholderText(
                "输入关键词后点击「搜索」，或直接按回车…"
            )
            self._set_tech_tags_enabled(True)
            self._render_current_results()
            self.status_label.setText("全网搜索 · 点击搜索或按回车")
        else:
            self.search_edit.setEnabled(True)
            self.search_button.setText("搜索")
            self.search_edit.setPlaceholderText(
                "搜索模型 / 场景：Qwen、Code、Llama、中文写作、推理…"
            )
            self._set_tech_tags_enabled(False)
            self._render_current_results()
            self.status_label.setText("就绪 · 本地推荐")

    @Slot()
    def _start_smart_search(self) -> None:
        if self._is_smart_mode:
            self._start_remote_search(force=True)

    @Slot()
    def _on_search_return(self) -> None:
        if self._is_remote_mode:
            self._start_remote_search(force=True)

    @Slot()
    def _on_search_button_clicked(self) -> None:
        if self._is_remote_mode:
            self._start_remote_search(force=True)
        else:
            self._render_current_results()

    def _close_remote_feed(self) -> None:
        feed = self._remote_feed
        self._remote_feed = None
        self._remote_has_more = False
        self._remote_load_failed = False
        if feed is not None:
            try:
                feed.close()
            except Exception:  # noqa: BLE001
                pass

    @property
    def _search_query(self) -> str:
        return self.search_edit.text().strip() if hasattr(self, "search_edit") else ""

    def _make_remote_searcher(self) -> RemoteSearcher:
        if self._remote_searcher_factory is not None:
            return self._remote_searcher_factory()
        endpoint = HF_MIRROR_ENDPOINT
        try:
            # download_source 才是唯一事实来源：即使用户选了 ModelScope 下载，
            # 全网搜索的 HF 部分也应该走镜像，而不是误用官方站导致超时。
            source = self._config_manager.load().download_source
            if source == DOWNLOAD_SOURCE_HF_OFFICIAL:
                endpoint = HF_ENDPOINT
        except Exception:  # noqa: BLE001 - 配置异常时优先用可访问的镜像
            endpoint = HF_MIRROR_ENDPOINT
        return RemoteSearcher(hf_endpoint=endpoint, timeout=8.0)

    def _start_remote_search(self, *, force: bool = False) -> None:
        """点击搜索键/回车/智能模式触发后台线程。"""
        if not self._is_remote_mode:
            return
        self._load_more_timer.stop()
        if self._is_scanning():
            self.status_label.setText("正在扫描硬件，请稍后再搜索全网")
            return
        if self._remote_worker is not None and self._remote_worker.isRunning():
            return
        if self._remote_load_worker is not None and self._remote_load_worker.isRunning():
            return
        if self._remote_loading_more:
            return
        if self._remote_file_worker is not None and self._remote_file_worker.isRunning():
            return
        if self._active_handle is not None and not self._active_handle.done:
            self.status_label.setText("下载进行中，完成后再搜索全网")
            return

        smart = self._is_smart_mode
        if smart:
            if self._hardware is None:
                self.status_label.setText("正在读取硬件信息，请稍后再智能匹配")
                return
            query = smart_query(self._hardware)
        else:
            query = self._search_query
        if not query:
            self.status_label.setText("请输入要搜索的模型名称")
            self.search_edit.setFocus()
            return
        if (
            not force
            and query == self._remote_query
            and self._remote_searched
        ):
            return

        self._remote_smart = smart
        tech_tags = self.selected_tech_tags()
        self._remote_tech_tags = tech_tags
        self._close_remote_feed()
        self._remote_feed = RemoteFeed(
            self._make_remote_searcher(),
            query,
            initial_size=30 if smart else 20,
            load_size=5,
            tech_tags=tech_tags,
        )
        self._remote_query = query
        self._remote_results = []
        self._remote_searched = False
        self._remote_warning = ""
        self._remote_has_more = False
        self._remote_loading_more = False
        self._remote_load_failed = False
        self.error_banner.hide()
        self.remote_spinner.start()
        self.search_edit.setEnabled(False)
        self.search_button.setEnabled(False)
        self.search_mode.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self._set_tech_tags_enabled(False)
        self._show_remote_loading(query)

        worker = RemoteSearchWorker(self, feed=self._remote_feed)
        worker.results_ready.connect(self._on_remote_results)
        worker.partial.connect(self._on_remote_partial)
        worker.failed.connect(self._on_remote_failed)
        self._remote_worker = worker
        worker.start()

    def _show_remote_loading(self, query: str) -> None:
        self._clear_cards()
        panel = QWidget(self._scroll_content)
        panel.setObjectName("remoteLoadingPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 52, 0, 52)
        layout.setSpacing(12)

        spinner = LoadingSpinner(panel)
        spinner.setFixedSize(38, 38)
        self._center_loading_spinner = spinner
        layout.addWidget(spinner, 0, Qt.AlignmentFlag.AlignHCenter)

        title = QLabel(
            "正在按硬件配置智能匹配..." if self._remote_smart
            else "正在连接全球模型库..."
        )
        title.setObjectName("remoteLoadingTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setWordWrap(True)
        layout.addWidget(title)

        hint = QLabel(
            "根据内存/显存自动选择小模型 · HuggingFace · ModelScope"
            if self._remote_smart
            else "HuggingFace · ModelScope · 实时检索"
        )
        hint.setObjectName("remoteLoadingHint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)
        layout.addStretch(1)

        tag_text = self._tech_tags_text()
        self._cards_layout.addWidget(panel)
        self._cards_layout.addStretch(1)
        spinner.start()
        self.count_label.setText("智能匹配中…" if self._remote_smart else "正在连接…")
        tag_suffix = f" · 技术标签「{tag_text}」" if tag_text else ""
        self.summary_label.setText(
            f"正在按硬件配置匹配 GGUF 模型（关键词「{query}」{tag_suffix}）"
            if self._remote_smart
            else f"正在连接全球模型库 · 关键词「{query}」{tag_suffix}"
        )
        self.status_label.setText(
            "正在按硬件配置智能匹配..." if self._remote_smart
            else "正在连接全球模型库..."
        )

    def _render_remote_prompt(self) -> None:
        self._clear_cards()
        label = QLabel(
            "输入模型名或作者后按回车，搜索全网新模型\n"
            "例如：Qwen3、DeepSeek、Llama、Gemma、Mistral\n"
            "也可以先点选上方的技术标签（蒸馏 / 量化 / LoRA 等）再搜索"
        )
        label.setObjectName("remotePrompt")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        self._cards_layout.addWidget(label)
        self._cards_layout.addStretch(1)
        self.count_label.setText("全网搜索")
        self.summary_label.setText(
            "全网搜索会实时查询 HuggingFace 与 ModelScope；按回车开始"
        )

    def _render_remote_empty(self, query: str, message: str | None = None) -> None:
        self._clear_cards()
        if self._remote_smart and message is None:
            message = (
                "没有找到适合当前硬件的 GGUF 模型\n"
                "可以稍后重试，或在“全网搜索”里手动搜索"
            )
        label = QLabel(
            message
            or f"没有找到与「{query}」匹配的 GGUF 模型\n试试更短的关键词，或换一个模型名"
        )
        label.setObjectName("searchEmpty")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setWordWrap(True)
        self._cards_layout.addWidget(label)
        self._cards_layout.addStretch(1)
        self.count_label.setText(
            "0 个智能匹配结果" if self._remote_smart else "0 个全网结果"
        )
        self.summary_label.setText(message or f"全网没有找到与「{query}」匹配的模型")
        self.status_label.setText(
            "就绪 · 没有智能匹配结果"
            if self._remote_smart
            else "就绪 · 全网没有匹配结果"
        )

    @Slot(str, object)
    def _on_remote_results(self, query: str, items: object) -> None:
        self._finish_remote_worker()
        if isinstance(items, RemoteFeedPage):
            page = items
        else:
            raw_list = [item for item in (items or []) if isinstance(item, dict)]
            page = RemoteFeedPage(
                items=tuple(raw_list),
                has_more=False,
                errors=(),
                total=len(raw_list),
            )
        raw = list(page.items)
        self._remote_query = query
        self._remote_searched = True
        self._remote_has_more = page.has_more
        if page.errors:
            self._remote_warning = "；".join(page.errors)
        if not raw:
            self._remote_results = []
            if not page.has_more:
                self._close_remote_feed()
            self._render_remote_empty(query)
            return

        hf_count = sum(1 for item in raw if item.get("source") == "huggingface")
        ms_count = sum(1 for item in raw if item.get("source") == "modelscope")
        self._remote_results = [
            self._remote_to_recommendation(item) for item in raw
        ]
        self._render_items(self._remote_results)
        self._add_remote_footer()
        self._ignore_scroll_until = time.monotonic() + 0.6
        count_text = "智能匹配结果" if self._remote_smart else "全网结果"
        self.count_label.setText(
            f"已加载 {len(self._remote_results)} 个{count_text}"
        )
        detail = " · ".join(
            part
            for part in (
                f"HuggingFace {hf_count}" if hf_count else "",
                f"ModelScope {ms_count}" if ms_count else "",
            )
            if part
        )
        tag_text = self._tech_tags_text()
        tag_suffix = f" · 技术标签「{tag_text}」" if tag_text else ""
        if self._remote_smart:
            hardware_text = "当前硬件"
            if self._hardware is not None:
                hardware_text = (
                    f"显存 {self._hardware.vram_total_gb:.1f} GB / "
                    f"内存 {self._hardware.ram_total_gb:.1f} GB"
                )
            summary = (
                f"智能匹配「{query}」 · {hardware_text} · {detail} · "
                f"推荐项按硬件筛选{tag_suffix} · 点击下载前会再次检查资源"
            )
        else:
            summary = (
                f"搜索「{query}」 · {detail} · 按下载量排序{tag_suffix} · "
                "点击下载会自动解析仓库中的 GGUF 文件"
            )
        if self._remote_has_more:
            summary += " · 滚动到底部继续加载"
        if self._remote_warning:
            summary += f"（{self._remote_warning}）"
        self.summary_label.setText(summary)
        self.status_label.setText(
            f"就绪 · 智能匹配 {len(self._remote_results)} 个模型"
            if self._remote_smart
            else f"就绪 · 已加载 {len(self._remote_results)} 个模型"
        )

    @Slot(str)
    def _on_remote_partial(self, message: str) -> None:
        self._remote_warning = message

    @Slot(str)
    def _on_remote_failed(self, _message: str) -> None:
        self._finish_remote_worker()
        self._remote_searched = True
        self._remote_results = []
        self._remote_has_more = False
        self._close_remote_feed()
        self._render_remote_empty(
            self._remote_query,
            f"{NETWORK_ERROR_MESSAGE}\n请检查网络连接、代理或镜像源后按回车重试",
        )
        self.error_banner.setText(
            f"⚠️ {NETWORK_ERROR_MESSAGE}。请检查网络连接、代理或镜像源后按回车重试。"
        )
        self.error_banner.show()
        self.count_label.setText("全网搜索失败")
        self.status_label.setText(NETWORK_ERROR_MESSAGE)

    def _finish_remote_worker(self) -> None:
        self.remote_spinner.stop()
        if self._center_loading_spinner is not None:
            self._center_loading_spinner.stop()
            self._center_loading_spinner = None
        if self._remote_worker is not None:
            self._remote_worker.deleteLater()
            self._remote_worker = None
        self._restore_search_controls()

    # ---------- 滚动加载更多 ----------

    def _add_remote_footer(self) -> None:
        if self._remote_footer is not None:
            return
        footer = QFrame(self._scroll_content)
        footer.setObjectName("remoteLoadFooter")
        footer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)
        layout.addStretch(1)

        spinner = LoadingSpinner(footer)
        spinner.setFixedSize(20, 20)
        layout.addWidget(spinner)
        label = QLabel("正在加载更多...")
        label.setObjectName("remoteLoadMoreText")
        layout.addWidget(label)

        retry = QPushButton("加载失败，点击重试")
        retry.setObjectName("loadMoreRetry")
        retry.setCursor(Qt.CursorShape.PointingHandCursor)
        retry.clicked.connect(self._retry_load_more)
        retry.hide()
        layout.addWidget(retry)
        layout.addStretch(1)

        insert_at = self._cards_layout.count()
        if (
            insert_at
            and self._cards_layout.itemAt(insert_at - 1).spacerItem() is not None
        ):
            insert_at -= 1
        self._cards_layout.insertWidget(insert_at, footer)
        footer.hide()
        self._remote_footer = footer
        self._load_more_spinner = spinner
        self._load_more_label = label
        self._load_more_retry = retry

    def _set_load_footer_loading(self) -> None:
        self._add_remote_footer()
        if self._remote_footer is None:
            return
        self._remote_footer.show()
        self._load_more_spinner.start()
        self._load_more_label.setText("正在加载更多...")
        self._load_more_label.show()
        self._load_more_retry.hide()
        QTimer.singleShot(
            0,
            lambda: self._recommend_scroll.ensureWidgetVisible(
                self._remote_footer, 0, 24
            ),
        )

    def _set_load_footer_retry(self) -> None:
        self._add_remote_footer()
        if self._remote_footer is None:
            return
        self._remote_footer.show()
        self._load_more_spinner.stop()
        self._load_more_label.hide()
        self._load_more_retry.show()
        self._load_more_retry.setEnabled(True)

    def _hide_load_footer(self) -> None:
        if self._remote_footer is None:
            return
        self._load_more_spinner.stop()
        self._remote_footer.hide()

    @Slot(int)
    def _on_scroll_value_changed(self, value: int) -> None:
        if not self._is_remote_mode or not self._remote_has_more:
            return
        if time.monotonic() < self._ignore_scroll_until:
            return
        if self._remote_loading_more or self._remote_load_failed:
            return
        if self._remote_load_worker is not None:
            return
        bar = self._recommend_scroll.verticalScrollBar()
        if bar.maximum() <= 0:
            return
        if value >= bar.maximum() - 6:
            self._load_more_timer.start(180)
        else:
            self._load_more_timer.stop()

    def _start_load_more(self) -> None:
        if not self._is_remote_mode:
            return
        if self._remote_feed is None or not self._remote_has_more:
            return
        if self._remote_loading_more or self._remote_load_failed:
            return
        if self._remote_load_worker is not None:
            return
        self._load_more_timer.stop()
        self._remote_loading_more = True
        self._remote_load_failed = False
        self.search_edit.setEnabled(False)
        self.search_button.setEnabled(False)
        self.search_mode.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self._set_tech_tags_enabled(False)
        self._set_load_footer_loading()
        self.status_label.setText("正在加载更多模型...")

        worker = RemoteLoadMoreWorker(self, feed=self._remote_feed)
        worker.page_ready.connect(self._on_load_more_ready)
        worker.failed.connect(self._on_load_more_failed)
        self._remote_load_worker = worker
        worker.start()

    @Slot(object)
    def _on_load_more_ready(self, page: object) -> None:
        self._finish_load_worker()
        if not isinstance(page, RemoteFeedPage):
            return
        new_items = [
            self._remote_to_recommendation(item)
            for item in page.items
            if isinstance(item, dict)
        ]
        self._remote_results.extend(new_items)
        self._append_remote_items(new_items)
        self._remote_has_more = page.has_more
        self._remote_load_failed = False
        self._ignore_scroll_until = time.monotonic() + 0.6
        self._hide_load_footer()
        count_text = "智能匹配结果" if self._remote_smart else "全网结果"
        self.count_label.setText(
            f"已加载 {len(self._remote_results)} 个{count_text}"
        )
        tag_text = self._tech_tags_text()
        tag_suffix = f" · 技术标签「{tag_text}」" if tag_text else ""
        if self._remote_smart:
            self.summary_label.setText(
                f"智能匹配「{self._remote_query}」{tag_suffix} · 已加载 "
                f"{len(self._remote_results)} 个 · 按下载量排序"
                + (" · 滚动到底部继续加载" if page.has_more else " · 已经到底了")
            )
        else:
            self.summary_label.setText(
                f"搜索「{self._remote_query}」{tag_suffix} · 已加载 "
                f"{len(self._remote_results)} 个 · 按下载量排序"
                + (" · 滚动到底部继续加载" if page.has_more else " · 已经到底了")
            )
        if page.errors:
            self.status_label.setText(
                f"已加载 {len(self._remote_results)} 个（部分来源暂不可用）"
            )
        else:
            self.status_label.setText(
                f"就绪 · 已加载 {len(self._remote_results)} 个模型"
            )

    @Slot(str)
    def _on_load_more_failed(self, _message: str) -> None:
        self._finish_load_worker()
        self._remote_load_failed = True
        self._set_load_footer_retry()
        self.status_label.setText("加载更多失败，点击底部重试")

    def _retry_load_more(self) -> None:
        if not self._is_remote_mode:
            return
        self._remote_load_failed = False
        self._start_load_more()

    def _finish_load_worker(self) -> None:
        if self._load_more_spinner is not None:
            self._load_more_spinner.stop()
        if self._remote_load_worker is not None:
            self._remote_load_worker.deleteLater()
            self._remote_load_worker = None
        self._remote_loading_more = False
        self._restore_search_controls()

    def _append_remote_items(
        self, recommendations: list[ModelRecommendation]
    ) -> None:
        if not recommendations:
            return
        for recommendation in recommendations:
            card = ModelCard(recommendation, self._scroll_content)
            card.download_requested.connect(self._on_download_requested)
            card.cancel_requested.connect(self._on_cancel_requested)
            card.open_requested.connect(self._open_folder)
            if self._remote_footer is not None:
                index = self._cards_layout.indexOf(self._remote_footer)
            else:
                index = max(0, self._cards_layout.count() - 1)
            self._cards_layout.insertWidget(index, card)
            self._cards.append(card)

    def _restore_search_controls(self) -> None:
        if self._is_scanning():
            return
        if self._active_handle is not None and not self._active_handle.done:
            return
        if self._remote_worker is not None and self._remote_worker.isRunning():
            return
        if self._remote_load_worker is not None and self._remote_load_worker.isRunning():
            return
        if self._remote_loading_more:
            return
        if self._remote_file_worker is not None and self._remote_file_worker.isRunning():
            return
        self.search_edit.setEnabled(not self._is_smart_mode)
        self.search_button.setEnabled(True)
        self.search_button.setText("重新匹配" if self._is_smart_mode else "搜索")
        self.search_mode.setEnabled(True)
        self.refresh_button.setEnabled(True)
        self._set_tech_tags_enabled(self._is_remote_mode)

    def _remote_to_recommendation(self, item: dict[str, object]) -> ModelRecommendation:
        repo_id = str(item.get("repo_id") or "")
        source = str(item.get("source") or "huggingface")
        source_label = str(
            item.get("source_label")
            or ("ModelScope" if source == "modelscope" else "HuggingFace")
        )
        tags = tuple(str(tag) for tag in (item.get("tags") or []) if str(tag).strip())
        raw_tech_tags = item.get("tech_tags")
        if raw_tech_tags is None:
            tech_tags = detect_tech_tags(repo_id, tags)
        else:
            tech_tags = normalise_tech_tags(raw_tech_tags)
        use_cases: list[str] = []
        for tag in tags:
            lowered = tag.lower()
            if lowered.startswith(
                ("license:", "base_model:", "dataset:", "language:", "library:")
            ):
                continue
            cleaned = tag.replace("custom_tag:", "").replace("task:", "")
            if cleaned and cleaned not in use_cases:
                use_cases.append(cleaned)
            if len(use_cases) >= 5:
                break
        risk = assess_remote_risk(
            repo_id,
            self._hardware,
            tags=tags,
        )
        if self._remote_smart:
            role = ROLE_RECOMMENDED if risk.recommended else ROLE_MATCH
            if risk.params_b > 0:
                notes = (
                    f"智能匹配：{risk.quant} · 预计需要 "
                    f"{risk.ram_need_gb:.1f} GB 内存 / "
                    f"{risk.vram_need_gb:.1f} GB 显存；下载前会再次检查资源"
                )
            else:
                notes = "智能匹配：远程仓库，下载时自动解析 GGUF 文件"
        else:
            role = ROLE_REMOTE
            notes = f"来自 {source_label} 的远程仓库；下载时自动解析 GGUF 文件"
        return ModelRecommendation(
            model_name=repo_id.rsplit("/", 1)[-1] or repo_id,
            repo_id=repo_id,
            quant=risk.quant,
            size_gb=risk.size_gb,
            est_vram_gb=risk.vram_need_gb,
            est_ram_gb=risk.ram_need_gb,
            use_cases=tuple(use_cases) or ("GGUF 量化模型",),
            notes=notes,
            fit=FIT_REMOTE,
            role=role,
            est_tok_s=(0, 0),
            model_license="以仓库页面为准",
            params_b=risk.params_b,
            modelscope_repo_id=repo_id if source == "modelscope" else "",
            source=source,
            source_label=source_label,
            downloads=int(item.get("downloads") or 0),
            last_modified=str(item.get("last_modified") or ""),
            tags=tags,
            tech_tags=tech_tags,
        )

    def _render_current_results(self) -> None:
        if self._is_remote_mode:
            if self._remote_query and self._remote_searched:
                if self._remote_results:
                    self._render_items(self._remote_results)
                    self._add_remote_footer()
                    count_text = (
                        "智能匹配结果" if self._remote_smart else "全网结果"
                    )
                    self.count_label.setText(
                        f"已加载 {len(self._remote_results)} 个{count_text}"
                    )
                    self.status_label.setText(
                        f"就绪 · 智能匹配 {len(self._remote_results)} 个模型"
                        if self._remote_smart
                        else f"就绪 · 已加载 {len(self._remote_results)} 个模型"
                    )
                else:
                    self._render_remote_empty(self._remote_query)
                return
            self._render_remote_prompt()
            return

        if self._plan is None:
            return
        query = self._search_query
        if not query:
            self._render_plan(self._plan)
            self.count_label.setText(f"{len(self._plan.items)} 个推荐")
            self.summary_label.setText(self._summary_text(self._plan))
            return

        results = self._recommender.search(query, self._hardware)
        self._render_search_results(query, results)
        self.count_label.setText(f"{len(results)} 个搜索结果")
        if results:
            self.summary_label.setText(
                f"搜索「{query}」 · 共 {len(results)} 个匹配 · "
                "已按本机适配度排序（越靠前越适合当前硬件）"
            )
        else:
            self.summary_label.setText(
                f"没有找到与「{query}」匹配的模型，试试 Qwen、Code、Llama 或「推理」。"
            )

    def _render_search_results(
        self,
        query: str,
        results: list[ModelRecommendation],
    ) -> None:
        self._clear_cards()
        if not results:
            empty = QLabel(
                f"没有找到「{query}」相关的模型\n"
                "可以搜索 Qwen、Code、Llama、Gemma、推理、中文写作 等关键字"
            )
            empty.setObjectName("searchEmpty")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            self._cards_layout.addWidget(empty)
            self._cards_layout.addStretch(1)
            self.status_label.setText("就绪 · 没有匹配的搜索结果")
            return
        self._render_items(results)
        self.status_label.setText(f"就绪 · 找到 {len(results)} 个搜索结果")

    @Slot(str)
    def _on_scan_failed(self, message: str) -> None:
        self._error_message = message
        self.status_label.setText("就绪 · 部分信息缺失（已降级）")
        self._update_banner()

    @Slot()
    def _on_worker_finished(self) -> None:
        self.refresh_spinner.stop()
        self.refresh_button.setEnabled(True)
        self.refresh_button.setText("刷新")
        if self._active_handle is None:
            self.search_edit.setEnabled(not self._is_smart_mode)
            self.search_button.setEnabled(True)
            self.search_button.setText("重新匹配" if self._is_smart_mode else "搜索")
            self.search_mode.setEnabled(True)
            self._set_tech_tags_enabled(self._is_remote_mode)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._is_smart_mode and not self._remote_searched:
            QTimer.singleShot(0, self._start_smart_search)

    # ---------- 渲染 ----------

    def _render_plan(self, plan: RecommendationPlan) -> None:
        self._render_items(plan.items)

    def _render_items(self, items) -> None:
        self._clear_cards()
        for recommendation in items:
            card = ModelCard(recommendation, self._scroll_content)
            card.download_requested.connect(self._on_download_requested)
            card.cancel_requested.connect(self._on_cancel_requested)
            card.open_requested.connect(self._open_folder)
            self._cards_layout.addWidget(card)
            self._cards.append(card)
            if not recommendation.is_remote:
                self._apply_local_state(card, recommendation)
        self._cards_layout.addStretch(1)

    def _summary_text(self, plan: RecommendationPlan) -> str:
        primary = plan.primary
        if self._hardware is None:
            return f"主推 {primary.model_name} {primary.quant} · {primary.fit_label}"
        gpu = self._hardware.gpu_name or "未知显卡"
        return (
            f"{gpu} · 显存 {self._hardware.vram_total_gb:.2f} GB"
            f" / 内存 {self._hardware.ram_total_gb:.2f} GB → "
            f"主推 {primary.model_name} {primary.quant} · {primary.fit_label}"
        )

    def _update_path_label(self) -> None:
        if self._storage is None:
            self.path_label.setText("存储路径：检测中…")
            return
        state = "待确认" if self._storage.needs_confirmation else (
            "已回退" if self._storage.needs_warning else "就绪"
        )
        self.path_label.setText(f"存储路径：{self._storage.base_path}（{state}）")

    def _update_banner(self) -> None:
        messages: list[str] = []
        if self._error_message:
            messages.append(f"⚠️ {self._error_message}，已按 CPU 运行兜底")
        if self._storage is not None and self._storage.needs_warning:
            messages.append(f"⚠️ {STORAGE_FALLBACK_MESSAGE}")
        if messages:
            self.warning_banner.setText("\n".join(messages))
            self.warning_banner.show()
        else:
            self.warning_banner.hide()

    # ---------- 本地下载状态 ----------

    def _inspect_local(
        self,
        recommendation: ModelRecommendation,
        save_dir: Path | None = None,
        *,
        quant: str | None = None,
        files: list[str] | tuple[str, ...] | None = None,
    ) -> LocalModelState | None:
        """读取保存目录状态；下载器不支持或磁盘异常时返回 None。"""
        inspector = getattr(self._downloader, "inspect_local", None)
        if inspector is None:
            return None
        try:
            return inspector(
                recommendation.repo_id,
                quant or recommendation.quant,
                save_dir=save_dir,
                model_name=recommendation.model_name,
                file_names=list(files) if files else None,
            )
        except Exception:  # noqa: BLE001 - 磁盘检查失败不应阻塞下载
            return None

    def _apply_local_state(
        self,
        card: ModelCard,
        recommendation: ModelRecommendation,
        save_dir: Path | None = None,
    ) -> None:
        """按磁盘现状初始化卡片：已完成 → 打开文件夹；有残留 → 继续下载。"""
        state = self._inspect_local(recommendation, save_dir)
        if state is None:
            return
        if state.is_complete:
            card.set_completed(state.save_dir, state.primary_file)
        elif state.is_partial:
            card.set_resumable(state.partial_bytes)

    def _refresh_card_state(
        self,
        recommendation: ModelRecommendation,
        save_dir: Path | None = None,
        *,
        quant: str | None = None,
        files: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        """取消 / 失败后把卡片同步成磁盘上的真实状态。"""
        card = self._card_for(recommendation)
        if card is None:
            return
        state = self._inspect_local(recommendation, save_dir, quant=quant, files=files)
        if state is None:
            card.reset_state()
        elif state.is_complete:
            card.set_completed(state.save_dir, state.primary_file)
        elif state.is_partial:
            card.set_resumable(state.partial_bytes)
        else:
            card.reset_state()

    def _ask_resume(self, state: LocalModelState) -> bool:
        """发现未完成文件时明确提示：将断点续传。"""
        dialog = QMessageBox(self)
        dialog.setWindowTitle("继续未完成的下载")
        dialog.setIcon(QMessageBox.Icon.Question)
        size = (
            f"已下载 {state.partial_mb:.1f} MB。"
            if state.partial_bytes > 0
            else ""
        )
        dialog.setText(
            "检测到未下载完成的文件，将为您继续断点续传。\n\n"
            f"{size}保存位置：\n{state.save_dir}\n\n是否继续？"
        )
        resume = dialog.addButton("继续下载", QMessageBox.ButtonRole.AcceptRole)
        dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(resume)
        dialog.exec()
        return dialog.clickedButton() is resume

    # ---------- 下载流程 ----------

    def _ask_storage_target(self, default_dir: Path) -> Path | None:
        """确认保存目录：同意 / 自定义路径 / 取消。"""
        if self._storage is None:
            return None

        dialog = QMessageBox(self)
        dialog.setWindowTitle("确认模型保存位置")
        dialog.setIcon(QMessageBox.Icon.Question)
        if self._storage.use_non_system_drive:
            drive = (self._storage.recommended_drive or "D:").rstrip(":") + " 盘"
            text = (
                f"检测到 {drive} 空间充足，将保存到：\n{default_dir}\n\n是否继续？"
            )
        else:
            text = (
                f"{STORAGE_FALLBACK_MESSAGE}\n\n"
                f"保存位置：\n{default_dir}\n\n是否继续？"
            )
        dialog.setText(text)
        agree = dialog.addButton("同意", QMessageBox.ButtonRole.AcceptRole)
        custom = dialog.addButton("自定义路径…", QMessageBox.ButtonRole.ActionRole)
        dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(agree)
        dialog.exec()

        clicked = dialog.clickedButton()
        if clicked is agree:
            return default_dir
        if clicked is custom:
            chosen = QFileDialog.getExistingDirectory(
                self, "选择模型保存目录", str(default_dir.parent)
            )
            if not chosen:
                return None
            return Path(chosen) / default_dir.name
        return None

    def _ask_license(self, recommendation: ModelRecommendation) -> bool:
        """模型许可确认（requires_agreement=True 时）。"""
        dialog = QMessageBox(self)
        dialog.setWindowTitle("模型许可确认")
        dialog.setIcon(QMessageBox.Icon.Warning)
        license_name = recommendation.model_license or "未标注（请自行确认）"
        dialog.setText(
            f"即将下载：{recommendation.model_name} ({recommendation.quant})\n\n"
            f"模型许可：{license_name}\n\n"
            "下载、使用和分发该模型需遵守其许可证条款。\n"
            "请确认你已阅读并同意该许可协议。"
        )
        if recommendation.est_ram_gb > 0:
            dialog.setInformativeText(
                f"⚠️ 当您的可用内存低于 "
                f"{recommendation.est_ram_gb + 2.0:.1f} GB 时，"
                "模型可能无法加载或极度卡顿。"
            )
        agree = dialog.addButton("我已阅读并同意", QMessageBox.ButtonRole.AcceptRole)
        dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(agree)
        dialog.exec()
        return dialog.clickedButton() is agree

    def _on_download_requested(self, recommendation: ModelRecommendation) -> None:
        if recommendation.is_remote:
            self._begin_remote_download(recommendation)
            return
        self._request_download(recommendation)

    def _begin_remote_download(self, recommendation: ModelRecommendation) -> None:
        """远程卡片：先做硬件红线检查，再读文件树确认具体 GGUF。"""
        if self._active_handle is not None and not self._active_handle.done:
            self.status_label.setText("已有下载任务进行中，请先等待或取消")
            return
        if self._remote_file_worker is not None and self._remote_file_worker.isRunning():
            self.status_label.setText("正在解析仓库文件，请稍候")
            return
        if self._storage is None:
            self.status_label.setText("正在扫描硬件与存储，请稍候再下载")
            return

        risk = assess_remote_risk(
            recommendation.repo_id,
            self._hardware,
            tags=recommendation.tags,
            quant=recommendation.quant,
        )
        if risk.needs_warning and not self._ask_remote_download_risk(
            recommendation, risk
        ):
            self.status_label.setText("已取消下载")
            return

        self.error_banner.hide()
        card = self._card_for(recommendation)
        if card is not None:
            card.set_resolving()
        self.search_edit.setEnabled(False)
        self.search_button.setEnabled(False)
        self.search_mode.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.remote_spinner.start()
        self.status_label.setText(
            f"正在解析 {recommendation.repo_id} 的 GGUF 文件…"
        )

        worker = RemoteFileWorker(
            self,
            recommendation=recommendation,
            searcher=self._make_remote_searcher(),
        )
        worker.resolved.connect(self._on_remote_files_ready)
        worker.failed.connect(self._on_remote_files_failed)
        self._remote_file_worker = worker
        worker.start()

    def _ask_remote_download_risk(
        self,
        recommendation: ModelRecommendation,
        risk: RemoteRisk,
    ) -> bool:
        """下载前红线确认：默认按钮是取消，避免误点。"""
        if not isinstance(risk, RemoteRisk):
            return True
        dialog = QMessageBox(self)
        dialog.setWindowTitle("下载前配置警告")
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setText(risk.warning_text)
        dialog.setInformativeText(
            f"模型：{recommendation.model_name}\n\n{risk.buffer_warning}"
        )
        continue_button = dialog.addButton(
            "继续下载", QMessageBox.ButtonRole.AcceptRole
        )
        cancel_button = dialog.addButton(
            "取消", QMessageBox.ButtonRole.RejectRole
        )
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        return dialog.clickedButton() is continue_button

    @Slot(object, object)
    def _on_remote_files_ready(
        self,
        recommendation: ModelRecommendation,
        variants: object,
    ) -> None:
        self._finish_remote_file_worker()
        card = self._card_for(recommendation)
        if card is not None:
            card.reset_state()
        items = [item for item in (variants or []) if isinstance(item, dict)]
        if not items:
            self._show_remote_file_error("该仓库没有可下载的 GGUF 文件")
            return

        selected = items[0]
        if len(items) > 1:
            selected = self._ask_remote_variant(recommendation, items)
            if selected is None:
                self.status_label.setText("已取消下载")
                self._restore_search_controls()
                return

        files = [str(name) for name in selected.get("files") or [] if str(name)]
        if not files:
            self._show_remote_file_error("仓库文件树解析失败，请换一个模型")
            return
        quant = str(selected.get("quant") or "GGUF")
        self.status_label.setText(
            f"已选择 {quant} · {len(files)} 个文件，准备下载…"
        )
        self._request_download(recommendation, files=files, quant=quant)

    @Slot(str)
    def _on_remote_files_failed(self, message: str) -> None:
        self._finish_remote_file_worker()
        for card in self._cards:
            if card.mode == "resolving":
                card.reset_state()
        self._show_remote_file_error(message)

    def _finish_remote_file_worker(self) -> None:
        self.remote_spinner.stop()
        if self._remote_file_worker is not None:
            self._remote_file_worker.deleteLater()
            self._remote_file_worker = None
        self._restore_search_controls()

    def _ask_remote_variant(
        self,
        recommendation: ModelRecommendation,
        variants: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        return ask_gguf_variant(self, recommendation.repo_id, variants)

    def _show_remote_file_error(self, message: str) -> None:
        self._restore_search_controls()
        if NETWORK_ERROR_MESSAGE in message or "连接" in message or "超时" in message:
            text = (
                f"⚠️ {NETWORK_ERROR_MESSAGE}。请检查网络连接、代理或镜像源后重试。"
            )
            status = NETWORK_ERROR_MESSAGE
        else:
            text = f"⚠️ {message}。请换一个仓库，或稍后重试。"
            status = message
        self.error_banner.setText(text)
        self.error_banner.show()
        self.status_label.setText(status)

    def _request_download(
        self,
        recommendation: ModelRecommendation,
        *,
        files: list[str] | None = None,
        quant: str | None = None,
    ) -> None:
        if self._active_handle is not None and not self._active_handle.done:
            self.status_label.setText("已有下载任务进行中，请先等待或取消")
            return
        if self._storage is None:
            self.status_label.setText("正在扫描硬件与存储，请稍候再下载")
            return

        effective_quant = quant or recommendation.quant
        self.error_banner.hide()
        default_dir = self._downloader.default_save_dir(
            recommendation.repo_id,
            effective_quant,
            recommendation.model_name,
            base_dir=self._storage.base_path,
        )

        # 已经下载完的模型：不必再问保存目录，直接亮出“打开文件夹”。
        state = self._inspect_local(
            recommendation, default_dir, quant=effective_quant, files=files
        )
        if state is not None and state.is_complete:
            self._open_completed(recommendation, state)
            return

        save_dir = default_dir
        if self._storage.needs_confirmation or self._storage.needs_warning:
            chosen = self._ask_storage_target(default_dir)
            if chosen is None:
                self.status_label.setText("已取消下载")
                return
            save_dir = chosen
            if save_dir != default_dir:
                state = self._inspect_local(
                    recommendation, save_dir, quant=effective_quant, files=files
                )

        if state is not None and state.is_complete:
            self._open_completed(recommendation, state)
            return

        resuming = state is not None and state.is_partial
        if resuming and not self._ask_resume(state):
            self.status_label.setText("已取消下载")
            return

        if recommendation.requires_agreement:
            if not self._ask_license(recommendation):
                self.status_label.setText("未同意模型许可，已取消下载")
                return

        self._start_download(
            recommendation,
            save_dir,
            resuming=resuming,
            quant=effective_quant,
            files=files,
        )

    def _open_completed(
        self, recommendation: ModelRecommendation, state: LocalModelState
    ) -> None:
        """已完成：卡片切到“打开文件夹”，并直接定位到模型文件。"""
        card = self._card_for(recommendation)
        if card is not None:
            card.set_completed(state.save_dir, state.primary_file)
        self.status_label.setText(f"模型已下载完成：{state.save_dir}")
        self._open_folder(str(state.primary_file or state.save_dir))

    def _start_download(
        self,
        recommendation: ModelRecommendation,
        save_dir: Path,
        *,
        resuming: bool = False,
        quant: str | None = None,
        files: list[str] | None = None,
    ) -> None:
        card = self._card_for(recommendation)
        effective_quant = quant or recommendation.quant
        self._active_card = card
        self._active_recommendation = recommendation
        self._active_save_dir = Path(save_dir)
        self._active_quant = effective_quant
        self._active_files = tuple(files or ())

        for other in self._cards:
            if other is not card:
                other.set_locked(True)
        if card is not None:
            card.set_downloading()
            QTimer.singleShot(
                0, lambda: self._recommend_scroll.ensureWidgetVisible(card, 0, 30)
            )
        self.search_edit.setEnabled(False)
        self.search_button.setEnabled(False)
        self.search_mode.setEnabled(False)
        self.refresh_button.setEnabled(False)

        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        verb = "继续下载" if resuming else "开始下载"
        self.status_label.setText(
            f"{verb} {recommendation.model_name} ({effective_quant})…"
        )

        kwargs: dict[str, Any] = {
            "save_dir": str(save_dir),
            "model_name": recommendation.model_name,
            "requires_agreement": recommendation.requires_agreement,
            "license_accepted": True,
            "model_license": recommendation.model_license,
            "modelscope_repo_id": recommendation.modelscope_repo_id,
            "on_progress": self._download_bridge.progress.emit,
        }
        if files:
            kwargs["file_names"] = list(files)
        try:
            handle = self._downloader.download_async(
                recommendation.repo_id,
                effective_quant,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - UI 不能因下载初始化失败而崩溃
            self._finish_error(f"无法启动下载：{exc}")
            return

        self._active_handle = handle
        self._poll_timer.start()

    def _card_for(self, recommendation: ModelRecommendation) -> ModelCard | None:
        for card in self._cards:
            if card.recommendation is recommendation:
                return card
        for card in self._cards:
            if card.recommendation == recommendation:
                return card
        return None

    @Slot(object)
    def _on_download_progress(self, progress: DownloadProgress) -> None:
        percent = max(0, min(100, int(round(progress.percent))))
        self.progress_bar.setValue(percent)
        if self._active_card is not None:
            self._active_card.set_progress(
                progress.percent,
                progress.speed_mb_s,
                progress.bytes_downloaded,
                progress.total_bytes,
            )

        name = (
            self._active_recommendation.model_name
            if self._active_recommendation is not None
            else progress.file_name
        )
        quant = (
            self._active_quant
            or (
                self._active_recommendation.quant
                if self._active_recommendation is not None
                else progress.quant_type
            )
        )
        self.status_label.setText(
            f"正在下载 {name} ({quant}) · {progress.percent:.1f}% · "
            f"{progress.speed_mb_s:.2f} MB/s"
        )

    def _poll_download(self) -> None:
        handle = self._active_handle
        if handle is None:
            self._poll_timer.stop()
            return
        if not handle.done:
            return

        self._poll_timer.stop()
        try:
            result = handle.result()
        except DownloadCancelled:
            self._finish_cancelled()
            return
        except DownloadError as exc:
            self._finish_error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            self._finish_error(f"未知错误：{exc}")
            return
        self._finish_success(result)

    def _finish_success(self, result: DownloadResult) -> None:
        if self._active_card is not None:
            self._active_card.set_completed(
                result.save_dir, result.primary_file, animate=True
            )
        self.progress_bar.setValue(100)
        self.progress_bar.setVisible(True)
        if self._content_stack.currentWidget() is self.library_panel:
            self.status_label.setText("下载完成，正在刷新模型库…")
            self.library_panel.refresh()
        elif self._content_stack.currentWidget() is self.chat_panel:
            self.status_label.setText("下载完成，正在刷新模型列表…")
            self.chat_panel.refresh_models()
        elif self._content_stack.currentWidget() is self.tools_panel:
            self.status_label.setText("下载完成，正在刷新工具集模型…")
            self.tools_panel.refresh_models()
        else:
            self.status_label.setText("下载完成")
            self.chat_panel.invalidate_models()
            self.tools_panel.invalidate_models()
        self._reset_active()
        self._apply_pending_downloader()

    def _finish_cancelled(self) -> None:
        recommendation = self._active_recommendation
        save_dir = self._active_save_dir
        if recommendation is not None:
            self._refresh_card_state(
                recommendation,
                save_dir,
                quant=self._active_quant,
                files=self._active_files,
            )
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("已取消下载")
        self._reset_active()
        self._apply_pending_downloader()

    def _finish_error(self, message: str) -> None:
        recommendation = self._active_recommendation
        save_dir = self._active_save_dir
        if recommendation is not None:
            self._refresh_card_state(
                recommendation,
                save_dir,
                quant=self._active_quant,
                files=self._active_files,
            )
        self.progress_bar.setVisible(False)
        self.progress_bar.setValue(0)
        self._show_download_error(f"下载失败：{message}")
        self._reset_active()
        self._apply_pending_downloader()

    def _show_download_error(self, message: str) -> None:
        self.error_banner.setText(
            f"⚠️ {message}。请检查网络连接，或切换镜像源后重试。"
        )
        self.error_banner.show()
        self.status_label.setText("下载失败")

    def _reset_active(self) -> None:
        for card in self._cards:
            card.set_locked(False)
        self._active_handle = None
        self._active_card = None
        self._active_recommendation = None
        self._active_save_dir = None
        self._active_quant = None
        self._active_files = ()
        if not self._is_scanning():
            self.search_edit.setEnabled(True)
            self.search_button.setEnabled(True)
            self.search_mode.setEnabled(True)
            self.refresh_button.setEnabled(True)

    @Slot(object)
    def _on_cancel_requested(self, recommendation: ModelRecommendation) -> None:
        if self._active_handle is None:
            return
        if not self._active_handle.done:
            self._active_handle.cancel()
            self.status_label.setText("正在取消下载…")

    def _open_folder(self, path: str) -> None:
        """目录 → 打开目录；文件 → 在资源管理器中选中该文件。"""
        target = Path(path)
        if target.is_file():
            self._reveal_in_explorer(target)
            return
        if not target.exists():
            self._show_download_error(f"目录不存在：{target}")
            return
        try:
            os.startfile(str(target))  # type: ignore[attr-defined]
        except OSError as exc:
            self._show_download_error(f"无法打开文件夹：{exc}")

    @staticmethod
    def _reveal_in_explorer(file_path: Path) -> None:
        """打开所在文件夹并选中文件（explorer /select）。"""
        try:
            subprocess.Popen(
                ["explorer.exe", "/select,", str(file_path)],
                close_fds=True,
            )
        except OSError:
            try:
                os.startfile(str(file_path.parent))  # type: ignore[attr-defined]
            except OSError:
                pass

    # ---------- 生命周期 ----------

    def closeEvent(self, event) -> None:
        if self._active_handle is not None and not self._active_handle.done:
            self._active_handle.cancel()

        if not self.tools_panel.shutdown():
            event.ignore()
            self.status_label.setText("文档翻译/模型加载进行中，请稍候再关闭…")
            return
        if not self.chat_panel.shutdown():
            event.ignore()
            self.status_label.setText("模型正在加载/生成，请稍候再关闭…")
            return
        if not self.library_panel.shutdown(10000):
            event.ignore()
            self.status_label.setText("正在扫描模型库，请稍候再关闭…")
            return
        if not self.lab_panel.shutdown():
            event.ignore()
            self.status_label.setText("模拟量化正在中止，请稍候再关闭…")
            return
        if not self.settings_panel.shutdown():
            event.ignore()
            self.status_label.setText("正在拉取云端模型列表，请稍候再关闭…")
            return

        worker = self._worker
        if worker is not None and worker.isRunning():
            if not worker.wait(3000):
                event.ignore()
                self.status_label.setText("正在完成硬件扫描，请稍候再关闭…")
                return

        for remote_worker, message in (
            (self._remote_worker, "正在等待全网搜索结束，请稍候再关闭…"),
            (self._remote_load_worker, "正在加载更多模型，请稍候再关闭…"),
            (self._remote_file_worker, "正在解析远程仓库文件，请稍候再关闭…"),
        ):
            if remote_worker is not None and remote_worker.isRunning():
                if not remote_worker.wait(3000):
                    event.ignore()
                    self.status_label.setText(message)
                    return

        self._close_remote_feed()
        try:
            self._downloader.close()
        except Exception:  # noqa: BLE001 - 关闭失败不应阻止退出
            pass
        super().closeEvent(event)

    # ---------- 样式 ----------

    def _apply_style(self) -> None:
        try:
            self.setStyleSheet(_STYLE_PATH.read_text(encoding="utf-8"))
        except OSError:
            pass
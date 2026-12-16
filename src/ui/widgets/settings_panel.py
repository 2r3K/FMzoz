r"""设置页：模型存储路径、下载源、关于与免责声明。

UI 只负责收集与展示；读写 JSON 全部委托给
:class:`src.core.config.ConfigManager`。保存成功后通过
``settings_saved(AppConfig)`` 通知主窗口热重载下载源 / 模型库。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ... import __version__ as _APP_VERSION
from ...core.cloud_engine import CloudEngine, CloudEngineError
from ...core.cloud_providers import (
    all_providers,
    get_provider,
    is_custom_provider,
)
from ...core.config import (
    DEFAULT_CLOUD_API_BASE,
    AppConfig,
    ConfigError,
    ConfigManager,
    DOWNLOAD_SOURCE_HF_MIRROR,
    DOWNLOAD_SOURCE_HF_OFFICIAL,
    DOWNLOAD_SOURCE_MODELSCOPE,
)

__all__ = ["SettingsPanel"]

APP_VERSION = f"V{_APP_VERSION}"
LICENSE_NAME = "Apache License 2.0"
DISCLAIMER = (
    "本工具默认提供本地模型下载、硬件检测与本地推理；也可由用户自行配置 "
    "OpenAI 兼容的云端 API（云端模式下聊天内容会发送到对应服务商）。"
    "模型版权归原作者所有，生成内容由模型产生，请自行判断其准确性。"
)
SIGNATURE_NOTICE = (
    "由于个人开发者未购买商业数字签名证书，安装时若被 Windows Defender / 360 拦截，"
    "请添加信任或点击‘仍要运行’。"
)
LAB_FORCE_REAL_HINT = (
    "勾选后，实验室功能将不再自动降级为模拟演示。如果硬件或 DLC 不足，"
    "将提示并以真实模式尝试执行（可能失败或非常慢）。"
)
LAB_EMERGENCY_BRAKE_HINT = (
    "开启后，实验室真实任务若长时间无输出或卡死，将自动强行中断，"
    "防止电脑假死。关闭后适合配置充足但担心偶发卡顿导致任务被误中断的用户。"
)


class _FetchModelsWorker(QThread):
    """后台请求 /models，避免设置页被网络阻塞。"""

    models_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, base_url: str, api_key: str, parent=None) -> None:
        super().__init__(parent)
        self._base_url = base_url
        self._api_key = api_key

    def run(self) -> None:
        try:
            models = CloudEngine.fetch_models(self._base_url, self._api_key)
        except CloudEngineError as exc:
            self.failed.emit(str(exc))
            return
        except Exception:  # noqa: BLE001 - 不把底层异常（可能含请求细节）直接展示
            self.failed.emit("拉取模型列表失败，请检查 Base URL、网络或 API Key")
            return
        self.models_ready.emit(models)


class SettingsPanel(QWidget):
    """设置页面。"""

    settings_saved = Signal(object)  # AppConfig
    cloud_models_ready = Signal(object)  # list[str]

    def __init__(
        self,
        manager: ConfigManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager or ConfigManager()
        self._config: AppConfig = self._manager.load()
        self._selected_path: str | None = None  # None=未改动；""=恢复自动
        self._effective_path: Path | None = None
        self._cloud_models: list[str] = []
        self._fetch_worker: _FetchModelsWorker | None = None
        self._key_visible = False
        self._cloud_provider = self._config.cloud_provider
        self._custom_bases = dict(self._config.cloud_custom_bases)

        self.setObjectName("settingsPanel")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("设置")
        title.setObjectName("mainTitle")
        header.addWidget(title)
        header.addStretch(1)
        version = QLabel(APP_VERSION)
        version.setObjectName("settingsVersion")
        header.addWidget(version)
        root.addLayout(header)

        scroll = QScrollArea(self)
        scroll.setObjectName("settingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._content = QWidget()
        self._content.setObjectName("scrollContent")
        layout = QVBoxLayout(self._content)
        layout.setContentsMargins(0, 2, 10, 6)
        layout.setSpacing(12)
        scroll.setWidget(self._content)
        root.addWidget(scroll, 1)

        layout.addWidget(self._build_path_card())
        layout.addWidget(self._build_source_card())
        layout.addWidget(self._build_cloud_card())
        layout.addWidget(self._build_lab_card())

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        layout.addWidget(self.error_banner)

        save_row = QHBoxLayout()
        save_row.setSpacing(12)
        self.save_button = QPushButton("保存设置")
        self.save_button.setObjectName("settingsSaveButton")
        self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.save_button.setFixedHeight(38)
        self.save_button.clicked.connect(self.save)
        self.status_label = QLabel("")
        self.status_label.setObjectName("settingsStatus")
        self.status_label.setWordWrap(True)
        save_row.addWidget(self.save_button)
        save_row.addWidget(self.status_label, 1)
        layout.addLayout(save_row)

        layout.addStretch(1)
        layout.addWidget(self._build_about_card())

        self._populate(self._config)

    # ---------- 构建 ----------

    def _build_path_card(self) -> QFrame:
        card = QFrame(self._content)
        card.setObjectName("settingsCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(9)

        title = QLabel("模型存储路径")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        self.path_label = QLabel("自动检测…")
        self.path_label.setObjectName("settingsPath")
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.path_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.change_path_button = QPushButton("更改路径")
        self.change_path_button.setObjectName("settingsSecondaryButton")
        self.change_path_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.change_path_button.clicked.connect(self._choose_path)
        self.auto_path_button = QPushButton("恢复自动检测")
        self.auto_path_button.setObjectName("settingsSecondaryButton")
        self.auto_path_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto_path_button.clicked.connect(self._use_auto_path)
        buttons.addWidget(self.change_path_button)
        buttons.addWidget(self.auto_path_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        hint = QLabel(
            "更改路径不会移动已下载的模型；保存后模型库会立即按新目录刷新，"
            "后续下载也会保存到新目录。"
        )
        hint.setObjectName("settingsHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return card

    def _build_source_card(self) -> QFrame:
        card = QFrame(self._content)
        card.setObjectName("settingsCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(9)

        title = QLabel("下载源")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        self.source_combo = QComboBox()
        self.source_combo.setObjectName("settingsCombo")
        self.source_combo.addItem(
            "国内加速（hf-mirror.com）", DOWNLOAD_SOURCE_HF_MIRROR
        )
        self.source_combo.addItem(
            "官方源（huggingface.co）", DOWNLOAD_SOURCE_HF_OFFICIAL
        )
        self.source_combo.addItem(
            "ModelScope（魔搭社区）", DOWNLOAD_SOURCE_MODELSCOPE
        )
        self.source_combo.currentIndexChanged.connect(self._mark_dirty)
        layout.addWidget(self.source_combo)

        hint = QLabel(
            "国内镜像速度通常更快；官方源适合镜像不可达或需要最新仓库元数据时使用；"
            "ModelScope（魔搭）适合国内网络与魔搭仓库。切换后保存即可生效，不需要重启。"
        )
        hint.setObjectName("settingsHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        return card

    def _build_cloud_card(self) -> QFrame:
        card = QFrame(self._content)
        card.setObjectName("settingsCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)

        title = QLabel("云端算力配置")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        hint = QLabel(
            "兼容 OpenAI 格式的云端 API。API Key 只保存在本机配置中"
            "（JSON 内做 Base64 混淆），不会写入日志或上传到其它服务。"
        )
        hint.setObjectName("settingsHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        provider_label = QLabel("服务提供商")
        provider_label.setObjectName("settingsFieldLabel")
        layout.addWidget(provider_label)
        self.cloud_provider_combo = QComboBox()
        self.cloud_provider_combo.setObjectName("settingsCombo")
        for provider in all_providers():
            self.cloud_provider_combo.addItem(provider.label, provider.key)
        self.cloud_provider_combo.currentIndexChanged.connect(
            self._on_provider_changed
        )
        layout.addWidget(self.cloud_provider_combo)

        self.provider_hint_label = QLabel()
        self.provider_hint_label.setObjectName("settingsProviderHint")
        self.provider_hint_label.setWordWrap(True)
        self.provider_hint_label.setOpenExternalLinks(True)
        self.provider_hint_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.provider_hint_label)

        self.cloud_base_label = QLabel("API Base URL（预设地址，只读）")
        self.cloud_base_label.setObjectName("settingsFieldLabel")
        layout.addWidget(self.cloud_base_label)
        self.cloud_base_edit = QLineEdit()
        self.cloud_base_edit.setObjectName("settingsInput")
        self.cloud_base_edit.setPlaceholderText(DEFAULT_CLOUD_API_BASE)
        self.cloud_base_edit.textChanged.connect(self._on_cloud_base_changed)
        layout.addWidget(self.cloud_base_edit)

        key_label = QLabel("API Key")
        key_label.setObjectName("settingsFieldLabel")
        layout.addWidget(key_label)
        key_row = QHBoxLayout()
        key_row.setSpacing(8)
        self.cloud_key_edit = QLineEdit()
        self.cloud_key_edit.setObjectName("settingsInput")
        self.cloud_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.cloud_key_edit.setPlaceholderText("sk-…")
        self.cloud_key_edit.textChanged.connect(self._mark_dirty)
        key_row.addWidget(self.cloud_key_edit, 1)
        self.toggle_key_button = QPushButton("显示")
        self.toggle_key_button.setObjectName("settingsSecondaryButton")
        self.toggle_key_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_key_button.setFixedHeight(32)
        self.toggle_key_button.clicked.connect(self._toggle_key_visibility)
        key_row.addWidget(self.toggle_key_button)
        layout.addLayout(key_row)

        self.fetch_models_button = QPushButton("测试连通性并拉取模型列表")
        self.fetch_models_button.setObjectName("settingsTestButton")
        self.fetch_models_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.fetch_models_button.setFixedHeight(34)
        self.fetch_models_button.clicked.connect(self._fetch_cloud_models)
        layout.addWidget(self.fetch_models_button)

        self.cloud_status_label = QLabel("尚未测试云端连接")
        self.cloud_status_label.setObjectName("settingsCloudStatus")
        self.cloud_status_label.setWordWrap(True)
        layout.addWidget(self.cloud_status_label)

        model_label = QLabel("云端模型")
        model_label.setObjectName("settingsFieldLabel")
        layout.addWidget(model_label)
        self.cloud_model_combo = QComboBox()
        self.cloud_model_combo.setObjectName("settingsCombo")
        self.cloud_model_combo.currentIndexChanged.connect(self._mark_dirty)
        layout.addWidget(self.cloud_model_combo)

        model_hint = QLabel(
            "拉取成功后选择模型，再点击下方“保存设置”。对话页/工具集切换到"
            "“云端 API”后即可使用。"
        )
        model_hint.setObjectName("settingsHint")
        model_hint.setWordWrap(True)
        layout.addWidget(model_hint)
        return card

    def _build_lab_card(self) -> QFrame:
        card = QFrame(self._content)
        card.setObjectName("settingsCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(8)

        title = QLabel("实验室设置")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        self.lab_force_real_checkbox = QCheckBox(
            "关闭实验室模拟（强制真实模式）"
        )
        self.lab_force_real_checkbox.setObjectName(
            "settingsForceRealCheck"
        )
        self.lab_force_real_checkbox.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.lab_force_real_checkbox.stateChanged.connect(self._mark_dirty)
        layout.addWidget(self.lab_force_real_checkbox)

        hint = QLabel(LAB_FORCE_REAL_HINT)
        hint.setObjectName("settingsHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.lab_emergency_brake_checkbox = QCheckBox(
            "实验室紧急卡死制动（推荐开启）"
        )
        self.lab_emergency_brake_checkbox.setObjectName(
            "settingsEmergencyBrakeCheck"
        )
        self.lab_emergency_brake_checkbox.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.lab_emergency_brake_checkbox.stateChanged.connect(
            self._mark_dirty
        )
        layout.addWidget(self.lab_emergency_brake_checkbox)

        brake_hint = QLabel(LAB_EMERGENCY_BRAKE_HINT)
        brake_hint.setObjectName("settingsHint")
        brake_hint.setWordWrap(True)
        layout.addWidget(brake_hint)
        return card

    def _build_about_card(self) -> QFrame:
        card = QFrame(self._content)
        card.setObjectName("settingsCard")
        card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(7)

        title = QLabel("关于与免责声明")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        self.about_label = QLabel(
            f"FMzoz - 本地AI模型部署工具  {APP_VERSION}  ·  "
            f"源代码许可：{LICENSE_NAME}"
        )
        self.about_label.setObjectName("settingsAbout")
        self.about_label.setWordWrap(True)
        layout.addWidget(self.about_label)

        disclaimer = QLabel(DISCLAIMER)
        disclaimer.setObjectName("settingsDisclaimer")
        disclaimer.setWordWrap(True)
        layout.addWidget(disclaimer)

        signature = QLabel(SIGNATURE_NOTICE)
        signature.setObjectName("settingsSignatureNotice")
        signature.setWordWrap(True)
        layout.addWidget(signature)
        return card

    # ---------- 配置 → 界面 ----------

    def _populate(self, config: AppConfig) -> None:
        self._config = config
        self.source_combo.blockSignals(True)
        index = self.source_combo.findData(config.download_source)
        self.source_combo.setCurrentIndex(index if index >= 0 else 0)
        self.source_combo.blockSignals(False)

        self.lab_force_real_checkbox.blockSignals(True)
        self.lab_force_real_checkbox.setChecked(bool(config.lab_force_real))
        self.lab_force_real_checkbox.blockSignals(False)
        self.lab_emergency_brake_checkbox.blockSignals(True)
        self.lab_emergency_brake_checkbox.setChecked(
            bool(config.lab_emergency_brake)
        )
        self.lab_emergency_brake_checkbox.blockSignals(False)

        self._custom_bases = dict(config.cloud_custom_bases)
        if is_custom_provider(config.cloud_provider) and config.cloud_api_base:
            self._custom_bases[config.cloud_provider] = config.cloud_api_base
        self._cloud_provider = config.cloud_provider
        self.cloud_provider_combo.blockSignals(True)
        provider_index = self.cloud_provider_combo.findData(
            config.cloud_provider
        )
        self.cloud_provider_combo.setCurrentIndex(
            provider_index if provider_index >= 0 else 0
        )
        self.cloud_provider_combo.blockSignals(False)
        self._apply_provider_state(config.cloud_provider, config.cloud_api_base)
        self.cloud_key_edit.blockSignals(True)
        self.cloud_key_edit.setText(config.cloud_api_key)
        self.cloud_key_edit.blockSignals(False)
        self._key_visible = False
        self.cloud_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.toggle_key_button.setText("显示")

        self._cloud_models = []
        self.cloud_model_combo.blockSignals(True)
        self.cloud_model_combo.clear()
        if config.cloud_selected_model:
            self.cloud_model_combo.addItem(
                config.cloud_selected_model, config.cloud_selected_model
            )
        self.cloud_model_combo.blockSignals(False)
        self.cloud_status_label.setText(
            "已保存云端配置，可点击上方按钮重新测试"
            if config.cloud_api_key
            else "尚未测试云端连接"
        )
        self._selected_path = None
        self._update_path_label()
        self.error_banner.hide()
        self.status_label.setText("")

    def refresh(self) -> None:
        """重新读取配置文件（切换页面时调用）。"""
        self._populate(self._manager.load())

    def set_effective_path(self, path: Path | None) -> None:
        """主窗口扫描完成后回填自动检测到的实际目录。"""
        self._effective_path = Path(path) if path is not None else None
        self._update_path_label()

    def _update_path_label(self) -> None:
        if self._selected_path is not None:
            if self._selected_path:
                self.path_label.setText(self._selected_path)
            else:
                self._show_auto_path()
            return
        if self._config.model_save_path:
            self.path_label.setText(self._config.model_save_path)
        else:
            self._show_auto_path()

    def _show_auto_path(self) -> None:
        if self._effective_path is not None:
            self.path_label.setText(
                f"自动检测：{self._effective_path}"
            )
        else:
            self.path_label.setText("自动检测（初始化中…）")

    # ---------- 交互 ----------

    def _choose_path(self) -> None:
        start = (
            self._selected_path
            or self._config.model_save_path
            or (str(self._effective_path) if self._effective_path else "")
        )
        chosen = QFileDialog.getExistingDirectory(
            self, "选择模型保存目录", start
        )
        if chosen:
            self.set_model_path(chosen)

    def set_model_path(self, path: str) -> None:
        """供文件夹选择器和测试使用。"""
        self._selected_path = str(Path(path))
        self._update_path_label()
        self._mark_dirty()

    def _use_auto_path(self) -> None:
        self._selected_path = ""
        self._update_path_label()
        self._mark_dirty()

    def _mark_dirty(self, *_args) -> None:
        self.status_label.setText("有未保存的更改")
        self.status_label.setProperty("state", "dirty")
        self._restyle_status()

    def _restyle_status(self) -> None:
        style = self.status_label.style()
        style.unpolish(self.status_label)
        style.polish(self.status_label)

    def _on_provider_changed(self, _index: int) -> None:
        key = str(self.cloud_provider_combo.currentData() or "")
        if not key:
            return
        old_key = self._cloud_provider
        if old_key and is_custom_provider(old_key):
            self._custom_bases[old_key] = (
                self.cloud_base_edit.text().strip().rstrip("/")
            )
        if key == old_key:
            self._update_provider_hint()
            return
        self._apply_provider_state(key)
        self._mark_dirty()

    def _apply_provider_state(
        self, key: str, base_text: str | None = None
    ) -> None:
        """应用预设/自定义槽位：预设填固定地址并锁定，自定义可编辑。"""
        provider = get_provider(key)
        self._cloud_provider = key if provider is not None else self._cloud_provider
        editable = provider is not None and provider.is_custom
        if editable:
            if base_text is None:
                value = self._custom_bases.get(key, "")
            else:
                value = base_text
            placeholder = "https://your-api.example.com/v1"
            tooltip = (
                "自定义槽位：填写服务商提供的 OpenAI 兼容 Base URL；"
                "保存后会按槽位分别记忆。"
            )
        else:
            value = (
                provider.base_url
                if provider is not None
                else DEFAULT_CLOUD_API_BASE
            )
            placeholder = value
            tooltip = (
                "预设服务商地址已锁定；如需自定义地址，请选择“自定义 1”"
                " ~ “自定义 5”。"
            )

        self.cloud_base_edit.blockSignals(True)
        self.cloud_base_edit.setText(value)
        self.cloud_base_edit.setPlaceholderText(placeholder)
        self.cloud_base_edit.blockSignals(False)
        self.cloud_base_edit.setReadOnly(not editable)
        self.cloud_base_edit.setProperty("locked", not editable)
        self.cloud_base_edit.setToolTip(tooltip)
        self.cloud_base_label.setText(
            "API Base URL（自定义，可编辑）"
            if editable
            else "API Base URL（预设地址，只读）"
        )
        self._restyle_cloud_base()
        self._update_provider_hint()

    def _restyle_cloud_base(self) -> None:
        style = self.cloud_base_edit.style()
        style.unpolish(self.cloud_base_edit)
        style.polish(self.cloud_base_edit)

    def _update_provider_hint(self) -> None:
        provider = get_provider(self._cloud_provider)
        if (
            provider is not None
            and not provider.is_custom
            and provider.console_url
        ):
            self.provider_hint_label.setText(
                "获取 API Key 请前往对应厂商的开发者控制台（"
                f'<a style="color:#7fb4ff;text-decoration:none;" '
                f'href="{provider.console_url}">打开 {provider.label} 控制台</a>）。'
            )
            self.provider_hint_label.setToolTip(provider.console_url)
        else:
            self.provider_hint_label.setText(
                "获取 API Key 请前往对应厂商的开发者控制台。"
            )
            self.provider_hint_label.setToolTip("")

    def _on_cloud_base_changed(self, text: str) -> None:
        if is_custom_provider(self._cloud_provider):
            self._custom_bases[self._cloud_provider] = text.strip().rstrip("/")
        self._mark_dirty()

    def _toggle_key_visibility(self) -> None:
        self._key_visible = not self._key_visible
        self.cloud_key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal
            if self._key_visible
            else QLineEdit.EchoMode.Password
        )
        self.toggle_key_button.setText("隐藏" if self._key_visible else "显示")

    def _fetch_cloud_models(self) -> None:
        if self._fetch_worker is not None and self._fetch_worker.isRunning():
            return
        base = self.cloud_base_edit.text().strip()
        key = self.cloud_key_edit.text().strip()
        if not base:
            self.cloud_status_label.setText("请先填写 API Base URL")
            return
        if not key:
            self.cloud_status_label.setText("请先填写 API Key")
            return

        self.fetch_models_button.setEnabled(False)
        self.fetch_models_button.setText("正在测试连接…")
        self.cloud_status_label.setText("正在连接云端 API 并拉取模型列表…")
        worker = _FetchModelsWorker(base, key, self)
        worker.models_ready.connect(self._on_cloud_models_ready)
        worker.failed.connect(self._on_cloud_models_failed)
        worker.finished.connect(self._on_cloud_fetch_finished)
        self._fetch_worker = worker
        worker.start()

    def _on_cloud_models_ready(self, models: object) -> None:
        items = [str(item) for item in (models or []) if str(item).strip()]
        self._cloud_models = items
        current = self.cloud_model_combo.currentData()
        self.cloud_model_combo.blockSignals(True)
        self.cloud_model_combo.clear()
        for model in items:
            self.cloud_model_combo.addItem(model, model)
        index = self.cloud_model_combo.findData(current)
        if index < 0 and items:
            saved = self._config.cloud_selected_model
            index = self.cloud_model_combo.findData(saved)
        self.cloud_model_combo.setCurrentIndex(index if index >= 0 else 0)
        self.cloud_model_combo.blockSignals(False)
        self.cloud_status_label.setText(
            f"连接成功，获取 {len(items)} 个模型；选择模型后请点击“保存设置”。"
        )
        self.cloud_models_ready.emit(items)
        self._mark_dirty()

    def _on_cloud_models_failed(self, message: str) -> None:
        self.cloud_status_label.setText(f"连接失败：{message}")

    def _on_cloud_fetch_finished(self) -> None:
        worker = self._fetch_worker
        if worker is not None:
            worker.deleteLater()
        self._fetch_worker = None
        self.fetch_models_button.setEnabled(True)
        self.fetch_models_button.setText("测试连通性并拉取模型列表")

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """等待后台模型列表请求结束；窗口关闭时调用。"""
        worker = self._fetch_worker
        if worker is not None and worker.isRunning():
            if not worker.wait(timeout_ms):
                return False
        return True

    # ---------- 保存 ----------

    def save(self) -> None:
        source = self.source_combo.currentData() or DOWNLOAD_SOURCE_MIRROR
        if self._selected_path is not None:
            model_path = self._selected_path.strip()
        else:
            model_path = self._config.model_save_path.strip()

        cloud_base = self.cloud_base_edit.text().strip().rstrip("/")
        cloud_key = self.cloud_key_edit.text().strip()
        cloud_model = str(self.cloud_model_combo.currentData() or "").strip()
        provider = str(
            self.cloud_provider_combo.currentData()
            or self._cloud_provider
            or self._config.cloud_provider
        )
        provider_info = get_provider(provider)
        if provider_info is None:
            provider = self._config.cloud_provider
            provider_info = get_provider(provider)
        custom_bases = dict(self._custom_bases)
        if provider_info is not None and provider_info.is_custom:
            custom_bases[provider] = cloud_base
            saved_base = cloud_base
        else:
            saved_base = (
                provider_info.base_url
                if provider_info is not None
                else DEFAULT_CLOUD_API_BASE
            )

        config = replace(
            self._config,
            model_save_path=model_path,
            use_mirror=source == DOWNLOAD_SOURCE_HF_MIRROR,
            download_source=source,
            cloud_provider=provider,
            cloud_api_base=saved_base,
            cloud_custom_bases=custom_bases,
            cloud_api_key=cloud_key,
            cloud_selected_model=cloud_model,
            lab_force_real=bool(
                self.lab_force_real_checkbox.isChecked()
            ),
            lab_emergency_brake=bool(
                self.lab_emergency_brake_checkbox.isChecked()
            ),
        )
        old_path = self._config.model_save_path
        try:
            self._manager.save(config)
        except ConfigError as exc:
            self.error_banner.setText(f"⚠️ {exc}")
            self.error_banner.show()
            self.status_label.setText("保存失败")
            return

        self.error_banner.hide()
        self._config = config
        self._selected_path = None
        self._update_path_label()
        self.status_label.setProperty("state", "saved")
        self._restyle_status()
        if model_path != old_path:
            self.status_label.setText(
                "已保存。模型库已刷新；已下载文件不会自动迁移。"
            )
        else:
            self.status_label.setText("已保存，后续下载将使用新的下载源。")
        self.cloud_status_label.setText(
            (
                "云端配置已保存"
                + (
                    f"，已拉取 {len(self._cloud_models)} 个模型"
                    if self._cloud_models
                    else ""
                )
            )
            if config.cloud_api_key and config.cloud_selected_model
            else "云端配置已保存；可继续测试连接或选择模型"
        )
        self.settings_saved.emit(config)

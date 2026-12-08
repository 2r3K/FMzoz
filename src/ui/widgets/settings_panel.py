r"""设置页：模型存储路径、下载源、关于与免责声明。

UI 只负责收集与展示；读写 JSON 全部委托给
:class:`src.core.config.ConfigManager`。保存成功后通过
``settings_saved(AppConfig)`` 通知主窗口热重载下载源 / 模型库。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ... import __version__ as _APP_VERSION
from ...core.config import (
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
    "本工具提供本地模型下载、硬件检测与本地推理，不提供任何联网生成式 AI 服务。"
    "模型版权归原作者所有，生成内容由模型产生，请自行判断其准确性。"
)
SIGNATURE_NOTICE = (
    "由于个人开发者未购买商业数字签名证书，安装时若被 Windows Defender / 360 拦截，"
    "请添加信任或点击‘仍要运行’。"
)


class SettingsPanel(QWidget):
    """设置页面。"""

    settings_saved = Signal(object)  # AppConfig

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
            f"FMzoz {APP_VERSION}  ·  源代码许可：{LICENSE_NAME}"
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

    # ---------- 保存 ----------

    def save(self) -> None:
        source = self.source_combo.currentData() or DOWNLOAD_SOURCE_MIRROR
        if self._selected_path is not None:
            model_path = self._selected_path.strip()
        else:
            model_path = self._config.model_save_path.strip()

        config = AppConfig(
            model_save_path=model_path,
            use_mirror=source == DOWNLOAD_SOURCE_HF_MIRROR,
            download_source=source,
            manual_scan_dirs=list(self._config.manual_scan_dirs),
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
        self.settings_saved.emit(config)

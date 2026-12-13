r"""模型推荐卡片控件：展示信息 + 下载/取消/打开文件夹三态按钮。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ...core.recommender import (
    ROLE_MATCH,
    ROLE_RECOMMENDED,
    ModelRecommendation,
)
from ...core.remote_search import tech_tag_labels

__all__ = ["ElidedLabel", "ModelCard"]

_VISUAL_ROLES = {"recommended": "primary", "fallback": "fallback"}


class ElidedLabel(QLabel):
    """单行标签：空间不足时显示省略号，完整文本放进 tooltip。"""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._full_text = text
        self.setToolTip(text)
        self.setMinimumWidth(90)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    @property
    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        self._apply_elide()

    def _apply_elide(self) -> None:
        width = max(0, self.contentsRect().width())
        if width <= 0:
            return
        elided = self.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, width
        )
        if elided != super().text():
            super().setText(elided)
        self.setToolTip(self._full_text)


class ModelCard(QFrame):
    """一张模型推荐卡：信息展示 + 下载 / 取消 / 打开文件夹。"""

    download_requested = Signal(object)  # ModelRecommendation
    cancel_requested = Signal(object)    # ModelRecommendation
    open_requested = Signal(str)         # 保存目录

    def __init__(
        self,
        recommendation: ModelRecommendation,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.recommendation = recommendation
        self._is_remote = recommendation.is_remote
        self.visual_role = (
            "remote"
            if self._is_remote
            else _VISUAL_ROLES.get(recommendation.role, "alternative")
        )
        self._mode = "download"
        self._saved_dir: Path | None = None
        self._saved_file: Path | None = None

        self.setObjectName("modelCard")
        self.setProperty("role", self.visual_role)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        self._build()
        self._apply_shadow()
        self._progress_timer = QTimer(self)
        self._progress_timer.setSingleShot(True)
        self._progress_timer.timeout.connect(self._hide_progress)

    # ---------- 构建 ----------

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 16, 18, 16)
        root.setSpacing(10)

        content = QHBoxLayout()
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(16)

        left = QVBoxLayout()
        left.setSpacing(8)

        title_row = QHBoxLayout()
        title_row.setSpacing(9)
        name = ElidedLabel(self.recommendation.model_name)
        name.setObjectName("cardModelName")
        title_row.addWidget(name, 1)

        quant = QLabel("GGUF 仓库" if self._is_remote else self.recommendation.quant)
        quant.setObjectName("cardQuant")
        title_row.addWidget(quant, 0, Qt.AlignmentFlag.AlignVCenter)

        if self._is_remote:
            source = QLabel(f"来自 {self.recommendation.source_label or self.recommendation.source}")
            source.setObjectName("cardSourceBadge")
            source.setProperty("source", self.recommendation.source)
            title_row.addWidget(source, 0, Qt.AlignmentFlag.AlignVCenter)
            if self.recommendation.role in {ROLE_RECOMMENDED, ROLE_MATCH}:
                badge = QLabel(self.recommendation.role_label)
                badge.setObjectName("cardRoleBadge")
                badge.setProperty("role", self.visual_role)
                title_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        else:
            badge = QLabel(self.recommendation.role_label)
            badge.setObjectName("cardRoleBadge")
            badge.setProperty("role", self.visual_role)
            title_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
        left.addLayout(title_row)

        tech_labels = tech_tag_labels(self.recommendation.tech_tags)
        if tech_labels:
            tech_line = QLabel(
                "  ".join(f"[{label}]" for label in tech_labels)
            )
            tech_line.setObjectName("cardTechTags")
            tech_line.setWordWrap(True)
            tech_line.setToolTip(
                "根据仓库名和 API 标签识别到的技术特征："
                + "、".join(tech_labels)
            )
            left.addWidget(tech_line)

        if self._is_remote:
            use_case_text = self._remote_tags_text()
        else:
            use_case_text = " · ".join(self.recommendation.use_cases)
        use_cases = QLabel(use_case_text)
        use_cases.setObjectName("cardUseCase")
        use_cases.setWordWrap(True)
        left.addWidget(use_cases)

        metrics = QHBoxLayout()
        metrics.setSpacing(28)
        if self._is_remote:
            metrics.addWidget(
                self._metric(self._format_downloads(self.recommendation.downloads), "下载量")
            )
            metrics.addWidget(
                self._metric(self._format_modified(self.recommendation.last_modified), "最近更新")
            )
            metrics.addWidget(
                self._metric(
                    self.recommendation.source_label or self.recommendation.source,
                    "模型来源",
                )
            )
            metrics.addWidget(self._metric("下载时解析", "GGUF 版本"))
        else:
            metrics.addWidget(
                self._metric(f"{self.recommendation.est_vram_gb:.2f} GB", "所需显存")
            )
            metrics.addWidget(
                self._metric(f"{self.recommendation.est_ram_gb:.2f} GB", "所需内存")
            )
            metrics.addWidget(self._metric(self.recommendation.tok_s_text, "预估速度"))
            metrics.addWidget(
                self._metric(f"{self.recommendation.size_gb:.2f} GB", "模型体积")
            )
        metrics.addStretch(1)
        left.addLayout(metrics)

        notes_text = (
            "远程仓库 · 下载前会读取文件树；如果仓库里有多个 GGUF，会先让你选择版本"
            if self._is_remote
            else self.recommendation.notes
        )
        notes = QLabel(notes_text)
        notes.setObjectName("cardNotes")
        notes.setWordWrap(True)
        left.addWidget(notes)

        license_text = (
            "许可：以仓库页面标注为准"
            if self._is_remote
            else f"许可：{self.recommendation.model_license}"
        )
        if self.recommendation.requires_agreement:
            license_text += " · 下载前需用户确认"
        license_label = QLabel(license_text)
        license_label.setObjectName("cardLicense")
        license_label.setWordWrap(True)
        left.addWidget(license_label)

        self.resume_hint = QLabel("")
        self.resume_hint.setObjectName("resumeHint")
        self.resume_hint.setWordWrap(True)
        self.resume_hint.hide()
        left.addWidget(self.resume_hint)

        self.download_button = QPushButton("下载", self)
        self.download_button.setObjectName("downloadButton")
        self.download_button.setProperty("kind", "download")
        self.download_button.setFixedSize(112, 40)
        self.download_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.download_button.clicked.connect(self._on_button_clicked)

        content.addLayout(left, 1)
        content.addWidget(self.download_button, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(content)
        root.addWidget(self._build_progress_panel())

    def _build_progress_panel(self) -> QWidget:
        """卡片内的大号下载进度面板（默认隐藏）。"""
        self.progress_panel = QFrame(self)
        self.progress_panel.setObjectName("cardProgressPanel")
        self.progress_panel.setAttribute(
            Qt.WidgetAttribute.WA_StyledBackground, True
        )
        layout = QVBoxLayout(self.progress_panel)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.progress_title = QLabel("准备下载…")
        self.progress_title.setObjectName("cardProgressTitle")
        top.addWidget(self.progress_title, 1)
        self.progress_percent = QLabel("0%")
        self.progress_percent.setObjectName("cardProgressPercent")
        top.addWidget(self.progress_percent)
        layout.addLayout(top)

        self.progress_bar = QProgressBar(self.progress_panel)
        self.progress_bar.setObjectName("cardProgressBar")
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(22)
        layout.addWidget(self.progress_bar)

        self.progress_detail = QLabel("0 B / 0 B · 0.00 MB/s")
        self.progress_detail.setObjectName("cardProgressDetail")
        layout.addWidget(self.progress_detail)

        self.progress_panel.hide()
        return self.progress_panel

    @staticmethod
    def _metric(value: str, caption: str) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)

        value_label = QLabel(value)
        value_label.setObjectName("metricValue")
        caption_label = QLabel(caption)
        caption_label.setObjectName("metricCaption")

        layout.addWidget(value_label)
        layout.addWidget(caption_label)
        return box

    def _apply_shadow(self) -> None:
        effect = QGraphicsDropShadowEffect(self)
        effect.setBlurRadius(26)
        effect.setOffset(0, 6)
        effect.setColor(QColor(0, 0, 0, 110))
        self.setGraphicsEffect(effect)

    # ---------- 状态 ----------

    @property
    def mode(self) -> str:
        return self._mode

    def set_resolving(self) -> None:
        """远程卡片：正在读取仓库文件树。"""
        self._mode = "resolving"
        self._saved_dir = None
        self._saved_file = None
        self.resume_hint.hide()
        self.progress_panel.hide()
        self._set_button("解析文件…", "resolving", enabled=False)

    def set_downloading(self) -> None:
        self._mode = "cancel"
        self._saved_dir = None
        self._saved_file = None
        self.resume_hint.hide()
        self._progress_timer.stop()
        self.progress_panel.show()
        self.progress_bar.setProperty("state", "active")
        self.progress_bar.setValue(0)
        self.progress_percent.setText("0.0%")
        self.progress_title.setText("正在下载…")
        self.progress_detail.setText("0 B / 0 B · 0.00 MB/s")
        self._restyle_progress()
        self._set_button("取消", "cancel", enabled=True)

    def set_progress(
        self,
        percent: float,
        speed_mb_s: float,
        downloaded_bytes: int,
        total_bytes: int,
    ) -> None:
        """更新卡片内的醒目进度面板。"""
        value = max(0, min(100, float(percent)))
        self.progress_panel.show()
        self.progress_bar.setProperty("state", "active")
        self.progress_bar.setValue(int(round(value * 10)))
        self.progress_percent.setText(f"{value:.1f}%")
        self.progress_title.setText("正在下载模型…")
        self.progress_detail.setText(
            f"{self._format_bytes(downloaded_bytes)} / "
            f"{self._format_bytes(total_bytes)} · {speed_mb_s:.2f} MB/s"
        )
        self._restyle_progress()

    def set_resumable(self, partial_bytes: int = 0) -> None:
        """检测到未完成文件：按钮提示「继续下载」，并说明会断点续传。"""
        self._mode = "download"
        self._saved_dir = None
        self._saved_file = None
        self.progress_panel.hide()
        size = ""
        if partial_bytes > 0:
            size = f"（已下载 {partial_bytes / (1024 * 1024):.1f} MB）"
        self.resume_hint.setText(
            f"⏸ 检测到未下载完成的文件{size}，点击「继续下载」将断点续传"
        )
        self.resume_hint.show()
        self._set_button("继续下载", "resume", enabled=True)

    def set_completed(
        self,
        save_dir: Path,
        file: Path | None = None,
        *,
        animate: bool = False,
    ) -> None:
        self._mode = "open"
        self._saved_dir = Path(save_dir)
        self._saved_file = Path(file) if file is not None else None
        self.resume_hint.hide()
        if animate:
            self.progress_panel.show()
            self.progress_bar.setProperty("state", "complete")
            self.progress_bar.setValue(1000)
            self.progress_percent.setText("100%")
            self.progress_title.setText("✅ 下载完成，正在刷新库…")
            self.progress_detail.setText("模型已保存，正在同步本地模型库与对话列表")
            self._restyle_progress()
            self._progress_timer.start(1800)
        else:
            self._progress_timer.stop()
            self.progress_panel.hide()
        self._set_button("打开文件夹", "open", enabled=True)
        self.download_button.setToolTip(str(self._saved_file or self._saved_dir))

    def reset_state(self) -> None:
        self._mode = "download"
        self._saved_dir = None
        self._saved_file = None
        self.resume_hint.hide()
        self.progress_panel.hide()
        self._progress_timer.stop()
        self._set_button("下载", "download", enabled=True)
        self.download_button.setToolTip("")

    def _hide_progress(self) -> None:
        if self._mode == "open":
            self.progress_panel.hide()

    @staticmethod
    def _format_downloads(value: int) -> str:
        count = max(0, int(value))
        if count >= 100_000_000:
            return f"{count / 100_000_000:.1f} 亿"
        if count >= 10_000:
            return f"{count / 10_000:.1f} 万"
        return f"{count:,}"

    @staticmethod
    def _format_modified(value: str) -> str:
        text = (value or "").strip()
        if len(text) >= 10 and text[4:5] == "-" and text[7:8] == "-":
            return text[:10]
        return text or "未知"

    def _remote_tags_text(self) -> str:
        ignored = (
            "license:",
            "base_model:",
            "dataset:",
            "language:",
            "model_type:",
            "library:",
            "deploy:",
        )
        tags: list[str] = []
        for tag in self.recommendation.tags:
            cleaned = str(tag).strip()
            if not cleaned or cleaned.lower().startswith(ignored):
                continue
            cleaned = cleaned.replace("custom_tag:", "").replace("task:", "")
            if cleaned and cleaned not in tags:
                tags.append(cleaned)
            if len(tags) >= 5:
                break
        return " · ".join(tags) if tags else "GGUF 量化模型 · 社区仓库"

    @staticmethod
    def _format_bytes(value: int) -> str:
        size = max(0, int(value))
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.1f} {unit}" if unit != "B" else f"{size} B"
            size /= 1024
        return f"{size:.1f} GB"

    def _restyle_progress(self) -> None:
        for widget in (self.progress_bar, self.progress_panel):
            style = widget.style()
            style.unpolish(widget)
            style.polish(widget)
        self.progress_bar.update()

    def set_locked(self, locked: bool) -> None:
        """下载期间锁住其他卡片。"""
        if self._mode == "download":
            self.download_button.setEnabled(not locked)

    def _set_button(self, text: str, kind: str, *, enabled: bool) -> None:
        self.download_button.setText(text)
        self.download_button.setProperty("kind", kind)
        self.download_button.setEnabled(enabled)
        style = self.download_button.style()
        style.unpolish(self.download_button)
        style.polish(self.download_button)

    def _on_button_clicked(self) -> None:
        if self._mode == "cancel":
            self.cancel_requested.emit(self.recommendation)
        elif self._mode == "open" and self._saved_dir is not None:
            self.open_requested.emit(str(self._saved_file or self._saved_dir))
        else:
            self.download_requested.emit(self.recommendation)
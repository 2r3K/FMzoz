r"""本地模型库页面：展示已下载的 GGUF、打开目录、二次确认删除。

该文件只负责展示与交互；扫描/删除等磁盘逻辑全部委托给
:class:`src.core.library.LocalModelManager`。
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...core.library import LocalModel, LocalModelManager

__all__ = ["LibraryPanel", "LibraryModelCard"]

EMPTY_TEXT = "暂未发现本地模型，快去左侧找找适合你的模型吧~"
EMPTY_HINT = "也可以点右上角「导入本地模型」，扫描电脑里已有的 GGUF 文件夹。"


class LibraryModelCard(QFrame):
    """单个本地模型卡片：名称、大小、路径 + 打开 / 删除按钮。"""

    open_requested = Signal(object)    # LocalModel
    delete_requested = Signal(object)  # LocalModel

    def __init__(self, model: LocalModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.setObjectName("libraryCard")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        root = QHBoxLayout(self)
        root.setContentsMargins(20, 16, 18, 16)
        root.setSpacing(16)

        left = QVBoxLayout()
        left.setSpacing(7)

        title_row = QHBoxLayout()
        title_row.setSpacing(9)
        name = QLabel(model.name)
        name.setObjectName("libraryName")
        name.setWordWrap(True)
        title_row.addWidget(name)

        if model.quant:
            quant = QLabel(model.quant)
            quant.setObjectName("libraryQuant")
            title_row.addWidget(quant, 0, Qt.AlignmentFlag.AlignVCenter)

        title_row.addStretch(1)
        left.addLayout(title_row)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(8)
        size = QLabel(model.size_text)
        size.setObjectName("librarySize")
        meta_row.addWidget(size)
        modified = QLabel(f"修改于 {model.modified_text}")
        modified.setObjectName("libraryMeta")
        meta_row.addWidget(modified)
        meta_row.addStretch(1)
        left.addLayout(meta_row)

        path = QLabel(str(model.path))
        path.setObjectName("libraryPath")
        path.setWordWrap(True)
        path.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        path.setToolTip(str(model.path))
        left.addWidget(path)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.open_button = QPushButton("打开文件夹")
        self.open_button.setObjectName("libraryButton")
        self.open_button.setProperty("kind", "open")
        self.open_button.setFixedSize(112, 36)
        self.open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_button.clicked.connect(
            lambda: self.open_requested.emit(self.model)
        )
        self.delete_button = QPushButton("删除")
        self.delete_button.setObjectName("libraryButton")
        self.delete_button.setProperty("kind", "delete")
        self.delete_button.setFixedSize(72, 36)
        self.delete_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_button.clicked.connect(
            lambda: self.delete_requested.emit(self.model)
        )
        buttons.addWidget(self.open_button)
        buttons.addWidget(self.delete_button)

        root.addLayout(left, 1)
        root.addLayout(buttons, 0)

        effect = QGraphicsDropShadowEffect(self)
        effect.setBlurRadius(24)
        effect.setOffset(0, 5)
        effect.setColor(QColor(0, 0, 0, 90))
        self.setGraphicsEffect(effect)


class _LibraryScanWorker(QThread):
    """后台扫描本地模型库，避免整个 D 盘 os.walk 阻塞界面。"""

    snapshot_ready = Signal(object)  # (root_path, models, manual_dirs)
    failed = Signal(str)

    def __init__(self, manager: LocalModelManager, parent=None) -> None:
        super().__init__(parent)
        self._manager = manager

    def run(self) -> None:
        try:
            root_path = self._manager.library_root()
            models = list(self._manager.scan_all())
            manual_dirs = tuple(self._manager.manual_dirs)
        except Exception as exc:  # noqa: BLE001 - 磁盘异常回到 UI 显示
            self.failed.emit(str(exc))
            return
        self.snapshot_ready.emit((root_path, models, manual_dirs))


class LibraryPanel(QWidget):
    """本地模型库页面（refresh 在后台重新扫描磁盘）。"""

    models_changed = Signal()
    status_message = Signal(str)

    def __init__(
        self,
        manager: LocalModelManager | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._manager = manager or LocalModelManager()
        self._models: list[LocalModel] = []
        self._cards: list[LibraryModelCard] = []
        self._last_signature: tuple[tuple[str, int], ...] | None = None
        self.empty_label: QLabel | None = None
        self._scan_worker: _LibraryScanWorker | None = None
        self._scanning = False

        self.setObjectName("libraryPanel")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("本地模型库")
        title.setObjectName("mainTitle")
        header.addWidget(title)
        header.addStretch(1)

        self.count_label = QLabel("0 个模型")
        self.count_label.setObjectName("summaryLabel")
        header.addWidget(self.count_label)

        self.refresh_button = QPushButton("刷新")
        self.refresh_button.setObjectName("libraryRefreshButton")
        self.refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_button.setFixedHeight(32)
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button)

        self.import_button = QPushButton("导入本地模型")
        self.import_button.setObjectName("libraryImportButton")
        self.import_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_button.setFixedHeight(32)
        self.import_button.clicked.connect(self._choose_import_dir)
        header.addWidget(self.import_button)
        root.addLayout(header)

        self.path_label = QLabel("模型目录：检测中…")
        self.path_label.setObjectName("summaryLabel")
        self.path_label.setWordWrap(False)
        self.path_label.setFixedHeight(18)
        root.addWidget(self.path_label)

        self.manual_label = QLabel("")
        self.manual_label.setObjectName("libraryManualDirs")
        self.manual_label.setWordWrap(False)
        self.manual_label.setFixedHeight(18)
        self.manual_label.hide()
        root.addWidget(self.manual_label)

        self.error_banner = QLabel("")
        self.error_banner.setObjectName("errorBanner")
        self.error_banner.setWordWrap(True)
        self.error_banner.hide()
        root.addWidget(self.error_banner)

        scroll = QScrollArea(self)
        scroll.setObjectName("libraryScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._content = QWidget()
        self._content.setObjectName("scrollContent")
        self._layout = QVBoxLayout(self._content)
        self._layout.setContentsMargins(0, 2, 10, 6)
        self._layout.setSpacing(12)
        scroll.setWidget(self._content)
        root.addWidget(scroll, 1)

        self._render_empty()
        self._busy_overlay = self._build_busy_overlay()

    def _build_busy_overlay(self) -> QFrame:
        overlay = QFrame(self)
        overlay.setObjectName("libraryBusyOverlay")
        overlay.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        overlay.hide()

        outer = QVBoxLayout(overlay)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.setSpacing(0)
        outer.addStretch(1)

        card = QFrame(overlay)
        card.setObjectName("libraryBusyCard")
        card.setFixedWidth(380)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 18, 22, 18)
        card_layout.setSpacing(12)

        title = QLabel("正在扫描本地模型库…")
        title.setObjectName("libraryBusyTitle")
        card_layout.addWidget(title)

        self._busy_progress = QProgressBar(card)
        self._busy_progress.setObjectName("libraryBusyProgress")
        self._busy_progress.setRange(0, 0)
        self._busy_progress.setTextVisible(False)
        self._busy_progress.setFixedHeight(8)
        card_layout.addWidget(self._busy_progress)

        hint = QLabel("正在读取默认模型目录和手动导入目录，请稍候")
        hint.setObjectName("libraryBusyHint")
        hint.setWordWrap(True)
        card_layout.addWidget(hint)

        outer.addWidget(card, 0, Qt.AlignmentFlag.AlignHCenter)
        outer.addStretch(1)
        return overlay

    def _show_busy(self) -> None:
        self._busy_overlay.setGeometry(self.rect())
        self._busy_overlay.raise_()
        self._busy_overlay.show()

    def _hide_busy(self) -> None:
        self._busy_overlay.hide()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        super().resizeEvent(event)
        overlay = getattr(self, "_busy_overlay", None)
        if overlay is not None:
            overlay.setGeometry(self.rect())

    # ---------- 对外 ----------

    @property
    def models(self) -> tuple[LocalModel, ...]:
        return tuple(self._models)

    @property
    def cards(self) -> tuple[LibraryModelCard, ...]:
        return tuple(self._cards)

    @property
    def is_scanning(self) -> bool:
        return self._scanning

    def set_root_hint(self, root_path: str | Path) -> None:
        """设置变化后先更新目录文字；模型卡片等下次进入页面再扫描。"""
        self.path_label.setText(f"默认模型目录：{root_path}")
        self.path_label.setToolTip(str(root_path))

    def shutdown(self, timeout_ms: int = 10000) -> bool:
        """等待后台扫描结束；返回 False 表示还没结束。"""
        if self._scan_worker is not None and self._scan_worker.isRunning():
            if not self._scan_worker.wait(timeout_ms):
                return False
        self._hide_busy()
        return True

    def refresh(self) -> None:
        """后台扫描默认模型目录 + 所有手动导入目录。"""
        self.error_banner.hide()
        if self._scanning:
            # 已经有扫描在跑：等当前结果即可，避免连续切页叠加全盘扫描。
            return

        self._scanning = True
        self.refresh_button.setEnabled(False)
        self.import_button.setEnabled(False)
        self._show_busy()
        self.status_message.emit("本地模型库 · 正在扫描模型…")

        worker = _LibraryScanWorker(self._manager, self)
        worker.snapshot_ready.connect(self._on_snapshot_ready)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(self._on_scan_finished)
        self._scan_worker = worker
        worker.start()

    def _on_snapshot_ready(self, snapshot: object) -> None:
        self._scanning = False
        self._hide_busy()
        self.refresh_button.setEnabled(True)
        self.import_button.setEnabled(True)
        root_path, models, manual_dirs = snapshot  # type: ignore[misc]
        self._apply_snapshot(root_path, list(models), tuple(manual_dirs))
        self.status_message.emit(
            f"本地模型库 · 已扫描 {len(self._models)} 个模型"
        )

    def _on_scan_failed(self, message: str) -> None:
        self._scanning = False
        self._hide_busy()
        self.refresh_button.setEnabled(True)
        self.import_button.setEnabled(True)
        self._show_error(f"读取本地模型失败：{message}")
        self.status_message.emit("本地模型库 · 扫描失败")

    def _on_scan_finished(self) -> None:
        worker = self._scan_worker
        if worker is not None:
            worker.deleteLater()
        self._scan_worker = None

    def _apply_snapshot(
        self,
        root_path: Path,
        models: list[LocalModel],
        manual_dirs: tuple[Path, ...],
    ) -> None:
        self._models = list(models)
        signature = tuple((str(model.path), int(model.size_bytes)) for model in models)
        if signature != self._last_signature:
            self._last_signature = signature
            self.models_changed.emit()
        self.path_label.setText(f"默认模型目录：{root_path}")
        self.path_label.setToolTip(str(root_path))
        if manual_dirs:
            self.manual_label.setText(
                f"已导入 {len(manual_dirs)} 个额外目录（鼠标悬停查看完整路径）"
            )
            self.manual_label.setToolTip("\n".join(str(path) for path in manual_dirs))
            self.manual_label.show()
        else:
            self.manual_label.hide()
            self.manual_label.setToolTip("")
        self.count_label.setText(f"{len(models)} 个模型")
        self._clear()

        if not models:
            self._render_empty()
            return

        for model in models:
            card = LibraryModelCard(model, self._content)
            card.open_requested.connect(self._open_model)
            card.delete_requested.connect(self._delete_model)
            self._layout.addWidget(card)
            self._cards.append(card)
        self._layout.addStretch(1)

    # ---------- 导入目录 ----------

    def _choose_import_dir(self) -> None:
        start = ""
        if self._manager.manual_dirs:
            start = str(self._manager.manual_dirs[-1])
        elif self._models:
            start = str(self._models[0].folder)
        chosen = QFileDialog.getExistingDirectory(
            self, "选择存放 GGUF 的文件夹", start
        )
        if not chosen:
            return
        try:
            self._manager.add_manual_dir(chosen)
        except Exception as exc:  # noqa: BLE001 - 配置/目录异常只提示，不崩溃
            QMessageBox.warning(
                self,
                "导入失败",
                f"无法导入目录：\n{chosen}\n\n{exc}",
            )
            return
        self.refresh()

    # ---------- 空状态 / 错误 ----------

    def _render_empty(self) -> None:
        widget = QWidget(self._content)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addStretch(1)

        self.empty_label = QLabel(EMPTY_TEXT)
        self.empty_label.setObjectName("libraryEmpty")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)

        hint = QLabel(EMPTY_HINT)
        hint.setObjectName("libraryHint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(hint)
        layout.addStretch(1)

        self._layout.addWidget(widget, 1)

    def _clear(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # 先隐藏再延迟删除，避免旧空状态在布局重排瞬间透出
                widget.hide()
                widget.deleteLater()
        self._cards.clear()
        self.empty_label = None

    def _show_error(self, message: str) -> None:
        self._clear()
        self.error_banner.setText(f"⚠️ {message}")
        self.error_banner.show()
        self.count_label.setText("扫描失败")
        self._models = []

    # ---------- 操作 ----------

    def _open_model(self, model: LocalModel) -> None:
        try:
            os.startfile(str(model.folder))  # type: ignore[attr-defined]
        except OSError as exc:
            QMessageBox.warning(
                self,
                "无法打开文件夹",
                f"{model.folder}\n\n{exc}",
            )

    def _delete_model(self, model: LocalModel) -> None:
        if not self._ask_delete(model):
            return
        try:
            self._manager.delete_model(model.path)
        except Exception as exc:  # noqa: BLE001 - 显示失败原因，不崩溃
            QMessageBox.warning(
                self,
                "删除失败",
                f"无法删除模型：\n{model.path}\n\n{exc}",
            )
            self.refresh()
            return
        self.refresh()

    def _ask_delete(self, model: LocalModel) -> bool:
        dialog = QMessageBox(self)
        dialog.setWindowTitle("删除本地模型")
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setText(
            f"确定要删除「{model.name}」吗？\n\n"
            f"{model.path}\n\n"
            "文件会从磁盘永久删除，操作不可恢复。"
        )
        delete_button = dialog.addButton("删除", QMessageBox.ButtonRole.DestructiveRole)
        cancel_button = dialog.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel_button)
        dialog.exec()
        return dialog.clickedButton() is delete_button

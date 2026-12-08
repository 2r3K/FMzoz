r"""远程仓库多 GGUF 版本选择框。"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

__all__ = ["GGUFSelectionDialog", "ask_gguf_variant"]


def _format_size(size_bytes: int) -> str:
    size = max(0.0, float(size_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}" if unit not in {"B"} else f"{int(size)} B"
        size /= 1024
    return f"{size:.2f} TB"


class GGUFSelectionDialog(QDialog):
    """检测到多个 GGUF 时，让用户明确选择要下载的版本。"""

    def __init__(
        self,
        repo_id: str,
        variants: list[dict[str, Any]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._variants = variants
        if parent is not None and parent.styleSheet():
            # 主窗口的 QSS 不会自动级联到独立顶层对话框，这里显式继承深色主题。
            self.setStyleSheet(parent.styleSheet())
        self.setWindowTitle("选择 GGUF 版本")
        self.setModal(True)
        self.resize(560, 390)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(10)

        title = QLabel("检测到多个 GGUF 文件，请选择要下载的版本")
        title.setObjectName("ggufDialogTitle")
        title.setWordWrap(True)
        layout.addWidget(title)

        repo = QLabel(f"仓库：{repo_id}")
        repo.setObjectName("ggufDialogRepo")
        repo.setWordWrap(True)
        layout.addWidget(repo)

        self.list_widget = QListWidget(self)
        self.list_widget.setObjectName("ggufVariantList")
        self.list_widget.setAlternatingRowColors(True)
        for variant in variants:
            files = variant.get("files") or []
            file_count = int(variant.get("file_count") or len(files))
            size = _format_size(int(variant.get("size") or 0))
            quant = str(variant.get("quant") or "GGUF")
            suffix = f" · {file_count} 个分片" if file_count > 1 else ""
            item = QListWidgetItem(f"{quant}  ·  {size}{suffix}")
            item.setToolTip("\n".join(str(name) for name in files))
            self.list_widget.addItem(item)
        layout.addWidget(self.list_widget, 1)

        self.detail = QLabel("")
        self.detail.setObjectName("ggufDialogDetail")
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.detail)

        buttons = QDialogButtonBox(self)
        self.download_button = buttons.addButton(
            "下载此版本", QDialogButtonBox.ButtonRole.AcceptRole
        )
        self.cancel_button = buttons.addButton(
            "取消", QDialogButtonBox.ButtonRole.RejectRole
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.list_widget.currentRowChanged.connect(self._update_detail)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self.accept())
        if variants:
            self.list_widget.setCurrentRow(0)

    @property
    def selected_variant(self) -> dict[str, Any] | None:
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._variants):
            return self._variants[row]
        return None

    def _update_detail(self, row: int) -> None:
        if not (0 <= row < len(self._variants)):
            self.detail.setText("")
            return
        variant = self._variants[row]
        files = [str(name) for name in variant.get("files") or []]
        self.detail.setText("将下载：\n" + "\n".join(files))


def ask_gguf_variant(
    parent: QWidget | None,
    repo_id: str,
    variants: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """弹窗并返回用户选中的版本；取消返回 ``None``。"""
    dialog = GGUFSelectionDialog(repo_id, variants, parent)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.selected_variant

r"""本地知识库文件夹选择弹窗：10 个固定槽位，支持选择 / 清除。"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ...core.knowledge import MAX_FOLDERS

__all__ = ["KnowledgeDialog", "ask_knowledge_dirs"]

WARNING_TEXT = (
    "⚠️ 目前仅支持 .txt、.md、.pdf 格式的文本文件。"
    "不支持图片、视频或表格格式。"
)


class KnowledgeDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        folders: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("本地知识库")
        self.setModal(True)
        self.setObjectName("knowledgeDialog")
        self.resize(760, 610)
        self._paths: list[str] = [""] * MAX_FOLDERS
        self._rows: list[QLineEdit] = []
        self._build_ui()
        self.set_paths(folders or ())

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(10)

        title = QLabel("📁 本地知识库")
        title.setObjectName("knowledgeDialogTitle")
        layout.addWidget(title)

        hint = QLabel(
            "选择存放资料的文件夹。软件会在本地读取文本并切片，"
            "提问时自动检索相关段落；文件不会上传。"
        )
        hint.setObjectName("knowledgeDialogHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        scroll = QScrollArea(self)
        scroll.setObjectName("knowledgeScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        content.setObjectName("knowledgeScrollContent")
        rows = QVBoxLayout(content)
        rows.setContentsMargins(2, 4, 2, 4)
        rows.setSpacing(7)
        for index in range(MAX_FOLDERS):
            row = QHBoxLayout()
            row.setSpacing(8)
            number = QLabel(f"{index + 1:02d}")
            number.setObjectName("knowledgeSlotNumber")
            number.setFixedWidth(28)
            row.addWidget(number)

            edit = QLineEdit()
            edit.setObjectName("knowledgePath")
            edit.setReadOnly(True)
            edit.setPlaceholderText("未选择文件夹")
            self._rows.append(edit)
            row.addWidget(edit, 1)

            choose = QPushButton("选择")
            choose.setObjectName("chatSecondaryButton")
            choose.setCursor(Qt.CursorShape.PointingHandCursor)
            choose.setFixedWidth(64)
            choose.clicked.connect(
                lambda _checked=False, i=index: self._choose(i)
            )
            row.addWidget(choose)

            clear = QPushButton("清除")
            clear.setObjectName("knowledgeClearButton")
            clear.setCursor(Qt.CursorShape.PointingHandCursor)
            clear.setFixedWidth(58)
            clear.clicked.connect(
                lambda _checked=False, i=index: self._clear(i)
            )
            row.addWidget(clear)
            rows.addLayout(row)
        rows.addStretch(1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        warning = QLabel(WARNING_TEXT)
        warning.setObjectName("knowledgeWarning")
        warning.setWordWrap(True)
        warning.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(warning)

        counter = QLabel(f"最多 {MAX_FOLDERS} 个文件夹 · 只读取文本，不修改原文件")
        counter.setObjectName("knowledgeCounter")
        layout.addWidget(counter)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("取消")
        cancel.setObjectName("chatSecondaryButton")
        cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        save = QPushButton("保存")
        save.setObjectName("chatPrimaryButton")
        save.setCursor(Qt.CursorShape.PointingHandCursor)
        save.setDefault(True)
        save.clicked.connect(self.accept)
        buttons.addWidget(save)
        layout.addLayout(buttons)

    # ------------------------------------------------------------------
    # 数据
    # ------------------------------------------------------------------

    @property
    def slot_count(self) -> int:
        return MAX_FOLDERS

    def path_at(self, index: int) -> str:
        return self._paths[index] if 0 <= index < len(self._paths) else ""

    def paths(self) -> list[str]:
        return [path for path in self._paths if path]

    def set_paths(self, folders) -> None:
        self._paths = [""] * MAX_FOLDERS
        for index, folder in enumerate(list(folders)[:MAX_FOLDERS]):
            value = str(folder or "").strip()
            self._paths[index] = value
            self._rows[index].setText(value)
            self._rows[index].setToolTip(value)
        for index in range(len(self._paths)):
            self._rows[index].setText(self._paths[index])
            self._rows[index].setToolTip(self._paths[index])
            self._rows[index].setCursorPosition(0)

    def _choose(self, index: int) -> None:
        current = self._paths[index]
        start = current if current and Path(current).is_dir() else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self,
            f"选择第 {index + 1} 个知识库文件夹",
            start,
        )
        if not chosen:
            return
        chosen_path = str(Path(chosen).resolve())
        if any(
            path and Path(path).resolve() == Path(chosen_path)
            for path in self._paths
        ):
            QMessageBox.information(self, "本地知识库", "该文件夹已经添加过了。")
            return
        self._paths[index] = chosen_path
        self._rows[index].setText(chosen_path)
        self._rows[index].setToolTip(chosen_path)

    def _clear(self, index: int) -> None:
        self._paths[index] = ""
        self._rows[index].clear()
        self._rows[index].setToolTip("")


def ask_knowledge_dirs(
    parent: QWidget | None,
    folders: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], bool]:
    dialog = KnowledgeDialog(parent, folders)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.paths(), True
    return list(folders or []), False

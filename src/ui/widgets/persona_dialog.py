r"""自定义角色提示词输入框（中文按钮，避免 QInputDialog 英文按钮）。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

__all__ = ["PersonaPromptDialog", "ask_persona_prompt"]


class PersonaPromptDialog(QDialog):
    def __init__(
        self,
        parent: QWidget | None = None,
        initial: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("自定义角色")
        self.setModal(True)
        self.setObjectName("personaPromptDialog")
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(10)

        title = QLabel("🎭 自定义角色")
        title.setObjectName("personaDialogTitle")
        layout.addWidget(title)

        hint = QLabel("请输入系统提示词，它会被注入到每轮对话的最前面：")
        hint.setObjectName("personaDialogHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.editor = QPlainTextEdit(self)
        self.editor.setObjectName("personaPromptEditor")
        self.editor.setPlaceholderText(
            "例如：你是一位擅长用比喻解释复杂概念的物理老师。回答要生动、简短。"
        )
        self.editor.setPlainText(initial)
        self.editor.setFixedHeight(150)
        layout.addWidget(self.editor)

        note = QLabel("提示：角色提示词只保存在本机配置中，不会上传。")
        note.setObjectName("personaDialogNote")
        note.setWordWrap(True)
        layout.addWidget(note)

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

    def prompt(self) -> str:
        return self.editor.toPlainText().strip()


def ask_persona_prompt(
    parent: QWidget | None,
    initial: str = "",
) -> tuple[str, bool]:
    dialog = PersonaPromptDialog(parent, initial)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return dialog.prompt(), True
    return "", False

r"""全局未捕获异常处理与“中箭”错误弹窗。"""

from __future__ import annotations

import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

__all__ = [
    "BUTTON_EXIT",
    "BUTTON_OPEN",
    "CRASH_MESSAGE",
    "CRASH_TITLE",
    "CrashDialog",
    "handle_uncaught_exception",
    "install_excepthook",
    "write_exception_log",
]

CRASH_TITLE = "发生了一点小意外"
CRASH_MESSAGE = (
    "软件的右腿膝盖上突然中了一箭，"
    "请点击下方按钮查看发生了什么并提交给开发者。"
)
BUTTON_OPEN = "《按钮》"
BUTTON_EXIT = "《退出》"

_handling = False


def _style_sheet() -> str:
    path = Path(__file__).with_name("style.qss")
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def write_exception_log(
    log_file: str | Path,
    exc_type,
    exc_value,
    exc_tb,
    *,
    context: str = "未捕获的异常",
) -> Path:
    """把完整 traceback 写入日志；主日志不可写时退到临时目录。"""
    primary = Path(log_file).expanduser()
    candidates = [primary, Path(tempfile.gettempdir()) / "fmzoz-crash.log"]
    text_traceback = "".join(
        traceback.format_exception(exc_type, exc_value, exc_tb)
    )
    header = (
        f"\n\n===== {datetime.now():%Y-%m-%d %H:%M:%S} {context} =====\n"
        f"Python: {sys.version}\n"
        f"Executable: {sys.executable}\n"
    )
    for candidate in candidates:
        try:
            candidate.parent.mkdir(parents=True, exist_ok=True)
            with candidate.open("a", encoding="utf-8") as handle:
                handle.write(header)
                handle.write(text_traceback)
                handle.flush()
            return candidate
        except OSError:
            continue
    return primary


def _open_log(path: Path) -> bool:
    try:
        if os.name == "nt":
            os.startfile(str(path))  # type: ignore[attr-defined]
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        return True
    except OSError:
        return False


class CrashDialog(QDialog):
    """未捕获异常时显示的“中箭”弹窗。按钮行为保持字面意思。"""

    def __init__(
        self,
        log_file: str | Path,
        *,
        exception_text: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._log_file = Path(log_file)
        self._exiting = False
        self._opened = False

        style = _style_sheet()
        if style:
            self.setStyleSheet(style)
        self.setWindowTitle(CRASH_TITLE)
        self.setWindowIcon(QApplication.windowIcon())
        self.setModal(True)
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(560)
        self.setMaximumWidth(700)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(14)
        icon = QLabel("!")
        icon.setObjectName("crashIcon")
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFixedSize(46, 46)
        header.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)

        title_box = QVBoxLayout()
        title_box.setSpacing(5)
        title = QLabel(CRASH_TITLE)
        title.setObjectName("crashTitle")
        title_box.addWidget(title)
        subtitle = QLabel("未捕获的异常")
        subtitle.setObjectName("crashSubtitle")
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        layout.addLayout(header)

        message = QLabel(CRASH_MESSAGE)
        message.setObjectName("crashBody")
        message.setWordWrap(True)
        message.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(message)

        if exception_text:
            exception = QLabel(exception_text)
            exception.setObjectName("crashException")
            exception.setWordWrap(True)
            exception.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
            )
            layout.addWidget(exception)

        log_box = QFrame(self)
        log_box.setObjectName("crashLogBox")
        log_layout = QVBoxLayout(log_box)
        log_layout.setContentsMargins(12, 9, 12, 9)
        log_layout.setSpacing(4)
        log_caption = QLabel("完整错误已写入日志，可复制后发给开发者：")
        log_caption.setObjectName("crashLogCaption")
        log_caption.setWordWrap(True)
        log_layout.addWidget(log_caption)
        self.log_path_label = QLabel(str(self._log_file))
        self.log_path_label.setObjectName("crashLogPath")
        self.log_path_label.setWordWrap(True)
        self.log_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        log_layout.addWidget(self.log_path_label)
        layout.addWidget(log_box)

        self.hint_label = QLabel("“按钮”会打开日志；“退出”会关闭软件。")
        self.hint_label.setObjectName("crashHint")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addStretch(1)
        self.open_button = QPushButton(BUTTON_OPEN)
        self.open_button.setObjectName("crashOpenButton")
        self.open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_button.setMinimumWidth(112)
        self.open_button.clicked.connect(self._on_open_clicked)
        buttons.addWidget(self.open_button)

        self.exit_button = QPushButton(BUTTON_EXIT)
        self.exit_button.setObjectName("crashExitButton")
        self.exit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.exit_button.setMinimumWidth(112)
        self.exit_button.setDefault(True)
        self.exit_button.clicked.connect(self._graceful_exit)
        buttons.addWidget(self.exit_button)
        layout.addLayout(buttons)

        self.exit_button.setFocus()

    def _on_open_clicked(self) -> None:
        if _open_log(self._log_file):
            self._opened = True
            self.hint_label.setText("日志已打开。复制内容发给开发者即可。")
            return
        QMessageBox.warning(
            self,
            "打不开日志",
            f"无法自动打开日志，请手动复制这个路径：\n{self._log_file}",
        )

    def _graceful_exit(self) -> None:
        if self._exiting:
            return
        self._exiting = True
        app = QApplication.instance()
        if app is not None:
            app.exit(1)
        self.done(QDialog.DialogCode.Rejected)

    def reject(self) -> None:  # noqa: N802 - Qt 命名
        self._graceful_exit()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 命名
        self._graceful_exit()
        event.accept()


def _show_crash_dialog(log_file: Path, exception_text: str) -> None:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    dialog = CrashDialog(
        log_file,
        exception_text=exception_text,
    )
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    dialog.exec()


def handle_uncaught_exception(
    exc_type,
    exc_value,
    exc_tb,
    log_file: str | Path,
) -> None:
    """记录完整 traceback 并弹出“中箭”弹窗；重复调用不会递归弹窗。"""
    global _handling
    if _handling:
        traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)
        return
    _handling = True
    try:
        path = write_exception_log(
            log_file, exc_type, exc_value, exc_tb, context="未捕获的异常"
        )
        traceback.print_exception(exc_type, exc_value, exc_tb, file=sys.stderr)
        print(f"[FMzoz] 完整日志：{path}", file=sys.stderr)
        exception_text = f"{getattr(exc_type, '__name__', 'Exception')}: {exc_value}"
        try:
            _show_crash_dialog(path, exception_text)
        except Exception:  # noqa: BLE001 - 弹窗失败也要留下日志
            try:
                QMessageBox.critical(
                    None,
                    CRASH_TITLE,
                    f"{CRASH_MESSAGE}\n\n日志文件：\n{path}",
                )
            except Exception:
                pass
    finally:
        _handling = False


def install_excepthook(log_file: str | Path) -> None:
    """安装全局 sys.excepthook。"""

    def hook(exc_type, exc_value, exc_tb) -> None:
        handle_uncaught_exception(exc_type, exc_value, exc_tb, log_file)

    sys.excepthook = hook

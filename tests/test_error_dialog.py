r"""未捕获异常弹窗与日志测试（offscreen）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QDialog, QLabel  # noqa: E402

import src.ui.error_dialog as error_ui  # noqa: E402
from src.ui.error_dialog import (  # noqa: E402
    BUTTON_EXIT,
    BUTTON_OPEN,
    CRASH_MESSAGE,
    CRASH_TITLE,
    CrashDialog,
    handle_uncaught_exception,
    write_exception_log,
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def _exception_info():
    try:
        raise ValueError("测试异常：膝盖中箭")
    except ValueError:
        return sys.exc_info()


def test_crash_dialog_copy_and_buttons(app: QApplication, tmp_path: Path) -> None:
    log = tmp_path / "fmzoz.log"
    dialog = CrashDialog(log, exception_text="ValueError: 测试异常")

    assert dialog.windowTitle() == CRASH_TITLE
    title = dialog.findChild(QLabel, "crashTitle")
    body = dialog.findChild(QLabel, "crashBody")
    summary = dialog.findChild(QLabel, "crashException")
    assert title is not None and title.text() == CRASH_TITLE
    assert body is not None and body.text() == CRASH_MESSAGE
    assert summary is not None and "ValueError" in summary.text()
    assert dialog.open_button.text() == BUTTON_OPEN
    assert dialog.exit_button.text() == BUTTON_EXIT
    assert str(log) in dialog.log_path_label.text()


def test_open_log_button_uses_startfile(
    app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "fmzoz.log"
    log.write_text("traceback", encoding="utf-8")
    opened: list[str] = []
    monkeypatch.setattr(
        error_ui.os,
        "startfile",
        lambda target: opened.append(target),
        raising=False,
    )
    dialog = CrashDialog(log)

    dialog.open_button.click()

    assert opened == [str(log)]
    assert "日志已打开" in dialog.hint_label.text()


def test_exit_button_closes_and_sets_rejected(
    app: QApplication, tmp_path: Path
) -> None:
    dialog = CrashDialog(tmp_path / "fmzoz.log")

    dialog.exit_button.click()

    assert dialog.result() == QDialog.DialogCode.Rejected


def test_write_exception_log_contains_full_traceback(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "fmzoz.log"
    exc_info = _exception_info()

    path = write_exception_log(log, *exc_info)

    text = path.read_text(encoding="utf-8")
    assert "Traceback (most recent call last)" in text
    assert "ValueError: 测试异常：膝盖中箭" in text
    assert "未捕获的异常" in text
    assert "Python:" in text


def test_handle_uncaught_exception_logs_and_shows_dialog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "fmzoz.log"
    shown: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        error_ui,
        "_show_crash_dialog",
        lambda path, text: shown.append((path, text)),
    )

    handle_uncaught_exception(*_exception_info(), log)

    assert shown
    path, text = shown[0]
    assert path == log
    assert "ValueError" in text
    assert "Traceback" in log.read_text(encoding="utf-8")

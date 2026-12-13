r"""知识库弹窗：10 个槽位、选择/清除与格式警告。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

import src.ui.widgets.knowledge_dialog as knowledge_dialog_module  # noqa: E402
from src.ui.widgets.knowledge_dialog import (  # noqa: E402
    WARNING_TEXT,
    KnowledgeDialog,
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def test_dialog_has_ten_slots_and_red_format_warning(app: QApplication) -> None:
    dialog = KnowledgeDialog(None, [])
    assert dialog.slot_count == 10
    assert all(dialog.path_at(index) == "" for index in range(10))
    assert "仅支持" in WARNING_TEXT
    assert "不支持图片" in WARNING_TEXT
    assert "pdf" in WARNING_TEXT
    dialog.close()


def test_dialog_selects_and_clears_folder(
    app: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    choices = iter([str(first), str(second)])
    monkeypatch.setattr(
        knowledge_dialog_module.QFileDialog,
        "getExistingDirectory",
        lambda *args, **kwargs: next(choices),
    )

    dialog = KnowledgeDialog(None, [])
    dialog._choose(0)
    dialog._choose(1)
    assert dialog.paths() == [str(first), str(second)]

    dialog._clear(0)
    assert dialog.paths() == [str(second)]
    dialog.close()


def test_dialog_caps_at_ten_paths(app: QApplication, tmp_path: Path) -> None:
    dirs = []
    for index in range(12):
        folder = tmp_path / f"d{index}"
        folder.mkdir()
        dirs.append(str(folder))

    dialog = KnowledgeDialog(None, dirs)
    assert len(dialog.paths()) == 10
    dialog.close()

r"""像素图标 PNG -> 多尺寸 ICO 转换测试。"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtGui import QColor, QImage  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import build  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def _write_png(path: Path, size: int = 512) -> Path:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(QColor("#e00000"))
    for x in range(size // 4, size * 3 // 4):
        for y in range(size // 4, size * 3 // 4):
            image.setPixelColor(x, y, QColor("#30a0ff"))
    assert image.save(str(path), "PNG")
    return path


def test_generate_icon_from_png_has_all_sizes(
    app: QApplication, tmp_path: Path
) -> None:
    source = _write_png(tmp_path / "icon.png")
    target = tmp_path / "icon.ico"

    build.generate_icon_from_png(source, target)

    data = target.read_bytes()
    reserved, kind, count = struct.unpack_from("<HHH", data, 0)
    assert (reserved, kind) == (0, 1)
    assert count == len(build.ICON_SIZES)
    sizes = []
    for index in range(count):
        width, height = struct.unpack_from("<BB", data, 6 + 16 * index)
        sizes.append(256 if width == 0 else width)
    assert sizes == list(build.ICON_SIZES)


def test_shipped_icon_png_and_ico_exist() -> None:
    assert build.PNG_ICON.is_file(), "assets/icon.png 应作为图标源文件保留"
    assert build.ICON.is_file()
    data = build.ICON.read_bytes()
    _, _, count = struct.unpack_from("<HHH", data, 0)
    assert count == len(build.ICON_SIZES)

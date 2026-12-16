"""V2.1.0 文档翻译纯逻辑测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.translation import (
    TranslationError,
    is_supported_text_file,
    read_text_file,
    split_text,
)


def test_supported_extensions_are_case_insensitive() -> None:
    assert is_supported_text_file("a.txt")
    assert is_supported_text_file("A.MD")
    assert not is_supported_text_file("a.docx")
    assert not is_supported_text_file("a.pdf")


def test_read_utf8_and_gb18030(tmp_path: Path) -> None:
    utf8 = tmp_path / "utf8.txt"
    utf8.write_bytes("你好，世界\nHello".encode("utf-8"))
    assert read_text_file(utf8) == "你好，世界\nHello"

    gbk = tmp_path / "gbk.txt"
    gbk.write_bytes("中文编码测试".encode("gb18030"))
    assert read_text_file(gbk) == "中文编码测试"


def test_read_utf16_bom(tmp_path: Path) -> None:
    target = tmp_path / "utf16.md"
    target.write_bytes("UTF-16 文档".encode("utf-16"))
    assert read_text_file(target) == "UTF-16 文档"


def test_read_missing_file_raises_translation_error(tmp_path: Path) -> None:
    with pytest.raises(TranslationError, match="无法读取文件"):
        read_text_file(tmp_path / "missing.txt")


def test_split_text_keeps_all_characters_and_limit() -> None:
    text = ("第一段。" * 180) + "\n\n" + ("second paragraph. " * 90)
    chunks = split_text(text, max_chars=1000)

    assert chunks
    assert all(0 < len(chunk) <= 1000 for chunk in chunks)
    assert "".join(chunks) == text


def test_split_text_empty_and_invalid_limit() -> None:
    assert split_text("") == []
    with pytest.raises(ValueError):
        split_text("x", max_chars=0)

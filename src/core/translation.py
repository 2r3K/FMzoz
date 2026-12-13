r"""文档翻译的纯逻辑：编码识别、分段与固定系统提示词。

UI 只负责选文件/展示进度，文本读取和分段集中在这里，便于单独测试。
"""

from __future__ import annotations

from pathlib import Path

__all__ = [
    "NO_MODEL_MESSAGE",
    "SUPPORTED_SUFFIXES",
    "TRANSLATION_SYSTEM_PROMPT",
    "TranslationError",
    "UNSUPPORTED_FILE_MESSAGE",
    "is_supported_text_file",
    "read_text_file",
    "split_text",
]

SUPPORTED_SUFFIXES = frozenset({".txt", ".md"})
TRANSLATION_SYSTEM_PROMPT = (
    "你是一个专业的翻译引擎，请直接将以下文本翻译成简体中文"
    "（如果是中文则翻译成英文），只输出翻译结果，不要任何废话。"
)
NO_MODEL_MESSAGE = "请先在上方加载一个模型再使用工具"
UNSUPPORTED_FILE_MESSAGE = (
    "目前仅支持纯文本(.txt, .md)翻译。"
    "请将您的文档内容复制到 txt 文件中后再试。"
)


class TranslationError(ValueError):
    """文档读取/翻译失败；消息可直接展示给用户。"""


def is_supported_text_file(path: str | Path) -> bool:
    """仅 .txt / .md，大小写不敏感。"""
    try:
        return Path(path).suffix.lower() in SUPPORTED_SUFFIXES
    except (TypeError, ValueError):
        return False


def read_text_file(path: str | Path) -> str:
    """读取纯文本，优先 UTF-8，兼容常见中文 GB18030 / UTF-16 BOM。"""
    file_path = Path(path)
    try:
        raw = file_path.read_bytes()
    except OSError as exc:
        raise TranslationError(f"无法读取文件：{exc}") from exc

    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise TranslationError("文件编码无法识别，请另存为 UTF-8 后重试") from exc

    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError as exc:
            raise TranslationError("文件编码无法识别，请另存为 UTF-8 后重试") from exc

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        pass

    try:
        return raw.decode("gb18030")
    except UnicodeDecodeError:
        pass

    raise TranslationError("文件编码无法识别，请另存为 UTF-8 后重试")


def split_text(text: str, max_chars: int = 1000) -> list[str]:
    """按段落/换行/句号优先切分，保证每段不超过 ``max_chars``。

    返回的片段按顺序拼接后与原文完全一致（不会丢失换行或标点）。
    """
    if max_chars <= 0:
        raise ValueError("max_chars 必须大于 0")
    if not text:
        return []

    chunks: list[str] = []
    remaining = text
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        cut = -1
        for separator in ("\n\n", "\n", "。", "！", "？", "；", ". ", "! ", "? "):
            index = window.rfind(separator)
            if index >= max_chars // 2:
                cut = index + len(separator)
                break
        if cut <= 0:
            cut = max_chars
        chunks.append(remaining[:cut])
        remaining = remaining[cut:]
    if remaining:
        chunks.append(remaining)
    return chunks

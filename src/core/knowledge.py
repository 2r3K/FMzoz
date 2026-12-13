r"""轻量本地知识库：文本切片 + 关键字检索 + Prompt 注入。

不引入向量数据库或 embedding 模型，适合 CPU / 小显存用户：

- 支持 ``.txt`` / ``.md`` / ``.pdf``（PDF 用 pypdf 提取文本）；
- 最多 10 个文件夹，路径保存在设置中；
- 每个文件按 500 字符切片，全部放在内存列表；
- 检索使用包含匹配 + 中文二元组 + 英文词频，返回最相关的若干片段。

这是“够用就好”的 RAG：不追求语义召回，但零额外模型、零 GPU 占用。
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

__all__ = [
    "CHUNK_SIZE",
    "MAX_FOLDERS",
    "RAG_PROMPT_TEMPLATE",
    "KnowledgeChunk",
    "KnowledgeLoadResult",
    "LocalKnowledgeBase",
    "build_rag_prompt",
]

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}
MAX_FOLDERS = 10
CHUNK_SIZE = 500
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_CHUNKS = 20_000
RAG_PROMPT_TEMPLATE = (
    "请基于以下本地知识库内容回答用户的问题。如果知识库中没有答案，请如实说明。\n"
    "[知识库内容]：{context}\n\n"
    "[用户问题]：{question}"
)

_CN_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-z0-9_]{2,}")


@dataclass(frozen=True)
class KnowledgeChunk:
    text: str
    source: str
    folder: str
    index: int

    @property
    def source_name(self) -> str:
        return Path(self.source).name


@dataclass
class KnowledgeLoadResult:
    folders: tuple[str, ...] = ()
    files: int = 0
    chunks: int = 0
    skipped_files: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.chunks > 0


class LocalKnowledgeBase:
    """内存型知识库；load() 扫描，search() 检索。"""

    def __init__(
        self,
        folders: Iterable[str] | None = None,
        *,
        chunk_size: int = CHUNK_SIZE,
        max_folders: int = MAX_FOLDERS,
    ) -> None:
        self.chunk_size = max(20, int(chunk_size))
        self.max_folders = max(1, int(max_folders))
        self._folders: list[str] = []
        self._chunks: list[KnowledgeChunk] = []
        self._result = KnowledgeLoadResult()
        self.set_folders(folders or ())

    @property
    def folders(self) -> tuple[str, ...]:
        return tuple(self._folders)

    @property
    def chunks(self) -> tuple[KnowledgeChunk, ...]:
        return tuple(self._chunks)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def enabled(self) -> bool:
        return bool(self._folders)

    @property
    def result(self) -> KnowledgeLoadResult:
        return self._result

    def set_folders(self, folders: Iterable[str]) -> int:
        """设置文件夹（去重、最多 10 个）；返回被截断的数量。"""
        normalized: list[str] = []
        seen: set[str] = set()
        for raw in folders:
            value = str(raw or "").strip()
            if not value:
                continue
            path = Path(value).expanduser()
            try:
                key = os.path.normcase(os.path.abspath(path))
            except OSError:
                key = value.lower()
            if key in seen:
                continue
            seen.add(key)
            normalized.append(str(path))
        self._folders = normalized[: self.max_folders]
        return max(0, len(normalized) - len(self._folders))

    def add_folder(self, folder: str) -> tuple[bool, str]:
        value = str(folder or "").strip()
        if not value:
            return False, "文件夹路径为空"
        if len(self._folders) >= self.max_folders:
            return False, f"最多只能添加 {self.max_folders} 个文件夹"
        path = Path(value).expanduser()
        if not path.is_dir():
            return False, "选择的文件夹不存在"
        if any(
            os.path.normcase(os.path.abspath(item))
            == os.path.normcase(os.path.abspath(path))
            for item in self._folders
        ):
            return False, "该文件夹已经在知识库中"
        self._folders.append(str(path))
        return True, ""

    def remove_folder(self, folder: str) -> bool:
        target = os.path.normcase(os.path.abspath(Path(folder).expanduser()))
        for index, item in enumerate(self._folders):
            if os.path.normcase(os.path.abspath(Path(item).expanduser())) == target:
                del self._folders[index]
                return True
        return False

    def clear(self) -> None:
        self._folders.clear()
        self._chunks.clear()
        self._result = KnowledgeLoadResult()

    # ------------------------------------------------------------------
    # 扫描 / 切片
    # ------------------------------------------------------------------

    def load(self) -> KnowledgeLoadResult:
        """扫描所有文件夹；跳过不支持的格式并汇总错误。"""
        chunks: list[KnowledgeChunk] = []
        files = 0
        skipped = 0
        errors: list[str] = []

        for folder_text in self._folders:
            folder = Path(folder_text)
            if not folder.is_dir():
                errors.append(f"文件夹不存在：{folder}")
                continue
            try:
                paths = sorted(
                    (
                        path
                        for path in folder.rglob("*")
                        if path.is_file()
                    ),
                    key=lambda item: str(item).lower(),
                )
            except OSError as exc:
                errors.append(f"无法读取文件夹 {folder}：{exc}")
                continue

            for path in paths:
                if len(chunks) >= MAX_CHUNKS:
                    errors.append(f"切片数量达到上限 {MAX_CHUNKS}，其余文件已跳过")
                    break
                suffix = path.suffix.lower()
                if suffix not in SUPPORTED_EXTENSIONS:
                    skipped += 1
                    continue
                try:
                    if path.stat().st_size > MAX_FILE_BYTES:
                        skipped += 1
                        errors.append(f"文件过大已跳过：{path.name}")
                        continue
                    text = self._read_file(path, suffix)
                except Exception as exc:  # noqa: BLE001 - 单个文件失败不拖垮整个库
                    errors.append(f"读取失败 {path.name}：{exc}")
                    continue
                files += 1
                for index, piece in enumerate(self._chunks_from_text(text)):
                    chunks.append(
                        KnowledgeChunk(
                            text=piece,
                            source=str(path),
                            folder=folder_text,
                            index=index,
                        )
                    )
                    if len(chunks) >= MAX_CHUNKS:
                        break

        self._chunks = chunks
        self._result = KnowledgeLoadResult(
            folders=tuple(self._folders),
            files=files,
            chunks=len(chunks),
            skipped_files=skipped,
            errors=errors[:20],
        )
        return self._result

    def _chunks_from_text(self, text: str) -> list[str]:
        normalized = re.sub(r"\s+", " ", text or "").strip()
        if not normalized:
            return []
        return [
            normalized[start : start + self.chunk_size].strip()
            for start in range(0, len(normalized), self.chunk_size)
            if normalized[start : start + self.chunk_size].strip()
        ]

    @staticmethod
    def _read_file(path: Path, suffix: str) -> str:
        if suffix == ".pdf":
            return _read_pdf(path)
        raw = path.read_bytes()
        for encoding in ("utf-8-sig", "gb18030", "utf-16"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------

    def search(self, query: str, *, top_k: int = 4) -> str:
        """关键词检索并拼接最相关片段；没有命中返回空串。"""
        question = (query or "").strip()
        if not question or not self._chunks:
            return ""

        lowered = question.lower()
        tokens = _tokens(lowered)
        if not tokens and not lowered:
            return ""

        scored: list[tuple[float, int, KnowledgeChunk]] = []
        for chunk in self._chunks:
            text = chunk.text.lower()
            score = 0.0
            if lowered in text:
                score += 8.0
            for token in tokens:
                count = text.count(token)
                if count:
                    score += (1.0 + math.log(count)) * (1.0 + min(len(token), 8) / 8.0)
            if score > 0:
                scored.append((score, chunk.index, chunk))

        if not scored:
            return ""
        scored.sort(key=lambda item: (-item[0], -item[1]))
        selected = scored[: max(1, int(top_k))]
        blocks: list[str] = []
        for position, (_score, _index, chunk) in enumerate(selected, start=1):
            blocks.append(
                f"【片段 {position} · {chunk.source_name}】\n{chunk.text}"
            )
        return "\n\n".join(blocks)


def build_rag_prompt(question: str, context: str) -> str:
    """按产品约定拼接 RAG Prompt；无上下文时返回空串。"""
    if not (context or "").strip():
        return ""
    return RAG_PROMPT_TEMPLATE.format(
        context=context.strip(),
        question=(question or "").strip(),
    )


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - requirements 已包含
        raise RuntimeError("缺少 pypdf，无法读取 PDF") from exc
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - 单页损坏继续读其他页
            pages.append("")
    return "\n".join(pages)


def _tokens(text: str) -> set[str]:
    tokens: set[str] = set(_WORD_RE.findall(text))
    for run in _CN_RUN_RE.findall(text):
        if len(run) <= 2:
            tokens.add(run)
        else:
            tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    return {token for token in tokens if len(token) >= 2}

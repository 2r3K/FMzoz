r"""全网模型搜索（纯数据层，不 import 任何 GUI 代码）。

数据源
------
- **Hugging Face**：``GET /api/models``，按 ``filter=gguf``、下载量倒序，
  先取 20 条；可用 ``hf_endpoint`` 指向官方站或国内镜像。
- **ModelScope（魔搭）**：``GET /openapi/v1/models``，按下载量倒序取候选，
  再筛出带 GGUF 标记的仓库，最多 20 条。

仓库文件树
----------
只有用户真正点击“下载”时才读取文件树：

- HF：``GET /api/models/{repo_id}/tree/main?recursive=true``
- ModelScope：``HubApi.get_model_files(repo_id, revision="master")``

返回结果统一为普通 ``dict``，便于跨线程传递；网络错误统一抛
:class:`RemoteSearchError`，UI 只需展示 ``网络请求失败，请稍后再试``。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable
from urllib.parse import parse_qs, quote, urlparse

__all__ = [
    "GGUFVariant",
    "HF_ENDPOINT",
    "HF_MIRROR_ENDPOINT",
    "MODELSCOPE_ENDPOINT",
    "NETWORK_ERROR_MESSAGE",
    "NoGGUFFilesError",
    "RemoteFeed",
    "RemoteFeedPage",
    "RemotePage",
    "RemoteSearchError",
    "RemoteSearcher",
    "SOURCE_HF",
    "SOURCE_LABELS",
    "SOURCE_MODELSCOPE",
    "TECH_TAGS",
    "TECH_TAG_BY_KEY",
    "TECH_TAG_LABELS",
    "TechTag",
    "build_search_text",
    "detect_tech_tags",
    "group_gguf_variants",
    "normalise_tech_tags",
    "tech_tag_labels",
]

HF_ENDPOINT = "https://huggingface.co"
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
MODELSCOPE_ENDPOINT = "https://modelscope.cn"

SOURCE_HF = "huggingface"
SOURCE_MODELSCOPE = "modelscope"
SOURCE_LABELS = {
    SOURCE_HF: "HuggingFace",
    SOURCE_MODELSCOPE: "ModelScope",
}

NETWORK_ERROR_MESSAGE = "网络请求失败，请稍后再试"
MAX_REMOTE_RESULTS = 20


@dataclass(frozen=True)
class TechTag:
    """一个面向普通用户的技术标签。

    ``label`` 是 UI 上展示的中文；``keywords`` 用于识别仓库名/API tags；
    ``query_terms`` 会拼进搜索参数，采用英文社区最常用的写法。
    """

    key: str
    label: str
    keywords: tuple[str, ...]
    query_terms: tuple[str, ...]


# 顺序即 UI 胶囊/卡片标签的展示顺序。
TECH_TAGS: tuple[TechTag, ...] = (
    TechTag("distill", "蒸馏", ("distill", "distillation"), ("distill",)),
    TechTag("quantized", "量化", ("gguf", "quantized", "quantization"), ("GGUF",)),
    TechTag("pruned", "剪枝", ("pruned", "pruning", "sparse"), ("pruned",)),
    TechTag(
        "full_finetune",
        "全量微调",
        ("full-finetune", "full_finetune", "full finetune", "finetune", "fine-tune"),
        ("finetune",),
    ),
    TechTag("lora", "LoRA微调", ("lora", "qlora"), ("lora",)),
    TechTag("instruct", "指令微调", ("instruct", "chat"), ("instruct",)),
)
TECH_TAG_BY_KEY = {tag.key: tag for tag in TECH_TAGS}
TECH_TAG_LABELS = {tag.key: tag.label for tag in TECH_TAGS}
_TECH_TAG_BY_LABEL = {tag.label.lower(): tag.key for tag in TECH_TAGS}
_TECH_TAG_BY_KEY_LOWER = {tag.key.lower(): tag.key for tag in TECH_TAGS}


def normalise_tech_tags(tags: Iterable[object] | None) -> tuple[str, ...]:
    """把中文标签、英文 key 或 :class:`TechTag` 统一成去重后的 key 元组。"""
    result: list[str] = []
    for item in tags or ():
        key = getattr(item, "key", item)
        text = str(key or "").strip()
        if not text:
            continue
        normalised = _TECH_TAG_BY_KEY_LOWER.get(text.lower())
        if normalised is None:
            normalised = _TECH_TAG_BY_LABEL.get(text.lower())
        if normalised and normalised not in result:
            result.append(normalised)
    return tuple(result)


def tech_tag_labels(tags: Iterable[object] | None) -> tuple[str, ...]:
    """把标签 key 转成中文展示名（按 TECH_TAGS 顺序）。"""
    labels: list[str] = []
    for key in normalise_tech_tags(tags):
        label = TECH_TAG_LABELS[key]
        if label not in labels:
            labels.append(label)
    return tuple(labels)


def _query_terms(tags: Iterable[object] | None) -> tuple[str, ...]:
    terms: list[str] = []
    seen: set[str] = set()
    for key in normalise_tech_tags(tags):
        for term in TECH_TAG_BY_KEY[key].query_terms:
            lowered = term.lower()
            if lowered not in seen:
                seen.add(lowered)
                terms.append(term)
    return tuple(terms)


def build_search_text(
    query: str,
    tech_tags: Iterable[object] | None = None,
    *,
    source: str = SOURCE_HF,
) -> str:
    """把用户关键词与技术标签拼成 API 的 ``search`` 参数。

    HF 的全文搜索对 ``distill``、``lora`` 这类词支持较好；ModelScope 则在
    关键词后追加 GGUF 再本地筛选。这里始终保留用户输入，避免只搜英文标签
    导致结果过少。
    """
    text = (query or "").strip()
    if not text:
        return ""
    parts = [text]
    lowered = text.lower()
    for term in _query_terms(tech_tags):
        if term.lower() not in lowered:
            parts.append(term)
            lowered += f" {term.lower()}"
    if source == SOURCE_MODELSCOPE and "gguf" not in lowered:
        parts.append("GGUF")
    return " ".join(parts)


_TECH_PATTERNS = {
    "distill": re.compile(r"(?i)(?:^|[^a-z0-9])distill(?:ed|ation|ing)?(?:[^a-z0-9]|$)"),
    "pruned": re.compile(r"(?i)(?:^|[^a-z0-9])(?:pruned|pruning|sparse)(?:[^a-z0-9]|$)"),
    "full_finetune": re.compile(
        r"(?i)(?:^|[^a-z0-9])(?:full[-_ ]?finetun(?:e|ed|ing)|finetun(?:e|ed|ing))(?:[^a-z0-9]|$)"
    ),
    "lora": re.compile(r"(?i)(?:^|[^a-z0-9])(?:q?lora)(?:[^a-z0-9]|$)"),
    "instruct": re.compile(r"(?i)(?:^|[^a-z0-9])(?:instruct|chat)(?:[^a-z0-9]|$)"),
}
_QUANT_TAG_MARKERS = {
    "gguf",
    "library:gguf",
    "custom_tag:gguf",
    "quantized",
    "quantization",
    "awq",
    "gptq",
    "int4",
    "int8",
    "4bit",
    "8bit",
}
_QUANT_NAME_RE = re.compile(
    r"(?i)(?:gguf|quantized|quantization|awq|gptq|int[48]|[48]bit|q[2-8](?:_|k|b|$))"
)


def detect_tech_tags(
    repo_id: str,
    tags: Iterable[object] | None = None,
) -> tuple[str, ...]:
    """从仓库名 + API tags 中识别技术标签，按 UI 顺序返回 key。"""
    name = str(repo_id or "")
    tag_text = " ".join(str(tag) for tag in (tags or ()) if str(tag).strip())
    haystack = f"{name} {tag_text}"
    lowered_tags = {str(tag).strip().lower() for tag in (tags or ())}

    result: list[str] = []
    if _TECH_PATTERNS["distill"].search(haystack):
        result.append("distill")

    # 所有 GGUF 结果本质上都是量化模型；仓库名/tag 带 GGUF 时也显示“量化”。
    if (
        lowered_tags & _QUANT_TAG_MARKERS
        or _QUANT_NAME_RE.search(name)
        or "gguf" in name.lower()
    ):
        result.append("quantized")

    if _TECH_PATTERNS["pruned"].search(haystack):
        result.append("pruned")

    has_lora = bool(_TECH_PATTERNS["lora"].search(haystack))
    has_explicit_full = any(
        token in lowered_tags
        for token in {"full-finetune", "full_finetune", "full finetune"}
    ) or bool(
        re.search(
            r"(?i)(?:^|[^a-z0-9])full[-_ ]?finetun(?:e|ed|ing)(?:[^a-z0-9]|$)",
            haystack,
        )
    )
    has_generic_finetune = bool(_TECH_PATTERNS["full_finetune"].search(haystack))
    if has_explicit_full or (has_generic_finetune and not has_lora):
        result.append("full_finetune")

    if has_lora:
        result.append("lora")

    if _TECH_PATTERNS["instruct"].search(haystack):
        result.append("instruct")

    return tuple(result)


class RemoteSearchError(RuntimeError):
    """网络、接口或返回格式异常；消息可直接展示给用户。"""

    def __init__(self, message: str = NETWORK_ERROR_MESSAGE) -> None:
        super().__init__(message)


class NoGGUFFilesError(RemoteSearchError):
    """仓库存在，但里面没有可下载的 .gguf 文件。"""

    def __init__(self, repo_id: str) -> None:
        super().__init__(f"{repo_id} 中没有可下载的 GGUF 文件")


@dataclass(frozen=True)
class RemotePage:
    """一个数据源的一页结果。"""

    items: tuple[dict[str, object], ...] = ()
    has_more: bool = False
    next_cursor: str | None = None
    next_page: int | None = None


@dataclass(frozen=True)
class RemoteFeedPage:
    """合并两个源之后，一次“加载更多”向 UI 返回的数据。"""

    items: tuple[dict[str, object], ...] = ()
    has_more: bool = False
    errors: tuple[str, ...] = ()
    total: int = 0


@dataclass(frozen=True)
class GGUFVariant:
    """仓库里的一个可选下载版本（分片文件会自动合并成一项）。"""

    files: tuple[str, ...]
    size_bytes: int
    quant: str

    @property
    def file_count(self) -> int:
        return len(self.files)

    @property
    def label(self) -> str:
        size = _format_size(self.size_bytes)
        if self.file_count > 1:
            return f"{self.quant} · {size} · {self.file_count} 个分片"
        return f"{self.quant} · {size}"

    def to_dict(self) -> dict[str, object]:
        return {
            "files": list(self.files),
            "size": self.size_bytes,
            "quant": self.quant,
            "file_count": self.file_count,
            "label": self.label,
        }


# ---------------------------------------------------------------------------
# 解析辅助
# ---------------------------------------------------------------------------

_QUANT_PATTERNS = (
    re.compile(r"(?i)(IQ\d+_[A-Z0-9_]+)"),
    re.compile(r"(?i)(Q\d+_K_[SML])"),
    re.compile(r"(?i)(Q\d+_K)"),
    re.compile(r"(?i)(Q\d+_\d)"),
    re.compile(r"(?i)(BF16|FP16|FP32|F16|F32|Q\d+)"),
)
_SHARD_RE = re.compile(
    r"^(?P<base>.+?)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$",
    re.IGNORECASE,
)


def _as_int(value: object) -> int:
    try:
        return max(0, int(value))  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0


def _as_tags(value: object) -> tuple[str, ...]:
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if isinstance(item, (str, int)))
    if isinstance(value, str) and value.strip():
        return (value.strip(),)
    return ()


def _format_size(size_bytes: int) -> str:
    size = max(0.0, float(size_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _detect_quant(names: Iterable[str]) -> str:
    joined = " ".join(str(name) for name in names)
    for pattern in _QUANT_PATTERNS:
        match = pattern.search(joined)
        if match:
            return match.group(1).upper()
    return "GGUF"


def _looks_like_gguf(repo_id: str, tags: Iterable[str]) -> bool:
    lowered = {str(tag).strip().lower() for tag in tags}
    return (
        any(tag in {"gguf", "library:gguf", "custom_tag:gguf"} for tag in lowered)
        or repo_id.lower().endswith("-gguf")
        or "gguf" in repo_id.lower()
    )


def _next_cursor_from_link(link: str) -> str | None:
    """从 HF 的 ``Link: <...>; rel="next"`` 中提取 cursor。"""
    if not link:
        return None
    for part in str(link).split(","):
        if 'rel="next"' not in part and "rel=next" not in part:
            continue
        match = re.search(r"<([^>]+)>", part)
        if not match:
            continue
        query = parse_qs(urlparse(match.group(1)).query)
        values = query.get("cursor")
        if values:
            return values[0]
    return None


def _normalise_file_entries(entries: Iterable[dict[str, Any]]) -> list[dict[str, object]]:
    files: list[dict[str, object]] = []
    seen: set[str] = set()
    for item in entries:
        if not isinstance(item, dict):
            continue
        entry_type = str(item.get("type") or "").strip().lower()
        if entry_type in {"directory", "dir", "tree"} or item.get("type") == "dir":
            continue
        path = item.get("path") or item.get("Path") or item.get("rfilename")
        if not isinstance(path, str):
            continue
        path = path.replace("\\", "/").strip("/")
        if not path or path in seen:
            continue
        size = item.get("size") or item.get("Size") or 0
        lfs = item.get("lfs")
        if not size and isinstance(lfs, dict):
            size = lfs.get("size") or 0
        seen.add(path)
        files.append({"path": path, "size": _as_int(size)})
    return files


def group_gguf_variants(files: Iterable[dict[str, Any]]) -> list[GGUFVariant]:
    """从文件树中提取 GGUF，并把同一模型的连续分片合并成一项。"""
    groups: dict[str, dict[str, Any]] = {}
    for item in files:
        path = str(item.get("path") or "").replace("\\", "/").strip("/")
        if not path or not path.lower().endswith(".gguf"):
            continue
        size = _as_int(item.get("size"))
        filename = path.rsplit("/", 1)[-1]
        match = _SHARD_RE.match(filename)
        if match:
            prefix = path[: len(path) - len(filename)]
            key = f"{prefix}{match.group('base').lower()}#shards"
        else:
            key = path.lower()
        group = groups.setdefault(key, {"files": [], "size": 0})
        group["files"].append(path)
        group["size"] += size

    variants: list[GGUFVariant] = []
    for group in groups.values():
        names = sorted(set(group["files"]), key=str.lower)
        variants.append(
            GGUFVariant(
                files=tuple(names),
                size_bytes=_as_int(group["size"]),
                quant=_detect_quant(names),
            )
        )
    variants.sort(key=lambda variant: (variant.quant, variant.files[0].lower()))
    return variants


# ---------------------------------------------------------------------------
# 网络客户端
# ---------------------------------------------------------------------------


class RemoteSearcher:
    """Hugging Face / ModelScope 搜索与仓库文件树读取。"""

    def __init__(
        self,
        *,
        timeout: float = 10.0,
        hf_endpoint: str = HF_ENDPOINT,
        modelscope_endpoint: str = MODELSCOPE_ENDPOINT,
        limit: int = MAX_REMOTE_RESULTS,
        session: Any | None = None,
        modelscope_api: Any | None = None,
        user_agent: str = "FMzoz/1.0",
    ) -> None:
        self.timeout = max(2.0, float(timeout))
        self.hf_endpoint = (hf_endpoint or HF_ENDPOINT).rstrip("/")
        self.modelscope_endpoint = (
            modelscope_endpoint or MODELSCOPE_ENDPOINT
        ).rstrip("/")
        self.limit = max(1, min(int(limit), MAX_REMOTE_RESULTS))
        self._session = session
        self._modelscope_api = modelscope_api
        self._user_agent = user_agent

    # ---------- 搜索 ----------

    def search_hf(
        self,
        query: str,
        *,
        tech_tags: Iterable[object] | None = None,
    ) -> list[dict[str, object]]:
        """兼容入口：Hugging Face 首批结果（默认 20 条）。"""
        return list(
            self.search_hf_page(
                query, limit=self.limit, tech_tags=tech_tags
            ).items
        )

    def search_hf_page(
        self,
        query: str,
        *,
        limit: int | None = None,
        cursor: str | None = None,
        tech_tags: Iterable[object] | None = None,
    ) -> RemotePage:
        """Hugging Face 分页：limit + Link 头里的 cursor。

        ``tech_tags`` 会转换成英文技术关键词并拼进 ``search``，与用户输入的
        模型名组合查询；``filter=gguf`` 继续保证只返回可下载的 GGUF 仓库。
        """
        text = (query or "").strip()
        if not text:
            return RemotePage()
        page_limit = max(1, min(int(limit or self.limit), 50))
        params: dict[str, object] = {
            "search": build_search_text(text, tech_tags, source=SOURCE_HF),
            "filter": "gguf",
            "sort": "downloads",
            "direction": -1,
            "limit": page_limit,
        }
        if cursor:
            params["cursor"] = cursor
        payload, headers = self._get_json_response(
            f"{self.hf_endpoint}/api/models", params=params
        )
        if not isinstance(payload, list):
            raise RemoteSearchError("Hugging Face 返回了无法识别的数据")

        results: list[dict[str, object]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            repo_id = item.get("id") or item.get("modelId")
            if not isinstance(repo_id, str) or "/" not in repo_id:
                continue
            results.append(
                self._result(
                    repo_id=repo_id,
                    source=SOURCE_HF,
                    downloads=item.get("downloads"),
                    last_modified=item.get("lastModified")
                    or item.get("last_modified")
                    or item.get("createdAt")
                    or item.get("created_at"),
                    tags=item.get("tags"),
                    pipeline_tag=item.get("pipeline_tag"),
                )
            )
            if len(results) >= page_limit:
                break
        next_cursor = _next_cursor_from_link(headers.get("link", ""))
        return RemotePage(
            items=tuple(results),
            has_more=bool(next_cursor),
            next_cursor=next_cursor,
        )

    def search_modelscope(
        self,
        query: str,
        *,
        tech_tags: Iterable[object] | None = None,
    ) -> list[dict[str, object]]:
        """兼容入口：ModelScope 首批结果（默认 20 条）。"""
        return list(
            self.search_modelscope_page(
                query, limit=self.limit, tech_tags=tech_tags
            ).items
        )[: self.limit]

    def search_modelscope_page(
        self,
        query: str,
        *,
        limit: int | None = None,
        page: int = 1,
        tech_tags: Iterable[object] | None = None,
    ) -> RemotePage:
        """ModelScope 分页：page_number / page_size。

        魔搭 OpenAPI 不支持服务端 ``gguf`` 过滤，因此查询词后追加 ``GGUF``，
        再在本地按标签/仓库名筛选；一页最多取 50 个候选，可能返回多个 GGUF
        （由 :class:`RemoteFeed` 缓冲后按 20/5 节流展示）。

        选择技术标签时，英文关键词同样会拼进 ``search`` 与用户关键词组合查询。
        """
        text = (query or "").strip()
        if not text:
            return RemotePage()
        page_number = max(1, int(page))
        search_text = build_search_text(
            text, tech_tags, source=SOURCE_MODELSCOPE
        )
        payload = self._get_json(
            f"{self.modelscope_endpoint}/openapi/v1/models",
            params={
                "search": search_text,
                "sort": "downloads",
                "page_size": 50,
                "page_number": page_number,
            },
        )
        data = payload.get("data") if isinstance(payload, dict) else None
        models = data.get("models") if isinstance(data, dict) else None
        if not isinstance(models, list):
            raise RemoteSearchError("ModelScope 返回了无法识别的数据")

        results: list[dict[str, object]] = []
        for item in models:
            if not isinstance(item, dict):
                continue
            repo_id = item.get("id") or item.get("model_id")
            if not isinstance(repo_id, str) or "/" not in repo_id:
                continue
            tags = _as_tags(item.get("tags"))
            if not _looks_like_gguf(repo_id, tags):
                continue
            results.append(
                self._result(
                    repo_id=repo_id,
                    source=SOURCE_MODELSCOPE,
                    downloads=item.get("downloads"),
                    last_modified=item.get("last_modified")
                    or item.get("lastModified")
                    or item.get("created_at")
                    or item.get("createdAt"),
                    tags=tags,
                    pipeline_tag=item.get("pipeline_tag") or item.get("task"),
                )
            )

        total = _as_int(data.get("total_count")) if isinstance(data, dict) else 0
        has_more = (
            page_number * 50 < total
            if total
            else len(models) >= 50
        )
        return RemotePage(
            items=tuple(results),
            has_more=has_more,
            next_page=page_number + 1 if has_more else None,
        )

    def search_all(
        self,
        query: str,
        *,
        tech_tags: Iterable[object] | None = None,
    ) -> tuple[list[dict[str, object]], list[str]]:
        """兼容入口：首批合并结果，最多 ``self.limit`` 条。"""
        results: list[dict[str, object]] = []
        errors: list[str] = []
        for source, func in (
            (
                SOURCE_HF,
                lambda: self.search_hf_page(
                    query, limit=self.limit, tech_tags=tech_tags
                ),
            ),
            (
                SOURCE_MODELSCOPE,
                lambda: self.search_modelscope_page(
                    query, limit=self.limit, tech_tags=tech_tags
                ),
            ),
        ):
            try:
                page = func()
                results.extend(page.items)
            except RemoteSearchError as exc:
                errors.append(f"{SOURCE_LABELS[source]}：{exc}")
            except Exception:  # noqa: BLE001 - 单个源异常不能拖垮整个搜索
                errors.append(f"{SOURCE_LABELS[source]}：{NETWORK_ERROR_MESSAGE}")
        results.sort(
            key=lambda item: (
                -_as_int(item.get("downloads")),
                str(item.get("repo_id") or "").lower(),
            )
        )
        return results[: self.limit], errors

    # ---------- 文件树 ----------

    def list_repo_files(
        self, source: str, repo_id: str
    ) -> list[dict[str, object]]:
        """读取仓库完整文件树（path + size），供下载前解析 GGUF。"""
        repo = self._validate_repo_id(repo_id)
        if source == SOURCE_HF:
            payload = self._get_json(
                f"{self.hf_endpoint}/api/models/{self._quote_repo(repo)}/tree/main",
                params={"recursive": "true"},
            )
            if not isinstance(payload, list):
                raise RemoteSearchError("Hugging Face 返回了无法识别的文件树")
            return _normalise_file_entries(payload)
        if source == SOURCE_MODELSCOPE:
            api = self._get_modelscope_api()
            try:
                raw = api.get_model_files(repo, revision="master")
            except Exception as exc:  # noqa: BLE001
                raise RemoteSearchError(NETWORK_ERROR_MESSAGE) from exc
            if not isinstance(raw, list):
                raise RemoteSearchError("ModelScope 返回了无法识别的文件树")
            return _normalise_file_entries(raw)
        raise RemoteSearchError(f"未知的模型来源：{source}")

    def gguf_variants(self, source: str, repo_id: str) -> list[dict[str, object]]:
        """读取文件树并返回可选的 GGUF 版本（分片已合并）。"""
        variants = group_gguf_variants(self.list_repo_files(source, repo_id))
        if not variants:
            raise NoGGUFFilesError(repo_id)
        return [variant.to_dict() for variant in variants]

    def close(self) -> None:
        session = self._session
        self._session = None
        if session is not None:
            try:
                session.close()
            except Exception:  # noqa: BLE001
                pass

    # ---------- 内部 ----------

    @staticmethod
    def _result(
        *,
        repo_id: str,
        source: str,
        downloads: object,
        last_modified: object,
        tags: object,
        pipeline_tag: object = None,
    ) -> dict[str, object]:
        tag_list = list(_as_tags(tags))
        return {
            "repo_id": repo_id,
            "downloads": _as_int(downloads),
            "last_modified": str(last_modified or ""),
            "tags": tag_list,
            "source": source,
            "source_label": SOURCE_LABELS.get(source, source),
            "pipeline_tag": str(pipeline_tag or ""),
            "tech_tags": list(detect_tech_tags(repo_id, tag_list)),
        }

    def _get_session(self):
        if self._session is None:
            try:
                import requests
            except ImportError as exc:  # pragma: no cover
                raise RemoteSearchError("缺少 requests，无法联网搜索") from exc
            self._session = requests.Session()
            self._session.headers.update({"User-Agent": self._user_agent})
        return self._session

    def _get_json(self, url: str, *, params: dict[str, object]):
        payload, _headers = self._get_json_response(url, params=params)
        return payload

    def _get_json_response(
        self, url: str, *, params: dict[str, object]
    ) -> tuple[Any, dict[str, str]]:
        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            raise RemoteSearchError("缺少 requests，无法联网搜索") from exc

        session = self._get_session()
        try:
            response = session.get(url, params=params, timeout=(4.0, self.timeout))
        except requests.Timeout as exc:
            raise RemoteSearchError(NETWORK_ERROR_MESSAGE) from exc
        except (requests.ConnectionError, requests.RequestException, OSError) as exc:
            raise RemoteSearchError(NETWORK_ERROR_MESSAGE) from exc
        except Exception as exc:  # noqa: BLE001 - 自定义 session / 代理异常
            raise RemoteSearchError(NETWORK_ERROR_MESSAGE) from exc

        status = getattr(response, "status_code", 200)
        if isinstance(status, int) and status >= 400:
            if status == 404:
                raise RemoteSearchError("仓库不存在或已下架")
            raise RemoteSearchError(NETWORK_ERROR_MESSAGE)
        try:
            payload = response.json()
        except Exception as exc:  # noqa: BLE001 - 网关 HTML / 空响应
            raise RemoteSearchError("服务器返回了无法识别的数据") from exc
        headers = getattr(response, "headers", None) or {}
        return payload, {
            str(key).lower(): str(value) for key, value in dict(headers).items()
        }

    def _get_modelscope_api(self):
        if self._modelscope_api is not None:
            return self._modelscope_api
        try:
            from modelscope.hub.api import HubApi
        except ImportError as exc:  # pragma: no cover
            raise RemoteSearchError(
                "未安装 modelscope，无法读取魔搭文件树"
            ) from exc
        self._modelscope_api = HubApi(endpoint=self.modelscope_endpoint)
        return self._modelscope_api

    @staticmethod
    def _validate_repo_id(repo_id: str) -> str:
        repo = (repo_id or "").strip().strip("/")
        if (
            not repo
            or repo.startswith(".")
            or ".." in repo.split("/")
            or repo.count("/") != 1
            or any(part in {"", ".", ".."} for part in repo.split("/"))
        ):
            raise RemoteSearchError("仓库 ID 不合法")
        return repo

    @staticmethod
    def _quote_repo(repo_id: str) -> str:
        return "/".join(quote(part, safe="") for part in repo_id.split("/"))


class RemoteFeed:
    """把两个分页源合并成一个可增量展示的列表。

    首次搜索各取 20 条，合并排序后只展示前 20 条；之后每次加载更多会向
    两个源各请求下一页 5 条，再合并、排序、展示接下来的 5 条。未展示的
    结果留在缓冲区，避免重新请求已经拿到的数据。
    """

    def __init__(
        self,
        searcher: RemoteSearcher,
        query: str,
        *,
        initial_size: int = 20,
        load_size: int = 5,
        tech_tags: Iterable[object] | None = None,
    ) -> None:
        self._searcher = searcher
        self.query = (query or "").strip()
        self.tech_tags = normalise_tech_tags(tech_tags)
        self.initial_size = max(1, int(initial_size))
        self.load_size = max(1, int(load_size))
        self._all: list[dict[str, object]] = []
        self._seen: set[tuple[str, str]] = set()
        self._shown = 0
        self._started = False
        self._hf_cursor: str | None = None
        self._hf_done = False
        self._ms_page = 1
        self._ms_done = False

    @property
    def total(self) -> int:
        return len(self._all)

    @property
    def shown(self) -> int:
        return self._shown

    @property
    def has_more(self) -> bool:
        return self._shown < len(self._all) or self.has_network_more

    @property
    def has_network_more(self) -> bool:
        return not (self._hf_done and self._ms_done)

    def initial(self) -> RemoteFeedPage:
        if self._started:
            return RemoteFeedPage(
                items=tuple(self._all[: self._shown]),
                has_more=self.has_more,
                total=len(self._all),
            )
        errors: list[str] = []
        successes = 0

        try:
            hf_page = self._hf_page(limit=self.initial_size)
            successes += 1
            self._consume_hf(hf_page)
        except RemoteSearchError as exc:
            errors.append(f"{SOURCE_LABELS[SOURCE_HF]}：{exc}")
        except Exception:  # noqa: BLE001
            errors.append(f"{SOURCE_LABELS[SOURCE_HF]}：{NETWORK_ERROR_MESSAGE}")

        try:
            ms_page = self._fetch_ms_page(limit=self.initial_size)
            successes += 1
            self._consume_ms(ms_page)
        except RemoteSearchError as exc:
            errors.append(f"{SOURCE_LABELS[SOURCE_MODELSCOPE]}：{exc}")
        except Exception:  # noqa: BLE001
            errors.append(
                f"{SOURCE_LABELS[SOURCE_MODELSCOPE]}：{NETWORK_ERROR_MESSAGE}"
            )

        if successes == 0:
            raise RemoteSearchError(NETWORK_ERROR_MESSAGE)

        self._started = True
        self._sort()
        self._shown = min(self.initial_size, len(self._all))
        return RemoteFeedPage(
            items=tuple(self._all[: self._shown]),
            has_more=self.has_more,
            errors=tuple(errors),
            total=len(self._all),
        )

    def load_more(self) -> RemoteFeedPage:
        if not self._started:
            return self.initial()

        errors: list[str] = []
        successes = 0
        attempted = False

        if not self._hf_done:
            attempted = True
            try:
                page = self._hf_page(
                    limit=self.load_size,
                    cursor=self._hf_cursor,
                )
                successes += 1
                self._consume_hf(page)
            except RemoteSearchError as exc:
                errors.append(f"{SOURCE_LABELS[SOURCE_HF]}：{exc}")
            except Exception:  # noqa: BLE001
                errors.append(f"{SOURCE_LABELS[SOURCE_HF]}：{NETWORK_ERROR_MESSAGE}")

        if not self._ms_done:
            attempted = True
            try:
                page = self._fetch_ms_page(
                    limit=self.load_size,
                    page=self._ms_page,
                )
                successes += 1
                self._consume_ms(page)
            except RemoteSearchError as exc:
                errors.append(f"{SOURCE_LABELS[SOURCE_MODELSCOPE]}：{exc}")
            except Exception:  # noqa: BLE001
                errors.append(
                    f"{SOURCE_LABELS[SOURCE_MODELSCOPE]}：{NETWORK_ERROR_MESSAGE}"
                )

        if attempted and successes == 0:
            raise RemoteSearchError(NETWORK_ERROR_MESSAGE)

        self._sort()
        start = self._shown
        self._shown = min(len(self._all), start + self.load_size)
        return RemoteFeedPage(
            items=tuple(self._all[start : self._shown]),
            has_more=self.has_more,
            errors=tuple(errors),
            total=len(self._all),
        )

    def close(self) -> None:
        if self._searcher is None:
            return
        try:
            self._searcher.close()
        except Exception:  # noqa: BLE001
            pass

    # ---------- 内部 ----------

    def _hf_page(
        self,
        *,
        limit: int,
        cursor: str | None = None,
    ) -> RemotePage:
        kwargs: dict[str, object] = {"limit": limit}
        if cursor is not None:
            kwargs["cursor"] = cursor
        if self.tech_tags:
            kwargs["tech_tags"] = self.tech_tags
        return self._searcher.search_hf_page(self.query, **kwargs)

    def _fetch_ms_page(
        self, *, limit: int, page: int = 1
    ) -> RemotePage:
        kwargs: dict[str, object] = {"limit": limit, "page": page}
        if self.tech_tags:
            kwargs["tech_tags"] = self.tech_tags
        return self._searcher.search_modelscope_page(self.query, **kwargs)

    def _add(self, items: Iterable[dict[str, object]]) -> None:
        for item in items:
            key = (
                str(item.get("source") or ""),
                str(item.get("repo_id") or "").lower(),
            )
            if not key[1] or key in self._seen:
                continue
            self._seen.add(key)
            self._all.append(item)

    def _sort(self) -> None:
        self._all.sort(
            key=lambda item: (
                -_as_int(item.get("downloads")),
                str(item.get("source") or ""),
                str(item.get("repo_id") or "").lower(),
            )
        )

    def _consume_hf(self, page: RemotePage) -> None:
        self._add(page.items)
        self._hf_done = not (page.has_more and page.next_cursor)
        self._hf_cursor = page.next_cursor if not self._hf_done else None

    def _consume_ms(self, page: RemotePage) -> None:
        self._add(page.items)
        self._ms_done = not page.has_more
        self._ms_page = page.next_page or (self._ms_page + 1)


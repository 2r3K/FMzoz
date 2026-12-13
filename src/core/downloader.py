r"""模型下载器（纯逻辑层，不 import 任何 GUI 代码）。

职责：
1. **镜像优先**：默认 ``HF_ENDPOINT=https://hf-mirror.com``，可一键切回官方源；
2. **精确定位**：``list_repo_files()`` 扫描仓库，只挑出「.gguf 且量化名精确匹配」的文件，
   绝不整仓下载（不碰 safetensors、不碰其它量化）；
3. **存储对接**：接收 :class:`StorageManager` 提供的保存路径，下载前调用 ``ensure_dirs()``；
4. **进度回调**：把字节级进度（百分比 / 已下载 / 总大小 / MB/s）通过回调推给外部；
5. **断点续传**：自己维护稳定的 ``<文件名>.part``，用 HTTP Range 从已有字节继续；
   即使取消、断网或进程被杀，``.part`` 都会保留（huggingface_hub 2.x 的 local_dir
   临时文件在异常时会删除，不能依赖）；
6. **合规**：``requires_agreement`` 未确认时抛 :class:`LicenseAgreementRequired`，由 UI 先弹许可确认；
7. **不阻塞**：``download()`` 阻塞（测试/CLI 用），``download_async()`` 返回 :class:`DownloadHandle`，
   下载在线程池里跑，GUI 侧把回调转成 Qt 信号即可。

进度实现
--------
``huggingface_hub.file_download.http_get()`` 支持注入 ``tqdm_class``，本模块传入一个
tqdm 子类，在每次 ``update()`` 时把字节数转成 :class:`DownloadProgress`，因此不需要
轮询文件大小，也不污染终端（进度条输出被重定向到内存）。

线程安全
--------
回调在下载线程中被调用；UI 层必须把回调转成信号（如 ``Signal(object)``）再碰控件。
"""

from __future__ import annotations

import io
import logging
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import quote, quote_plus

# 镜像不代理 Xet token 接口；禁用 Xet，改走普通 HTTP（断点续传仍然有效）。
# 必须在导入 huggingface_hub 之前设置，因为常量在 import 时固化。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.file_download import http_get
from tqdm import tqdm as _BaseTqdm

from .config import (
    ConfigManager,
    DOWNLOAD_SOURCE_HF_MIRROR,
    DOWNLOAD_SOURCE_HF_OFFICIAL,
    DOWNLOAD_SOURCE_MODELSCOPE,
    normalize_source,
)
from .storage import StorageManager

LOGGER = logging.getLogger(__name__)

__all__ = [
    "BaseDownloader",
    "DownloadCancelled",
    "DownloadError",
    "DownloadHandle",
    "DownloadProgress",
    "DownloadResult",
    "DownloaderFactory",
    "HFDownloader",
    "LOCAL_COMPLETE",
    "LOCAL_NONE",
    "LOCAL_PARTIAL",
    "LicenseAgreementRequired",
    "LocalModelState",
    "MIRROR_ENDPOINT",
    "MODELSCOPE_ENDPOINT",
    "ModelDownloader",
    "ModelFileNotFoundError",
    "ModelScopeDownloader",
    "OFFICIAL_ENDPOINT",
    "PART_SUFFIX",
]

MIRROR_ENDPOINT = "https://hf-mirror.com"
OFFICIAL_ENDPOINT = "https://huggingface.co"
MODELSCOPE_ENDPOINT = "https://modelscope.cn"

_BYTES_PER_MB = 1024 * 1024

#: 本地目录里没有该模型的任何文件。
LOCAL_NONE = "none"
#: 有未下载完成的临时文件（可断点续传）。
LOCAL_PARTIAL = "partial"
#: 至少一个完整的 .gguf 已落盘。
LOCAL_COMPLETE = "complete"

_PARTIAL_SUFFIXES = (".incomplete", ".part", ".partial")

#: 未完成文件后缀（自己维护，保证取消/崩溃后仍可续传）
PART_SUFFIX = ".part"

ProgressCallback = Callable[["DownloadProgress"], None]


class DownloadError(RuntimeError):
    """下载过程中的可预期错误。"""


class ModelFileNotFoundError(DownloadError):
    """仓库里找不到匹配量化版本的 GGUF 文件。"""


class LicenseAgreementRequired(DownloadError):
    """模型带自定义许可，必须由用户先确认。"""

    def __init__(self, repo_id: str, quant_type: str, model_license: str = "") -> None:
        self.repo_id = repo_id
        self.quant_type = quant_type
        self.model_license = model_license
        hint = f"（模型许可：{model_license}）" if model_license else ""
        super().__init__(
            f"{repo_id} ({quant_type}) 需要用户同意许可证{hint}后才能下载；"
            "请先弹出许可确认框，用户确认后以 license_accepted=True 重试。"
        )


class DownloadCancelled(DownloadError):
    """用户主动取消下载。"""


@dataclass(frozen=True)
class DownloadProgress:
    """一次进度快照（UI 进度条 / 速度标签直接用）。"""

    repo_id: str
    quant_type: str
    file_name: str
    bytes_downloaded: int
    total_bytes: int
    percent: float
    speed_mb_s: float
    eta_seconds: float | None
    files_completed: int
    files_total: int
    status: str = "downloading"

    def to_dict(self) -> dict[str, object]:
        return {
            "repo_id": self.repo_id,
            "quant_type": self.quant_type,
            "file_name": self.file_name,
            "bytes_downloaded": self.bytes_downloaded,
            "total_bytes": self.total_bytes,
            "percent": self.percent,
            "speed_mb_s": self.speed_mb_s,
            "eta_seconds": self.eta_seconds,
            "files_completed": self.files_completed,
            "files_total": self.files_total,
            "status": self.status,
        }


@dataclass(frozen=True)
class DownloadResult:
    """下载完成后的结果。"""

    repo_id: str
    quant_type: str
    save_dir: Path
    files: tuple[Path, ...]
    total_bytes: int
    elapsed_s: float
    endpoint: str

    @property
    def primary_file(self) -> Path:
        return self.files[0]


@dataclass(frozen=True)
class LocalModelState:
    """本地保存目录里某个量化的下载状态（纯磁盘检查，不联网）。"""

    status: str
    save_dir: Path
    files: tuple[Path, ...] = ()
    partial_files: tuple[Path, ...] = ()
    partial_bytes: int = 0
    total_bytes: int = 0

    @property
    def is_complete(self) -> bool:
        return self.status == LOCAL_COMPLETE

    @property
    def is_partial(self) -> bool:
        return self.status == LOCAL_PARTIAL

    @property
    def primary_file(self) -> Path | None:
        """已下载完成的第一个 .gguf（打开文件夹时直接定位到它）。"""
        return self.files[0] if self.files else None

    @property
    def partial_mb(self) -> float:
        return round(self.partial_bytes / _BYTES_PER_MB, 1)


class DownloadHandle:
    """``download_async()`` 返回的句柄。"""

    def __init__(self, future: Future, cancel_event: threading.Event) -> None:
        self._future = future
        self._cancel_event = cancel_event

    @property
    def done(self) -> bool:
        return self._future.done()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def cancel(self) -> bool:
        self._cancel_event.set()
        return self._future.cancel()

    def wait(self, timeout: float | None = None) -> DownloadResult | None:
        try:
            return self._future.result(timeout=timeout)
        except FuturesTimeoutError:
            return None

    def result(self) -> DownloadResult:
        return self._future.result()


class _ProgressReporter:
    """把单个文件的字节进度汇总成整体进度并节流回调。"""

    def __init__(
        self,
        *,
        repo_id: str,
        quant_type: str,
        files_total: int,
        total_bytes: int,
        callback: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> None:
        self._repo_id = repo_id
        self._quant_type = quant_type
        self._files_total = files_total
        self._total_bytes = max(0, int(total_bytes))
        self._callback = callback
        self._cancel_event = cancel_event
        self._completed_bytes = 0
        self._files_completed = 0
        self._current_file = ""
        self._last_bytes = 0
        self._last_time = time.monotonic()
        self._last_percent = -1.0
        self._last_emit = 0.0

    @property
    def downloaded_bytes(self) -> int:
        return self._completed_bytes

    def begin_file(self, file_name: str, resume_bytes: int = 0) -> None:
        self._current_file = file_name
        self._last_time = time.monotonic()
        # 续传时 tqdm 的 initial 已包含旧字节；基线也同步，避免首帧速度虚高。
        self._last_bytes = self._completed_bytes + max(0, int(resume_bytes))
        self._last_percent = self._percent(self._last_bytes)
        if resume_bytes > 0 and self._callback is not None:
            self._emit(
                self._last_bytes,
                self._last_percent,
                0.0,
                "downloading",
            )

    def finish_file(self, file_name: str, size_bytes: int) -> None:
        self._current_file = file_name
        self._completed_bytes += max(0, int(size_bytes))
        self._files_completed += 1

    def handle_update(self, current_file_bytes: int) -> None:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise DownloadCancelled(
                f"下载已取消: {self._repo_id} ({self._quant_type})"
            )
        downloaded = self._completed_bytes + max(0, int(current_file_bytes))
        now = time.monotonic()
        delta_time = now - self._last_time
        delta_bytes = downloaded - self._last_bytes
        self._last_time = now
        self._last_bytes = downloaded
        speed = (delta_bytes / delta_time / _BYTES_PER_MB) if delta_time > 0 else 0.0
        speed = max(0.0, speed)
        percent = self._percent(downloaded)

        if self._callback is None:
            return
        # 节流：至少 100ms 或进度变化 1% 才回调，避免刷爆 UI 事件循环
        if now - self._last_emit < 0.1 and percent - self._last_percent < 1.0:
            return
        self._last_emit = now
        self._last_percent = percent
        self._emit(downloaded, percent, speed, "downloading")

    def emit_completed(self) -> None:
        if self._callback is None:
            return
        total = max(self._total_bytes, self._completed_bytes)
        self._emit(total, 100.0, 0.0, "completed", total_override=total)

    def emit_cancelled(self) -> None:
        if self._callback is None:
            return
        self._emit(self._completed_bytes, self._percent(self._completed_bytes), 0.0, "cancelled")

    def _percent(self, downloaded: int) -> float:
        if self._total_bytes > 0:
            return min(99.9, downloaded * 100.0 / self._total_bytes)
        if self._files_total > 0:
            return min(99.9, self._files_completed * 100.0 / self._files_total)
        return 0.0

    def _emit(
        self,
        downloaded: int,
        percent: float,
        speed: float,
        status: str,
        *,
        total_override: int | None = None,
    ) -> None:
        total = total_override if total_override is not None else self._total_bytes
        eta = None
        if speed > 0 and total > downloaded:
            eta = (total - downloaded) / (speed * _BYTES_PER_MB)
        progress = DownloadProgress(
            repo_id=self._repo_id,
            quant_type=self._quant_type,
            file_name=self._current_file,
            bytes_downloaded=int(downloaded),
            total_bytes=int(total),
            percent=round(float(percent), 2),
            speed_mb_s=round(float(speed), 2),
            eta_seconds=round(eta, 1) if eta is not None else None,
            files_completed=self._files_completed,
            files_total=self._files_total,
            status=status,
        )
        self._callback(progress)


def _make_tqdm_class(reporter: _ProgressReporter) -> type[_BaseTqdm]:
    """构造一个把 update() 转成进度回调的 tqdm 子类。"""

    class _ReportingTqdm(_BaseTqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("log_level", None)  # huggingface_hub 内部参数，tqdm 不认
            kwargs.pop("name", None)
            kwargs["disable"] = False       # disable=True 时 tqdm 不累计 n
            kwargs.setdefault("file", io.StringIO())  # 不往终端/日志刷进度条
            super().__init__(*args, **kwargs)

        def update(self, n: int = 1) -> None:
            super().update(n)
            reporter.handle_update(int(self.n or 0))

    return _ReportingTqdm


class BaseDownloader(ABC):
    """下载器统一接口（HF 镜像 / 官方 / ModelScope 适配器）。"""

    @property
    @abstractmethod
    def source(self) -> str:
        """规范下载源标识。"""

    @property
    @abstractmethod
    def endpoint(self) -> str:
        """当前服务端点。"""

    @abstractmethod
    def default_save_dir(
        self,
        repo_id: str,
        quant_type: str,
        model_name: str | None = None,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> Path:
        """计算模型默认保存目录。"""

    @abstractmethod
    def inspect_local(
        self,
        repo_id: str,
        quant_type: str,
        *,
        save_dir: str | os.PathLike[str] | None = None,
        model_name: str | None = None,
    ) -> LocalModelState:
        """检查本地保存状态。"""

    @abstractmethod
    def download(self, repo_id: str, quant_type: str, **kwargs) -> DownloadResult:
        """阻塞下载。"""

    def download_async(
        self, repo_id: str, quant_type: str, **kwargs
    ) -> DownloadHandle:
        """在线程池里下载，返回可等待/可取消的句柄。"""
        cancel_event = kwargs.pop("cancel_event", None) or threading.Event()
        future = self._get_executor().submit(
            self.download,
            repo_id,
            quant_type,
            cancel_event=cancel_event,
            **kwargs,
        )
        return DownloadHandle(future, cancel_event)

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_workers, thread_name_prefix="fmzoz-download"
            )
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def __enter__(self) -> BaseDownloader:
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False


class ModelScopeDownloader(BaseDownloader):
    """ModelScope（魔搭）下载器。

    只用 SDK 做仓库文件列表（``HubApi.get_model_files``），传输走魔搭公开直链
    ``/api/v1/models/{id}/repo?Revision=master&FilePath=...``。这样仍然复用本项目的
    ``.part`` + HTTP Range 断点续传、取消与进度回调，不受 SDK 内部临时文件策略影响。
    """

    def __init__(
        self,
        storage: StorageManager | None = None,
        *,
        base_dir: str | os.PathLike[str] | None = None,
        endpoint: str = MODELSCOPE_ENDPOINT,
        revision: str = "master",
        token: str | None = None,
        max_workers: int = 2,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        if storage is None and base_dir is None:
            storage = StorageManager()
        self._storage = storage
        self._base_dir = Path(base_dir).expanduser() if base_dir is not None else None
        self._base_cache: Path | None = None
        self._endpoint = endpoint.rstrip("/")
        self._revision = revision
        self._token = token
        self.max_workers = max(1, int(max_workers))
        self._on_progress = on_progress
        self._executor: ThreadPoolExecutor | None = None

    # ---------- 接口 ----------

    @property
    def source(self) -> str:
        return DOWNLOAD_SOURCE_MODELSCOPE

    @property
    def endpoint(self) -> str:
        return self._endpoint

    def default_save_dir(
        self,
        repo_id: str,
        quant_type: str,
        model_name: str | None = None,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> Path:
        base = Path(base_dir).expanduser() if base_dir is not None else self._base_path()
        return base / HFDownloader._slug(repo_id, quant_type, model_name)

    def inspect_local(
        self,
        repo_id: str,
        quant_type: str,
        *,
        save_dir: str | os.PathLike[str] | None = None,
        model_name: str | None = None,
        file_names: Iterable[str] | None = None,
    ) -> LocalModelState:
        target = (
            Path(save_dir).expanduser()
            if save_dir is not None
            else self.default_save_dir(repo_id, quant_type, model_name)
        )
        if not target.is_dir():
            return LocalModelState(LOCAL_NONE, target)

        try:
            ggufs = [
                path
                for path in target.rglob("*.gguf")
                if path.is_file() and ".cache" not in path.relative_to(target).parts
            ]
        except OSError:
            ggufs = []

        if file_names:
            ggufs = HFDownloader._filter_ggufs(ggufs, target, file_names)
        else:
            token = (quant_type or "").strip()
            if token and ggufs:
                by_name = {path.name: path for path in ggufs}
                matched = HFDownloader.match_gguf_files(list(by_name), token)
                ggufs = [by_name[name] for name in matched]
        ggufs.sort(key=lambda path: str(path).lower())

        partials: dict[Path, int] = {}
        for pattern in ("*.incomplete", "*.part", "*.partial"):
            try:
                candidates = list(target.rglob(pattern))
            except OSError:
                candidates = []
            for path in candidates:
                if path in partials:
                    continue
                try:
                    if path.is_file():
                        partials[path] = path.stat().st_size
                except OSError:
                    continue

        def _size(path: Path) -> int:
            try:
                return path.stat().st_size
            except OSError:
                return 0

        complete_bytes = sum(_size(path) for path in ggufs)
        partial_bytes = sum(partials.values())
        if partials:
            status = LOCAL_PARTIAL
        elif ggufs:
            status = LOCAL_COMPLETE
        else:
            status = LOCAL_NONE

        return LocalModelState(
            status=status,
            save_dir=target,
            files=tuple(ggufs),
            partial_files=tuple(sorted(partials, key=lambda path: str(path).lower())),
            partial_bytes=partial_bytes,
            total_bytes=complete_bytes + partial_bytes,
        )

    def reload_config(self) -> None:
        """ModelScope 源不依赖 HF 端点；工厂会在保存设置时重建实例。"""
        self._base_cache = None

    # ---------- 路径 / 文件 ----------

    def _base_path(self) -> Path:
        if self._base_dir is not None:
            return self._base_dir
        if self._base_cache is None:
            if self._storage is None:
                raise DownloadError("未提供 storage 或 base_dir，无法确定保存路径")
            self._base_cache = Path(self._storage.recommend().base_path)
        return self._base_cache

    def _model_files(self, model_id: str) -> dict[str, int]:
        try:
            from modelscope.hub.api import HubApi
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确提示
            raise DownloadError(
                "未安装 modelscope，无法使用魔搭源；请运行 "
                "pip install -r requirements.txt"
            ) from exc

        try:
            api = HubApi(endpoint=self._endpoint, token=self._token)
            raw = api.get_model_files(model_id, revision=self._revision)
        except Exception as exc:  # noqa: BLE001
            raise DownloadError(f"读取魔搭仓库文件列表失败：{model_id}（{exc}）") from exc

        files: dict[str, int] = {}
        for item in raw or []:
            if not isinstance(item, dict):
                continue
            name = item.get("Path") or item.get("path")
            size = item.get("Size") or item.get("size") or 0
            if isinstance(name, str) and name.lower().endswith(".gguf"):
                try:
                    files[name] = int(size)
                except (TypeError, ValueError):
                    files[name] = 0
        return files

    def resolve_files(self, model_id: str, quant_type: str) -> list[str]:
        files = self._model_files(model_id)
        matched = HFDownloader.match_gguf_files(list(files), quant_type)
        if not matched:
            raise ModelFileNotFoundError(
                f"魔搭仓库 {model_id} 中找不到量化 {quant_type} 的 GGUF 文件"
            )
        return matched

    def _file_url(self, model_id: str, filename: str) -> str:
        model = quote(model_id, safe="/")
        file_path = quote_plus(filename)
        return (
            f"{self._endpoint}/api/v1/models/{model}/repo"
            f"?Revision={quote_plus(self._revision)}&FilePath={file_path}"
        )

    def _download_file(
        self,
        session,
        model_id: str,
        filename: str,
        target: Path,
        *,
        expected_size: int | None,
        reporter: _ProgressReporter,
    ) -> Path:
        final = target / Path(*filename.split("/"))
        final.parent.mkdir(parents=True, exist_ok=True)
        part = final.with_name(final.name + PART_SUFFIX)
        resume_size = HFDownloader._part_bytes(part, expected_size)

        if expected_size is not None and resume_size == expected_size:
            os.replace(part, final)
            return final

        url = self._file_url(model_id, filename)
        headers: dict[str, str] = {}
        if resume_size:
            headers["Range"] = f"bytes={resume_size}-"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        try:
            response = session.get(
                url, headers=headers, stream=True, timeout=(15, 60)
            )
            with response:
                if (
                    response.status_code == 416
                    and expected_size is not None
                    and resume_size >= expected_size
                ):
                    os.replace(part, final)
                    return final
                response.raise_for_status()

                mode = "ab"
                if response.status_code == 200 and resume_size:
                    # 服务端忽略 Range：放弃旧字节，从头写，避免内容重复
                    resume_size = 0
                    mode = "wb"

                content_length = int(response.headers.get("Content-Length") or 0)
                if expected_size is None and content_length:
                    expected_size = content_length + resume_size

                written = resume_size
                with part.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        reporter.handle_update(written)
        except DownloadCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DownloadError(f"下载魔搭文件失败：{filename}（{exc}）") from exc

        actual = part.stat().st_size
        if expected_size is not None and actual != expected_size:
            raise DownloadError(
                f"{filename} 大小校验失败：期望 {expected_size} 字节，实际 {actual} 字节"
            )
        os.replace(part, final)
        return final

    def download(
        self,
        repo_id: str,
        quant_type: str,
        *,
        save_dir: str | os.PathLike[str] | None = None,
        model_name: str | None = None,
        requires_agreement: bool = False,
        license_accepted: bool = False,
        model_license: str = "",
        modelscope_repo_id: str = "",
        file_names: Iterable[str] | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> DownloadResult:
        """从魔搭下载指定量化的 GGUF（阻塞）。

        ``file_names`` 用于全网搜索：文件名由下载前的仓库文件树决定，此时不再
        按 ``quant_type`` 匹配，直接下载用户选中的 .gguf（分片会全部下载）。
        """
        if requires_agreement and not license_accepted:
            raise LicenseAgreementRequired(repo_id, quant_type, model_license)
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelled(f"下载已取消: {repo_id} ({quant_type})")

        model_id = (modelscope_repo_id or repo_id).strip()
        LOGGER.info(
            "尝试使用 ModelScope 下载 %s (%s)",
            model_id,
            quant_type,
        )
        target = (
            Path(save_dir).expanduser()
            if save_dir is not None
            else self.default_save_dir(repo_id, quant_type, model_name)
        )
        if self._storage is not None:
            self._storage.ensure_dirs(target)
        else:
            target.mkdir(parents=True, exist_ok=True)

        sizes = self._model_files(model_id)
        explicit = HFDownloader._normalise_file_names(file_names)
        if explicit:
            files = explicit
        else:
            files = HFDownloader.match_gguf_files(list(sizes), quant_type)
            if not files:
                raise ModelFileNotFoundError(
                    f"魔搭仓库 {model_id} 中找不到量化 {quant_type} 的 GGUF 文件"
                )
        total_bytes = sum(sizes.get(name, 0) for name in files)

        reporter = _ProgressReporter(
            repo_id=model_id,
            quant_type=quant_type,
            files_total=len(files),
            total_bytes=total_bytes,
            callback=on_progress if on_progress is not None else self._on_progress,
            cancel_event=cancel_event,
        )
        started = time.monotonic()
        downloaded: list[Path] = []

        try:
            import requests
        except ImportError as exc:  # pragma: no cover
            raise DownloadError(
                "未安装 requests，无法访问魔搭直链；请安装 modelscope/requests"
            ) from exc

        with requests.Session() as session:
            try:
                for filename in files:
                    if cancel_event is not None and cancel_event.is_set():
                        raise DownloadCancelled(
                            f"下载已取消: {repo_id} ({quant_type})"
                        )
                    part = target / Path(*filename.split("/"))
                    part = part.with_name(part.name + PART_SUFFIX)
                    resume = HFDownloader._part_bytes(part, sizes.get(filename))
                    reporter.begin_file(filename, resume_bytes=resume)
                    path = self._download_file(
                        session,
                        model_id,
                        filename,
                        target,
                        expected_size=sizes.get(filename) or None,
                        reporter=reporter,
                    )
                    size = path.stat().st_size if path.exists() else 0
                    reporter.finish_file(filename, size)
                    downloaded.append(path)
            except DownloadCancelled:
                reporter.emit_cancelled()
                raise

        reporter.emit_completed()
        elapsed = time.monotonic() - started
        total = sum(path.stat().st_size for path in downloaded if path.exists())
        return DownloadResult(
            repo_id=model_id,
            quant_type=quant_type,
            save_dir=target,
            files=tuple(downloaded),
            total_bytes=total,
            elapsed_s=round(elapsed, 2),
            endpoint=self._endpoint,
        )


class DownloaderFactory:
    """按配置里的下载源创建对应适配器。"""

    @staticmethod
    def create(
        source: str | None = None,
        *,
        config: ConfigManager | None = None,
        storage: StorageManager | None = None,
        base_dir: str | os.PathLike[str] | None = None,
        token: str | None = None,
    ) -> BaseDownloader:
        cfg = config or ConfigManager()
        selected = normalize_source(
            source if source is not None else cfg.load().download_source
        )
        if selected == DOWNLOAD_SOURCE_MODELSCOPE:
            return ModelScopeDownloader(
                storage=storage,
                base_dir=base_dir,
                token=token,
            )
        return HFDownloader(
            storage=storage,
            base_dir=base_dir,
            use_mirror=selected == DOWNLOAD_SOURCE_HF_MIRROR,
            config=cfg,
            token=token,
        )



class HFDownloader(BaseDownloader):
    """Hugging Face 下载器（官方 / hf-mirror 镜像）。"""

    def __init__(
        self,
        storage: StorageManager | None = None,
        *,
        base_dir: str | os.PathLike[str] | None = None,
        endpoint: str | None = None,
        use_mirror: bool | None = None,
        config: ConfigManager | None = None,
        token: str | None = None,
        max_workers: int = 2,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        if storage is None and base_dir is None:
            storage = StorageManager(config=config)
        self._storage = storage
        self._base_dir = Path(base_dir).expanduser() if base_dir is not None else None
        self._base_cache: Path | None = None
        self._token = token
        self.max_workers = max(1, int(max_workers))
        self._on_progress = on_progress
        self._executor: ThreadPoolExecutor | None = None

        # endpoint / use_mirror 显式传入时优先；否则读取 ConfigManager。
        self._explicit_source = endpoint is not None or use_mirror is not None
        self._config = config
        if self._config is None and not self._explicit_source:
            self._config = ConfigManager()

        if endpoint:
            self._endpoint = endpoint.rstrip("/")
        else:
            if use_mirror is None:
                use_mirror = self._configured_use_mirror()
            self._endpoint = (
                MIRROR_ENDPOINT if use_mirror else OFFICIAL_ENDPOINT
            )
        self._apply_endpoint(self._endpoint)

    # ---------- 端点 / 镜像 ----------

    @property
    def endpoint(self) -> str:
        return self._endpoint

    @property
    def source(self) -> str:
        return (
            DOWNLOAD_SOURCE_HF_MIRROR
            if self._endpoint == MIRROR_ENDPOINT
            else DOWNLOAD_SOURCE_HF_OFFICIAL
        )

    @property
    def use_mirror(self) -> bool:
        return self._endpoint == MIRROR_ENDPOINT

    def _configured_use_mirror(self) -> bool:
        if self._config is None:
            return True
        try:
            return bool(self._config.load().use_mirror)
        except Exception:  # noqa: BLE001 - 配置异常退回镜像
            return True

    def reload_config(self) -> None:
        """重新读取配置里的下载源，并清掉已缓存的模型根目录。"""
        self._base_cache = None
        if self._config is None or self._explicit_source:
            return
        self.set_endpoint(
            MIRROR_ENDPOINT
            if self._configured_use_mirror()
            else OFFICIAL_ENDPOINT
        )

    def set_endpoint(self, endpoint: str) -> None:
        text = (endpoint or "").strip().rstrip("/")
        if not text:
            raise ValueError("endpoint 不能为空")
        self._endpoint = text
        self._apply_endpoint(text)

    def use_official_source(self) -> None:
        """切回官方源 https://huggingface.co。"""
        self.set_endpoint(OFFICIAL_ENDPOINT)

    def use_mirror_source(self) -> None:
        """切回国内镜像 https://hf-mirror.com。"""
        self.set_endpoint(MIRROR_ENDPOINT)

    def set_progress_callback(self, callback: ProgressCallback | None) -> None:
        self._on_progress = callback

    @staticmethod
    def _apply_endpoint(endpoint: str) -> None:
        # 环境变量供其它库/子进程使用；显式传 endpoint 给 HfApi / hf_hub_url 作为主保障。
        os.environ["HF_ENDPOINT"] = endpoint
        try:
            import huggingface_hub.constants as constants

            constants.HF_HUB_DISABLE_XET = True
            old = getattr(constants, "ENDPOINT", "")
            # huggingface_hub 的 hf_hub_url() 用模板拼 URL，只在运行时改 ENDPOINT 不会生效，
            # 必须把模板里的域名一起换掉，否则仍会请求 huggingface.co。
            template = getattr(constants, "HUGGINGFACE_CO_URL_TEMPLATE", "")
            if isinstance(template, str) and old and old in template:
                constants.HUGGINGFACE_CO_URL_TEMPLATE = template.replace(
                    old, endpoint, 1
                )
            home = getattr(constants, "HUGGINGFACE_CO_URL_HOME", "")
            if isinstance(home, str) and old and old in home:
                constants.HUGGINGFACE_CO_URL_HOME = home.replace(old, endpoint, 1)
            constants.ENDPOINT = endpoint
        except Exception:  # pragma: no cover - 仅兼容老版本
            pass

    def _api(self) -> HfApi:
        return HfApi(endpoint=self._endpoint, token=self._token)

    # ---------- 路径 ----------

    def _base_path(self) -> Path:
        if self._base_dir is not None:
            return self._base_dir
        if self._base_cache is None:
            if self._storage is None:
                raise DownloadError("未提供 storage 或 base_dir，无法确定保存路径")
            self._base_cache = Path(self._storage.recommend().base_path)
        return self._base_cache

    def default_save_dir(
        self,
        repo_id: str,
        quant_type: str,
        model_name: str | None = None,
        *,
        base_dir: str | os.PathLike[str] | None = None,
    ) -> Path:
        """计算（不创建）默认保存目录，供 UI 在下载前展示给用户。"""
        base = Path(base_dir).expanduser() if base_dir is not None else self._base_path()
        return base / self._slug(repo_id, quant_type, model_name)

    def inspect_local(
        self,
        repo_id: str,
        quant_type: str,
        *,
        save_dir: str | os.PathLike[str] | None = None,
        model_name: str | None = None,
        file_names: Iterable[str] | None = None,
    ) -> LocalModelState:
        """检查保存目录，判断是「没有 / 有未完成文件 / 已完成」（不联网）。

        识别规则与 huggingface_hub 的 ``local_dir`` 布局一致：

        - 完整文件：``*.gguf``（hub 只在下载完成后才把临时文件移到正式路径）；
        - 未完成文件：``.cache/huggingface/download/**/*.incomplete``，
          以及旧版本或其它工具留下的 ``*.part`` / ``*.partial``。

        远程下载会传入 ``file_names``，此时按文件树里的相对路径/文件名精确匹配；
        本地推荐没有该参数时，仍按量化名匹配。用户若选了公共父目录，
        临时文件名是哈希，无法反推量化，所以目录内的临时文件都算作当前模型。
        """
        target = self._resolve_save_dir(repo_id, quant_type, save_dir, model_name)
        if not target.is_dir():
            return LocalModelState(LOCAL_NONE, target)

        try:
            ggufs = [
                path
                for path in target.rglob("*.gguf")
                if path.is_file() and ".cache" not in path.relative_to(target).parts
            ]
        except OSError:
            ggufs = []

        if file_names:
            ggufs = self._filter_ggufs(ggufs, target, file_names)
        else:
            token = (quant_type or "").strip()
            if token and ggufs:
                by_name = {path.name: path for path in ggufs}
                matched = self.match_gguf_files(list(by_name), token)
                # 严格匹配：公共父目录里只有别的量化时，不能把当前量化误判为已完成。
                ggufs = [by_name[name] for name in matched]
        ggufs.sort(key=lambda path: str(path).lower())

        partials: dict[Path, int] = {}
        for pattern in ("*.incomplete", "*.part", "*.partial"):
            try:
                candidates = list(target.rglob(pattern))
            except OSError:
                candidates = []
            for path in candidates:
                if path in partials:
                    continue
                try:
                    if path.is_file():
                        partials[path] = path.stat().st_size
                except OSError:
                    continue

        def _size(path: Path) -> int:
            try:
                return path.stat().st_size
            except OSError:
                return 0

        complete_bytes = sum(_size(path) for path in ggufs)
        partial_bytes = sum(partials.values())
        if partials:
            status = LOCAL_PARTIAL
        elif ggufs:
            status = LOCAL_COMPLETE
        else:
            status = LOCAL_NONE

        return LocalModelState(
            status=status,
            save_dir=target,
            files=tuple(ggufs),
            partial_files=tuple(sorted(partials, key=lambda path: str(path).lower())),
            partial_bytes=partial_bytes,
            total_bytes=complete_bytes + partial_bytes,
        )

    def _resolve_save_dir(
        self,
        repo_id: str,
        quant_type: str,
        save_dir: str | os.PathLike[str] | None,
        model_name: str | None,
    ) -> Path:
        if save_dir is not None:
            return Path(save_dir).expanduser()
        return self.default_save_dir(repo_id, quant_type, model_name)

    @staticmethod
    def _slug(repo_id: str, quant_type: str, model_name: str | None = None) -> str:
        name = (model_name or repo_id.split("/")[-1]).strip()
        if name.lower().endswith("-gguf"):
            name = name[: -len("-gguf")]
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-._") or "model"
        return f"{safe}-{quant_type}"

    def _prepare_save_dir(self, save_dir: Path) -> Path:
        """下载前建目录：沿用 StorageManager 的 ensure_dirs 约定。"""
        if self._storage is not None:
            self._storage.ensure_dirs(save_dir)
        else:
            save_dir.mkdir(parents=True, exist_ok=True)
        return save_dir

    # ---------- 文件定位 ----------

    @staticmethod
    def match_gguf_files(files: list[str], quant_type: str) -> list[str]:
        """只保留 `.gguf` 且量化名精确匹配的文件（分片会全部返回）。"""
        token = (quant_type or "").strip().lower()
        if not token:
            raise ValueError("quant_type 不能为空")
        pattern = re.compile(r"(?<![a-z0-9])" + re.escape(token) + r"(?![a-z0-9])")
        matched = [
            name
            for name in files
            if name.lower().endswith(".gguf") and pattern.search(name.lower())
        ]
        return sorted(matched, key=str.lower)

    def resolve_files(self, repo_id: str, quant_type: str) -> list[str]:
        """扫描仓库并返回该量化对应的 GGUF 文件列表（通常 1 个，分片时多个）。"""
        files = self._list_repo_files(repo_id)
        matched = self.match_gguf_files(files, quant_type)
        if not matched:
            available = sorted(name for name in files if name.lower().endswith(".gguf"))
            preview = available[:10]
            raise ModelFileNotFoundError(
                f"{repo_id} 中找不到量化 {quant_type} 的 GGUF 文件；"
                f"可用 GGUF: {preview}{' ...' if len(available) > 10 else ''}"
            )
        return matched

    def _list_repo_files(self, repo_id: str) -> list[str]:
        try:
            return list(self._api().list_repo_files(repo_id, repo_type="model"))
        except Exception as exc:
            raise DownloadError(f"读取仓库文件列表失败: {repo_id}") from exc

    def _file_sizes(self, repo_id: str) -> dict[str, int]:
        try:
            info = self._api().model_info(repo_id, files_metadata=True)
        except Exception:
            return {}
        sizes: dict[str, int] = {}
        for sibling in getattr(info, "siblings", None) or []:
            name = getattr(sibling, "rfilename", None)
            size = getattr(sibling, "size", None)
            if name and size:
                sizes[name] = int(size)
        return sizes

    # ---------- 下载 ----------

    @staticmethod
    def _final_path(save_dir: Path, filename: str) -> Path:
        return save_dir / Path(*filename.split("/"))

    @staticmethod
    def _part_path(save_dir: Path, filename: str) -> Path:
        final = ModelDownloader._final_path(save_dir, filename)
        return final.with_name(final.name + PART_SUFFIX)

    @staticmethod
    def _normalise_file_names(
        file_names: Iterable[str] | None,
    ) -> list[str]:
        """校验远程文件树给出的文件名，拒绝绝对路径与路径穿越。"""
        if not file_names:
            return []
        if isinstance(file_names, str):
            file_names = [file_names]
        result: list[str] = []
        for raw in file_names:
            name = str(raw or "").replace("\\", "/").strip()
            while name.startswith("./"):
                name = name[2:]
            name = name.lstrip("/")
            parts = name.split("/")
            if (
                not name
                or not name.lower().endswith(".gguf")
                or any(part in {"", ".", ".."} for part in parts)
            ):
                raise ValueError(f"非法的 GGUF 文件名：{raw!r}")
            result.append(name)
        return sorted(set(result), key=str.lower)

    @staticmethod
    def _filter_ggufs(
        ggufs: Iterable[Path],
        target: Path,
        file_names: Iterable[str],
    ) -> list[Path]:
        try:
            wanted = HFDownloader._normalise_file_names(file_names)
        except ValueError:
            return []
        if not wanted:
            return list(ggufs)
        wanted_paths = {name.lower() for name in wanted}
        wanted_names = {name.rsplit("/", 1)[-1].lower() for name in wanted}
        result: list[Path] = []
        for path in ggufs:
            try:
                rel = path.relative_to(target).as_posix().lower()
            except ValueError:
                rel = path.name.lower()
            if rel in wanted_paths or path.name.lower() in wanted_names:
                result.append(path)
        return result

    @staticmethod
    def _part_bytes(part: Path, expected_size: int | None) -> int:
        if not part.is_file():
            return 0
        try:
            size = part.stat().st_size
        except OSError:
            return 0
        if expected_size is not None and size > expected_size:
            try:
                part.unlink()
            except OSError:
                pass
            return 0
        return size

    def _download_file(
        self,
        repo_id: str,
        filename: str,
        target: Path,
        *,
        expected_size: int | None,
        tqdm_class: type[_BaseTqdm],
    ) -> Path:
        """下载单个文件到稳定的 ``.part``，完成后原子改名（支持 Range 续传）。"""
        final = self._final_path(target, filename)
        final.parent.mkdir(parents=True, exist_ok=True)
        part = final.with_name(final.name + PART_SUFFIX)
        resume_size = self._part_bytes(part, expected_size)

        if expected_size is not None and resume_size == expected_size:
            os.replace(part, final)
            return final

        url = hf_hub_url(
            repo_id=repo_id,
            filename=filename,
            endpoint=self._endpoint,
        )
        headers = (
            {"Authorization": f"Bearer {self._token}"} if self._token else None
        )

        # 用 r+b 而不是 ab：服务器忽略 Range 返回 200 时 http_get 会回退文件指针，
        # 追加模式无法回退，会造成内容重复。
        mode = "r+b" if part.exists() else "wb"
        with part.open(mode) as handle:
            handle.seek(0, os.SEEK_END)
            http_get(
                url,
                handle,
                resume_size=resume_size,
                headers=headers,
                expected_size=expected_size,
                displayed_filename=filename,
                tqdm_class=tqdm_class,
            )

        actual = part.stat().st_size
        if expected_size is not None and actual != expected_size:
            raise DownloadError(
                f"{filename} 大小校验失败：期望 {expected_size} 字节，实际 {actual} 字节"
            )
        os.replace(part, final)
        return final

    def download(
        self,
        repo_id: str,
        quant_type: str,
        *,
        save_dir: str | os.PathLike[str] | None = None,
        model_name: str | None = None,
        requires_agreement: bool = False,
        license_accepted: bool = False,
        model_license: str = "",
        modelscope_repo_id: str = "",
        file_names: Iterable[str] | None = None,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> DownloadResult:
        """下载指定量化的 GGUF 文件（阻塞）。

        ``file_names`` 用于全网搜索：文件名由下载前的仓库文件树决定，此时不再
        按 ``quant_type`` 匹配，直接下载用户选中的 .gguf（分片会全部下载）。
        """
        if requires_agreement and not license_accepted:
            raise LicenseAgreementRequired(repo_id, quant_type, model_license)
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelled(f"下载已取消: {repo_id} ({quant_type})")

        self._apply_endpoint(self._endpoint)
        target = self._resolve_save_dir(repo_id, quant_type, save_dir, model_name)
        self._prepare_save_dir(target)

        explicit = self._normalise_file_names(file_names)
        files = explicit or self.resolve_files(repo_id, quant_type)
        sizes = self._file_sizes(repo_id)
        total_bytes = (
            sum(sizes.get(name, 0) for name in files)
            if all(name in sizes for name in files)
            else 0
        )

        reporter = _ProgressReporter(
            repo_id=repo_id,
            quant_type=quant_type,
            files_total=len(files),
            total_bytes=total_bytes,
            callback=on_progress if on_progress is not None else self._on_progress,
            cancel_event=cancel_event,
        )
        tqdm_class = _make_tqdm_class(reporter)
        started = time.monotonic()
        downloaded: list[Path] = []

        try:
            for filename in files:
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelled(f"下载已取消: {repo_id} ({quant_type})")

                part = self._part_path(target, filename)
                resume_bytes = self._part_bytes(part, sizes.get(filename))
                reporter.begin_file(filename, resume_bytes=resume_bytes)
                try:
                    path = self._download_file(
                        repo_id,
                        filename,
                        target,
                        expected_size=sizes.get(filename),
                        tqdm_class=tqdm_class,
                    )
                except DownloadCancelled:
                    raise
                except DownloadError:
                    raise
                except Exception as exc:
                    raise DownloadError(f"下载 {filename} 失败: {exc}") from exc

                size = path.stat().st_size if path.exists() else sizes.get(filename, 0)
                reporter.finish_file(filename, size)
                downloaded.append(path)
        except DownloadCancelled:
            reporter.emit_cancelled()
            raise

        reporter.emit_completed()
        elapsed = time.monotonic() - started
        total = sum(p.stat().st_size for p in downloaded if p.exists())
        return DownloadResult(
            repo_id=repo_id,
            quant_type=quant_type,
            save_dir=target,
            files=tuple(downloaded),
            total_bytes=total,
            elapsed_s=round(elapsed, 2),
            endpoint=self._endpoint,
        )

    # ---------- 异步 ----------


# 兼容旧代码/测试：原 ModelDownloader 现在就是 HF 适配器。
ModelDownloader = HFDownloader


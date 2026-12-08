r"""后台扫描任务（QThread），避免硬件 / 磁盘扫描阻塞 UI。

``ScanWorker`` 在线程里依次执行：

1. ``HardwareScanner().scan()``  → ``hardware_ready``
2. ``StorageManager().recommend()`` → ``storage_ready``
3. ``ModelRecommender().plan(hardware)`` → ``plan_ready``

任一步失败都会降级（未知设备 / 默认存储目录 / CPU 兜底方案），并通过
``failed`` 把原因回抛给 UI，主线程不会因为异常而崩溃。
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from ..core.hardware import HardwareInfo, HardwareScanner
from ..core.recommender import ModelRecommendation, ModelRecommender, RecommendationPlan
from ..core.remote_search import (
    NETWORK_ERROR_MESSAGE,
    RemoteFeed,
    RemoteSearchError,
    RemoteSearcher,
)
from ..core.storage import StorageDecision, StorageManager

__all__ = [
    "RemoteFileWorker",
    "RemoteLoadMoreWorker",
    "RemoteSearchWorker",
    "ScanWorker",
    "fallback_plan",
    "fallback_storage_decision",
    "unknown_hardware",
]


def unknown_hardware() -> HardwareInfo:
    """扫描失败时的占位硬件信息。"""
    return HardwareInfo(
        cpu_name="未知设备",
        ram_total_gb=0.0,
        ram_available_gb=0.0,
        gpu_name="未知设备",
        vram_total_gb=0.0,
        vram_available_gb=0.0,
        has_cuda=False,
        has_nvidia_gpu=False,
        gpu_vendor="",
        gpu_source="none",
    )


def fallback_storage_decision() -> StorageDecision:
    """存储扫描失败时的默认目录（%LOCALAPPDATA%\\fmzoz）。"""
    local = Path(
        os.environ.get("LOCALAPPDATA")
        or (Path.home() / "AppData" / "Local")
    )
    return StorageDecision(
        base_path=local / "fmzoz",
        use_non_system_drive=False,
        needs_confirmation=False,
        needs_warning=True,
        reason="存储扫描失败，已回退到默认目录",
    )


def fallback_plan() -> RecommendationPlan:
    """推荐引擎异常时的最小 CPU 兜底方案。"""
    recommendation = ModelRecommendation(
        model_name="Qwen2.5-1.5B-Instruct",
        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=1.02,
        est_vram_gb=1.54,
        est_ram_gb=2.04,
        use_cases=("日常问答", "文本润色"),
        notes="扫描失败后的 CPU 兜底方案；1.5B 体积小，内存/显存都能容纳",
        fit="cpu",
        role="recommended",
        est_tok_s=(8, 14),
        model_license="Apache-2.0",
        params_b=1.5,
        modelscope_repo_id="qwen/Qwen2.5-1.5B-Instruct-GGUF",
    )
    return RecommendationPlan(
        items=(recommendation,),
        summary="未能生成完整推荐，已使用最小 CPU 兜底方案",
        warnings=("硬件信息不完整，已按 CPU 运行处理",),
        tier="tiny",
    )


class ScanWorker(QThread):
    """一次完整扫描：硬件 → 存储 → 推荐。"""

    hardware_ready = Signal(object)   # HardwareInfo
    storage_ready = Signal(object)    # StorageDecision
    plan_ready = Signal(object)       # RecommendationPlan
    failed = Signal(str)              # 部分失败原因（UI 已拿到降级数据）

    def __init__(
        self,
        parent=None,
        *,
        scanner: HardwareScanner | None = None,
        storage: StorageManager | None = None,
        recommender: ModelRecommender | None = None,
    ) -> None:
        super().__init__(parent)
        self._scanner = scanner or HardwareScanner()
        self._storage = storage or StorageManager()
        self._recommender = recommender or ModelRecommender()

    def run(self) -> None:
        error: str | None = None

        try:
            hardware = self._scanner.scan()
        except Exception as exc:
            hardware = unknown_hardware()
            error = f"硬件扫描失败：{exc}"

        try:
            storage = self._storage.recommend()
        except Exception as exc:
            storage = fallback_storage_decision()
            error = error or f"存储扫描失败：{exc}"

        try:
            plan = self._recommender.plan(hardware)
        except Exception as exc:
            plan = fallback_plan()
            error = error or f"推荐生成失败：{exc}"

        self.hardware_ready.emit(hardware)
        self.storage_ready.emit(storage)
        self.plan_ready.emit(plan)
        if error is not None:
            self.failed.emit(error)


class RemoteSearchWorker(QThread):
    """后台查询两个源的首批结果，避免网络请求卡住 UI。"""

    results_ready = Signal(str, object)  # query, RemoteFeedPage
    partial = Signal(str)                # 单个来源失败（仍有另一个来源的结果）
    failed = Signal(str)                 # 两个来源都失败

    def __init__(
        self,
        parent=None,
        *,
        feed: RemoteFeed,
    ) -> None:
        super().__init__(parent)
        self._feed = feed

    def run(self) -> None:
        try:
            page = self._feed.initial()
        except RemoteSearchError as exc:
            self.failed.emit(str(exc))
            return
        except Exception:  # noqa: BLE001 - 后台线程绝不能把异常抛给 Qt
            self.failed.emit(NETWORK_ERROR_MESSAGE)
            return
        if page.errors:
            self.partial.emit("；".join(page.errors))
        self.results_ready.emit(self._feed.query, page)


class RemoteLoadMoreWorker(QThread):
    """后台加载下一页，失败时 UI 保留已有列表并显示重试。"""

    page_ready = Signal(object)  # RemoteFeedPage
    failed = Signal(str)

    def __init__(self, parent=None, *, feed: RemoteFeed) -> None:
        super().__init__(parent)
        self._feed = feed

    def run(self) -> None:
        try:
            page = self._feed.load_more()
        except RemoteSearchError as exc:
            self.failed.emit(str(exc))
            return
        except Exception:  # noqa: BLE001
            self.failed.emit(NETWORK_ERROR_MESSAGE)
            return
        self.page_ready.emit(page)


class RemoteFileWorker(QThread):
    """点击远程卡片的下载后，先读取仓库文件树并解析 GGUF。"""

    resolved = Signal(object, object)  # ModelRecommendation, list[dict]
    failed = Signal(str)

    def __init__(
        self,
        parent=None,
        *,
        recommendation: ModelRecommendation,
        searcher: RemoteSearcher,
    ) -> None:
        super().__init__(parent)
        self._recommendation = recommendation
        self._searcher = searcher

    def run(self) -> None:
        try:
            variants = self._searcher.gguf_variants(
                self._recommendation.source,
                self._recommendation.repo_id,
            )
        except RemoteSearchError as exc:
            self.failed.emit(str(exc))
            return
        except Exception:  # noqa: BLE001
            self.failed.emit(NETWORK_ERROR_MESSAGE)
            return
        finally:
            try:
                self._searcher.close()
            except Exception:  # noqa: BLE001
                pass
        self.resolved.emit(self._recommendation, variants)
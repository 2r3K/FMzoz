r"""加载前模型可运行性预估（纯逻辑层，不依赖 Qt）。

目标
====
在真正把 GGUF 权重交给 llama.cpp 之前，先根据当前可用内存、显存、
模型文件大小和量化层数，判断模型是“可以运行”“接近极限”还是“很可能
跑不动”。UI 只对 ``tight`` / ``insufficient`` 弹确认框，避免用户点下
“加载模型”后界面直接卡死。

估算口径与推荐模块保持一致：
- 权重 ≈ GGUF 文件大小；
- KV cache + 运行时开销 ≈ ``0.4 GB + 0.08 × 参数量``（按 4K 上下文）；
- CPU 侧再预留 0.5 GB 给进程与系统；
- GPU 侧按 ``n_gpu_layers`` 比例拆分权重和 KV cache，并额外预留
  0.25 GB 计算缓冲。

这是保守估算，不是精确测量；模型能否加载最终还受驱动、其他程序占用
显存、mmap 行为等因素影响，所以“接近极限”仍然允许用户继续。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .engine import (
    detect_gpu_offload_supported,
    plan_inference,
    read_gguf_metadata,
)
from .hardware import GB, HardwareInfo

__all__ = ["FitReport", "assess_model_fit", "guess_parameters_b"]

FIT_SAFE = "safe"
FIT_TIGHT = "tight"
FIT_INSUFFICIENT = "insufficient"
FIT_UNKNOWN = "unknown"

# 与 recommender._ModelSpec 的估算保持一致。
_KV_BASE_GB = 0.4
_KV_PER_B_GB = 0.08
# CPU 进程 / 系统缓冲，以及 GPU 计算缓冲。
_CPU_BUFFER_GB = 0.5
_GPU_BUFFER_GB = 0.25

_PARAM_RE = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z0-9])")


@dataclass(frozen=True)
class FitReport:
    """一次加载前检查的结果。"""

    status: str
    model_name: str
    model_size_gb: float
    backend: str
    block_count: int
    gpu_layers: int
    ram_need_gb: float
    vram_need_gb: float
    ram_available_gb: float
    vram_available_gb: float
    reason: str
    backend_note: str = ""
    params_b: float = 0.0

    @property
    def needs_confirmation(self) -> bool:
        """只有“接近极限”和“可能跑不动”需要用户二次确认。"""
        return self.status in {FIT_TIGHT, FIT_INSUFFICIENT}

    @property
    def status_label(self) -> str:
        return {
            FIT_SAFE: "可以运行",
            FIT_TIGHT: "接近本机极限",
            FIT_INSUFFICIENT: "可能无法运行",
            FIT_UNKNOWN: "无法预估",
        }.get(self.status, "无法预估")

    @property
    def headline(self) -> str:
        return {
            FIT_TIGHT: "这个模型接近本机极限",
            FIT_INSUFFICIENT: "这个模型很可能跑不动",
        }.get(self.status, "加载前检查")

    @property
    def warning(self) -> str:
        if self.status == FIT_INSUFFICIENT:
            return (
                "继续加载可能导致界面卡死、系统内存耗尽，甚至需要强制结束程序。"
                "建议先卸载其他模型、关闭占用显存的程序，或换更小的量化版本。"
            )
        return (
            "继续加载后系统可能明显变卡，生成速度也会较慢。"
            "如果加载失败，请换更小的量化版本。"
        )

    @property
    def buffer_warning(self) -> str:
        """下载/加载前统一展示的动态内存缓冲预警。"""
        threshold = round(self.ram_need_gb + 2.0, 1)
        return (
            f"⚠️ 当您的可用内存低于 {threshold:.1f} GB 时，"
            "模型可能无法加载或极度卡顿。"
        )


def guess_parameters_b(model_name: str) -> float:
    """从模型名称猜参数量（如 ``Qwen2.5-7B`` → 7.0）。

    名称里没有明确参数量时返回 0，调用方会使用更保守的固定开销。
    """
    values = [
        float(match.group(1))
        for match in _PARAM_RE.finditer(str(model_name or ""))
    ]
    if not values:
        return 0.0
    # 取最大的那个，避免把 “Qwen2.5” 之类的版本号误当参数量。
    return max(values)


def _available(available: float, total: float, *, ratio: float) -> float:
    value = max(0.0, float(available or 0.0))
    if value > 0:
        return value
    total_value = max(0.0, float(total or 0.0))
    return round(total_value * ratio, 2) if total_value > 0 else 0.0


def _unknown_report(
    *,
    model_name: str,
    model_size_gb: float,
    reason: str,
) -> FitReport:
    return FitReport(
        status=FIT_UNKNOWN,
        model_name=model_name,
        model_size_gb=model_size_gb,
        backend="未知",
        block_count=0,
        gpu_layers=0,
        ram_need_gb=0.0,
        vram_need_gb=0.0,
        ram_available_gb=0.0,
        vram_available_gb=0.0,
        reason=reason,
    )


def _is_tight(need: float, available: float) -> bool:
    """资源够用，但剩余空间低于 15% 或 0.75 GB 时视为接近极限。"""
    if available <= 0:
        return False
    headroom = available - need
    return headroom < max(0.75, available * 0.15)


def _is_hard_over(need: float, available: float) -> bool:
    """明显超出可用资源；轻微超出（共享显存 / 系统回收可兜底）算“接近极限”。"""
    if available <= 0:
        return False
    tolerance = max(0.2, available * 0.05)
    return need > available + tolerance


def assess_model_fit(
    model_path: str | Path,
    hardware: HardwareInfo | None,
    *,
    model_name: str = "",
    size_bytes: int | None = None,
    metadata: dict | None = None,
    gpu_offload_supported: bool | None = None,
) -> FitReport:
    """判断一个 GGUF 模型在当前设备上是否适合加载。

    ``size_bytes`` / ``metadata`` 主要供测试注入；正常调用只传路径和硬件，
    函数会读取文件大小和 GGUF 头部（毫秒级，不加载权重）。
    """
    path = Path(model_path)
    name = model_name or path.stem

    if size_bytes is None:
        try:
            size_bytes = path.stat().st_size
        except OSError:
            return _unknown_report(
                model_name=name,
                model_size_gb=0.0,
                reason="无法读取模型文件大小，跳过加载前预估。",
            )
    size_bytes = max(0, int(size_bytes))
    size_gb = round(size_bytes / GB, 2)

    if size_bytes <= 0:
        return _unknown_report(
            model_name=name,
            model_size_gb=0.0,
            reason="模型文件为空，无法预估资源占用。",
        )

    if hardware is None:
        return _unknown_report(
            model_name=name,
            model_size_gb=size_gb,
            reason="硬件信息尚未就绪，跳过加载前预估。",
        )

    ram_available = _available(
        hardware.ram_available_gb, hardware.ram_total_gb, ratio=0.75
    )
    if ram_available <= 0:
        return _unknown_report(
            model_name=name,
            model_size_gb=size_gb,
            reason="无法读取可用内存，跳过加载前预估。",
        )

    if metadata is None:
        try:
            metadata = dict(read_gguf_metadata(path))
        except Exception:  # noqa: BLE001 - 预检失败不应阻止用户尝试
            metadata = {}
    metadata = dict(metadata or {})

    if gpu_offload_supported is None:
        gpu_supported = detect_gpu_offload_supported()
    else:
        gpu_supported = bool(gpu_offload_supported)

    plan = plan_inference(
        hardware,
        size_bytes,
        metadata,
        gpu_offload_supported=gpu_supported,
    )

    params_b = guess_parameters_b(name)
    if params_b > 0:
        overhead = _KV_BASE_GB + params_b * _KV_PER_B_GB
    else:
        # 不知道参数量时按 0.8 GB 固定开销估算。
        overhead = 0.8
    kv_gb = max(0.0, overhead - _KV_BASE_GB)

    weights_gb = size_gb
    if plan.backend == "GPU" and plan.block_count > 0:
        if plan.n_gpu_layers < 0:
            fraction = 1.0
        else:
            fraction = min(1.0, max(0.0, plan.n_gpu_layers / plan.block_count))
        vram_available = _available(
            hardware.vram_available_gb, hardware.vram_total_gb, ratio=0.75
        )
        vram_need = (
            weights_gb * fraction
            + kv_gb * fraction
            + _GPU_BUFFER_GB
        )
        ram_need = (
            weights_gb * (1.0 - fraction)
            + kv_gb * (1.0 - fraction)
            + _CPU_BUFFER_GB
        )
    else:
        vram_available = 0.0
        vram_need = 0.0
        ram_need = weights_gb + kv_gb + _CPU_BUFFER_GB

    vram_need = round(max(0.0, vram_need), 2)
    ram_need = round(max(0.0, ram_need), 2)
    vram_available = round(vram_available, 2)
    ram_available = round(ram_available, 2)

    backend_note = ""
    if hardware.has_cuda and not gpu_supported:
        backend_note = (
            "检测到 NVIDIA 显卡，但当前 llama.cpp 是 CPU-only 构建，"
            "显卡不会参与计算，模型将全部占用内存。"
        )
    elif not hardware.has_cuda and hardware.gpu_name:
        backend_note = "未检测到可用的 CUDA 显卡，模型将使用 CPU 推理。"

    vram_over = _is_hard_over(vram_need, vram_available)
    ram_over = _is_hard_over(ram_need, ram_available)
    vram_tight = _is_tight(vram_need, vram_available) or (
        vram_need > vram_available and not vram_over
    )
    ram_tight = _is_tight(ram_need, ram_available) or (
        ram_need > ram_available and not ram_over
    )

    if vram_over or ram_over:
        status = FIT_INSUFFICIENT
        parts: list[str] = []
        if vram_over:
            parts.append(
                f"预计需要显存 {vram_need:.1f} GB，当前可用 {vram_available:.1f} GB"
            )
        if ram_over:
            parts.append(
                f"预计需要内存 {ram_need:.1f} GB，当前可用 {ram_available:.1f} GB"
            )
        reason = "；".join(parts) + "，加载后很可能卡死或报错。"
    elif vram_tight or ram_tight:
        status = FIT_TIGHT
        details: list[str] = []
        if vram_need > 0:
            suffix = "（略超）" if vram_need > vram_available else ""
            details.append(
                f"显存 {vram_need:.1f}/{vram_available:.1f} GB{suffix}"
            )
        suffix = "（略超）" if ram_need > ram_available else ""
        details.append(f"内存 {ram_need:.1f}/{ram_available:.1f} GB{suffix}")
        reason = "资源接近上限：" + "，".join(details) + "，加载后可能明显卡顿。"
    else:
        status = FIT_SAFE
        details = []
        if vram_need > 0:
            details.append(
                f"显存 {vram_need:.1f}/{vram_available:.1f} GB"
            )
        details.append(f"内存 {ram_need:.1f}/{ram_available:.1f} GB")
        reason = "预计资源充足：" + "，".join(details) + "。"

    return FitReport(
        status=status,
        model_name=name,
        model_size_gb=size_gb,
        backend=plan.backend,
        block_count=plan.block_count,
        gpu_layers=plan.n_gpu_layers,
        ram_need_gb=ram_need,
        vram_need_gb=vram_need,
        ram_available_gb=ram_available,
        vram_available_gb=vram_available,
        reason=reason,
        backend_note=backend_note,
        params_b=params_b,
    )

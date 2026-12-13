r"""全网模型的下载前资源估算与智能匹配查询。

远程卡片在下载前只有仓库名/标签，没有 GGUF 文件大小；这里按参数量与量化
做保守估算，用于“红线拦截”和“智能匹配”。真正下载时仍会解析仓库文件树。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .fit_check import guess_parameters_b
from .hardware import HardwareInfo

__all__ = [
    "RemoteRisk",
    "assess_remote_risk",
    "detect_quant",
    "smart_query",
]

_QUANT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<quant>"
    r"(?:I?Q\d+(?:_[A-Z0-9]+)*|F16|F32|BF16|FP16|FP32)"
    r")(?![A-Za-z0-9.])",
    re.IGNORECASE,
)
_QUANT_FACTORS = (
    ("Q2", 0.40),
    ("Q3", 0.50),
    ("Q4", 0.63),
    ("Q5", 0.75),
    ("Q6", 0.85),
    ("Q8", 1.07),
    ("F16", 2.00),
    ("BF16", 2.00),
    ("FP16", 2.00),
    ("F32", 4.00),
    ("FP32", 4.00),
)


def detect_quant(*texts: object) -> str:
    """从仓库名/标签里识别量化；无法识别时按最常见的 Q4_K_M 估算。"""
    for text in texts:
        if isinstance(text, (list, tuple)):
            source = " ".join(str(item) for item in text)
        else:
            source = str(text or "")
        match = _QUANT_RE.search(source)
        if match:
            return match.group("quant").upper()
    return "Q4_K_M"


def _size_factor(quant: str) -> float:
    upper = quant.upper()
    for prefix, factor in _QUANT_FACTORS:
        if upper.startswith(prefix):
            return factor
    return 0.63


def _target_params(hardware: HardwareInfo) -> float:
    if getattr(hardware, "is_integrated_or_virtual", False):
        return 1.5 if hardware.ram_total_gb >= 8 else 0.5
    vram = float(hardware.vram_total_gb or 0.0)
    if vram < 6.0:
        return 7.0
    if vram < 12.0:
        return 7.0
    if vram < 20.0:
        return 14.0
    return 32.0


def smart_query(hardware: HardwareInfo | None) -> str:
    """根据总内存/总显存生成可直接搜索的 GGUF 关键词。"""
    if hardware is None:
        return "1.5B GGUF"
    target = _target_params(hardware)
    label = f"{target:g}".rstrip("0").rstrip(".")
    return f"{label}B GGUF"


@dataclass(frozen=True)
class RemoteRisk:
    repo_id: str
    params_b: float
    quant: str
    size_gb: float
    ram_need_gb: float
    vram_need_gb: float
    severity: str  # ok / warning
    target_params_b: float

    @property
    def needs_warning(self) -> bool:
        return self.severity == "warning"

    @property
    def buffer_threshold_gb(self) -> float:
        return round(self.ram_need_gb + 2.0, 1)

    @property
    def needed_text(self) -> str:
        return (
            f"约 {self.ram_need_gb:.1f} GB 内存 / "
            f"{self.vram_need_gb:.1f} GB 显存"
        )

    @property
    def warning_text(self) -> str:
        return (
            "警告：该模型可能超出了您的电脑配置"
            f"（需要约 {self.ram_need_gb:.1f} GB 内存/"
            f"{self.vram_need_gb:.1f} GB 显存），"
            "强行加载大概率会失败或极度卡顿。确定要继续下载吗？"
        )

    @property
    def buffer_warning(self) -> str:
        return (
            f"⚠️ 当您的可用内存低于 {self.buffer_threshold_gb:.1f} GB 时，"
            "模型可能无法加载或极度卡顿。"
        )

    @property
    def recommended(self) -> bool:
        return (
            self.params_b > 0
            and not self.needs_warning
            and self.params_b <= self.target_params_b * 1.25
        )


def assess_remote_risk(
    repo_id: str,
    hardware: HardwareInfo | None,
    *,
    tags: tuple[str, ...] | list[str] = (),
    quant: str = "",
) -> RemoteRisk:
    """估算远程仓库在当前硬件上的内存/显存风险。"""
    text = " ".join((repo_id or "", *[str(tag) for tag in tags]))
    params_b = guess_parameters_b(text)
    normalized_quant = (quant or "").strip().upper()
    if normalized_quant in {"", "GGUF"}:
        detected_quant = detect_quant(repo_id, tags)
    else:
        detected_quant = normalized_quant
    target = _target_params(hardware) if hardware is not None else 0.0

    if hardware is None or params_b <= 0:
        return RemoteRisk(
            repo_id=repo_id,
            params_b=params_b,
            quant=detected_quant,
            size_gb=0.0,
            ram_need_gb=0.0,
            vram_need_gb=0.0,
            severity="ok",
            target_params_b=target,
        )

    size_gb = round(params_b * _size_factor(detected_quant), 2)
    kv_gb = 0.4 + params_b * 0.08
    ram_need = round(size_gb + kv_gb + 0.5, 2)
    vram_need = round(size_gb + kv_gb, 2)
    ram_total = max(0.0, float(hardware.ram_total_gb or 0.0))
    vram_total = max(0.0, float(hardware.vram_total_gb or 0.0))

    severe = False
    if ram_total > 0 and ram_need > ram_total * 0.90:
        severe = True
    if params_b >= 7.0 and vram_need > max(2.0, vram_total * 2.0):
        severe = True
    if (
        getattr(hardware, "is_integrated_or_virtual", False)
        and params_b >= 7.0
    ):
        severe = True

    return RemoteRisk(
        repo_id=repo_id,
        params_b=params_b,
        quant=detected_quant,
        size_gb=size_gb,
        ram_need_gb=ram_need,
        vram_need_gb=vram_need,
        severity="warning" if severe else "ok",
        target_params_b=target,
    )

r"""实验室硬件能力分级（纯逻辑层，不 import GUI）。

根据显存与内存把机器分成三档，并用 :meth:`CapabilityManager.can_run` 判断
某个实验室功能是否允许真实执行。能力不足时，UI 必须降级为 Mock 模拟，
不允许伪装成真实微调/量化。

分级（同时满足显存与内存门槛）：
- TIER_LOW  : < 8 GB 显存或 < 32 GB 内存；仅推理 + 模拟演示；
- TIER_MID  : >= 8 GB 显存且 >= 32 GB 内存；LoRA / 向量微调；
- TIER_HIGH : >= 24 GB 显存且 >= 64 GB 内存；全量微调、真实 GGUF 量化、剪枝。

注意：真实量化还需要 llama.cpp 工具链，能力分级只代表“硬件门槛”，
不代表工具链已经随安装包分发。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "FEATURE_DISTILL",
    "FEATURE_FULL_FINETUNE",
    "FEATURE_INFERENCE",
    "FEATURE_LORA_FINETUNE",
    "FEATURE_MOCK_QUANTIZE",
    "FEATURE_PRUNE",
    "FEATURE_REAL_QUANTIZE",
    "FEATURE_VECTOR_FINETUNE",
    "FEATURE_LABELS",
    "TIER_HIGH",
    "TIER_LABELS",
    "TIER_LOW",
    "TIER_MID",
    "CapabilityManager",
    "CapabilityReport",
]

TIER_LOW = "low"
TIER_MID = "mid"
TIER_HIGH = "high"

TIER_LABELS = {
    TIER_LOW: "低配 / 演示模式",
    TIER_MID: "中配 / 部分真实功能",
    TIER_HIGH: "高配 / 真实执行",
}

# 公开的 feature_name，避免 UI 与测试散落魔法字符串。
FEATURE_INFERENCE = "inference"
FEATURE_MOCK_QUANTIZE = "mock_quantize"
FEATURE_REAL_QUANTIZE = "real_quantize"
FEATURE_LORA_FINETUNE = "lora_finetune"
FEATURE_VECTOR_FINETUNE = "vector_finetune"
FEATURE_FULL_FINETUNE = "full_finetune"
FEATURE_PRUNE = "prune"
FEATURE_DISTILL = "distill"

FEATURE_LABELS = {
    FEATURE_INFERENCE: "本地推理",
    FEATURE_MOCK_QUANTIZE: "模拟量化演示",
    FEATURE_REAL_QUANTIZE: "真实 GGUF 量化",
    FEATURE_LORA_FINETUNE: "LoRA 微调",
    FEATURE_VECTOR_FINETUNE: "向量微调",
    FEATURE_FULL_FINETUNE: "全量微调",
    FEATURE_PRUNE: "模型剪枝",
    FEATURE_DISTILL: "模型蒸馏",
}

_FEATURE_REQUIREMENTS = {
    FEATURE_INFERENCE: TIER_LOW,
    FEATURE_MOCK_QUANTIZE: TIER_LOW,
    FEATURE_LORA_FINETUNE: TIER_MID,
    FEATURE_VECTOR_FINETUNE: TIER_MID,
    FEATURE_FULL_FINETUNE: TIER_HIGH,
    FEATURE_REAL_QUANTIZE: TIER_HIGH,
    FEATURE_PRUNE: TIER_HIGH,
    FEATURE_DISTILL: TIER_HIGH,
}

_TIER_RANK = {TIER_LOW: 0, TIER_MID: 1, TIER_HIGH: 2}

_FEATURE_ALIASES = {
    "infer": FEATURE_INFERENCE,
    "inference": FEATURE_INFERENCE,
    "mock": FEATURE_MOCK_QUANTIZE,
    "mock_quantize": FEATURE_MOCK_QUANTIZE,
    "mock_quantization": FEATURE_MOCK_QUANTIZE,
    "quantize": FEATURE_REAL_QUANTIZE,
    "quantization": FEATURE_REAL_QUANTIZE,
    "real_quantize": FEATURE_REAL_QUANTIZE,
    "real_quantization": FEATURE_REAL_QUANTIZE,
    "lora": FEATURE_LORA_FINETUNE,
    "lora_finetune": FEATURE_LORA_FINETUNE,
    "vector": FEATURE_VECTOR_FINETUNE,
    "vector_finetune": FEATURE_VECTOR_FINETUNE,
    "full": FEATURE_FULL_FINETUNE,
    "full_finetune": FEATURE_FULL_FINETUNE,
    "prune": FEATURE_PRUNE,
    "pruning": FEATURE_PRUNE,
    "distill": FEATURE_DISTILL,
    "distillation": FEATURE_DISTILL,
}

MIN_MID_VRAM_GB = 8.0
MIN_MID_RAM_GB = 32.0
MIN_HIGH_VRAM_GB = 24.0
MIN_HIGH_RAM_GB = 64.0


def _as_float(value: Any) -> float:
    try:
        return max(0.0, float(value or 0.0))
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class CapabilityReport:
    """一次能力评估的完整结果，便于 UI 展示与日志记录。"""

    tier: str
    vram_gb: float
    ram_gb: float
    reason: str
    features: tuple[str, ...]

    @property
    def tier_label(self) -> str:
        return TIER_LABELS.get(self.tier, self.tier)

    @property
    def demo_mode(self) -> bool:
        return self.tier == TIER_LOW

    @property
    def real_mode(self) -> bool:
        return self.tier == TIER_HIGH


class CapabilityManager:
    """根据硬件评估实验室功能的真实/模拟执行权限。

    ``force_real`` 只关闭 UI 的 Mock 自动降级，不会改变硬件分级本身；
    真正的组件检查与低配确认仍在 UI/执行入口完成。
    """

    def __init__(
        self,
        hardware: Any | None = None,
        *,
        force_real: bool = False,
    ) -> None:
        self._hardware = hardware
        self._force_real = bool(force_real)
        self._report = self._assess(hardware)

    @classmethod
    def from_hardware(cls, hardware: Any | None) -> CapabilityManager:
        return cls(hardware)

    @property
    def hardware(self) -> Any | None:
        return self._hardware

    @property
    def report(self) -> CapabilityReport:
        return self._report

    @property
    def force_real(self) -> bool:
        return self._force_real

    def set_force_real(self, force_real: bool) -> None:
        """设置后立刻影响 can_run，不需要重启或重新扫描硬件。"""
        self._force_real = bool(force_real)

    @property
    def tier(self) -> str:
        return self._report.tier

    @property
    def tier_label(self) -> str:
        return self._report.tier_label

    @property
    def is_low(self) -> bool:
        return self.tier == TIER_LOW

    @property
    def is_mid(self) -> bool:
        return self.tier == TIER_MID

    @property
    def is_high(self) -> bool:
        return self.tier == TIER_HIGH

    @property
    def demo_mode(self) -> bool:
        return self.is_low and not self._force_real

    @property
    def real_mode_unlocked(self) -> bool:
        return self.is_high or self._force_real

    @property
    def reason(self) -> str:
        return self._report.reason

    def refresh(self, hardware: Any | None = None) -> CapabilityReport:
        """硬件扫描完成后重新评估（主窗口启动时为 None，稍后回填）。"""
        if hardware is not None:
            self._hardware = hardware
        self._report = self._assess(self._hardware)
        return self._report

    def set_hardware(self, hardware: Any | None) -> CapabilityReport:
        return self.refresh(hardware)

    def normalize_feature(self, feature_name: str | None) -> str:
        if not isinstance(feature_name, str):
            return ""
        return _FEATURE_ALIASES.get(feature_name.strip().lower(), "")

    def hardware_can_run(self, feature_name: str) -> bool:
        """仅按硬件门槛判断，不受 force_real 影响。"""
        feature = self.normalize_feature(feature_name)
        required = _FEATURE_REQUIREMENTS.get(feature)
        if required is None:
            return False
        return _TIER_RANK[self.tier] >= _TIER_RANK[required]

    def can_run(self, feature_name: str) -> bool:
        """feature_name 对应功能是否允许真实执行。

        未知功能一律返回 False（fail closed）；``force_real=True`` 时，
        已知功能跳过硬件门槛，是否真的可执行由 UI 继续检查 DLC 组件。
        """
        feature = self.normalize_feature(feature_name)
        if not feature:
            return False
        if self._force_real:
            return True
        return self.hardware_can_run(feature)

    def required_tier(self, feature_name: str) -> str | None:
        feature = self.normalize_feature(feature_name)
        return _FEATURE_REQUIREMENTS.get(feature)

    def available_real_features(self) -> tuple[str, ...]:
        return tuple(
            feature
            for feature in _FEATURE_REQUIREMENTS
            if self.can_run(feature)
            and feature
            not in {FEATURE_INFERENCE, FEATURE_MOCK_QUANTIZE}
        )

    @staticmethod
    def _assess(hardware: Any | None) -> CapabilityReport:
        if hardware is None:
            return CapabilityReport(
                tier=TIER_LOW,
                vram_gb=0.0,
                ram_gb=0.0,
                reason="尚未完成硬件扫描，默认锁定为演示模拟模式",
                features=(FEATURE_INFERENCE, FEATURE_MOCK_QUANTIZE),
            )

        vram = _as_float(getattr(hardware, "vram_total_gb", 0.0))
        ram = _as_float(getattr(hardware, "ram_total_gb", 0.0))
        integrated = bool(
            getattr(hardware, "is_integrated_or_virtual", False)
        )

        if integrated:
            tier = TIER_LOW
            reason = "检测到核显/虚拟显卡，实验室功能锁定为演示模拟模式"
        elif vram >= MIN_HIGH_VRAM_GB and ram >= MIN_HIGH_RAM_GB:
            tier = TIER_HIGH
            reason = (
                f"显存 {vram:.1f} GB / 内存 {ram:.1f} GB，达到高配门槛"
            )
        elif vram >= MIN_MID_VRAM_GB and ram >= MIN_MID_RAM_GB:
            tier = TIER_MID
            reason = (
                f"显存 {vram:.1f} GB / 内存 {ram:.1f} GB，达到中配门槛"
            )
        else:
            tier = TIER_LOW
            reason = (
                f"显存 {vram:.1f} GB / 内存 {ram:.1f} GB，未达到 "
                f"{MIN_MID_VRAM_GB:.0f} GB 显存 + "
                f"{MIN_MID_RAM_GB:.0f} GB 内存的中配门槛，"
                "实验室功能锁定为演示模拟模式"
            )

        features = tuple(
            feature
            for feature, required in _FEATURE_REQUIREMENTS.items()
            if _TIER_RANK[tier] >= _TIER_RANK[required]
        )
        return CapabilityReport(
            tier=tier,
            vram_gb=vram,
            ram_gb=ram,
            reason=reason,
            features=features,
        )

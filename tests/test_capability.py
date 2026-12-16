"""V2.1.0 实验室 CapabilityManager 分级与 can_run 测试。"""

from __future__ import annotations

from src.core.capability import (
    FEATURE_DISTILL,
    FEATURE_FULL_FINETUNE,
    FEATURE_INFERENCE,
    FEATURE_LORA_FINETUNE,
    FEATURE_MOCK_QUANTIZE,
    FEATURE_PRUNE,
    FEATURE_REAL_QUANTIZE,
    FEATURE_VECTOR_FINETUNE,
    TIER_HIGH,
    TIER_LOW,
    TIER_MID,
    CapabilityManager,
)
from src.core.hardware import HardwareInfo


def _hardware(
    vram: float,
    ram: float,
    *,
    integrated: bool = False,
) -> HardwareInfo:
    return HardwareInfo(
        cpu_name="CPU",
        ram_total_gb=ram,
        ram_available_gb=max(0.0, ram / 2),
        gpu_name="GPU",
        vram_total_gb=vram,
        vram_available_gb=max(0.0, vram / 2),
        has_cuda=not integrated,
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        has_nvidia_gpu=not integrated,
        gpu_vendor="NVIDIA",
        gpu_source="test",
        is_integrated_or_virtual=integrated,
    )


def test_low_tier_forces_demo_mode() -> None:
    manager = CapabilityManager(_hardware(4.0, 16.0))

    assert manager.tier == TIER_LOW
    assert manager.demo_mode is True
    assert manager.real_mode_unlocked is False
    assert manager.can_run(FEATURE_INFERENCE) is True
    assert manager.can_run(FEATURE_MOCK_QUANTIZE) is True
    assert manager.can_run(FEATURE_REAL_QUANTIZE) is False
    assert manager.can_run(FEATURE_LORA_FINETUNE) is False
    assert manager.can_run(FEATURE_FULL_FINETUNE) is False
    assert manager.can_run(FEATURE_PRUNE) is False
    assert "演示" in manager.reason


def test_mid_tier_unlocks_lora_and_vector_only() -> None:
    manager = CapabilityManager(_hardware(8.0, 32.0))

    assert manager.tier == TIER_MID
    assert manager.demo_mode is False
    assert manager.real_mode_unlocked is False
    assert manager.can_run(FEATURE_LORA_FINETUNE) is True
    assert manager.can_run(FEATURE_VECTOR_FINETUNE) is True
    assert manager.can_run(FEATURE_REAL_QUANTIZE) is False
    assert manager.can_run(FEATURE_FULL_FINETUNE) is False
    assert manager.can_run(FEATURE_PRUNE) is False
    assert manager.can_run(FEATURE_DISTILL) is False
    assert set(manager.available_real_features()) == {
        FEATURE_LORA_FINETUNE,
        FEATURE_VECTOR_FINETUNE,
    }


def test_high_tier_unlocks_all_real_features() -> None:
    manager = CapabilityManager(_hardware(24.0, 64.0))

    assert manager.tier == TIER_HIGH
    assert manager.demo_mode is False
    assert manager.real_mode_unlocked is True
    for feature in (
        FEATURE_REAL_QUANTIZE,
        FEATURE_LORA_FINETUNE,
        FEATURE_VECTOR_FINETUNE,
        FEATURE_FULL_FINETUNE,
        FEATURE_PRUNE,
        FEATURE_DISTILL,
    ):
        assert manager.can_run(feature) is True


def test_force_real_skips_hardware_gate_but_keeps_unknown_false() -> None:
    manager = CapabilityManager(_hardware(4.0, 16.0), force_real=True)

    assert manager.tier == TIER_LOW
    assert manager.force_real is True
    assert manager.demo_mode is False
    assert manager.real_mode_unlocked is True
    assert manager.hardware_can_run(FEATURE_REAL_QUANTIZE) is False
    assert manager.can_run(FEATURE_REAL_QUANTIZE) is True
    assert manager.can_run(FEATURE_FULL_FINETUNE) is True
    assert manager.can_run("unknown_feature") is False

    manager.set_force_real(False)
    assert manager.can_run(FEATURE_REAL_QUANTIZE) is False
    assert manager.demo_mode is True


def test_thresholds_require_both_vram_and_ram() -> None:
    assert CapabilityManager(_hardware(8.0, 16.0)).tier == TIER_LOW
    assert CapabilityManager(_hardware(4.0, 64.0)).tier == TIER_LOW
    assert CapabilityManager(_hardware(24.0, 32.0)).tier == TIER_MID
    assert CapabilityManager(_hardware(8.0, 64.0)).tier == TIER_MID
    assert CapabilityManager(_hardware(24.0, 64.0)).tier == TIER_HIGH


def test_integrated_gpu_is_always_low() -> None:
    manager = CapabilityManager(_hardware(32.0, 128.0, integrated=True))

    assert manager.tier == TIER_LOW
    assert manager.can_run(FEATURE_REAL_QUANTIZE) is False


def test_feature_aliases_and_unknown_features() -> None:
    high = CapabilityManager(_hardware(24.0, 64.0))
    low = CapabilityManager(_hardware(4.0, 16.0))

    assert high.can_run("lora") is True
    assert high.can_run("full") is True
    assert high.can_run("quantize") is True
    assert high.can_run("pruning") is True
    assert low.can_run("unknown_feature") is False
    assert low.can_run("") is False
    assert low.required_tier("real_quantize") == TIER_HIGH


def test_refresh_updates_tier_and_no_hardware_defaults_low() -> None:
    manager = CapabilityManager(None)
    assert manager.tier == TIER_LOW

    manager.refresh(_hardware(24.0, 64.0))
    assert manager.tier == TIER_HIGH
    assert manager.can_run(FEATURE_REAL_QUANTIZE) is True

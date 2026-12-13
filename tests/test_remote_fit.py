r"""全网模型红线估算与智能匹配测试。"""

from __future__ import annotations

from src.core.hardware import HardwareInfo
from src.core.remote_fit import assess_remote_risk, detect_quant, smart_query


def _hardware(
    *,
    ram: float = 16.0,
    vram: float = 4.0,
    cuda: bool = True,
    integrated: bool = False,
) -> HardwareInfo:
    return HardwareInfo(
        cpu_name="i5",
        ram_total_gb=ram,
        ram_available_gb=8.0,
        gpu_name="Intel UHD Graphics" if integrated else "RTX 3050 Ti",
        vram_total_gb=vram,
        vram_available_gb=vram * 0.75,
        has_cuda=cuda,
        gpu_vendor="Intel" if integrated else "NVIDIA",
        is_integrated_or_virtual=integrated,
    )


def test_14b_q4_on_16gb_4gb_triggers_warning() -> None:
    risk = assess_remote_risk(
        "org/DeepSeek-14B-Instruct-GGUF",
        _hardware(),
        tags=("gguf", "Q4_K_M"),
    )

    assert risk.params_b == 14.0
    assert risk.quant == "Q4_K_M"
    assert risk.needs_warning is True
    assert risk.ram_need_gb > 0
    assert "内存" in risk.warning_text
    assert "显存" in risk.warning_text
    assert f"{risk.ram_need_gb + 2:.1f} GB" in risk.buffer_warning


def test_7b_q4_on_16gb_4gb_is_allowed() -> None:
    risk = assess_remote_risk(
        "org/Qwen2.5-7B-Instruct-GGUF",
        _hardware(),
        tags=("gguf", "Q4_K_M"),
    )

    assert risk.params_b == 7.0
    assert risk.needs_warning is False
    assert "内存" in risk.buffer_warning


def test_integrated_gpu_7b_triggers_cpu_warning() -> None:
    risk = assess_remote_risk(
        "org/Qwen2.5-7B-Instruct-GGUF",
        _hardware(vram=0.0, cuda=False, integrated=True),
        tags=("gguf", "Q4_K_M"),
    )

    assert risk.needs_warning is True


def test_small_model_does_not_warn() -> None:
    risk = assess_remote_risk(
        "org/Qwen2.5-1.5B-Instruct-GGUF",
        _hardware(vram=0.0, cuda=False, integrated=True),
        tags=("gguf", "Q4_K_M"),
    )

    assert risk.params_b == 1.5
    assert risk.needs_warning is False


def test_smart_query_uses_hardware() -> None:
    assert smart_query(_hardware(vram=0.0, cuda=False, integrated=True)) == "1.5B GGUF"
    assert smart_query(_hardware(vram=4.0)) == "7B GGUF"
    assert smart_query(_hardware(vram=16.0)) == "14B GGUF"
    assert smart_query(_hardware(vram=24.0)) == "32B GGUF"


def test_unknown_params_are_not_blocked() -> None:
    risk = assess_remote_risk("org/custom-gguf", _hardware())

    assert risk.params_b == 0.0
    assert risk.needs_warning is False


def test_quant_detection_ignores_qwen_version() -> None:
    assert detect_quant("org/Qwen2.5-7B-Instruct-GGUF") == "Q4_K_M"
    assert detect_quant("org/Qwen2.5-7B-Instruct-GGUF", ["Q4_K_M"]) == "Q4_K_M"
    assert detect_quant("org/Model-Q8_0-GGUF") == "Q8_0"

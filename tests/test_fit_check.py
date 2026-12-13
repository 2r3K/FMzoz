r"""加载前模型可运行性评估测试（不加载真实模型）。"""

from __future__ import annotations

from pathlib import Path

from src.core.fit_check import (
    FIT_INSUFFICIENT,
    FIT_SAFE,
    FIT_TIGHT,
    FIT_UNKNOWN,
    assess_model_fit,
    guess_parameters_b,
)
from src.core.hardware import GB, HardwareInfo


def _hardware(
    *,
    ram_total: float = 15.85,
    ram_available: float = 9.96,
    vram_total: float = 4.0,
    vram_available: float = 3.24,
    cuda: bool = True,
) -> HardwareInfo:
    return HardwareInfo(
        cpu_name="Intel Core i5-11400H",
        ram_total_gb=ram_total,
        ram_available_gb=ram_available,
        gpu_name="NVIDIA GeForce RTX 3050 Ti Laptop GPU" if cuda else "",
        vram_total_gb=vram_total,
        vram_available_gb=vram_available,
        has_cuda=cuda,
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        has_nvidia_gpu=cuda,
        gpu_vendor="NVIDIA" if cuda else "",
        gpu_source="nvidia-smi" if cuda else "none",
    )


_METADATA = {
    "general.architecture": "llama",
    "llama.block_count": 32,
    "llama.context_length": 8192,
}


def test_cpu_only_14gb_7b_is_insufficient() -> None:
    report = assess_model_fit(
        "DeepSeek-7B-Original.gguf",
        _hardware(),
        size_bytes=int(14.19 * GB),
        metadata=_METADATA,
        gpu_offload_supported=False,
    )

    assert report.status == FIT_INSUFFICIENT
    assert report.needs_confirmation is True
    assert report.backend == "CPU"
    assert report.ram_need_gb > report.ram_available_gb
    assert "CPU-only" in report.backend_note
    assert "内存" in report.reason
    assert f"{report.ram_need_gb + 2:.1f} GB" in report.buffer_warning


def test_4gb_gpu_with_7b_q4_is_tight_not_impossible() -> None:
    report = assess_model_fit(
        "DeepSeek-7B-Original-Q4_K_M.gguf",
        _hardware(),
        size_bytes=int(4.36 * GB),
        metadata=_METADATA,
        gpu_offload_supported=True,
    )

    assert report.status == FIT_TIGHT
    assert report.needs_confirmation is True
    assert report.backend == "GPU"
    assert report.gpu_layers == 20
    assert report.vram_need_gb > report.vram_available_gb
    assert report.vram_need_gb - report.vram_available_gb < 0.5


def test_cpu_only_small_model_is_safe_and_silent() -> None:
    report = assess_model_fit(
        "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
        _hardware(cuda=False, vram_total=0, vram_available=0),
        size_bytes=int(1.02 * GB),
        metadata=_METADATA,
        gpu_offload_supported=False,
    )

    assert report.status == FIT_SAFE
    assert report.needs_confirmation is False
    assert report.vram_need_gb == 0.0
    assert report.ram_need_gb < report.ram_available_gb


def test_unknown_hardware_skips_confirmation() -> None:
    report = assess_model_fit(
        "model.gguf",
        None,
        size_bytes=int(4.0 * GB),
        metadata=_METADATA,
    )

    assert report.status == FIT_UNKNOWN
    assert report.needs_confirmation is False
    assert "硬件信息尚未就绪" in report.reason


def test_missing_file_skips_confirmation(tmp_path: Path) -> None:
    report = assess_model_fit(tmp_path / "missing.gguf", _hardware())

    assert report.status == FIT_UNKNOWN
    assert report.needs_confirmation is False


def test_parameter_count_guess() -> None:
    assert guess_parameters_b("DeepSeek-7B-Original") == 7.0
    assert guess_parameters_b("Qwen2.5-1.5B-Instruct-Q4_K_M") == 1.5
    assert guess_parameters_b("Qwen2.5-7B-Instruct-GGUF") == 7.0
    assert guess_parameters_b("custom-model") == 0.0

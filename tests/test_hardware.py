r"""硬件检测模块测试。

查看本机真实硬件信息（-s 才会显示 print 输出）::

    python -m pytest tests/test_hardware.py -q -s
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import src.core.hardware as hw
from src.core.hardware import HardwareInfo, HardwareScanner


def test_print_actual_hardware() -> None:
    """打印本机真实扫描结果，并校验数据自洽。"""
    info = HardwareScanner().scan()

    print("\n" + "=" * 68)
    print("FMzoz 硬件检测 —— 本机真实扫描结果")
    print("=" * 68)
    print(f"CPU           : {info.cpu_name}")
    print(f"CPU 核心      : {info.cpu_physical_cores} 物理 / {info.cpu_logical_cores} 逻辑")
    print(
        f"内存          : {info.ram_total_gb:.2f} GB 总 / {info.ram_available_gb:.2f} GB 可用"
        f"（已用 {info.ram_used_gb:.2f} GB）"
    )
    print("-" * 68)
    print(f"GPU           : {info.gpu_name or '(未检测到)'}")
    print(f"GPU 厂商      : {info.gpu_vendor or '(未知)'}")
    print(f"GPU 来源      : {info.gpu_source}")
    print(
        f"显存          : {info.vram_total_gb:.2f} GB 总 / {info.vram_available_gb:.2f} GB 可用"
        f"（已用 {info.vram_used_gb:.2f} GB）"
    )
    print(f"CUDA 可用     : {info.has_cuda}")
    print(f"检测到 NVIDIA : {info.has_nvidia_gpu}")
    print("=" * 68)

    assert info.cpu_name, "CPU 型号不应为空"
    assert info.ram_total_gb > 0, "内存总量应大于 0"
    assert 0 <= info.ram_available_gb <= info.ram_total_gb

    if info.has_cuda:
        assert info.gpu_name
        assert info.vram_total_gb > 0
        assert 0 <= info.vram_available_gb <= info.vram_total_gb
        assert info.gpu_vendor == "NVIDIA"
        assert info.gpu_source == "nvidia-smi"


def test_vram_matches_nvidia_smi_raw() -> None:
    """与 nvidia-smi 原始解析值对比，验证显存抓取是否准确。"""
    scanner = HardwareScanner()
    raw = scanner._query_nvidia_gpu()
    if raw is None:
        pytest.skip("本机没有可用的 nvidia-smi")
    raw_name, raw_total, raw_free = raw
    info = scanner.scan()

    print(f"\n[nvidia-smi 直接解析] {raw_name} | total={raw_total} GB | free={raw_free} GB")
    print(
        f"[HardwareScanner]    {info.gpu_name} | total={info.vram_total_gb} GB | "
        f"free={info.vram_available_gb} GB"
    )

    assert info.has_cuda is True
    assert info.gpu_name == raw_name
    assert info.vram_total_gb == pytest.approx(raw_total, abs=0.01)
    # 可用显存是实时值，两次调用间允许小幅波动
    assert info.vram_available_gb == pytest.approx(raw_free, abs=0.5)


class _StubScanner(HardwareScanner):
    """替换 GPU 探测结果以测试决策与降级逻辑（CPU / 内存仍走真实数据）。"""

    def __init__(self, nvidia=None, generic=None) -> None:
        super().__init__()
        self._nvidia = nvidia
        self._generic = generic

    def _query_nvidia_gpu(self):  # type: ignore[override]
        return self._nvidia

    def _query_generic_gpu(self):  # type: ignore[override]
        return self._generic


def test_nvidia_smi_wins_over_generic() -> None:
    scanner = _StubScanner(
        nvidia=("NVIDIA GeForce RTX 3050 Ti Laptop GPU", 4.0, 3.08),
        generic=("Intel(R) UHD Graphics", 2.0, "wmic"),
    )
    info = scanner.scan()

    assert info.has_cuda is True
    assert info.has_nvidia_gpu is True
    assert info.gpu_source == "nvidia-smi"
    assert info.gpu_vendor == "NVIDIA"
    assert info.vram_available_gb == 3.08


def test_fallback_marks_no_cuda() -> None:
    scanner = _StubScanner(
        nvidia=None, generic=("Intel(R) UHD Graphics", 2.0, "powershell-cim")
    )
    info = scanner.scan()

    assert info.has_cuda is False
    assert info.has_nvidia_gpu is False
    assert info.gpu_vendor == "Intel"
    assert info.gpu_source == "powershell-cim"
    assert info.vram_available_gb == 0.0  # 回退来源拿不到实时可用显存


def test_no_gpu_found() -> None:
    info = _StubScanner(nvidia=None, generic=None).scan()

    assert info.gpu_name == ""
    assert info.has_cuda is False
    assert info.gpu_source == "none"
    assert info.vram_total_gb == 0.0


def test_parse_nvidia_smi_single() -> None:
    parsed = HardwareScanner.parse_nvidia_smi(
        "NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096, 3154\n"
    )
    assert parsed == ("NVIDIA GeForce RTX 3050 Ti Laptop GPU", 4.0, 3.08)


def test_parse_nvidia_smi_multi_gpu_picks_largest() -> None:
    parsed = HardwareScanner.parse_nvidia_smi(
        "NVIDIA GeForce RTX 3060, 12288, 10000\n"
        "NVIDIA GeForce RTX 4090, 24576, 24000\n"
    )
    assert parsed is not None
    assert parsed[0] == "NVIDIA GeForce RTX 4090"
    assert parsed[1] == 24.0


def test_parse_nvidia_smi_ignores_na_rows() -> None:
    text = (
        "NVIDIA GeForce RTX 3050 Ti Laptop GPU, N/A, N/A\n"
        "\n"
        "NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096, 3154\n"
    )
    assert HardwareScanner.parse_nvidia_smi(text) == (
        "NVIDIA GeForce RTX 3050 Ti Laptop GPU",
        4.0,
        3.08,
    )
    assert HardwareScanner.parse_nvidia_smi("") is None


def test_parse_nvidia_smi_clamps_free_to_total() -> None:
    assert HardwareScanner.parse_nvidia_smi("X GPU, 4096, 9999\n") == ("X GPU", 4.0, 4.0)


def test_parse_wmic_list() -> None:
    text = (
        "\r\r\nAdapterRAM=2147483648\r\r\n\r\r\nName=Intel(R) UHD Graphics\r\r\n\r\r\n"
        "\r\r\nAdapterRAM=4293918720\r\r\n\r\r\n"
        "Name=NVIDIA GeForce RTX 3050 Ti Laptop GPU\r\r\n\r\r\n"
    )
    records = hw._parse_wmic_list(text)

    assert len(records) == 2
    assert records[0]["Name"] == "Intel(R) UHD Graphics"
    assert records[1]["Name"].startswith("NVIDIA")


def test_pick_gpu_prefers_discrete() -> None:
    records = [
        {"Name": "Intel(R) UHD Graphics", "AdapterRAM": 2147483648},
        {"Name": "NVIDIA GeForce RTX 3050 Ti Laptop GPU", "AdapterRAM": 4293918720},
    ]
    picked = hw._pick_gpu(records, "wmic")

    assert picked is not None
    assert picked[0].startswith("NVIDIA")
    assert picked[1] == pytest.approx(4.0, abs=0.01)
    assert picked[2] == "wmic"


def test_pick_gpu_skips_basic_display_adapter() -> None:
    records = [{"Name": "Microsoft Basic Display Adapter", "AdapterRAM": 0}]
    assert hw._pick_gpu(records, "wmic") is None


def test_vendor_detection() -> None:
    assert hw._vendor_of("NVIDIA GeForce RTX 3050 Ti Laptop GPU") == "NVIDIA"
    assert hw._vendor_of("AMD Radeon RX 6600") == "AMD"
    assert hw._vendor_of("Intel(R) UHD Graphics 630") == "Intel"
    assert hw._vendor_of("Some Unknown GPU") == ""


def test_missing_command_returns_none() -> None:
    """命令不存在时不能抛异常，必须返回 None。"""
    scanner = HardwareScanner()
    assert scanner._run(["fmzoz-definitely-missing-exe"], 5) is None


@pytest.mark.skipif(os.name != "nt", reason="仅 Windows 有 CREATE_NO_WINDOW")
def test_no_window_flag_on_windows() -> None:
    assert hw._no_window_flags() == subprocess.CREATE_NO_WINDOW


def test_to_dict_contains_required_fields() -> None:
    data = HardwareInfo(
        cpu_name="Intel Core i5",
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        gpu_name="RTX 3050 Ti",
        vram_total_gb=4.0,
        vram_available_gb=3.0,
        has_cuda=True,
    ).to_dict()

    for key in (
        "cpu_name",
        "ram_total_gb",
        "ram_available_gb",
        "gpu_name",
        "vram_total_gb",
        "vram_available_gb",
        "has_cuda",
        "is_integrated_or_virtual",
    ):
        assert key in data


@pytest.mark.parametrize(
    ("name", "vram", "cuda", "vendor", "expected"),
    [
        ("VMware SVGA II", 0.0, False, "", True),
        ("Intel UHD Graphics 630", 0.0, False, "Intel", True),
        ("Intel Iris Xe Graphics", 1.0, False, "Intel", True),
        ("NVIDIA GeForce RTX 3050 Ti", 4.0, True, "NVIDIA", False),
        ("Intel Arc A770", 8.0, True, "Intel", False),
        ("Small GPU", 1.5, False, "AMD", True),
        ("", 0.0, False, "", True),
    ],
)
def test_integrated_or_virtual_classification(
    name: str,
    vram: float,
    cuda: bool,
    vendor: str,
    expected: bool,
) -> None:
    assert hw._looks_integrated_or_virtual(name, vram, cuda, vendor) is expected


def test_hardware_module_has_no_gui_dependency() -> None:
    """解耦约束：hardware.py 里不允许出现任何 PySide6 / 弹窗代码。"""
    source = Path(hw.__file__).read_text(encoding="utf-8")
    for banned in ("PySide6", "QApplication", "QMessageBox", "QFileDialog"):
        assert banned not in source, f"hardware.py 不应依赖 GUI: {banned}"


def test_import_does_not_pull_qt() -> None:
    """单独导入 hardware 不会连带加载 Qt。"""
    code = (
        "import sys; import src.core.hardware; "
        "assert 'PySide6' not in sys.modules, 'hardware 不应导入 PySide6'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
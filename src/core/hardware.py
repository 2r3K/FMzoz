r"""硬件检测（纯逻辑层，不 import 任何 GUI 代码）。

采集 CPU 型号、内存总量/可用量、GPU 型号与显存，供模型推荐模块使用。

GPU 探测顺序（Windows）::

    1. nvidia-smi：显存总量与"当前可用"显存都准确，标记 has_cuda=True；
    2. 回退链：wmic → PowerShell CIM → 注册表，枚举通用显卡（核显 / AMD），
       此时 has_cuda=False，且拿不到"可用显存"，vram_available_gb 置 0。

所有外部调用都封装在受保护方法里（_run / _query_nvidia_gpu / _query_generic_gpu ...），
测试可以整体替换，无需真实硬件；scan() 对任何单点失败都降级而不抛异常。

注意：psutil 本身不提供 GPU 信息，它只用于 CPU 核心数与内存。
"""

from __future__ import annotations

import json
import locale
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psutil

__all__ = ["GB", "HardwareInfo", "HardwareScanner"]

GB = 1024 ** 3


def _no_window_flags() -> int:
    """Windows 下隐藏子进程黑框；其他平台返回 0。"""
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


def _decode(raw: bytes) -> str:
    """尽量无痛地解码子进程输出。

    PowerShell 5.1 重定向时按本地代码页输出，nvidia-smi 通常是 ASCII，
    因此依次尝试 UTF-8、系统首选编码、UTF-16LE，最后用替换字符兜底。
    """
    if not raw:
        return ""
    for encoding in ("utf-8", locale.getpreferredencoding(False) or "utf-8", "utf-16-le"):
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def _vendor_of(name: str) -> str:
    low = (name or "").lower()
    if any(k in low for k in ("nvidia", "geforce", "rtx", "gtx", "quadro")):
        return "NVIDIA"
    if any(k in low for k in ("amd", "radeon", "firepro")):
        return "AMD"
    if any(k in low for k in ("intel", "iris", "uhd", "hd graphics", "arc")):
        return "Intel"
    return ""


def _is_virtual_or_basic(name: str) -> bool:
    """过滤掉没有实际推理能力的虚拟显卡 / 基本显示适配器。"""
    low = (name or "").lower()
    return (
        not low.strip()
        or "microsoft basic" in low
        or "basic display" in low
        or "hyper-v" in low
        or "remote desktop" in low
        or "virtual" in low
        or "virtualbox" in low
        or "vbox" in low
        or "qxl" in low
        or "virtio" in low
        or "llvmpipe" in low
        or "swiftshader" in low
    )


def _looks_integrated_or_virtual(
    name: str,
    vram_total_gb: float,
    has_cuda: bool,
    vendor: str,
) -> bool:
    """识别无独显 / 虚拟显卡 / 小显存设备。

    这类设备继续按“有独显”展示会让用户误以为可以 GPU 加速。Intel Arc 等
    独显不在降级范围；Intel UHD/Iris、VMware/VirtualBox、小于 2 GB 显存
    以及完全未识别到显卡的情况都返回 True。
    """
    low = (name or "").lower()
    if not low.strip():
        return True
    if any(
        token in low
        for token in (
            "vmware",
            "svga",
            "virtualbox",
            "vbox",
            "hyper-v",
            "qxl",
            "virtio",
            "llvmpipe",
            "swiftshader",
            "microsoft basic",
            "basic display",
            "remote desktop",
        )
    ):
        return True
    if vendor == "Intel" and "arc" not in low:
        return True
    if float(vram_total_gb or 0.0) < 2.0:
        return True
    return False


def _adapter_ram_gb(value: Any) -> float:
    """WMI 的 AdapterRAM 是 uint32，超过 4 GB 会溢出成 4294967295，此时视为未知。"""
    try:
        num = int(str(value).strip())
    except (TypeError, ValueError):
        return 0.0
    if num <= 0 or num >= 0xFFFFFFFF:
        return 0.0
    gb = num / GB
    return round(gb, 2) if gb <= 64 else 0.0


def _parse_wmic_list(text: str) -> list[dict[str, str]]:
    """解析 ``wmic ... /format:list`` 的输出。

    WMIC 用空行分隔字段、两条记录之间再空一行；同一字段重复出现即视为新记录开始，
    这样两种分隔风格都能兼容。
    """
    records: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key in current:
            records.append(current)
            current = {}
        current[key] = value.strip()
    if current:
        records.append(current)
    return records


def _pick_gpu(records: Sequence[dict[str, Any]], source: str) -> tuple[str, float, str] | None:
    """从候选记录里挑一张最像"推理主力卡"的 GPU。

    优先独显（NVIDIA / AMD），其次按显存从大到小；核显与虚拟卡只作兜底。
    """
    best: tuple[str, float] | None = None
    best_key: tuple[bool, float] | None = None
    for record in records:
        name = str(record.get("Name") or "").strip()
        if _is_virtual_or_basic(name):
            continue
        vram_gb = _adapter_ram_gb(record.get("AdapterRAM"))
        vendor = _vendor_of(name)
        key = (vendor in ("NVIDIA", "AMD"), vram_gb)
        if best is None or best_key is None or key > best_key:
            best = (name, vram_gb)
            best_key = key
    if best is None:
        return None
    return best[0], best[1], source


@dataclass(frozen=True)
class HardwareInfo:
    """一次硬件扫描的结果（纯数据，UI 层只读）。"""

    cpu_name: str = ""
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    gpu_name: str = ""
    vram_total_gb: float = 0.0
    vram_available_gb: float = 0.0
    has_cuda: bool = False

    # ---- 附加诊断字段 ----
    cpu_physical_cores: int = 0
    cpu_logical_cores: int = 0
    has_nvidia_gpu: bool = False
    gpu_vendor: str = ""          # NVIDIA / AMD / Intel / ""（未知或无卡）
    gpu_source: str = "none"      # nvidia-smi / wmic / powershell-cim / registry / none
    is_integrated_or_virtual: bool = False

    @property
    def ram_used_gb(self) -> float:
        return round(max(0.0, self.ram_total_gb - self.ram_available_gb), 2)

    @property
    def vram_used_gb(self) -> float:
        return round(max(0.0, self.vram_total_gb - self.vram_available_gb), 2)

    def to_dict(self) -> dict[str, object]:
        return {
            "cpu_name": self.cpu_name,
            "ram_total_gb": self.ram_total_gb,
            "ram_available_gb": self.ram_available_gb,
            "gpu_name": self.gpu_name,
            "vram_total_gb": self.vram_total_gb,
            "vram_available_gb": self.vram_available_gb,
            "has_cuda": self.has_cuda,
            "cpu_physical_cores": self.cpu_physical_cores,
            "cpu_logical_cores": self.cpu_logical_cores,
            "has_nvidia_gpu": self.has_nvidia_gpu,
            "gpu_vendor": self.gpu_vendor,
            "gpu_source": self.gpu_source,
            "is_integrated_or_virtual": self.is_integrated_or_virtual,
        }


@dataclass(frozen=True)
class _GpuDetection:
    """内部用：单次 GPU 探测结果。"""

    name: str
    vram_total_gb: float
    vram_available_gb: float
    has_cuda: bool
    vendor: str
    source: str


class HardwareScanner:
    """扫描 CPU / 内存 / GPU 信息。"""

    def __init__(
        self,
        *,
        nvidia_smi_timeout: float = 8.0,
        system_timeout: float = 10.0,
    ) -> None:
        self.nvidia_smi_timeout = float(nvidia_smi_timeout)
        self.system_timeout = float(system_timeout)
        self._nvidia_smi_path: str | None = None
        self._nvidia_smi_resolved = False

    # ---------- 外部命令封装 ----------

    def _run(self, args: Sequence[str], timeout: float) -> tuple[int, str, str] | None:
        """执行外部命令，任何失败（不存在 / 超时 / 无权限）都返回 None。"""
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "timeout": float(timeout),
            "check": False,
        }
        if os.name == "nt":
            kwargs["creationflags"] = _no_window_flags()
        try:
            proc = subprocess.run([str(a) for a in args], **kwargs)
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError, ValueError):
            return None
        return proc.returncode, _decode(proc.stdout or b""), _decode(proc.stderr or b"")

    # ---------- GPU：nvidia-smi ----------

    def _find_nvidia_smi(self) -> str | None:
        if not self._nvidia_smi_resolved:
            self._nvidia_smi_resolved = True
            self._nvidia_smi_path = self._locate_nvidia_smi()
        return self._nvidia_smi_path

    @staticmethod
    def _locate_nvidia_smi() -> str | None:
        found = shutil.which("nvidia-smi")
        if found:
            return found
        if os.name != "nt":
            return None
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
        candidates = [
            os.path.join(windir, "System32", "nvidia-smi.exe"),
            os.path.join(r"C:\Program Files", "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path
        return None

    def _query_nvidia_gpu(self) -> tuple[str, float, float] | None:
        """返回 ``(名称, 显存总量 GB, 当前可用显存 GB)``，拿不到则 None。"""
        exe = self._find_nvidia_smi()
        if not exe:
            return None
        args = [
            exe,
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ]
        result = self._run(args, self.nvidia_smi_timeout)
        if result is None:
            return None
        code, out, _err = result
        if code != 0:
            return None
        return self.parse_nvidia_smi(out)

    @staticmethod
    def parse_nvidia_smi(output: str) -> tuple[str, float, float] | None:
        """解析 ``name, totalMiB, freeMiB`` 的 CSV 输出，多卡时取显存最大的一块。"""
        rows: list[tuple[str, float, float]] = []
        for line in (output or "").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 3:
                continue
            name = parts[0]
            if not name:
                continue
            try:
                total_mib = float(parts[1].replace("MiB", "").strip())
                free_mib = float(parts[2].replace("MiB", "").strip())
            except ValueError:  # "N/A" 等
                continue
            if total_mib <= 0:
                continue
            free_mib = max(0.0, min(free_mib, total_mib))
            rows.append((name, round(total_mib / 1024, 2), round(free_mib / 1024, 2)))
        if not rows:
            return None
        rows.sort(key=lambda row: (row[1], row[2]), reverse=True)
        return rows[0]

    # ---------- GPU：通用回退链 ----------

    def _query_generic_gpu(self) -> tuple[str, float, str] | None:
        """依次尝试 wmic → PowerShell CIM → 注册表，返回 ``(名称, 显存 GB, 来源)``。"""
        for getter in (self._gpu_from_wmic, self._gpu_from_cim, self._gpu_from_registry):
            try:
                found = getter()
            except Exception:  # 任一来源异常都不能影响整体扫描
                found = None
            if found:
                return found
        return None

    def _gpu_from_wmic(self) -> tuple[str, float, str] | None:
        if os.name != "nt":
            return None
        exe = shutil.which("wmic")
        if not exe:
            return None
        result = self._run(
            [exe, "path", "win32_VideoController", "get", "Name,AdapterRAM", "/format:list"],
            self.system_timeout,
        )
        if result is None:
            return None
        code, out, _err = result
        if code != 0 or not out.strip():
            return None
        return _pick_gpu(_parse_wmic_list(out), "wmic")

    def _gpu_from_cim(self) -> tuple[str, float, str] | None:
        if os.name != "nt":
            return None
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if not powershell:
            return None
        script = (
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterRAM | ConvertTo-Json -Compress"
        )
        result = self._run(
            [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
            self.system_timeout,
        )
        if result is None:
            return None
        code, out, _err = result
        if code != 0:
            return None
        raw = out.lstrip("\ufeff").strip()
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if isinstance(payload, dict):
            records: list[dict[str, Any]] = [payload]
        elif isinstance(payload, list):
            records = [item for item in payload if isinstance(item, dict)]
        else:
            return None
        return _pick_gpu(records, "powershell-cim")

    def _gpu_from_registry(self) -> tuple[str, float, str] | None:
        """最后兜底：显示适配器驱动注册表里的 DriverDesc，完全不依赖 WMI。"""
        if os.name != "nt":
            return None
        try:
            import winreg
        except ImportError:
            return None
        base = (
            r"SYSTEM\CurrentControlSet\Control\Class"
            r"\{4d36e968-e325-11ce-bfc1-08002be10318}"
        )
        records: list[dict[str, Any]] = []
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base) as root:
                index = 0
                while True:
                    try:
                        sub_name = winreg.EnumKey(root, index)
                    except OSError:
                        break
                    index += 1
                    try:
                        with winreg.OpenKey(root, sub_name) as sub:
                            desc = winreg.QueryValueEx(sub, "DriverDesc")[0]
                    except OSError:
                        continue
                    if isinstance(desc, str) and desc.strip():
                        records.append({"Name": desc, "AdapterRAM": 0})
        except OSError:
            return None
        return _pick_gpu(records, "registry")

    def _detect_gpu(self) -> _GpuDetection:
        nvidia = self._query_nvidia_gpu()
        if nvidia is not None:
            name, total_gb, free_gb = nvidia
            return _GpuDetection(
                name=name,
                vram_total_gb=total_gb,
                vram_available_gb=free_gb,
                has_cuda=True,
                vendor="NVIDIA",
                source="nvidia-smi",
            )

        generic = self._query_generic_gpu()
        if generic is not None:
            name, total_gb, source = generic
            vendor = _vendor_of(name)
            return _GpuDetection(
                name=name,
                vram_total_gb=total_gb,
                vram_available_gb=0.0,  # 回退来源拿不到实时可用显存
                has_cuda=False,
                vendor=vendor,
                source=source,
            )

        return _GpuDetection(
            name="", vram_total_gb=0.0, vram_available_gb=0.0,
            has_cuda=False, vendor="", source="none",
        )

    # ---------- CPU / 内存 ----------

    def _query_cpu_name(self) -> str:
        if os.name == "nt":
            name = _cpu_name_from_registry()
            if name:
                return name
        elif sys.platform == "linux":
            try:
                with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        if line.lower().startswith("model name"):
                            return line.split(":", 1)[1].strip()
            except OSError:
                pass
        elif sys.platform == "darwin":
            result = self._run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], self.system_timeout
            )
            if result is not None and result[0] == 0 and result[1].strip():
                return result[1].strip()
        return platform.processor() or platform.machine() or ""

    @staticmethod
    def _cpu_counts() -> tuple[int, int]:
        physical = psutil.cpu_count(logical=False) or 0
        logical = psutil.cpu_count(logical=True) or 0
        return int(physical), int(logical)

    @staticmethod
    def _ram_gb() -> tuple[float, float]:
        memory = psutil.virtual_memory()
        return round(memory.total / GB, 2), round(memory.available / GB, 2)

    # ---------- 对外入口 ----------

    def scan(self) -> HardwareInfo:
        """扫描整机硬件；任何单项失败都降级为默认值，不会抛异常。"""
        try:
            cpu_name = self._query_cpu_name()
        except Exception:
            cpu_name = platform.processor() or ""

        try:
            physical_cores, logical_cores = self._cpu_counts()
            ram_total, ram_available = self._ram_gb()
        except Exception:
            physical_cores = logical_cores = 0
            ram_total = ram_available = 0.0

        try:
            gpu = self._detect_gpu()
        except Exception:
            gpu = _GpuDetection(
                name="", vram_total_gb=0.0, vram_available_gb=0.0,
                has_cuda=False, vendor="", source="none",
            )

        return HardwareInfo(
            cpu_name=cpu_name,
            ram_total_gb=ram_total,
            ram_available_gb=ram_available,
            gpu_name=gpu.name,
            vram_total_gb=gpu.vram_total_gb,
            vram_available_gb=gpu.vram_available_gb,
            has_cuda=gpu.has_cuda,
            cpu_physical_cores=physical_cores,
            cpu_logical_cores=logical_cores,
            has_nvidia_gpu=gpu.vendor == "NVIDIA",
            gpu_vendor=gpu.vendor,
            gpu_source=gpu.source,
            is_integrated_or_virtual=_looks_integrated_or_virtual(
                gpu.name,
                gpu.vram_total_gb,
                gpu.has_cuda,
                gpu.vendor,
            ),
        )


def _cpu_name_from_registry() -> str:
    try:
        import winreg
    except ImportError:
        return ""
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            value = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    except OSError:
        return ""
    return str(value).strip()
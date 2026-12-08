r"""存储路径规划（纯逻辑层，不 import 任何 GUI 代码）。

职责：
    1. 扫描本机分区，挑出「非系统盘 + 剩余可用空间 > 50 GB」中空间最大的一个；
    2. 返回推荐目录与决策标志（是否需要 UI 弹窗确认 / 是否需要警告）；
    3. 按用户确认后的路径创建 models / logs / configs 三个子目录。

UI 层只消费 StorageDecision，弹窗由 UI 自己负责。

目录布局约定（base_path 为应用数据根目录）::

    推荐（命中非系统盘）:  D:\AI_Base\fmzoz_models\
                             ├── models\    ← 模型文件
                             ├── logs\      ← 运行日志
                             └── configs\   ← 用户配置

    回退（只有系统盘）  :  %LOCALAPPDATA%\fmzoz\
                             ├── models\
                             ├── logs\
                             └── configs\
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import psutil

from .config import ConfigManager

__all__ = [
    "GB",
    "MIN_FREE_GB",
    "MODELS_SUBDIR",
    "REQUIRED_SUBDIRS",
    "PartitionInfo",
    "StorageDecision",
    "StorageManager",
]

GB = 1024 ** 3
MIN_FREE_GB = 50.0
MODELS_SUBDIR = "fmzoz_models"
REQUIRED_SUBDIRS: tuple[str, ...] = ("models", "logs", "configs")


def _to_gb(num_bytes: float) -> float:
    """字节转 GB，保留两位小数，避免 123.72000000001 这类浮点噪声。"""
    return round(float(num_bytes) / GB, 2)


def _drive_key(mountpoint: str) -> str:
    """把 ``D:\\`` 归一化为 ``D:``；非盘符挂载点（Linux/macOS）退回规范化路径。"""
    mp = mountpoint or ""
    if len(mp) >= 2 and mp[1] == ":":
        return mp[:2].upper()
    return os.path.normpath(mp) if mp else ""


def _normalize_drive(value: str) -> str:
    text = (value or "").strip().rstrip("\\/")
    return text.upper() or "C:"


@dataclass(frozen=True)
class PartitionInfo:
    """单个分区的只读快照。"""

    drive: str          # 归一化盘符，如 "D:"
    mountpoint: str     # psutil 给出的挂载点，如 "D:\\"
    total_gb: float
    free_gb: float
    is_system: bool     # 是否为系统盘（通常是 C:）

    def to_dict(self) -> dict[str, object]:
        return {
            "drive": self.drive,
            "mountpoint": self.mountpoint,
            "total_gb": self.total_gb,
            "free_gb": self.free_gb,
            "is_system": self.is_system,
        }


@dataclass(frozen=True)
class StorageDecision:
    """一次存储规划的结果；UI 层据此决定弹确认框还是警告框。"""

    base_path: Path
    use_non_system_drive: bool   # 是否命中了非系统盘
    needs_confirmation: bool     # True → UI 弹窗请求用户确认推荐路径
    needs_warning: bool          # True → 已回退到系统盘，UI 需提示风险
    reason: str                  # 人类可读的决策说明，可直接展示
    recommended_drive: str | None = None
    partitions: tuple[PartitionInfo, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "base_path": str(self.base_path),
            "use_non_system_drive": self.use_non_system_drive,
            "needs_confirmation": self.needs_confirmation,
            "needs_warning": self.needs_warning,
            "reason": self.reason,
            "recommended_drive": self.recommended_drive,
            "partitions": [p.to_dict() for p in self.partitions],
        }


class StorageManager:
    """扫描分区并规划模型存储路径。"""

    def __init__(
        self,
        *,
        min_free_gb: float = MIN_FREE_GB,
        system_drive: str | None = None,
        local_appdata: str | os.PathLike[str] | None = None,
        config: ConfigManager | None = None,
    ) -> None:
        self.min_free_gb = float(min_free_gb)
        self._config = config
        self._system_drive = _normalize_drive(
            system_drive or os.environ.get("SystemDrive") or "C:"
        )
        self._local_appdata = Path(
            local_appdata
            or os.environ.get("LOCALAPPDATA")
            or Path.home() / "AppData" / "Local"
        )

    # ---------- 只读属性 ----------

    @property
    def system_drive(self) -> str:
        return self._system_drive

    @property
    def fallback_base_path(self) -> Path:
        """回退目录：``%LOCALAPPDATA%\\fmzoz``（其 models 子目录即需求里的 %LOCALAPPDATA%\\fmzoz\\models）。"""
        return self._local_appdata / "fmzoz"

    # ---------- 扫描 ----------

    def _read_partitions(self) -> list[tuple[str, str]]:
        """返回 ``[(挂载点, 文件系统), ...]``。

        psutil 的原始调用集中在这里，测试可以安全地替换掉它。
        """
        try:
            raw = psutil.disk_partitions(all=False)
        except (OSError, RuntimeError):  # 极端情况下枚举失败，按"无分区"处理
            return []

        entries: list[tuple[str, str]] = []
        for part in raw:
            fstype = (part.fstype or "").lower()
            if "cdrom" in fstype:  # 光驱/只读介质没有可写空间
                continue
            entries.append((part.mountpoint, fstype))
        return entries

    def _disk_usage(self, mountpoint: str) -> tuple[int, int]:
        """返回 ``(总字节, 可用字节)``；独立成方法同样是为了方便测试注入。"""
        usage = psutil.disk_usage(mountpoint)
        return int(usage.total), int(usage.free)

    def scan_partitions(self) -> list[PartitionInfo]:
        """扫描所有可读的本地分区，按剩余空间降序返回。"""
        partitions: list[PartitionInfo] = []
        seen: set[str] = set()

        for mountpoint, _fstype in self._read_partitions():
            drive = _drive_key(mountpoint)
            if not drive or drive in seen:
                continue
            try:
                total, free = self._disk_usage(mountpoint)
            except (PermissionError, OSError):
                continue  # 空光驱、未就绪的移动盘等，跳过即可
            seen.add(drive)
            partitions.append(
                PartitionInfo(
                    drive=drive,
                    mountpoint=mountpoint,
                    total_gb=_to_gb(total),
                    free_gb=_to_gb(free),
                    is_system=drive == self._system_drive,
                )
            )

        partitions.sort(key=lambda p: p.free_gb, reverse=True)
        return partitions

    # ---------- 决策 ----------

    def _configured_base_path(self) -> Path | None:
        """读取用户显式设置的模型目录；没有配置返回 None（走自动扫盘）。"""
        if self._config is None:
            return None
        try:
            config = self._config.load()
        except Exception:  # noqa: BLE001 - 配置异常退化为自动扫盘
            return None
        raw = (config.model_save_path or "").strip()
        if not raw:
            return None
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        try:
            return path.resolve()
        except OSError:
            return None

    def recommend(self) -> StorageDecision:
        """扫描并给出推荐存储路径。

        - 设置里显式配置了 ``model_save_path``：直接使用，不再扫盘；
        - 命中非系统盘：返回 ``<盘符>:\\AI_Base\\fmzoz_models``，``needs_confirmation=True``；
        - 否则回退到 ``%LOCALAPPDATA%\\fmzoz``，``needs_warning=True``。
        """
        configured = self._configured_base_path()
        if configured is not None:
            drive = _drive_key(configured.drive) if configured.drive else ""
            return StorageDecision(
                base_path=configured,
                use_non_system_drive=bool(drive) and drive != self._system_drive,
                needs_confirmation=False,
                needs_warning=False,
                reason=f"使用设置中的模型目录：{configured}",
                recommended_drive=drive or None,
                partitions=(),
            )

        partitions = self.scan_partitions()
        candidates = [
            p for p in partitions if not p.is_system and p.free_gb > self.min_free_gb
        ]
        candidates.sort(key=lambda p: p.free_gb, reverse=True)

        if candidates:
            best = candidates[0]
            base_path = Path(best.mountpoint) / "AI_Base" / MODELS_SUBDIR
            return StorageDecision(
                base_path=base_path,
                use_non_system_drive=True,
                needs_confirmation=True,
                needs_warning=False,
                reason=(
                    f"非系统盘 {best.drive} 剩余 {best.free_gb:.2f} GB，"
                    f"超过阈值 {self.min_free_gb:g} GB，推荐将模型库放在 {base_path}。"
                ),
                recommended_drive=best.drive,
                partitions=tuple(partitions),
            )

        base_path = self.fallback_base_path
        return StorageDecision(
            base_path=base_path,
            use_non_system_drive=False,
            needs_confirmation=False,
            needs_warning=True,
            reason=(
                f"未找到剩余空间大于 {self.min_free_gb:g} GB 的非系统盘"
                f"（系统盘 {self._system_drive} 不参与推荐），"
                f"回退到 {base_path}。"
            ),
            recommended_drive=None,
            partitions=tuple(partitions),
        )

    # ---------- 目录初始化 ----------

    def ensure_dirs(self, base_path: str | os.PathLike[str]) -> list[Path]:
        """创建 ``base_path`` 及其下的 models / logs / configs 三个子目录。

        已存在的目录直接复用，不会清空原有数据；权限不足时抛出 OSError，
        由 UI 层决定如何提示用户。

        返回按创建顺序排列的目录列表（base 在最前）。
        """
        base = Path(base_path).expanduser()
        base.mkdir(parents=True, exist_ok=True)

        created: list[Path] = [base]
        for name in REQUIRED_SUBDIRS:
            target = base / name
            target.mkdir(parents=True, exist_ok=True)
            created.append(target)
        return created
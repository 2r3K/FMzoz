"""存储路径模块测试。

查看本机真实推荐结果（-s 才会显示 print 输出）::

    python -m pytest tests/test_storage.py -q -s
"""

from __future__ import annotations

import os
from pathlib import Path

from src.core.storage import (
    MIN_FREE_GB,
    MODELS_SUBDIR,
    REQUIRED_SUBDIRS,
    StorageManager,
)

GB = 1024 ** 3


class _FakeManager(StorageManager):
    """用内存里的假分区替换真实 psutil 扫描，专测决策逻辑。"""

    def __init__(self, volumes: dict[str, tuple[int, int]], **kwargs: object) -> None:
        super().__init__(**kwargs)
        self._volumes = volumes

    def _read_partitions(self) -> list[tuple[str, str]]:
        return [(mount, "NTFS") for mount in self._volumes]

    def _disk_usage(self, mountpoint: str) -> tuple[int, int]:
        return self._volumes[mountpoint]


def test_print_actual_recommendation() -> None:
    """打印本机真实扫描结果，并校验决策自洽。"""
    manager = StorageManager()
    decision = manager.recommend()

    print("\n" + "=" * 68)
    print("FMzoz 存储规划 —— 本机真实扫描结果")
    print("=" * 68)
    print(f"系统盘        : {manager.system_drive}（不参与推荐）")
    print(f"推荐阈值      : 非系统盘剩余 > {MIN_FREE_GB:g} GB")
    print(f"扫描到分区数  : {len(decision.partitions)}")
    for part in decision.partitions:
        if part.is_system:
            tag = "系统盘，排除"
        elif part.free_gb > MIN_FREE_GB:
            tag = "可用，候选"
        else:
            tag = "剩余不足，排除"
        print(
            f"  - {part.drive:<3} 总容量 {part.total_gb:9.2f} GB"
            f"  剩余 {part.free_gb:9.2f} GB  [{tag}]"
        )
    print("-" * 68)
    print(f"推荐目录      : {decision.base_path}")
    print(f"命中非系统盘  : {decision.use_non_system_drive}")
    print(f"需要用户确认  : {decision.needs_confirmation}")
    print(f"需要警告提示  : {decision.needs_warning}")
    print(f"决策说明      : {decision.reason}")
    print("=" * 68)

    # --- 结果必须自洽 ---
    assert decision.partitions, "应当至少扫描到一个可读分区"
    assert decision.base_path.is_absolute()

    if decision.use_non_system_drive:
        assert decision.needs_confirmation is True
        assert decision.needs_warning is False
        assert decision.recommended_drive is not None
        non_system = [p for p in decision.partitions if not p.is_system]
        winner = max(non_system, key=lambda p: p.free_gb)
        assert winner.free_gb > manager.min_free_gb
        assert winner.drive == decision.recommended_drive
        assert winner.drive in str(decision.base_path)
        assert decision.base_path.name == MODELS_SUBDIR
    else:
        assert decision.needs_confirmation is False
        assert decision.needs_warning is True
        assert decision.recommended_drive is None
        assert decision.base_path == manager.fallback_base_path


def test_picks_largest_eligible_non_system_drive() -> None:
    manager = _FakeManager(
        {
            "C:\\": (500 * GB, 40 * GB),
            "D:\\": (500 * GB, 200 * GB),
            "E:\\": (500 * GB, 120 * GB),
        }
    )
    decision = manager.recommend()

    assert decision.use_non_system_drive is True
    assert decision.needs_confirmation is True
    assert decision.recommended_drive == "D:"
    assert str(decision.base_path).upper().startswith("D:")
    assert decision.base_path.name == MODELS_SUBDIR


def test_falls_back_when_only_system_drive() -> None:
    manager = _FakeManager(
        {"C:\\": (500 * GB, 400 * GB)},
        system_drive="C:",
        local_appdata=Path("C:/Users/tester/AppData/Local"),
    )
    decision = manager.recommend()

    assert decision.use_non_system_drive is False
    assert decision.needs_confirmation is False
    assert decision.needs_warning is True
    assert decision.base_path == Path("C:/Users/tester/AppData/Local") / "fmzoz"
    assert "未检测到其他盘符" in decision.reason
    assert "极度" not in decision.reason


def test_falls_back_when_non_system_drive_too_small() -> None:
    manager = _FakeManager(
        {
            "C:\\": (500 * GB, 400 * GB),
            "D:\\": (500 * GB, 30 * GB),
        },
        system_drive="C:",
        local_appdata=Path("C:/Users/tester/AppData/Local"),
    )
    decision = manager.recommend()

    assert decision.needs_warning is True
    assert decision.use_non_system_drive is False


def test_free_space_must_strictly_exceed_threshold() -> None:
    """恰好 50 GB 不算“大于 50 GB”，应回退。"""
    manager = _FakeManager(
        {
            "C:\\": (500 * GB, 400 * GB),
            "D:\\": (500 * GB, 50 * GB),
        },
        local_appdata=Path("C:/Users/tester/AppData/Local"),
    )
    decision = manager.recommend()

    assert decision.needs_warning is True


def test_ensure_dirs_creates_required_subdirs(tmp_path: Path) -> None:
    manager = StorageManager()
    base = tmp_path / "AI_Base" / "fmzoz_models"

    created = manager.ensure_dirs(base)
    assert base.is_dir()
    for name in REQUIRED_SUBDIRS:
        assert (base / name).is_dir(), f"缺少子目录 {name}"
    assert len(created) == 1 + len(REQUIRED_SUBDIRS)

    # 重复调用必须幂等（不能因为已存在而报错）
    manager.ensure_dirs(base)
    assert (base / "models").is_dir()


def test_storage_module_has_no_gui_dependency() -> None:
    """解耦约束：storage.py 里不允许出现任何 PySide6 / 弹窗代码。"""
    import src.core.storage as storage_module

    source = Path(storage_module.__file__).read_text(encoding="utf-8")
    for banned in ("PySide6", "QApplication", "QMessageBox", "QFileDialog"):
        assert banned not in source, f"storage.py 不应依赖 GUI: {banned}"


def test_no_pyside6_imported_by_storage() -> None:
    """再确认一次：单独导入 storage 不会连带加载 Qt。"""
    import subprocess
    import sys

    code = (
        "import sys; import src.core.storage; "
        "assert 'PySide6' not in sys.modules, 'storage 不应导入 PySide6'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_configured_path_takes_priority(
    tmp_path: Path, monkeypatch
) -> None:
    """配置里的 model_save_path 优先，且不应该再扫盘。"""
    from src.core.config import AppConfig, ConfigManager

    config = ConfigManager(tmp_path / "settings.json")
    config.save(AppConfig(model_save_path="D:/MyModels"))
    manager = StorageManager(config=config, system_drive="C:")

    def _boom():
        raise AssertionError("配置了路径后不应再扫描分区")

    monkeypatch.setattr(manager, "scan_partitions", _boom)
    decision = manager.recommend()

    assert decision.base_path == Path("D:/MyModels").resolve()
    assert decision.needs_confirmation is False
    assert decision.needs_warning is False
    assert decision.recommended_drive == "D:"


def test_empty_configured_path_falls_back_to_scan(tmp_path: Path) -> None:
    from src.core.config import AppConfig, ConfigManager

    config = ConfigManager(tmp_path / "settings.json")
    config.save(AppConfig(model_save_path=""))
    manager = _FakeManager(
        {
            "C:\\": (500 * GB, 400 * GB),
            "D:\\": (500 * GB, 100 * GB),
        },
        system_drive="C:",
        local_appdata=Path("C:/Users/tester/AppData/Local"),
        config=config,
    )

    decision = manager.recommend()

    assert decision.needs_confirmation is True
    assert decision.base_path == Path("D:/AI_Base/fmzoz_models")
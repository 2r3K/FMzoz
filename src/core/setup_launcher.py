r"""极简解压启动器（纯逻辑，便于测试）。

绿色包根目录的 ``【点击这里启动】FMzoz_Setup.exe`` 只做三件事：

1. 检查自己是否位于完整解压目录（同目录必须有 ``FMzoz.exe`` 与 ``_internal``）；
2. 启动真正的 ``FMzoz.exe``；
3. 静默在桌面创建指向它的快捷方式。

不在完整目录时只弹一个原生错误框，绝不启动半套程序。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

from .shortcut import create_desktop_shortcut

__all__ = [
    "SETUP_EXE_NAME",
    "is_extracted_payload",
    "main",
    "show_error",
]

SETUP_EXE_NAME = "【点击这里启动】FMzoz_Setup.exe"
MAIN_EXE_NAME = "FMzoz.exe"
INTERNAL_DIR = "_internal"
NOT_EXTRACTED_MESSAGE = (
    "请先把压缩包完整解压，再运行【点击这里启动】FMzoz_Setup.exe。\n\n"
    "不要把引导程序单独拖出来运行，否则找不到 FMzoz 运行库。"
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _app_base_dir(base_dir: str | os.PathLike[str] | None = None) -> Path:
    if base_dir is not None:
        return Path(base_dir).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return _project_root()


def is_extracted_payload(base_dir: str | os.PathLike[str]) -> bool:
    """完整解压目录必须同时存在主程序与 _internal 运行库。"""
    base = Path(base_dir)
    return (base / MAIN_EXE_NAME).is_file() and (base / INTERNAL_DIR).is_dir()


def show_error(message: str = NOT_EXTRACTED_MESSAGE) -> None:
    """不依赖 Qt 的原生错误框；失败时静默。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(
            None,
            message,
            "FMzoz - 本地AI模型部署工具",
            0x10,  # MB_ICONERROR
        )
    except Exception:  # noqa: BLE001
        pass


def _launch(
    exe_path: Path,
    base_dir: Path,
) -> subprocess.Popen | None:
    try:
        return subprocess.Popen(
            [str(exe_path)],
            cwd=str(base_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
    except OSError:
        return None


def main(
    base_dir: str | os.PathLike[str] | None = None,
    *,
    shortcut_func: Callable[..., bool] = create_desktop_shortcut,
    launcher: Callable[[Path, Path], subprocess.Popen | None] = _launch,
    error_func: Callable[[str], None] = show_error,
) -> int:
    """启动主程序并创建桌面图标；返回进程退出码。"""
    base = _app_base_dir(base_dir)
    exe_path = base / MAIN_EXE_NAME
    if not is_extracted_payload(base):
        error_func(NOT_EXTRACTED_MESSAGE)
        return 2

    process = launcher(exe_path, base)
    if process is None:
        error_func(
            "FMzoz.exe 启动失败。\n\n"
            "请确认压缩包已完整解压，且杀毒软件没有隔离 FMzoz.exe。"
        )
        return 1

    # 先启动主程序，再静默建图标；快捷方式失败也不影响本次使用。
    try:
        shortcut_func(exe_path)
    except Exception:  # noqa: BLE001
        pass
    return 0

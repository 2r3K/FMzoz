r"""Windows 桌面快捷方式（静默创建，失败不打扰用户）。

用户解压绿色版后常常不知道去哪个目录找 ``FMzoz.exe``。打包版第一次启动时
在后台调用 PowerShell 的 ``WScript.Shell`` 在桌面生成快捷方式：

- 文件名固定为 ``FMzoz - 本地AI模型部署工具.lnk``；
- 目标指向当前 ``FMzoz.exe``，工作目录为 exe 所在目录；
- 图标使用 exe 内嵌图标（``IconLocation = "<exe>,0"``）；
- 已存在则直接跳过；
- 权限不足、桌面路径不可用、PowerShell 失败时返回 ``False``，绝不弹窗。

``FMZOZ_DESKTOP_DIR`` 仅用于测试 / 自动化验收时重定向桌面目录。
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

__all__ = [
    "SHORTCUT_NAME",
    "create_desktop_shortcut",
    "start_desktop_shortcut",
]

SHORTCUT_NAME = "FMzoz - 本地AI模型部署工具.lnk"

_PS_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
try {
    $exe = $env:FMZOZ_SHORTCUT_EXE
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { exit 1 }

    $desktop = $env:FMZOZ_SHORTCUT_DESKTOP
    if ([string]::IsNullOrWhiteSpace($desktop)) {
        $desktop = [Environment]::GetFolderPath('Desktop')
    }
    if ([string]::IsNullOrWhiteSpace($desktop)) {
        $desktop = Join-Path $env:USERPROFILE 'Desktop'
    }
    if (-not (Test-Path -LiteralPath $desktop -PathType Container)) { exit 1 }

    $lnk = Join-Path $desktop $env:FMZOZ_SHORTCUT_NAME
    if (Test-Path -LiteralPath $lnk) { exit 0 }

    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($lnk)
    $shortcut.TargetPath = $exe
    $shortcut.WorkingDirectory = Split-Path -Parent $exe
    $shortcut.IconLocation = "$exe,0"
    $shortcut.Description = 'FMzoz - 本地AI模型部署工具'
    $shortcut.Save()
    exit 0
} catch {
    exit 1
}
"""


def _hidden_startupinfo():
    """隐藏 PowerShell 窗口；不能用 CREATE_NO_WINDOW，否则 WScript.Shell COM 会失败。"""
    if os.name != "nt":
        return None
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0  # SW_HIDE
    return startupinfo


def create_desktop_shortcut(
    exe_path: str | os.PathLike[str] | None = None,
    *,
    desktop_dir: str | os.PathLike[str] | None = None,
    timeout: float = 10.0,
) -> bool:
    """静默创建桌面快捷方式；成功或已存在返回 True，其它情况 False。"""
    if os.name != "nt":
        return False

    executable = Path(exe_path or sys.executable).expanduser()
    try:
        executable = executable.resolve()
    except OSError:
        return False
    if not executable.is_file():
        return False

    desktop: Path | None = None
    if desktop_dir is None and os.environ.get("FMZOZ_DESKTOP_DIR"):
        desktop_dir = os.environ["FMZOZ_DESKTOP_DIR"]
    if desktop_dir is not None:
        desktop = Path(desktop_dir).expanduser()
        if not desktop.is_dir():
            return False
        if (desktop / SHORTCUT_NAME).is_file():
            return True

    env = os.environ.copy()
    env["FMZOZ_SHORTCUT_EXE"] = str(executable)
    env["FMZOZ_SHORTCUT_NAME"] = SHORTCUT_NAME
    env["FMZOZ_SHORTCUT_DESKTOP"] = str(desktop) if desktop is not None else ""

    try:
        for attempt in range(4):
            # 前三次用 SW_HIDE 启动信息；仍失败时去掉 startupinfo 再试，
            # 某些安全软件/受限桌面会让带 startupinfo 的 PowerShell COM 初始化失败。
            hidden = attempt < 3
            kwargs = {
                "capture_output": True,
                "timeout": max(2.0, float(timeout)),
                "check": False,
                "env": env,
            }
            if hidden:
                kwargs["startupinfo"] = _hidden_startupinfo()
            result = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-WindowStyle",
                    "Hidden",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-Command",
                    _PS_SCRIPT,
                ],
                **kwargs,
            )
            if desktop is not None and (desktop / SHORTCUT_NAME).is_file():
                return True
            if result.returncode == 0 and desktop is None:
                return True
            # WScript.Shell 首次启动 COM 服务时偶发失败，短暂等待后再试。
            time.sleep(0.35)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return False

    if desktop is not None:
        return (desktop / SHORTCUT_NAME).is_file()
    return False


def start_desktop_shortcut() -> threading.Thread | None:
    """打包环境启动时调用：后台线程静默创建，不阻塞主界面。"""
    if not getattr(sys, "frozen", False):
        return None
    try:
        thread = threading.Thread(
            target=create_desktop_shortcut,
            name="fmzoz-desktop-shortcut",
            daemon=True,
        )
        thread.start()
    except Exception:  # noqa: BLE001 - 快捷方式失败绝不能影响启动
        return None
    return thread

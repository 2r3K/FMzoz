r"""桌面快捷方式创建测试（不依赖外部 PowerShell COM）。

真实 PowerShell / WScript.Shell 创建已在打包版手工验收；这里用假 runner
验证路径、环境变量、幂等和失败静默，避免测试机 COM 服务波动导致误报。
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.shortcut import SHORTCUT_NAME, _PS_SCRIPT, create_desktop_shortcut

pytestmark = pytest.mark.skipif(os.name != "nt", reason="仅 Windows")


def _install_fake_powershell(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, str]]:
    calls: list[dict[str, str]] = []

    def fake_run(_args, **kwargs):
        env = kwargs["env"]
        calls.append(dict(env))
        desktop = Path(env["FMZOZ_SHORTCUT_DESKTOP"])
        name = env["FMZOZ_SHORTCUT_NAME"]
        exe = Path(env["FMZOZ_SHORTCUT_EXE"])
        content = (
            f"TargetPath={exe}\n"
            f"WorkingDirectory={exe.parent}\n"
            f"IconLocation={exe},0\n"
        ).encode("utf-16le")
        (desktop / name).write_bytes(content)
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr("src.core.shortcut.subprocess.run", fake_run)
    return calls


def _shortcut_strings(path: Path) -> str:
    raw = path.read_bytes()
    return raw.decode("utf-16le", errors="ignore") + "\n" + raw.decode(
        "mbcs", errors="ignore"
    )


def test_create_shortcut_target_icon_and_idempotent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    exe = tmp_path / "FMzoz.exe"
    exe.write_bytes(b"MZ test")
    calls = _install_fake_powershell(monkeypatch)

    assert create_desktop_shortcut(exe, desktop_dir=desktop) is True

    lnk = desktop / SHORTCUT_NAME
    assert lnk.is_file()
    strings = _shortcut_strings(lnk)
    target = str(exe.resolve())
    assert target in strings
    assert str(exe.resolve().parent) in strings
    assert f"{target},0" in strings
    assert calls[0]["FMZOZ_SHORTCUT_DESKTOP"] == str(desktop)
    assert calls[0]["FMZOZ_SHORTCUT_NAME"] == SHORTCUT_NAME

    first = lnk.stat().st_mtime_ns
    assert create_desktop_shortcut(exe, desktop_dir=desktop) is True
    assert lnk.stat().st_mtime_ns == first
    assert len(calls) == 1  # 已存在时不再启动 PowerShell


def test_powershell_script_sets_target_and_icon() -> None:
    assert "TargetPath" in _PS_SCRIPT
    assert "WorkingDirectory" in _PS_SCRIPT
    assert "IconLocation" in _PS_SCRIPT
    assert "$exe,0" in _PS_SCRIPT


def test_shortcut_name_is_exact() -> None:
    assert SHORTCUT_NAME == "FMzoz - 本地AI模型部署工具.lnk"


def test_create_shortcut_failure_is_silent(tmp_path: Path) -> None:
    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("x", encoding="utf-8")
    exe = tmp_path / "FMzoz.exe"
    exe.write_bytes(b"MZ test")

    assert create_desktop_shortcut(exe, desktop_dir=not_a_dir) is False


def test_create_shortcut_requires_existing_exe(tmp_path: Path) -> None:
    desktop = tmp_path / "Desktop"
    desktop.mkdir()

    assert create_desktop_shortcut(tmp_path / "missing.exe", desktop_dir=desktop) is False
    assert not (desktop / SHORTCUT_NAME).exists()

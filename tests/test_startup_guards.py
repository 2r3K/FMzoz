r"""启动防呆：VC++ 运行库检测。"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pytest

import main as app_main


pytestmark = pytest.mark.skipif(os.name != "nt", reason="仅 Windows")


def test_missing_vc_runtime_detected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_cdll(name):
        if "msvcp140" in str(name):
            raise OSError("not found")
        return object()

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)

    assert app_main._missing_vc_runtime(tmp_path) == ["msvcp140.dll"]


def test_all_vc_runtime_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ctypes, "CDLL", lambda _name: object())

    assert app_main._missing_vc_runtime(tmp_path) == []


def test_vc_runtime_message_is_exact() -> None:
    assert app_main.VC_RUNTIME_MESSAGE == (
        "检测到您的系统缺少微软运行库，可能导致无法运行 AI，"
        "请前往网盘下载并安装后再试。"
    )

"""测试环境：把临时目录放到项目内，避开受限的 %TEMP%。

DSH 的 Windows 沙箱会拒绝部分系统临时目录的写入；pytest 自带的
``tmp_path`` 又会在会话结束时扫描 basetemp，可能触发权限错误。
这里用同名 fixture 覆盖它，测试代码无需修改。
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pytest

_TMP_ROOT = Path(
    os.environ.get("FMZOZ_TEST_TMP")
    or (Path(__file__).resolve().parent / ".test-tmp")
)


@pytest.fixture()
def tmp_path():
    _TMP_ROOT.mkdir(parents=True, exist_ok=True)
    # 不用 tempfile.mkdtemp：它按 0o700 建目录，在 DSH 的 Windows
    # 文件权限下会导致子进程无法写入。Path.mkdir 使用默认权限。
    path = _TMP_ROOT / f"case-{uuid.uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=False)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(autouse=True)
def _isolate_runtime_state(tmp_path, monkeypatch):
    """隔离真实引擎状态，避免测试读取开发机上的 DLC 挂载。"""
    monkeypatch.setenv(
        "FMZOZ_RUNTIME_STATE",
        str(tmp_path / "configs" / "real_runtime.json"),
    )

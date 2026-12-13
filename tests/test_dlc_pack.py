"""Mock DLC 测试包生成与导入联调测试。"""

from __future__ import annotations

import zipfile
from pathlib import Path

from scripts.make_dlc_test_pack import MANIFEST, build_test_dlc
from src.core.runtime_manager import RuntimeManager


def test_generated_test_dlc_can_be_imported(tmp_path: Path) -> None:
    archive = build_test_dlc(tmp_path / "DLC_Test.zip")
    assert archive.is_file()
    assert archive.name == "DLC_Test.zip"

    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        bundle.extractall(tmp_path / "unpacked")
    assert "FMzozEngineDLC_Test/runtime_manifest.json" in names
    assert "FMzozEngineDLC_Test/llama-quantize.exe" in names
    assert "FMzozEngineDLC_Test/python_runtime/python.exe" in names

    engine = tmp_path / "unpacked" / "FMzozEngineDLC_Test"
    manager = RuntimeManager(
        state_path=tmp_path / "configs" / "real_runtime.json"
    )
    assert manager.import_engine_dir(engine) is True

    status = manager.detect()
    assert status.ready is True
    assert status.version == MANIFEST["version"]
    assert status.llama_quantize == (
        engine / "llama-quantize.exe"
    ).resolve()
    assert status.python_runtime == (
        engine / "python_runtime"
    ).resolve()
    assert "torch" in status.components

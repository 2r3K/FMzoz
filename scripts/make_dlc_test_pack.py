r"""生成用于 UI 联调的 Mock DLC 测试包。

用法::

    .venv\Scripts\python.exe scripts\make_dlc_test_pack.py

默认输出::

    dist/FMzoz_v2.3.2_win64_engine_DLC_Test.zip

注意：包内的 llama-quantize.exe 与 python_runtime 都是**占位文件**，
只能用于验证 DLC 导入流程，不能执行真实量化或训练。
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGET = (
    ROOT
    / "dist"
    / "FMzoz_v2.3.2_win64_engine_DLC_Test.zip"
)
DLC_FOLDER = "FMzozEngineDLC_Test"
MANIFEST = {
    "name": "FMzoz Real Engine DLC (Test)",
    "version": "2.3.2-test",
    "type": "quantize",
    "capabilities": ["quantize"],
    "components": [
        "llama.cpp",
        "python_runtime",
        "torch",
        "transformers",
        "peft",
        "bitsandbytes",
        "sentence-transformers",
    ],
    "description": (
        "Mock DLC for FMzoz import-flow testing. "
        "llama-quantize.exe and python_runtime are placeholders."
    ),
}


def build_test_dlc(target: str | Path | None = None) -> Path:
    """Build the test DLC zip and return its absolute path."""
    destination = Path(target or DEFAULT_TARGET).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fmzoz-dlc-") as temp:
        folder = Path(temp) / DLC_FOLDER
        runtime = folder / "python_runtime"
        runtime.mkdir(parents=True)
        (folder / "runtime_manifest.json").write_text(
            json.dumps(MANIFEST, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (folder / "llama-quantize.exe").write_bytes(
            b"MZ-FMZOZ-MOCK-QUANTIZE-NOT-EXECUTABLE\n"
        )
        (runtime / "python.exe").write_bytes(
            b"MZ-FMZOZ-MOCK-PYTHON-NOT-EXECUTABLE\n"
        )
        (runtime / "site-packages").mkdir()
        (runtime / "site-packages" / "README.txt").write_text(
            "Mock site-packages for FMzoz DLC import testing.\n",
            encoding="utf-8",
        )
        (folder / "README_DLC_TEST.txt").write_text(
            "Mock DLC for FMzoz UI import testing.\n"
            "This package cannot perform real quantization or training.\n",
            encoding="utf-8",
        )
        with zipfile.ZipFile(
            destination,
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as bundle:
            for path in sorted(folder.rglob("*")):
                if path.is_file():
                    bundle.write(
                        path,
                        arcname=str(
                            Path(DLC_FOLDER)
                            / path.relative_to(folder)
                        ).replace("\\", "/"),
                    )
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(
        description="生成 FMzoz Mock DLC 测试包"
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_TARGET),
        help="输出 zip 路径",
    )
    args = parser.parse_args()
    target = build_test_dlc(args.output)
    print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

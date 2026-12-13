"""许可证合规测试（强制红线）。

FMzoz 采用 Apache-2.0 且计划闭源商用，因此任何 GPL / AGPL / SSPL 系依赖都会让
整个产品被迫开源。本文件把这条底线固化成可执行测试：

1. requirements.txt 只能出现白名单内的包，且禁止 PySide6 元包；
2. src/ 不能 import GPL-only 的 Qt 模块或 GPL / AGPL 的 Python 库；
3. 安装环境里不能残留 GPLv3-only 的 Qt 模块（防有人重装 PySide6 元包）；
4. 仓库内不能出现模型权重文件；
5. 已安装分发不能是强传染性许可（AGPL / SSPL / 纯 GPL）。

注意：wheel 级许可证元数据无法反映 Qt 子模块的许可证，因此第 3 条按"安装目录文件级"检查，
Qt 发布包中的 GPL-only 模块由 THIRD_PARTY_NOTICES.md 的打包排除清单兜底。
"""

from __future__ import annotations

import os
import re
from importlib import metadata
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

# 允许的依赖（新增前必须完成许可证审查并更新 THIRD_PARTY_NOTICES.md）
ALLOWED_REQUIREMENTS = {
    "pyside6-essentials",  # LGPLv3，只保留 QtCore / QtGui / QtWidgets 等 Essential 模块
    "psutil",              # BSD-3-Clause
    "huggingface-hub",     # Apache-2.0
    "modelscope",          # Apache-2.0（魔搭 SDK）
    "requests",            # Apache-2.0（魔搭直链下载）
    "llama-cpp-python",    # MIT（llama.cpp 的 Python 绑定，预编译 wheel）
    "numpy",               # BSD-3-Clause（llama_cpp 依赖）
    "diskcache",           # Apache-2.0（llama_cpp 的 prompt cache）
    "jinja2",              # BSD-3-Clause（chat template）
    "typing-extensions",   # PSF-2.0（llama_cpp 依赖）
    "pypdf",               # BSD-3-Clause（知识库 PDF 文本提取）
}

# 明确禁止的 Python 包（强传染性 / 非 LGPL 的 Qt 绑定）
FORBIDDEN_PACKAGES = {
    "pyqt5",                 # GPLv3 / 商业双许可
    "pyqt6",                 # GPLv3 / 商业双许可
    "pymupdf",               # AGPL-3.0
    "fitz",                  # PyMuPDF 的导入名，含同名 BSD 库，出现即需人工复核
    "mysql-connector-python",  # GPLv2 with FOSS exception
}

# 仅 GPLv3 可用的 Qt 模块（Qt 官方许可页 / 模块文档）
FORBIDDEN_QT_MODULES = {
    "qtcharts",
    "qtdatavisualization",
    "qtvirtualkeyboard",
    "qtquick3d",
    "qtgraphs",
    "qtgraphswidgets",
    "qthttpserver",
    "qtnetworkauth",
    "qtcanvaspainter",
    "qtgrpc",
    "qtmqtt",
    "qtcoap",
    "qtlottie",
}

# 安装目录中这些名字的 DLL / 模块一律视为 GPLv3-only 残留
GPL_QT_FILE_TOKENS = (
    "charts",
    "datavisualization",
    "graphs",
    "quick3d",
    "virtualkeyboard",
    "httpserver",
    "networkauth",
    "canvaspainter",
)

# 权重文件后缀：仓库内出现即视为违规分发
WEIGHT_SUFFIXES = {
    ".gguf", ".safetensors", ".ckpt", ".pt", ".pth", ".onnx",
    ".h5", ".tflite", ".msgpack", ".npy", ".npz", ".bin",
}

SKIP_DIRS = {".venv", "venv", "env", ".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".idea", "FMzoz_DLC", "dist", "build"}

IMPORT_RE = re.compile(
    r"^\s*(?:from\s+([A-Za-z_][A-Za-z0-9_.]*)|import\s+([A-Za-z_][A-Za-z0-9_.]*))",
    re.MULTILINE,
)


def _walk_project_files():
    for root, dirs, files in os.walk(PROJECT_ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            yield Path(root) / name


def _requirement_names() -> set[str]:
    names: set[str] = set()
    for raw in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        name = re.split(r"[<>=!~\[;\s]", line, maxsplit=1)[0]
        if name:
            names.add(name.strip().lower().replace("_", "-"))
    return names


def _imported_modules() -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for path in SRC_DIR.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for match in IMPORT_RE.finditer(text):
            module = match.group(1) or match.group(2)
            if module:
                found.append((path, module.lower()))
    return found


def _license_text(dist: metadata.Distribution) -> str:
    raw = dist.metadata.get("License-Expression") or dist.metadata.get("License") or ""
    classifiers = " ".join(dist.metadata.get_all("Classifier") or [])
    return f"{raw} {classifiers}".upper()


def _is_strong_copyleft(text: str) -> bool:
    if "LGPL" in text:          # LGPL 属于可用的弱 copyleft（需动态链接等义务）
        return False
    return any(key in text for key in ("AGPL", "AFFERO", "SSPL", "SERVER SIDE PUBLIC", "GPL"))


def test_license_file_is_apache_2() -> None:
    text = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8", errors="replace")
    assert "Apache License" in text
    assert "Version 2.0" in text
    assert "END OF TERMS AND CONDITIONS" in text


def test_readme_declares_licenses() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Apache License 2.0" in readme
    assert "LGPL" in readme
    assert "THIRD_PARTY_NOTICES" in readme
    assert "PySide6-Essentials" in readme
    assert "V2.0.0" in readme


def test_third_party_notices_exists() -> None:
    notices = (PROJECT_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    assert "R-1" in notices
    assert "GPL" in notices


def test_requirements_are_allowlisted() -> None:
    unknown = _requirement_names() - ALLOWED_REQUIREMENTS
    assert not unknown, (
        f"未通过许可证审查的依赖: {sorted(unknown)}。"
        "新增依赖前请先更新 THIRD_PARTY_NOTICES.md 并加入白名单。"
    )


def test_requirements_do_not_contain_forbidden_packages() -> None:
    bad = _requirement_names() & FORBIDDEN_PACKAGES
    assert not bad, f"requirements.txt 含禁止依赖: {sorted(bad)}"


def test_requirements_do_not_use_pyside6_meta_package() -> None:
    """PySide6 元包会拉入 Addons（含 GPLv3-only 模块），必须只用 Essentials。"""
    assert "pyside6" not in _requirement_names(), (
        "requirements.txt 不得使用 PySide6 元包；请改为 PySide6-Essentials。"
    )


def test_src_does_not_import_forbidden_packages() -> None:
    offenders: list[str] = []
    for path, module in _imported_modules():
        root = module.split(".")[0]
        if root in FORBIDDEN_PACKAGES or root in FORBIDDEN_QT_MODULES:
            offenders.append(f"{path.relative_to(PROJECT_ROOT)} -> {module}")
    assert not offenders, f"src 中禁止 import 的模块: {offenders}"


def test_src_does_not_import_gpl_only_qt_modules() -> None:
    """显式按 Qt 模块段名检查，防止 `from PySide6 import QtCharts` 这类写法漏网。"""
    offenders: list[str] = []
    for path, module in _imported_modules():
        segments = module.split(".")
        if any(seg in FORBIDDEN_QT_MODULES for seg in segments):
            offenders.append(f"{path.relative_to(PROJECT_ROOT)} -> {module}")
    assert not offenders, f"src 中禁止使用 GPLv3-only 的 Qt 模块: {offenders}"


def test_installed_pyside6_has_no_gpl_only_modules() -> None:
    """安装环境里若残留 Addons，说明有人装回了元包，必须立即报警。"""
    pyside6 = _require_pyside6()

    package_dir = Path(pyside6.__file__).parent
    offenders = sorted(
        {
            entry.name
            for entry in package_dir.iterdir()
            if any(token in entry.name.lower() for token in GPL_QT_FILE_TOKENS)
        }
    )
    assert not offenders, (
        "PySide6 安装目录中存在 GPLv3-only 模块残留: "
        f"{offenders[:10]}。请卸载 PySide6_Addons 并重装 PySide6-Essentials。"
    )


def _require_pyside6():
    import importlib.util

    if importlib.util.find_spec("PySide6") is None:
        import pytest

        pytest.skip("PySide6 未安装，跳过安装目录检查")
    import PySide6

    return PySide6


def test_no_model_weights_in_repository() -> None:
    offenders = [
        str(path.relative_to(PROJECT_ROOT))
        for path in _walk_project_files()
        if path.suffix.lower() in WEIGHT_SUFFIXES
    ]
    assert not offenders, (
        "仓库内禁止存放模型权重（只做下载器/推荐器）: "
        f"{offenders[:10]}{' ...' if len(offenders) > 10 else ''}"
    )


def test_installed_distributions_are_not_strong_copyleft() -> None:
    # 构建期工具：PyInstaller 引导器为 GPLv2 + 官方例外（允许分发闭源程序），
    # 且只在 build.py 里调用，不进入 FMzoz 的 import 依赖。
    build_only = {"pyinstaller", "pyinstaller-hooks-contrib"}
    offenders: list[str] = []
    for dist in metadata.distributions():
        name = (dist.metadata.get("Name") or "?").lower()
        if name in build_only:
            continue
        text = _license_text(dist)
        if _is_strong_copyleft(text):
            offenders.append(f"{name}=={dist.version} ({text.strip()[:80]})")
    assert not offenders, f"环境中存在强传染性许可的分发包: {offenders}"
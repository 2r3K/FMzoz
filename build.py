r"""FMzoz 打包脚本（PyInstaller onedir / windowed）。

用法（在项目根目录）::

    .venv\Scripts\python.exe build.py            # 完整打包
    .venv\Scripts\python.exe build.py --clean    # 先清缓存再打包
    .venv\Scripts\python.exe build.py --console  # 带控制台，便于排查启动问题
    .venv\Scripts\python.exe build.py --no-install

产物：``dist\FMzoz\FMzoz.exe``（整个 ``dist\FMzoz`` 目录可直接拷贝分发）。

设计要点：
- ``--onedir``：启动快，不每次解压；
- ``--windowed``：无黑色控制台窗口；
- 只带 PySide6-Essentials 实际用到的 Qt 模块，排除 Designer（GPLv3）、
  QtNetwork/QtQml/QtWebEngine 等用不到的模块，减小体积；
- ``style.qss`` 与 ``assets/icon.ico`` 用 ``--add-data`` 打进 ``_internal``；
- 图标缺失时用 Qt 现场生成多尺寸 ICO（不依赖 Pillow）。
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:  # 避免 Windows GBK 控制台遇到 emoji / 特殊字符直接崩溃
        _stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except (AttributeError, OSError):
        pass

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
ENTRY = ROOT / "main.py"
SETUP_ENTRY = ROOT / "scripts" / "setup_launcher.py"
ICON = ROOT / "assets" / "icon.ico"
PNG_ICON = ROOT / "assets" / "icon.png"
DIST = ROOT / "dist"
BUILD = ROOT / "build"
NAME = "FMzoz"
SETUP_NAME = "FMzoz_Setup"
SETUP_DISPLAY_NAME = "【点击这里启动】FMzoz_Setup.exe"

ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)

QT_EXCLUDES = (
    # GPLv3-only / 设计器（绝不能带进 LGPL 分发）
    "PySide6.QtDesigner",
    "PySide6.QtUiTools",
    # 本项目完全用不到、但 PyInstaller 会顺带打包的模块
    "PySide6.QtNetwork",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtXml",
    "PySide6.QtHelp",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtCharts",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "PySide6.QtTextToSpeech",
    "PySide6.QtConcurrent",
    "PySide6.QtDBus",
    "PySide6.QtHttpServer",
    "PySide6.QtGraphs",
)

PY_EXCLUDES = (
    "tkinter",
    "pytest",
    "PIL",
    "setuptools",
    "pip",
    "IPython",
    "hf_xet",  # 镜像不代理 Xet；下载器已强制走普通 HTTP
    "llama_cpp.server",  # 只用本地推理，不带 FastAPI/uvicorn 服务端
)

DATA_FILES = (
    (ROOT / "src" / "ui" / "style.qss", "src/ui"),
    (ROOT / "assets" / "icon.ico", "assets"),
    # DLC 缺失 worker 时，主程序可从 _internal 自动补齐 trainer_worker.py
    (ROOT / "src" / "core" / "heavy_worker.py", "src/core"),
)

# 分发目录里必须保留的合规文件
NOTICE_FILES = (
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "README.md",
    "【必看】第一次运行说明.txt",
)

# PyInstaller 的 Qt 钩子会无条件带上这些运行库；本产品只用 QtWidgets 光栅渲染，
# 不需要软件 OpenGL，也不走 QtNetwork（下载用 httpx），删除可省约 21 MB。
PRUNE_FILES = (
    "_internal/PySide6/opengl32sw.dll",
    "_internal/PySide6/Qt6Network.dll",
)


# --------------------------------------------------------------------------
# 图标生成（纯 Qt，无 Pillow 依赖；自己写 BMP 格式 ICO，兼容性最好）
# --------------------------------------------------------------------------


def _render_icon(size: int):
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QLinearGradient, QPainter

    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)

    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    gradient = QLinearGradient(0, 0, size, size)
    gradient.setColorAt(0.0, QColor("#4f8ef7"))
    gradient.setColorAt(1.0, QColor("#1d3f8f"))
    painter.setBrush(gradient)
    painter.setPen(Qt.PenStyle.NoPen)
    radius = size * 0.22
    painter.drawRoundedRect(QRectF(0, 0, size, size), radius, radius)

    painter.setPen(QColor("#ffffff"))
    font = QFont("Segoe UI")
    font.setPixelSize(max(6, int(size * 0.62)))
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(
        QRectF(0, -size * 0.04, size, size),
        Qt.AlignmentFlag.AlignCenter,
        "F",
    )
    painter.end()
    return image


def _bmp_icon_entry(image) -> bytes:
    """把 QImage 转成 ICO 里的 BMP 条目（32bpp BGRA + 全零 AND 掩码）。"""
    from PySide6.QtGui import QImage

    size = image.width()
    image = image.convertToFormat(QImage.Format.Format_ARGB32)
    stride = image.bytesPerLine()
    raw = bytes(image.constBits())

    xor = bytearray()
    for y in range(size - 1, -1, -1):  # BMP 自下而上
        xor += raw[y * stride : y * stride + size * 4]

    and_stride = ((size + 31) // 32) * 4  # 32 位对齐的 1bpp 掩码
    and_mask = bytes(and_stride * size)

    header = struct.pack(
        "<IiiHHIIiiII",
        40,          # biSize
        size,        # biWidth
        size * 2,    # biHeight：XOR + AND 两张图
        1,           # biPlanes
        32,          # biBitCount
        0,           # biCompression
        len(xor) + len(and_mask),
        0,
        0,
        0,
        0,
    )
    return header + bytes(xor) + and_mask


def generate_icon(target: Path = ICON) -> Path:
    """生成多尺寸 icon.ico（仅依赖 PySide6）。"""
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841 - 字体系统需要
    entries = [(size, _bmp_icon_entry(_render_icon(size))) for size in ICON_SIZES]
    return _write_ico(entries, target)


def _square_icon(image, size: int):
    """等比缩放并居中到透明方形画布，保留像素图标的完整轮廓。"""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter

    scaled = image.scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.FastTransformation,
    )
    canvas = QImage(size, size, QImage.Format.Format_ARGB32)
    canvas.fill(Qt.GlobalColor.transparent)
    painter = QPainter(canvas)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    painter.drawImage(
        (size - scaled.width()) // 2,
        (size - scaled.height()) // 2,
        scaled,
    )
    painter.end()
    return canvas


def generate_icon_from_png(
    source: Path = PNG_ICON,
    target: Path = ICON,
) -> Path:
    """把用户提供的像素风 PNG 转成 Windows 多尺寸 ICO。"""
    from PySide6.QtGui import QGuiApplication, QImage

    if not source.is_file():
        raise SystemExit(f"找不到图标源文件：{source}")

    app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    image = QImage(str(source))
    if image.isNull():
        raise SystemExit(f"无法读取图标 PNG：{source}")
    if image.width() <= 0 or image.height() <= 0:
        raise SystemExit(f"图标 PNG 尺寸异常：{source}")

    entries = [
        (size, _bmp_icon_entry(_square_icon(image, size)))
        for size in ICON_SIZES
    ]
    return _write_ico(entries, target)


def _write_ico(entries: list[tuple[int, bytes]], target: Path) -> Path:
    offset = 6 + 16 * len(entries)
    header = struct.pack("<HHH", 0, 1, len(entries))
    directory = bytearray()
    blobs = bytearray()
    for size, blob in entries:
        dim = 0 if size >= 256 else size
        directory += struct.pack(
            "<BBBBHHII", dim, dim, 0, 0, 1, 32, len(blob), offset
        )
        offset += len(blob)
        blobs += blob

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(header + bytes(directory) + bytes(blobs))
    return target


# --------------------------------------------------------------------------
# 辅助
# --------------------------------------------------------------------------


def _reexec_in_venv() -> None:
    """如果当前解释器不是项目 .venv，自动切换过去。"""
    if os.environ.get("FMZOZ_BUILD_REEXEC") == "1":
        return
    if not VENV_PYTHON.is_file():
        return
    try:
        current = Path(sys.executable).resolve()
        current.relative_to((ROOT / ".venv").resolve())
        return
    except (ValueError, OSError):
        pass
    env = os.environ.copy()
    env["FMZOZ_BUILD_REEXEC"] = "1"
    raise SystemExit(
        subprocess.call(
            [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=str(ROOT),
            env=env,
        )
    )


def ensure_pyinstaller(no_install: bool) -> None:
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        if no_install:
            raise SystemExit(
                "未安装 PyInstaller。请先运行：.venv\\Scripts\\python.exe -m pip install -r requirements-build.txt"
            )
        print("[2/5] 未检测到 PyInstaller，正在安装…")
        requirements = ROOT / "requirements-build.txt"
        target = (
            ["-r", str(requirements)]
            if requirements.is_file()
            else ["pyinstaller"]
        )
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", *target],
            cwd=str(ROOT),
        )


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} GB"


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _build_setup_launcher(app_dir: Path, *, clean: bool = False) -> Path:
    """把 scripts/setup_launcher.py 打成根目录的单文件引导程序。"""
    if not SETUP_ENTRY.is_file():
        raise SystemExit(f"找不到启动器入口：{SETUP_ENTRY}")

    setup_dist = DIST / "_setup"
    setup_build = BUILD / "setup"
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onefile",
        "--windowed",
        "--name",
        SETUP_NAME,
        "--icon",
        str(ICON),
        "--distpath",
        str(setup_dist),
        "--workpath",
        str(setup_build),
        "--specpath",
        str(setup_build),
        "--paths",
        str(ROOT),
        "--log-level",
        "WARN",
        str(SETUP_ENTRY),
    ]
    if clean:
        command.append("--clean")
    print("[4/5] 生成极简解压启动器…")
    result = subprocess.call(command, cwd=str(ROOT), stderr=subprocess.STDOUT)
    if result != 0:
        raise SystemExit(f"启动器打包失败（exit {result}）")

    built = setup_dist / f"{SETUP_NAME}.exe"
    if not built.is_file():
        raise SystemExit(f"启动器打包结束但找不到 {built}")
    target = app_dir / SETUP_DISPLAY_NAME
    shutil.copy2(built, target)
    shutil.rmtree(setup_dist, ignore_errors=True)
    shutil.rmtree(setup_build, ignore_errors=True)
    return target


def build(args: argparse.Namespace) -> int:
    if not ENTRY.is_file():
        raise SystemExit(f"找不到入口文件：{ENTRY}")

    png_newer = (
        PNG_ICON.is_file()
        and (not ICON.is_file() or PNG_ICON.stat().st_mtime > ICON.stat().st_mtime)
    )
    if args.icon_from_png or png_newer:
        if not PNG_ICON.is_file():
            raise SystemExit(f"找不到图标源文件：{PNG_ICON}")
        print(f"[1/5] 从 icon.png 生成图标：{ICON}")
        generate_icon_from_png(PNG_ICON, ICON)
    elif args.force_icon or not ICON.is_file():
        print(f"[1/5] 生成占位图标：{ICON}")
        generate_icon(ICON)
    else:
        print(f"[1/5] 使用现有图标：{ICON}（{_human_size(ICON.stat().st_size)}）")

    ensure_pyinstaller(args.no_install)
    import PyInstaller

    print(f"[2/5] PyInstaller {PyInstaller.__version__}")

    try:
        import llama_cpp
    except Exception as exc:  # noqa: BLE001 - 打包前必须确认推理后端可用
        raise SystemExit(
            "未找到可用的 llama-cpp-python，打包后的对话页将无法工作。\n"
            "请先执行：.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n"
            f"底层错误：{exc}"
        ) from exc
    gpu_ok = bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)())
    print(
        f"      推理后端 : llama-cpp-python {getattr(llama_cpp, '__version__', '?')}"
        f" / {'GPU offload 可用' if gpu_ok else 'CPU-only'}"
    )

    for source, destination in DATA_FILES:
        if not source.is_file():
            raise SystemExit(f"静态资源缺失：{source}")

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--name",
        args.name,
        "--icon",
        str(ICON),
        "--distpath",
        str(DIST),
        "--workpath",
        str(BUILD),
        "--specpath",
        str(BUILD),
        # llama_cpp 的 .dll 放在包内 lib/ 下，必须显式收集，
        # 否则打包后 import 会报 “DLL load failed”。
        # 用 collect-binaries/data 而不是 collect-all，避免把用不到的
        # llama_cpp.server（FastAPI）也拉进来。
        "--collect-binaries",
        "llama_cpp",
        "--collect-data",
        "llama_cpp",
        "--hidden-import",
        "pypdf",
        "--add-data",
        f"{DATA_FILES[0][0]};{DATA_FILES[0][1]}",
        "--add-data",
        f"{DATA_FILES[1][0]};{DATA_FILES[1][1]}",
        "--add-data",
        f"{DATA_FILES[2][0]};{DATA_FILES[2][1]}",
        "--log-level",
        "WARN",
    ]
    command += ["--windowed"] if not args.console else ["--console"]
    if args.clean:
        command.append("--clean")
    for module in QT_EXCLUDES + PY_EXCLUDES:
        command += ["--exclude-module", module]
    command.append(str(ENTRY))

    started = datetime.now()
    print("[3/5] 运行 PyInstaller（首次约 1-3 分钟）…")
    print("      " + " ".join(command[:8]) + " …")
    result = subprocess.call(
        command, cwd=str(ROOT), stderr=subprocess.STDOUT
    )
    if result != 0:
        print(f"\n打包失败（exit {result}）")
        return result

    app_dir = DIST / args.name
    exe = app_dir / f"{args.name}.exe"
    if not exe.is_file():
        print(f"打包结束但找不到 {exe}")
        return 1

    for name in NOTICE_FILES:
        source = ROOT / name
        if source.is_file():
            shutil.copy2(source, app_dir / name)

    # 绿色版只需要运行环境，绝不把“安装用的 wheel / sdist”带进产物。
    wheel_leaks = sorted(
        str(path.relative_to(app_dir))
        for path in app_dir.rglob("*")
        if path.is_file()
        and (
            path.suffix.lower() in {".whl"}
            or path.name.lower().endswith(".tar.gz")
        )
    )
    vendor_leak = (app_dir / "vendor").exists()
    if wheel_leaks or vendor_leak:
        print("\n[ERROR] 打包产物中混入了安装包：")
        for item in wheel_leaks[:20]:
            print(f"  - {item}")
        if vendor_leak:
            print("  - vendor/")
        raise SystemExit(1)
    print("      安装包检查 : vendor wheel 未进入产物 [OK]")

    # 让产物里的 README 截图链接也可用（约 0.5 MB）
    docs_source = ROOT / "docs"
    if docs_source.is_dir():
        shutil.copytree(docs_source, app_dir / "docs", dirs_exist_ok=True)
    # 软著材料体积大、只用于申请，不随绿色包分发。
    for pattern in (
        "source_code*.docx",
        "source_code*.pdf",
        "Software_Manual.docx",
        "Software_Manual.pdf",
    ):
        for path in (app_dir / "docs").glob(pattern):
            path.unlink(missing_ok=True)

    pruned = 0
    for relative in PRUNE_FILES:
        target = app_dir / relative
        if target.is_file():
            pruned += target.stat().st_size
            target.unlink()
    # llama_cpp 的 wheel 同时带 .lib 静态库（PyInstaller 会当二进制收集），
    # 运行时只需要 .dll；删掉可省约 7.8 MB。
    llama_lib_dir = app_dir / "_internal" / "llama_cpp" / "lib"
    if llama_lib_dir.is_dir():
        for lib in llama_lib_dir.glob("*.lib"):
            pruned += lib.stat().st_size
            lib.unlink()
    if pruned:
        print(f"      裁剪运行库 : 删除未使用 Qt DLL / llama .lib（{_human_size(pruned)}）")

    setup_exe = _build_setup_launcher(app_dir, clean=args.clean)

    total = _dir_size(app_dir)
    elapsed = (datetime.now() - started).total_seconds()
    print("\n[5/5] 打包完成")
    print(f"      产物目录 : {app_dir}")
    print(f"      可执行文件 : {exe}（{_human_size(exe.stat().st_size)}）")
    print(f"      解压启动器 : {setup_exe}（{_human_size(setup_exe.stat().st_size)}）")
    print(f"      目录总体积 : {_human_size(total)}")
    print(f"      耗时       : {elapsed:.1f} 秒")

    missing = [
        module
        for module in ("PySide6/QtDesigner.pyd", "PySide6/QtNetwork.pyd")
        if (app_dir / "_internal" / module).exists()
    ]
    if missing:
        print(f"      [WARN] 排除未生效：{missing}")
    else:
        print("      排除检查   : QtDesigner / QtNetwork 未打包 [OK]")

    top = sorted(
        (
            (child.name, _dir_size(child) if child.is_dir() else child.stat().st_size)
            for child in app_dir.iterdir()
        ),
        key=lambda item: item[1],
        reverse=True,
    )[:5]
    print("      体积占比 Top5：")
    for name, size in top:
        print(f"        - {name:<28} {_human_size(size)}")
    return 0


def main() -> int:
    _reexec_in_venv()

    parser = argparse.ArgumentParser(description="打包 FMzoz 为 Windows 可执行程序")
    parser.add_argument("--clean", action="store_true", help="清理 PyInstaller 缓存后重打")
    parser.add_argument("--console", action="store_true", help="保留控制台窗口（排查启动问题）")
    parser.add_argument("--no-install", action="store_true", help="缺少 PyInstaller 时不自动安装")
    parser.add_argument("--force-icon", action="store_true", help="重新生成占位图标")
    parser.add_argument(
        "--icon-from-png",
        action="store_true",
        help="从 assets/icon.png 生成多尺寸 icon.ico",
    )
    parser.add_argument("--name", default=NAME, help="产物名称（默认 FMzoz）")
    args = parser.parse_args()
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())

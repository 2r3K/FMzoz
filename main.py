"""FMzoz 启动入口。

日常请双击 ``FMzoz.vbs`` 启动（wscript + pythonw，无黑框）。
``run.bat`` 用于首次安装依赖；直接 ``python main.py`` 只在激活虚拟环境时推荐，
系统 Python 缺少 PySide6 时会自动切换到 ``.venv`` 重新启动（会短暂闪一下黑框）。
"""

from __future__ import annotations

import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = (
    Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    / "fmzoz"
    / "logs"
)
LOG_FILE = LOG_DIR / "fmzoz.log"


def _resource_path(relative: str) -> Path:
    """打包后从 _MEIPASS 取资源，源码运行时从项目根目录取。"""
    base = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))
    return base / relative

def _venv_executable() -> Path | None:
    """定位项目 .venv 里的解释器（优先 pythonw，避免黑框）。"""
    candidates = (
        PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe",
        PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",
        PROJECT_ROOT / ".venv" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _relaunch_with_venv() -> bool:
    """当前解释器不在 .venv 里且缺少 PySide6 时，用 .venv 重新拉起自己。"""
    executable = _venv_executable()
    if executable is None:
        return False

    try:
        current = Path(sys.executable).resolve()
        venv_dir = (PROJECT_ROOT / ".venv").resolve()
        current.relative_to(venv_dir)
        return False  # 已经在 .venv 里，不再重启
    except (ValueError, OSError):
        pass

    try:
        subprocess.Popen(
            [str(executable), str(Path(__file__).resolve()), *sys.argv[1:]],
            cwd=str(PROJECT_ROOT),
        )
    except OSError:
        return False
    return True


def _native_message_box(title: str, message: str) -> None:
    """Qt 不可用时的兜底：用 Win32 MessageBox 显示错误。"""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
    except Exception:
        pass


WINDOW_TITLE = "FMzoz - 本地AI模型部署工具"
VC_RUNTIME_MESSAGE = (
    "检测到您的系统缺少微软运行库，可能导致无法运行 AI，"
    "请前往网盘下载并安装后再试。"
)
VC_RUNTIME_DLLS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def _missing_vc_runtime(system_root: str | os.PathLike[str] | None = None) -> list[str]:
    """检查 System32 里的 VC++ 2015-2022 运行库，避免误用包内 DLL。"""
    if os.name != "nt":
        return []
    import ctypes

    root = Path(
        system_root
        or os.environ.get("SystemRoot")
        or os.environ.get("WINDIR")
        or r"C:\Windows"
    )
    missing: list[str] = []
    for dll in VC_RUNTIME_DLLS:
        candidate = root / "System32" / dll
        target = str(candidate) if candidate.is_file() else dll
        try:
            ctypes.CDLL(target)
        except OSError:
            missing.append(dll)
    return missing


def _ask_continue_without_runtime(missing: list[str]) -> bool:
    """缺少运行库时允许用户强行启动；默认按钮是退出。"""
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication([])
        box = QMessageBox()
        box.setWindowTitle("缺少微软运行库")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(VC_RUNTIME_MESSAGE)
        box.setInformativeText(
            "缺失：" + "、".join(missing) + "\n\n"
            "仍然可以尝试启动，但本地 AI 推理可能失败。"
        )
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        try:
            style = _resource_path("src/ui/style.qss")
            if style.is_file():
                box.setStyleSheet(style.read_text(encoding="utf-8"))
        except OSError:
            pass
        continue_button = box.addButton(
            "仍然启动", QMessageBox.ButtonRole.AcceptRole
        )
        exit_button = box.addButton("退出", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(exit_button)
        box.exec()
        return box.clickedButton() is continue_button
    except Exception:  # noqa: BLE001 - 弹窗失败时放行，不让用户卡死
        return True


def _log_line(message: str) -> None:
    """追加一条启动日志（成功 / 失败都用它）。"""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}\n")
    except OSError:
        pass


def _log_exception(context: str) -> None:
    """把异常写入 %LOCALAPPDATA%\\fmzoz\\logs\\fmzoz.log。"""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] {context}\n")
            traceback.print_exc(file=handle)
    except OSError:
        pass


def _show_fatal(message: str) -> None:
    """尽量把启动错误显示出来：控制台 + 日志 + 弹窗（若 Qt 可用）。"""
    _log_exception(message)
    print(f"[FMzoz] {message}", file=sys.stderr)
    print(f"[FMzoz] 日志文件：{LOG_FILE}", file=sys.stderr)
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication([])
        QMessageBox.critical(
            None,
            "FMzoz 启动失败",
            f"{message}\n\n日志文件：\n{LOG_FILE}",
        )
    except Exception:
        pass
    _native_message_box("FMzoz 启动失败", message)


def _install_excepthook() -> None:
    """安装“中箭”异常弹窗：完整 traceback 写日志，并可一键打开日志。"""
    try:
        from src.ui.error_dialog import install_excepthook

        install_excepthook(LOG_FILE)
    except Exception:  # noqa: BLE001 - 异常处理器自身失败不能拖垮启动
        pass


def _set_windows_app_id() -> None:
    """让任务栏使用 FMzoz 自己的图标，而不是 python.exe 的图标。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "FMzoz.LocalAIModelDeployTool.1.5"
        )
    except Exception:  # noqa: BLE001 - 非 Windows / 旧系统忽略
        pass


def _start_desktop_shortcut() -> None:
    """打包版最早启动阶段静默创建桌面快捷方式。"""
    if not getattr(sys, "frozen", False):
        return
    try:
        from src.core.shortcut import start_desktop_shortcut

        start_desktop_shortcut()
    except Exception:  # noqa: BLE001 - 快捷方式失败绝不能影响启动
        pass


def _run_doctor() -> int:
    """环境自检：不启动 GUI，打印解释器与依赖状态。"""
    import importlib

    print("=" * 56)
    print("FMzoz 环境自检")
    print("=" * 56)
    print(f"项目目录 : {PROJECT_ROOT}")
    print(f"Python   : {sys.version.split()[0]}")
    print(f"解释器   : {sys.executable}")
    using_venv = sys.prefix != sys.base_prefix
    print(f"虚拟环境 : {'是' if using_venv else '否  ← 请用 run.bat 启动'}")
    print(f"日志文件 : {LOG_FILE}")
    print("-" * 56)

    checks = (
        ("PySide6", "PySide6"),
        ("psutil", "psutil"),
        ("huggingface_hub", "huggingface_hub"),
        ("modelscope", "modelscope"),
        ("llama-cpp-python", "llama_cpp"),
        ("numpy", "numpy"),
        ("tqdm", "tqdm"),
    )
    ok = True
    for label, module_name in checks:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "已安装")
            print(f"{label:<16}: {version}")
            if module_name == "llama_cpp":
                try:
                    gpu_ok = bool(module.llama_supports_gpu_offload())
                except Exception:
                    gpu_ok = False
                print(f"{'GPU offload':<16}: {'可用' if gpu_ok else '不可用（CPU 模式）'}")
        except Exception as exc:  # noqa: BLE001 - 自检需要把所有异常都显示出来
            print(f"{label:<16}: 不可用 -> {exc}")
            ok = False

    if not using_venv:
        print("-" * 56)
        print("提示：当前不是虚拟环境。请双击 run.bat，")
        print("      或运行 .venv\\Scripts\\python.exe main.py --doctor")
        ok = False

    print("=" * 56)
    print("结论：", "环境正常，可以启动" if ok else "环境有问题，请按提示修复")
    return 0 if ok else 1


def _run_engine_smoke(model_path: str) -> int:
    """打包后自检本地推理链路：加载指定 GGUF 并生成一小段文本。

    主要用于排查 “源码能跑、打包后 DLL 找不到” 这类冻结环境问题；
    结果同时写到 ``%LOCALAPPDATA%\\fmzoz\\logs\\engine-smoke.json``。
    """
    import json

    from src.core.engine import LocalEngine
    from src.core.hardware import HardwareScanner

    payload: dict[str, object] = {"ok": False, "model": model_path}
    try:
        engine = LocalEngine(hardware=HardwareScanner().scan(), max_tokens=16)
        info = engine.load(model_path)
        text = engine.generate(
            "Hello",
            stream=False,
            messages=[{"role": "user", "content": "Say hello in one short sentence."}],
            max_tokens=16,
        )
        payload.update(
            {
                "ok": True,
                "plan": info.plan.describe(),
                "reason": info.plan.reason,
                "text": text,
            }
        )
        engine.unload()
    except Exception as exc:  # noqa: BLE001 - 自检必须把异常写进结果文件
        payload["error"] = f"{type(exc).__name__}: {exc}"
        try:
            traceback.print_exc()
        except Exception:
            pass

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "engine-smoke.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError:
        pass
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload.get("ok") else 1


def main() -> int:
    if "--doctor" in sys.argv[1:]:
        return _run_doctor()

    if "--engine-smoke" in sys.argv[1:]:
        try:
            index = sys.argv.index("--engine-smoke")
            model_path = sys.argv[index + 1]
        except (ValueError, IndexError):
            print("用法：FMzoz.exe --engine-smoke <模型.gguf>", file=sys.stderr)
            return 2
        return _run_engine_smoke(model_path)

    # 打包版最早阶段：静默创建桌面快捷方式，并让任务栏使用自己的图标。
    _start_desktop_shortcut()
    _set_windows_app_id()
    missing_runtime = _missing_vc_runtime()

    try:
        from PySide6.QtWidgets import QApplication
    except (ModuleNotFoundError, ImportError):
        if _relaunch_with_venv():
            print("[FMzoz] 当前 Python 缺少 PySide6，已自动切换到 .venv 重新启动…", file=sys.stderr)
            return 0
        _show_fatal(
            "PySide6 无法加载（未安装或缺少 Qt 运行库）。请双击项目根目录的 run.bat 启动，"
            "或激活虚拟环境后运行：.venv\\Scripts\\python.exe main.py"
        )
        return 1

    try:
        from src import __version__ as app_version
    except Exception:  # noqa: BLE001
        app_version = "2.0.0"

    app = QApplication(sys.argv)
    app.setApplicationName("FMzoz")
    app.setApplicationDisplayName(WINDOW_TITLE)
    app.setApplicationVersion(str(app_version))
    app.setOrganizationName("FMzoz")

    try:
        from PySide6.QtGui import QIcon

        icon_path = _resource_path("assets/icon.ico")
        if icon_path.is_file():
            app.setWindowIcon(QIcon(str(icon_path)))
    except Exception:  # noqa: BLE001 - 图标缺失不影响启动
        pass

    _install_excepthook()

    if missing_runtime:
        _log_line("缺少微软运行库：" + "、".join(missing_runtime))
        if not _ask_continue_without_runtime(missing_runtime):
            return 1

    try:
        from src.core.config import ConfigManager

        # 首次启动（或用户删掉 %LOCALAPPDATA%\fmzoz 后）主动落一份默认配置，
        # 让“干净环境”也有可预期的 configs\settings.json，而不是等用户改设置才创建。
        config = ConfigManager()
        if not config.config_path.is_file():
            config.save(config.defaults())
    except Exception:  # noqa: BLE001 - 配置初始化失败不应阻止 GUI 启动
        pass

    crash_test = "--crash-test" in sys.argv[1:]
    try:
        from src.ui.main_window import MainWindow

        window = MainWindow()
        window.setWindowIcon(app.windowIcon())
        window.show()
        _log_line(f"启动成功（{sys.executable}）")
        if crash_test:
            from PySide6.QtCore import QTimer

            def _trigger_test_crash() -> None:
                try:
                    raise RuntimeError("这是一次故意的测试异常：检查“中箭”弹窗")
                except RuntimeError:
                    sys.excepthook(*sys.exc_info())

            # 必须保留引用：local function 可能被 GC，QTimer 就不会再触发。
            window._crash_test_callback = _trigger_test_crash  # type: ignore[attr-defined]
            QTimer.singleShot(300, window._crash_test_callback)
        return app.exec()
    except Exception as exc:
        _show_fatal(f"启动失败：{exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
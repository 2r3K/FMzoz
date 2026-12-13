"""界面冒烟 + 集成测试（离线运行，不触发真实扫描/下载）。

覆盖：
1. 窗口结构、加载态；
2. 通过信号回填真实数据后的硬件面板与推荐卡片；
3. 存储告警横幅、路径待确认；
4. 下载前的路径确认弹窗（mock）；
5. ScanWorker 成功 / 失败降级（mock 依赖）。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.recommender import ModelRecommender  # noqa: E402
from src.core.storage import STORAGE_FALLBACK_MESSAGE, StorageDecision  # noqa: E402
from src.ui.main_window import (  # noqa: E402
    MIN_WINDOW_SIZE,
    WINDOW_SIZE,
    WINDOW_TITLE,
    MainWindow,
)
from src.ui.workers import ScanWorker, fallback_plan, unknown_hardware  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def _hardware(vram: float = 4.0, ram: float = 15.85, cuda: bool = True) -> HardwareInfo:
    return HardwareInfo(
        cpu_name="11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz",
        ram_total_gb=ram,
        ram_available_gb=round(ram * 0.4, 2),
        gpu_name="NVIDIA GeForce RTX 3050 Ti Laptop GPU" if cuda else "未知设备",
        vram_total_gb=vram,
        vram_available_gb=round(vram * 0.7, 2) if cuda else 0.0,
        has_cuda=cuda,
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        has_nvidia_gpu=cuda,
        gpu_vendor="NVIDIA" if cuda else "",
        gpu_source="nvidia-smi" if cuda else "none",
    )


def _decision(**overrides) -> StorageDecision:
    data = {
        "base_path": Path("D:/AI_Base/fmzoz_models"),
        "use_non_system_drive": True,
        "needs_confirmation": True,
        "needs_warning": False,
        "reason": "测试数据",
    }
    data.update(overrides)
    return StorageDecision(**data)


def _apply(window: MainWindow, hardware=None, decision=None):
    hardware = hardware or _hardware()
    decision = decision or _decision()
    plan = ModelRecommender().plan(hardware)
    window._on_hardware_ready(hardware)
    window._on_storage_ready(decision)
    window._on_plan_ready(plan)
    return plan, decision


def test_window_title_and_size(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    assert window.windowTitle() == WINDOW_TITLE
    width, height = window.width(), window.height()
    assert MIN_WINDOW_SIZE[0] <= width <= WINDOW_SIZE[0]
    assert MIN_WINDOW_SIZE[1] <= height <= WINDOW_SIZE[1]
    assert window.minimumWidth() == MIN_WINDOW_SIZE[0]
    assert window.minimumHeight() == MIN_WINDOW_SIZE[1]
    window.close()


def test_loading_state_before_scan(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    texts = " ".join(label.text() for label in window.hardware_panel.findChildren(QLabel))
    assert "正在扫描硬件" in texts
    assert window.cards == ()
    assert "扫描中" in window.count_label.text()
    assert "正在扫描" in window.status_label.text()
    window.close()


def test_real_plan_updates_panel_and_cards(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    plan, decision = _apply(window)

    assert len(window.cards) == len(plan.items) >= 2
    assert window.cards[0].recommendation.role == "recommended"
    assert window.cards[1].recommendation.role == "fallback"
    assert "Qwen2.5-7B" in window.cards[0].recommendation.model_name

    texts = " ".join(label.text() for label in window.hardware_panel.findChildren(QLabel))
    assert "i5-11400H" in texts
    assert "15.85 GB" in texts
    assert "RTX 3050 Ti" in texts
    assert "4.00 GB" in texts

    assert "Qwen2.5-7B-Instruct" in window.summary_label.text()
    assert "就绪" in window.status_label.text()
    assert str(decision.base_path) in window.path_label.text()
    assert "待确认" in window.path_label.text()
    window.close()


def test_warning_banner_when_storage_falls_back(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    decision = _decision(
        base_path=Path("C:/Users/tester/AppData/Local/fmzoz"),
        use_non_system_drive=False,
        needs_confirmation=False,
        needs_warning=True,
    )
    _apply(window, decision=decision)

    assert not window.warning_banner.isHidden()
    assert STORAGE_FALLBACK_MESSAGE in window.warning_banner.text()
    assert "极度" not in window.warning_banner.text()
    assert "已回退" in window.path_label.text()
    window.close()


def test_integrated_gpu_banner_is_visible(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    hardware = HardwareInfo(
        cpu_name="i5",
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        gpu_name="Intel UHD Graphics",
        vram_total_gb=0.0,
        vram_available_gb=0.0,
        has_cuda=False,
        gpu_vendor="Intel",
        is_integrated_or_virtual=True,
    )

    window._on_hardware_ready(hardware)

    assert window.integrated_banner.isHidden() is False
    assert "无独立显卡" in window.integrated_banner.text()
    assert "CPU 运行模式" in window.integrated_banner.text()
    window.close()


def test_reapplying_plan_does_not_duplicate_cards(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    plan, _ = _apply(window)
    window._on_plan_ready(plan)

    assert len(window.cards) == len(plan.items)
    window.close()


def test_failed_scan_degrades_to_cpu_fallback(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    hardware = unknown_hardware()
    decision = _decision(
        base_path=Path("C:/Users/tester/AppData/Local/fmzoz"),
        needs_confirmation=False,
        needs_warning=True,
    )
    plan = fallback_plan()

    window._on_hardware_ready(hardware)
    window._on_storage_ready(decision)
    window._on_plan_ready(plan)
    window._on_scan_failed("硬件扫描失败：测试异常")

    texts = " ".join(label.text() for label in window.hardware_panel.findChildren(QLabel))
    assert "未知设备" in texts
    assert "CPU" in window.cards[0].recommendation.notes or "CPU" in window.warning_banner.text().upper()
    assert not window.warning_banner.isHidden()
    assert "兜底" in window.warning_banner.text()
    assert len(window.cards) == 1
    window.close()


class _FakeScanner:
    def scan(self) -> HardwareInfo:
        return _hardware()


class _FakeStorage:
    def recommend(self) -> StorageDecision:
        return _decision()


class _BrokenScanner:
    def scan(self):
        raise RuntimeError("nvidia-smi 不可用")


def test_scan_worker_emits_all_results(app: QApplication) -> None:
    worker = ScanWorker(
        scanner=_FakeScanner(),
        storage=_FakeStorage(),
        recommender=ModelRecommender(),
    )
    captured: dict[str, object] = {}
    worker.hardware_ready.connect(lambda value: captured.__setitem__("hardware", value))
    worker.storage_ready.connect(lambda value: captured.__setitem__("storage", value))
    worker.plan_ready.connect(lambda value: captured.__setitem__("plan", value))
    worker.failed.connect(lambda message: captured.__setitem__("failed", message))

    worker.run()  # 直接调用 run，同一线程内同步发信号

    assert isinstance(captured["hardware"], HardwareInfo)
    assert isinstance(captured["storage"], StorageDecision)
    assert captured["plan"].primary.role == "recommended"
    assert "failed" not in captured


def test_scan_worker_degrades_on_error(app: QApplication) -> None:
    worker = ScanWorker(
        scanner=_BrokenScanner(),
        storage=_FakeStorage(),
        recommender=ModelRecommender(),
    )
    captured: dict[str, object] = {}
    worker.hardware_ready.connect(lambda value: captured.__setitem__("hardware", value))
    worker.plan_ready.connect(lambda value: captured.__setitem__("plan", value))
    worker.failed.connect(lambda message: captured.__setitem__("failed", message))

    worker.run()

    assert captured["hardware"].gpu_name == "未知设备"
    assert captured["plan"].primary.model_name
    assert "硬件扫描失败" in captured["failed"]


def test_stylesheet_contains_ui_rules(app: QApplication) -> None:
    window = MainWindow(auto_scan=False)
    style = window.styleSheet()
    assert "modelCard" in style
    assert "warningBanner" in style
    window.close()


def test_launcher_scripts_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    run_bat = (root / "run.bat").read_text(encoding="utf-8")
    assert "pythonw.exe" in run_bat
    assert "main.py" in run_bat
    debug_bat = (root / "debug.bat").read_text(encoding="utf-8")
    assert "python.exe" in debug_bat

    vbs = (root / "FMzoz.vbs").read_text(encoding="utf-16")
    assert "pythonw.exe" in vbs
    assert "main.py" in vbs
    assert "shell.Run" in vbs


def test_doctor_mode_reports_environment() -> None:
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, "main.py", "--doctor"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "环境自检" in result.stdout
    assert "PySide6" in result.stdout

def test_relaunch_is_noop_inside_venv() -> None:
    """在 .venv 里运行时，自动重启逻辑必须什么都不做。"""
    import main as fmzoz_main

    assert fmzoz_main._venv_executable() is not None
    assert fmzoz_main._relaunch_with_venv() is False

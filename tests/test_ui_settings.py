r"""设置页 UI 与配置联动测试（offscreen，不写真实用户配置）。"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.config import (  # noqa: E402
    AppConfig,
    ConfigManager,
    DOWNLOAD_SOURCE_HF_MIRROR,
    DOWNLOAD_SOURCE_HF_OFFICIAL,
    DOWNLOAD_SOURCE_MODELSCOPE,
)
from src.core.downloader import (  # noqa: E402
    MIRROR_ENDPOINT,
    OFFICIAL_ENDPOINT,
    ModelScopeDownloader,
)
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.recommender import ModelRecommender  # noqa: E402
from src.core.storage import StorageDecision  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402
from src.ui.widgets.settings_panel import (  # noqa: E402
    APP_VERSION,
    DISCLAIMER,
    LICENSE_NAME,
    SIGNATURE_NOTICE,
    SettingsPanel,
)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


def _settings(tmp_path: Path) -> SettingsPanel:
    return SettingsPanel(ConfigManager(tmp_path / "settings.json"))


def test_settings_defaults_and_disclaimer(
    app: QApplication, tmp_path: Path
) -> None:
    panel = _settings(tmp_path)
    panel.set_effective_path(Path("D:/AI_Base/fmzoz_models"))

    assert panel.source_combo.currentData() == DOWNLOAD_SOURCE_HF_MIRROR
    assert "自动检测" in panel.path_label.text()
    assert APP_VERSION == "V1.0.1"
    assert APP_VERSION in panel.about_label.text()
    assert LICENSE_NAME in panel.about_label.text()
    labels = " ".join(
        label.text() for label in panel.findChildren(type(panel.about_label))
    )
    assert DISCLAIMER in labels
    assert SIGNATURE_NOTICE in labels
    panel.close()


def test_settings_save_preserves_manual_scan_dirs(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(AppConfig(manual_scan_dirs=[r"D:\ImportedModels"]))
    panel = SettingsPanel(manager)

    panel.save()

    assert manager.load().manual_scan_dirs == [r"D:\ImportedModels"]
    panel.close()


def test_save_download_source(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    panel = SettingsPanel(manager)
    saved: list[AppConfig] = []
    panel.settings_saved.connect(saved.append)

    panel.source_combo.setCurrentIndex(
        panel.source_combo.findData(DOWNLOAD_SOURCE_HF_OFFICIAL)
    )
    assert "未保存" in panel.status_label.text()
    panel.save()

    loaded = manager.load()
    assert loaded.download_source == DOWNLOAD_SOURCE_HF_OFFICIAL
    assert loaded.use_mirror is False
    assert saved and saved[0].download_source == DOWNLOAD_SOURCE_HF_OFFICIAL
    assert "已保存" in panel.status_label.text()
    panel.close()


def test_save_model_path_and_auto_reset(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    panel = SettingsPanel(manager)
    target = tmp_path / "custom models"
    panel.set_model_path(str(target))

    assert str(target) in panel.path_label.text()
    panel.save()
    assert manager.load().model_save_path == str(target)
    assert "模型库已刷新" in panel.status_label.text()

    panel._use_auto_path()
    panel.save()
    assert manager.load().model_save_path == ""
    panel.close()


def test_settings_nav_switches_page(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    model_dir = tmp_path / "models"
    manager.save(AppConfig(model_save_path=str(model_dir)))
    window = MainWindow(auto_scan=False, config_manager=manager)

    window.nav_settings.click()

    assert window._content_stack.currentWidget() is window.settings_panel
    assert window.nav_settings.isChecked()
    assert window.nav_recommend.isChecked() is False
    assert str(model_dir) in window.settings_panel.path_label.text()
    assert "设置" in window.status_label.text()
    window.close()


def test_saving_source_updates_downloader_environment(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    model_dir = tmp_path / "models"
    manager.save(AppConfig(model_save_path=str(model_dir)))
    window = MainWindow(auto_scan=False, config_manager=manager)

    panel = window.settings_panel
    panel.source_combo.setCurrentIndex(
        panel.source_combo.findData(DOWNLOAD_SOURCE_HF_OFFICIAL)
    )
    panel.save()

    assert window._downloader.endpoint == OFFICIAL_ENDPOINT
    assert window._downloader.source == DOWNLOAD_SOURCE_HF_OFFICIAL
    assert os.environ["HF_ENDPOINT"] == OFFICIAL_ENDPOINT
    assert manager.load().download_source == DOWNLOAD_SOURCE_HF_OFFICIAL
    assert window.status_label.text() == "设置已保存"

    panel.source_combo.setCurrentIndex(
        panel.source_combo.findData(DOWNLOAD_SOURCE_HF_MIRROR)
    )
    panel.save()
    assert window._downloader.endpoint == MIRROR_ENDPOINT
    assert window._downloader.source == DOWNLOAD_SOURCE_HF_MIRROR
    assert os.environ["HF_ENDPOINT"] == MIRROR_ENDPOINT
    window.close()


def test_modelscope_source_rebuilds_adapter(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(
        AppConfig(
            model_save_path=str(tmp_path / "models"),
            download_source=DOWNLOAD_SOURCE_MODELSCOPE,
            use_mirror=False,
        )
    )
    window = MainWindow(auto_scan=False, config_manager=manager)

    assert isinstance(window._downloader, ModelScopeDownloader)
    assert window._downloader.source == DOWNLOAD_SOURCE_MODELSCOPE
    assert (
        window.settings_panel.source_combo.findData(
            DOWNLOAD_SOURCE_MODELSCOPE
        )
        >= 0
    )
    window.close()


def test_saving_path_reloads_storage_and_library(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(AppConfig(model_save_path=str(tmp_path / "old")))
    window = MainWindow(auto_scan=False, config_manager=manager)
    new_dir = tmp_path / "new models"

    window.settings_panel.set_model_path(str(new_dir))
    window.settings_panel.save()

    assert manager.load().model_save_path == str(new_dir)
    assert window._storage is not None
    assert window._storage.base_path == new_dir.resolve()
    assert window.library_panel.path_label.text().endswith(
        str(new_dir.resolve())
    )
    assert window._downloader.default_save_dir(
        "Qwen/Qwen2.5-7B-Instruct-GGUF",
        "Q4_K_M",
        "Qwen2.5-7B-Instruct",
    ) == new_dir.resolve() / "Qwen2.5-7B-Instruct-Q4_K_M"
    window.close()


def test_modelscope_button_passes_modelscope_repo(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(
        AppConfig(
            model_save_path=str(tmp_path / "models"),
            download_source=DOWNLOAD_SOURCE_MODELSCOPE,
            use_mirror=False,
        )
    )
    window = MainWindow(auto_scan=False, config_manager=manager)
    hardware = HardwareInfo(
        cpu_name="CPU",
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        gpu_name="GPU",
        vram_total_gb=4.0,
        vram_available_gb=3.0,
        has_cuda=True,
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        has_nvidia_gpu=True,
        gpu_vendor="NVIDIA",
        gpu_source="test",
    )
    plan = ModelRecommender().plan(hardware)
    window._on_hardware_ready(hardware)
    window._on_storage_ready(
        StorageDecision(
            base_path=tmp_path / "models",
            use_non_system_drive=True,
            needs_confirmation=False,
            needs_warning=False,
            reason="测试",
            recommended_drive="D:",
        )
    )
    window._on_plan_ready(plan)

    class _DoneHandle:
        done = True

        def cancel(self) -> None:
            pass

    calls: list[dict] = []

    def fake_download_async(repo_id, quant_type, **kwargs):
        calls.append({"repo_id": repo_id, "quant_type": quant_type, **kwargs})
        return _DoneHandle()

    window._downloader.download_async = fake_download_async  # type: ignore[method-assign]
    window.cards[0].download_button.click()

    assert calls
    assert calls[0]["modelscope_repo_id"] == plan.items[0].modelscope_repo_id
    assert calls[0]["modelscope_repo_id"].startswith("qwen/")
    window.close()


def test_first_run_tip_shows_only_once(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    manager.save(AppConfig())

    window = MainWindow(auto_scan=False, config_manager=manager)
    app.processEvents()
    assert window.welcome_banner.isHidden() is False
    assert manager.load().first_run_tip_shown is True

    window.welcome_close_button.click()
    app.processEvents()
    assert window.welcome_banner.isHidden() is True
    window.close()

    second = MainWindow(auto_scan=False, config_manager=manager)
    app.processEvents()
    assert second.welcome_banner.isHidden() is True
    second.close()

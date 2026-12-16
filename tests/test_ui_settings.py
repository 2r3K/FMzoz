r"""设置页 UI 与配置联动测试（offscreen，不写真实用户配置）。"""

from __future__ import annotations

import os
import json
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.cloud_providers import (  # noqa: E402
    all_providers,
    get_provider,
)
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
    LAB_EMERGENCY_BRAKE_HINT,
    LAB_FORCE_REAL_HINT,
    LICENSE_NAME,
    SIGNATURE_NOTICE,
    SettingsPanel,
)
from src.ui.widgets.lab_panel import (  # noqa: E402
    LAB_DEMO_BANNER,
    LAB_FORCE_REAL_BANNER,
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
    assert APP_VERSION == "V2.3.2"
    assert "FMzoz - 本地AI模型部署工具" in panel.about_label.text()
    assert APP_VERSION in panel.about_label.text()
    assert LICENSE_NAME in panel.about_label.text()
    labels = " ".join(
        label.text() for label in panel.findChildren(type(panel.about_label))
    )
    assert DISCLAIMER in labels
    assert SIGNATURE_NOTICE in labels
    panel.close()


def test_lab_force_real_toggle_saves_and_takes_effect_immediately(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    window = MainWindow(auto_scan=False, config_manager=manager)
    checkbox = window.settings_panel.lab_force_real_checkbox
    label_hints = " ".join(
        label.text()
        for label in window.settings_panel.findChildren(
            type(window.settings_panel.about_label)
        )
    )

    assert checkbox.isChecked() is False
    assert LAB_FORCE_REAL_HINT in label_hints
    assert window.lab_panel.force_real_enabled is False

    checkbox.setChecked(True)
    window.settings_panel.save()

    assert manager.load().lab_force_real is True
    assert window.lab_panel.force_real_enabled is True
    assert window.lab_panel.capability_label.text() == (
        LAB_FORCE_REAL_BANNER
    )
    assert "FORCED REAL" in window.lab_panel.mode_badge.text()
    restored_on = SettingsPanel(manager)
    assert restored_on.lab_force_real_checkbox.isChecked() is True
    restored_on.close()

    checkbox.setChecked(False)
    window.settings_panel.save()

    assert manager.load().lab_force_real is False
    assert window.lab_panel.force_real_enabled is False
    assert window.lab_panel.capability_label.text() == LAB_DEMO_BANNER

    restored = SettingsPanel(manager)
    assert restored.lab_force_real_checkbox.isChecked() is False
    restored.close()
    window.close()


def test_lab_emergency_brake_toggle_saves_and_takes_effect_immediately(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    window = MainWindow(auto_scan=False, config_manager=manager)
    checkbox = window.settings_panel.lab_emergency_brake_checkbox
    label_hints = " ".join(
        label.text()
        for label in window.settings_panel.findChildren(
            type(window.settings_panel.about_label)
        )
    )

    assert checkbox.isChecked() is True
    assert LAB_EMERGENCY_BRAKE_HINT in label_hints
    assert window.lab_panel.emergency_brake_enabled is True
    assert window.lab_panel._engine.emergency_brake_enabled is True

    checkbox.setChecked(False)
    window.settings_panel.save()

    assert manager.load().lab_emergency_brake is False
    assert window.lab_panel.emergency_brake_enabled is False
    assert window.lab_panel._engine.emergency_brake_enabled is False

    restored_off = SettingsPanel(manager)
    assert restored_off.lab_emergency_brake_checkbox.isChecked() is False
    restored_off.close()

    checkbox.setChecked(True)
    window.settings_panel.save()

    assert manager.load().lab_emergency_brake is True
    assert window.lab_panel.emergency_brake_enabled is True
    assert window.lab_panel._engine.emergency_brake_enabled is True

    restored_on = SettingsPanel(manager)
    assert restored_on.lab_emergency_brake_checkbox.isChecked() is True
    restored_on.close()
    window.close()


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


def test_cloud_settings_save_and_key_is_obfuscated(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    panel = SettingsPanel(manager)
    models: list[list[str]] = []
    panel.cloud_models_ready.connect(lambda items: models.append(list(items)))

    panel.cloud_provider_combo.setCurrentIndex(
        panel.cloud_provider_combo.findData("custom_1")
    )
    panel.cloud_base_edit.setText("https://api.example.com/v1")
    panel.cloud_key_edit.setText("sk-secret")
    panel._on_cloud_models_ready(["model-a", "model-b"])
    panel.cloud_model_combo.setCurrentIndex(1)
    panel.save()

    loaded = manager.load()
    assert loaded.cloud_api_base == "https://api.example.com/v1"
    assert loaded.cloud_api_key == "sk-secret"
    assert loaded.cloud_selected_model == "model-b"
    assert models == [["model-a", "model-b"]]
    raw = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert raw["cloud_api_key"].startswith("b64:")
    assert "sk-secret" not in raw["cloud_api_key"]
    panel.close()


def test_cloud_key_visibility_toggle(
    app: QApplication, tmp_path: Path
) -> None:
    panel = _settings(tmp_path)
    from PySide6.QtWidgets import QLineEdit

    assert panel.cloud_key_edit.echoMode() == QLineEdit.EchoMode.Password
    panel.toggle_key_button.click()
    assert panel.cloud_key_edit.echoMode() == QLineEdit.EchoMode.Normal
    assert panel.toggle_key_button.text() == "隐藏"
    panel.toggle_key_button.click()
    assert panel.cloud_key_edit.echoMode() == QLineEdit.EchoMode.Password
    panel.close()


def test_cloud_provider_switch_fills_and_locks_preset_url(
    app: QApplication, tmp_path: Path
) -> None:
    panel = _settings(tmp_path)

    assert panel.cloud_provider_combo.count() == 12
    assert panel.cloud_provider_combo.currentData() == "deepseek"
    assert panel.cloud_base_edit.text() == (
        "https://api.deepseek.com/v1"
    )
    assert panel.cloud_base_edit.isReadOnly() is True
    assert bool(panel.cloud_base_edit.property("locked")) is True

    zhipu_index = panel.cloud_provider_combo.findData("zhipu")
    panel.cloud_provider_combo.setCurrentIndex(zhipu_index)
    assert panel.cloud_base_edit.text() == (
        "https://open.bigmodel.cn/api/paas/v4"
    )
    assert panel.cloud_base_edit.isReadOnly() is True
    assert "获取 API Key" in panel.provider_hint_label.text()
    assert "open.bigmodel.cn" in panel.provider_hint_label.text()

    for provider in all_providers():
        index = panel.cloud_provider_combo.findData(provider.key)
        assert index >= 0
        panel.cloud_provider_combo.setCurrentIndex(index)
        if provider.is_custom:
            assert panel.cloud_base_edit.isReadOnly() is False
            continue
        assert panel.cloud_base_edit.text() == provider.base_url
        assert panel.cloud_base_edit.isReadOnly() is True
    panel.close()


def test_custom_provider_slots_unlock_save_and_restore(
    app: QApplication, tmp_path: Path
) -> None:
    manager = ConfigManager(tmp_path / "settings.json")
    panel = SettingsPanel(manager)

    panel.cloud_provider_combo.setCurrentIndex(
        panel.cloud_provider_combo.findData("custom_1")
    )
    assert panel.cloud_base_edit.text() == ""
    assert panel.cloud_base_edit.isReadOnly() is False
    assert bool(panel.cloud_base_edit.property("locked")) is False
    assert "获取 API Key" in panel.provider_hint_label.text()

    panel.cloud_base_edit.setText("https://custom.example.com/v1/")
    panel.save()

    loaded = manager.load()
    assert loaded.cloud_provider == "custom_1"
    assert loaded.cloud_api_base == "https://custom.example.com/v1"
    assert loaded.cloud_custom_bases["custom_1"] == (
        "https://custom.example.com/v1"
    )
    raw = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert raw["provider"] == "custom_1"

    panel.close()
    restored = SettingsPanel(manager)
    assert restored.cloud_provider_combo.currentData() == "custom_1"
    assert restored.cloud_base_edit.text() == (
        "https://custom.example.com/v1"
    )
    assert restored.cloud_base_edit.isReadOnly() is False

    restored.cloud_provider_combo.setCurrentIndex(
        restored.cloud_provider_combo.findData("custom_2")
    )
    assert restored.cloud_base_edit.text() == ""
    restored.cloud_base_edit.setText("https://second.example.com/v1")
    restored.cloud_provider_combo.setCurrentIndex(
        restored.cloud_provider_combo.findData("custom_1")
    )
    assert restored.cloud_base_edit.text() == (
        "https://custom.example.com/v1"
    )

    restored.cloud_provider_combo.setCurrentIndex(
        restored.cloud_provider_combo.findData("custom_2")
    )
    restored.save()
    reloaded = manager.load()
    assert reloaded.cloud_provider == "custom_2"
    assert reloaded.cloud_custom_bases == {
        "custom_1": "https://custom.example.com/v1",
        "custom_2": "https://second.example.com/v1",
    }
    restored.close()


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

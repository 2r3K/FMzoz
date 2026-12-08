r"""设置持久化测试（临时目录，不写真实用户配置）。"""

from __future__ import annotations

import json
from pathlib import Path

from src.core.config import (
    AppConfig,
    ConfigManager,
    DOWNLOAD_SOURCE_MIRROR,
    DOWNLOAD_SOURCE_OFFICIAL,
)


def test_missing_file_returns_defaults(tmp_path: Path) -> None:
    manager = ConfigManager(tmp_path / "configs" / "settings.json")
    config = manager.load()

    assert config.model_save_path == ""
    assert config.use_mirror is True
    assert config.download_source == DOWNLOAD_SOURCE_MIRROR
    assert config.first_run_tip_shown is False
    assert manager.config_path.name == "settings.json"


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "configs" / "settings.json"
    manager = ConfigManager(path)
    config = AppConfig(
        model_save_path=r"D:\My Models",
        use_mirror=False,
        download_source=DOWNLOAD_SOURCE_OFFICIAL,
    )

    saved = manager.save(config)
    loaded = manager.load()

    assert saved == path
    assert loaded == config
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["model_save_path"] == r"D:\My Models"
    assert raw["use_mirror"] is False
    assert raw["download_source"] == DOWNLOAD_SOURCE_OFFICIAL
    assert raw["first_run_tip_shown"] is False


def test_corrupt_json_resets_and_backs_up(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{ this is not json", encoding="utf-8")
    manager = ConfigManager(path)

    config = manager.load()

    assert config == AppConfig()
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8"))["use_mirror"] is True
    backups = list(tmp_path.glob("settings.json.corrupt-*"))
    assert len(backups) == 1


def test_non_object_json_resets(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text('["not", "a", "dict"]', encoding="utf-8")
    manager = ConfigManager(path)

    assert manager.load() == AppConfig()
    assert (
        json.loads(path.read_text(encoding="utf-8"))["download_source"]
        == DOWNLOAD_SOURCE_MIRROR
    )


def test_bad_values_are_normalized(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "model_save_path": 123,
                "use_mirror": "yes",
                "download_source": "magic",
            }
        ),
        encoding="utf-8",
    )

    config = ConfigManager(path).load()

    assert config.model_save_path == ""
    assert config.use_mirror is True
    assert config.download_source == DOWNLOAD_SOURCE_MIRROR


def test_download_source_is_source_of_truth(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "use_mirror": True,
                "download_source": DOWNLOAD_SOURCE_OFFICIAL,
            }
        ),
        encoding="utf-8",
    )

    config = ConfigManager(path).load()

    assert config.download_source == DOWNLOAD_SOURCE_OFFICIAL
    assert config.use_mirror is False


def test_save_defaults_creates_parent_dir(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "deeper" / "settings.json"
    manager = ConfigManager(path)

    manager.save(AppConfig())

    assert path.is_file()


def test_bom_json_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes(
        "\ufeff".encode("utf-8")
        + json.dumps({"download_source": "modelscope"}).encode("utf-8")
    )

    config = ConfigManager(path).load()

    assert config.download_source == "modelscope"


def test_source_aliases_are_normalized(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"download_source": "hf"}), encoding="utf-8")
    assert ConfigManager(path).load().download_source == DOWNLOAD_SOURCE_OFFICIAL

    path.write_text(
        json.dumps({"download_source": "hf-mirror"}), encoding="utf-8"
    )
    assert ConfigManager(path).load().download_source == DOWNLOAD_SOURCE_MIRROR

    path.write_text(
        json.dumps({"download_source": "ModelScope"}), encoding="utf-8"
    )
    assert ConfigManager(path).load().download_source == "modelscope"


def test_manual_scan_dirs_are_persisted_and_deduplicated(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    config = AppConfig(
        manual_scan_dirs=[
            r"D:\Models\One",
            r"D:\Models\One",
            r"E:\Models\Two",
        ]
    )

    manager.save(config)
    loaded = manager.load()

    assert loaded.manual_scan_dirs == [r"D:\Models\One", r"E:\Models\Two"]
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["manual_scan_dirs"] == [r"D:\Models\One", r"E:\Models\Two"]


def test_invalid_manual_scan_dirs_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"manual_scan_dirs": [123, "", "  ", r"D:\Good"]}),
        encoding="utf-8",
    )

    assert ConfigManager(path).load().manual_scan_dirs == [r"D:\Good"]

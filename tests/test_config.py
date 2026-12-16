r"""设置持久化测试（临时目录，不写真实用户配置）。"""

from __future__ import annotations

import json
from pathlib import Path

from src.core.cloud_providers import (
    CUSTOM_SLOT_KEYS,
    PRESET_PROVIDERS,
    all_providers,
    get_provider,
)
from src.core.config import (
    AppConfig,
    ConfigManager,
    DOWNLOAD_SOURCE_MIRROR,
    DOWNLOAD_SOURCE_OFFICIAL,
)


def test_cloud_config_is_obfuscated_and_roundtrips(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    config = AppConfig(
        cloud_api_base="https://api.deepseek.com/v1/",
        cloud_api_key="sk-secret",
        cloud_selected_model="deepseek-chat",
    )

    manager.save(config)
    loaded = manager.load()

    assert loaded.cloud_api_base == "https://api.deepseek.com/v1"
    assert loaded.cloud_api_key == "sk-secret"
    assert loaded.cloud_selected_model == "deepseek-chat"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["cloud_api_key"].startswith("b64:")
    assert "sk-secret" not in path.read_text(encoding="utf-8")


def test_invalid_cloud_base_falls_back(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"cloud_api_base": "ftp://not-http", "cloud_api_key": None}),
        encoding="utf-8",
    )

    config = ConfigManager(path).load()

    assert config.cloud_api_base.startswith("https://")
    assert config.cloud_api_key == ""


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


def test_knowledge_dirs_are_persisted_deduped_and_capped(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    dirs = [str(tmp_path / f"kb{index}") for index in range(12)]
    config = AppConfig(knowledge_dirs=[dirs[0], dirs[0], *dirs[1:]])

    manager.save(config)
    loaded = manager.load()

    assert len(loaded.knowledge_dirs) == 10
    assert loaded.knowledge_dirs[0] == dirs[0]
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert len(raw["knowledge_dirs"]) == 10


def test_persona_roundtrip_and_invalid_fallback(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    config = AppConfig(
        persona_key="custom",
        custom_persona_prompt="你是一个童话作家。",
    )

    manager.save(config)
    loaded = manager.load()
    assert loaded.persona_key == "custom"
    assert loaded.custom_persona_prompt == "你是一个童话作家。"

    path.write_text(json.dumps({"persona_key": "unknown"}), encoding="utf-8")
    normalized = manager.load()
    assert normalized.persona_key == "default"

    path.write_text(
        json.dumps({"persona_key": "custom", "custom_persona_prompt": ""}),
        encoding="utf-8",
    )
    assert manager.load().persona_key == "default"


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


def test_quantizer_input_dir_is_persisted(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    manager.save(AppConfig(quantizer_input_dir=r"D:\Models\Qwen2.5-7B"))

    loaded = manager.load()

    assert loaded.quantizer_input_dir == r"D:\Models\Qwen2.5-7B"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["quantizer_input_dir"] == r"D:\Models\Qwen2.5-7B"


def test_invalid_quantizer_input_dir_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"quantizer_input_dir": 123}), encoding="utf-8"
    )

    assert ConfigManager(path).load().quantizer_input_dir == ""


def test_lab_force_real_defaults_false_and_roundtrips(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    assert manager.load().lab_force_real is False

    manager.save(AppConfig(lab_force_real=True))

    assert manager.load().lab_force_real is True
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["lab_force_real"] is True


def test_invalid_lab_force_real_falls_back_to_false(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"lab_force_real": "yes"}), encoding="utf-8"
    )

    assert ConfigManager(path).load().lab_force_real is False


def test_lab_emergency_brake_defaults_true_and_roundtrips(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    assert manager.load().lab_emergency_brake is True

    manager.save(AppConfig(lab_emergency_brake=False))

    assert manager.load().lab_emergency_brake is False
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["lab_emergency_brake"] is False


def test_invalid_lab_emergency_brake_falls_back_to_true(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"lab_emergency_brake": "off"}), encoding="utf-8"
    )

    assert ConfigManager(path).load().lab_emergency_brake is True


def test_cloud_provider_presets_have_expected_urls() -> None:
    expected = {
        "deepseek": "https://api.deepseek.com/v1",
        "zhipu": "https://open.bigmodel.cn/api/paas/v4",
        "moonshot": "https://api.moonshot.cn/v1",
        "minimax": "https://api.minimax.chat/v1",
        "dashscope": (
            "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        "volcengine": "https://ark.cn-beijing.volces.com/api/v3",
        "qianfan": "https://qianfan.baidubce.com/v2",
    }
    assert {provider.key: provider.base_url for provider in PRESET_PROVIDERS} == expected
    assert len(all_providers()) == 12
    assert CUSTOM_SLOT_KEYS == tuple(f"custom_{i}" for i in range(1, 6))
    assert get_provider("custom_5") is not None
    assert get_provider("unknown") is None


def test_provider_and_custom_slots_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    config = AppConfig(
        cloud_provider="custom_2",
        cloud_api_base="https://two.example.com/v1/",
        cloud_custom_bases={
            "custom_1": "https://one.example.com/v1/",
            "custom_2": "https://two.example.com/v1/",
        },
    )

    manager.save(config)
    loaded = manager.load()
    raw = json.loads(path.read_text(encoding="utf-8"))

    assert loaded.cloud_provider == "custom_2"
    assert loaded.cloud_api_base == "https://two.example.com/v1"
    assert loaded.cloud_custom_bases == {
        "custom_1": "https://one.example.com/v1",
        "custom_2": "https://two.example.com/v1",
    }
    assert raw["provider"] == "custom_2"
    assert "cloud_provider" not in raw
    assert raw["cloud_custom_bases"]["custom_1"] == (
        "https://one.example.com/v1"
    )


def test_legacy_custom_base_migrates_to_custom_slot(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"cloud_api_base": "https://legacy.example.com/v1"}),
        encoding="utf-8",
    )

    loaded = ConfigManager(path).load()

    assert loaded.cloud_provider == "custom_1"
    assert loaded.cloud_api_base == "https://legacy.example.com/v1"
    assert loaded.cloud_custom_bases["custom_1"] == (
        "https://legacy.example.com/v1"
    )


def test_known_base_infers_preset_provider(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {"cloud_api_base": "https://open.bigmodel.cn/api/paas/v4/"}
        ),
        encoding="utf-8",
    )

    loaded = ConfigManager(path).load()

    assert loaded.cloud_provider == "zhipu"
    assert loaded.cloud_api_base == "https://open.bigmodel.cn/api/paas/v4"


def test_preset_provider_ignores_mismatched_base(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps(
            {
                "provider": "dashscope",
                "cloud_api_base": "https://wrong.example.com/v1",
            }
        ),
        encoding="utf-8",
    )

    loaded = ConfigManager(path).load()

    assert loaded.cloud_provider == "dashscope"
    assert loaded.cloud_api_base == (
        "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )


def test_empty_custom_base_does_not_fall_back_to_deepseek(
    tmp_path: Path,
) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)

    manager.save(
        AppConfig(
            cloud_provider="custom_3",
            cloud_api_base="",
            cloud_custom_bases={},
        )
    )
    loaded = manager.load()

    assert loaded.cloud_provider == "custom_3"
    assert loaded.cloud_api_base == ""

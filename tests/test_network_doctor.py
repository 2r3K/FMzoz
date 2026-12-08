"""网络自检脚本测试：不访问真实网络。"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.network_doctor import (
    EndpointProbe,
    apply_fix,
    choose_download_source,
    inspect_proxies,
    main,
)
from src.core.config import (
    DOWNLOAD_SOURCE_HF_MIRROR,
    DOWNLOAD_SOURCE_HF_OFFICIAL,
    DOWNLOAD_SOURCE_MODELSCOPE,
    AppConfig,
    ConfigManager,
)


def test_choose_download_source_prefers_working_endpoint() -> None:
    assert (
        choose_download_source(True, False, DOWNLOAD_SOURCE_HF_OFFICIAL)
        == DOWNLOAD_SOURCE_HF_MIRROR
    )
    assert (
        choose_download_source(True, True, DOWNLOAD_SOURCE_HF_MIRROR)
        == DOWNLOAD_SOURCE_HF_MIRROR
    )
    assert (
        choose_download_source(False, True, DOWNLOAD_SOURCE_HF_OFFICIAL)
        == DOWNLOAD_SOURCE_HF_OFFICIAL
    )
    assert choose_download_source(False, False) is None


def test_modelscope_source_stays_when_mirror_works() -> None:
    assert (
        choose_download_source(True, True, DOWNLOAD_SOURCE_MODELSCOPE)
        == DOWNLOAD_SOURCE_MODELSCOPE
    )


def test_inspect_proxies_flags_closed_local_port() -> None:
    proxies = inspect_proxies(
        {"HTTPS_PROXY": "http://127.0.0.1:7890"},
        port_checker=lambda host, port: False,
    )

    assert len(proxies) == 1
    assert proxies[0].env_key == "HTTPS_PROXY"
    assert proxies[0].local is True
    assert proxies[0].issue is True


def test_main_json_reports_recommendation(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    def fake_probe(key, label, url, timeout):
        return EndpointProbe(
            key=key,
            label=label,
            url=url,
            ok=key != "hf-official",
            status=200 if key != "hf-official" else 0,
            latency_ms=10,
        )

    monkeypatch.setattr(
        "scripts.network_doctor.probe_endpoint", fake_probe
    )
    code = main(
        ["--json", "--config", str(tmp_path / "settings.json")]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["recommended_source"] == DOWNLOAD_SOURCE_HF_MIRROR
    assert payload["config_path"].endswith("settings.json")
    assert len(payload["probes"]) == 3


def test_apply_fix_preserves_other_settings(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    manager = ConfigManager(path)
    manager.save(
        AppConfig(
            model_save_path="D:/Models",
            download_source=DOWNLOAD_SOURCE_MODELSCOPE,
            manual_scan_dirs=["D:/Imported"],
        )
    )

    old, new, written = apply_fix(
        DOWNLOAD_SOURCE_HF_MIRROR, config_path=path
    )
    loaded = manager.load()

    assert old == DOWNLOAD_SOURCE_MODELSCOPE
    assert new == DOWNLOAD_SOURCE_HF_MIRROR
    assert written == path
    assert loaded.download_source == DOWNLOAD_SOURCE_HF_MIRROR
    assert loaded.model_save_path == "D:/Models"
    assert loaded.manual_scan_dirs == ["D:/Imported"]

r"""下载器测试（全部 mock，不消耗流量）。

验证：
1. 只挑选目标量化的单个 GGUF 文件，不碰 safetensors / 其它量化；
2. 保存路径拼接正确，且下载前创建目录（对接 StorageManager.ensure_dirs）；
3. 进度回调被触发（百分比、字节数、速度）；
4. 许可证未确认时抛 LicenseAgreementRequired；
5. 镜像端点默认值与切换；
6. 异步下载与取消。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.core.downloader as dl_mod
from src.core.config import AppConfig, ConfigManager
from src.core.downloader import (
    DownloadCancelled,
    DownloadProgress,
    DownloaderFactory,
    HFDownloader,
    LicenseAgreementRequired,
    LOCAL_COMPLETE,
    LOCAL_NONE,
    LOCAL_PARTIAL,
    MIRROR_ENDPOINT,
    ModelDownloader,
    ModelFileNotFoundError,
    ModelScopeDownloader,
    OFFICIAL_ENDPOINT,
)

REPO = "Qwen/Qwen2.5-7B-Instruct-GGUF"
Q4_FILE = "qwen2.5-7b-instruct-q4_k_m.gguf"

GGUF_FILES = [
    "README.md",
    "qwen2.5-7b-instruct-q4_k_m.gguf",
    "qwen2.5-7b-instruct-q5_k_m.gguf",
    "qwen2.5-7b-instruct-q8_0.gguf",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
]
SIZES = {
    "qwen2.5-7b-instruct-q4_k_m.gguf": 400,
    "qwen2.5-7b-instruct-q5_k_m.gguf": 600,
}


class _FakeApi:
    def __init__(self, files: list[str], sizes: dict[str, int]) -> None:
        self.files = files
        self.sizes = sizes
        self.list_calls: list[str] = []
        self.info_calls: list[str] = []

    def list_repo_files(self, repo_id: str, repo_type: str = "model") -> list[str]:
        self.list_calls.append(repo_id)
        return list(self.files)

    def model_info(self, repo_id: str, files_metadata: bool = False):
        self.info_calls.append(repo_id)
        siblings = [
            SimpleNamespace(rfilename=name, size=self.sizes.get(name))
            for name in self.files
        ]
        return SimpleNamespace(siblings=siblings)


class _FakeStorage:
    def __init__(self, base: Path) -> None:
        self.base = Path(base)
        self.calls: list[Path] = []

    def recommend(self):
        return SimpleNamespace(base_path=self.base)

    def ensure_dirs(self, path):
        self.calls.append(Path(path))
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        for sub in ("models", "logs", "configs"):
            (target / sub).mkdir(exist_ok=True)
        return [target]


def _fake_http_get_factory(sizes: dict[str, int], calls: list[dict]):
    """模拟 hub 的 http_get：写入流并汇报进度，支持 resume_size。"""

    def fake_http_get(
        url: str,
        temp_file,
        *,
        resume_size: int = 0,
        headers=None,
        expected_size=None,
        displayed_filename=None,
        tqdm_class=None,
        **kwargs,
    ) -> None:
        filename = displayed_filename or url.rsplit("/", 1)[-1]
        calls.append(
            {
                "url": url,
                "filename": filename,
                "resume_size": resume_size,
                "expected_size": expected_size,
                "headers": headers,
                "file": temp_file,
            }
        )
        total = expected_size or sizes.get(filename, 400)
        bar = tqdm_class(total=total, initial=resume_size) if tqdm_class else None
        written = resume_size
        while written < total:
            step = max(1, total // 4)
            size = min(step, total - written)
            temp_file.write(b"x" * size)
            written += size
            if bar is not None:
                bar.update(size)
        if bar is not None:
            bar.close()

    return fake_http_get


def _make_downloader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    files: list[str] | None = None,
    sizes: dict[str, int] | None = None,
    **kwargs,
):
    files = list(GGUF_FILES if files is None else files)
    sizes = dict(SIZES if sizes is None else sizes)
    api = _FakeApi(files, sizes)
    calls: list[dict] = []

    downloader = ModelDownloader(
        base_dir=tmp_path,
        storage=None,
        config=ConfigManager(tmp_path / "settings.json"),
        **kwargs,
    )
    monkeypatch.setattr(dl_mod, "HfApi", lambda **api_kwargs: api)
    monkeypatch.setattr(dl_mod, "http_get", _fake_http_get_factory(sizes, calls))
    return downloader, api, calls


def test_downloads_only_selected_quant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, api, calls = _make_downloader(monkeypatch, tmp_path)
    save_dir = tmp_path / "model_q4"

    result = downloader.download(REPO, "Q4_K_M", save_dir=save_dir)

    assert [call["filename"] for call in calls] == [Q4_FILE]
    assert api.list_calls == [REPO]
    assert calls[0]["expected_size"] == 400
    assert calls[0]["resume_size"] == 0
    assert calls[0]["url"].startswith(dl_mod.MIRROR_ENDPOINT)
    assert result.files == (save_dir / Q4_FILE,)
    assert not (save_dir / "qwen2.5-7b-instruct-q5_k_m.gguf").exists()
    assert not list(save_dir.glob("*.safetensors"))
    assert (save_dir / Q4_FILE).read_bytes() == b"x" * 400
    assert not (save_dir / (Q4_FILE + ".part")).exists()
    downloader.close()


def test_save_dir_created_before_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, _, _ = _make_downloader(monkeypatch, tmp_path)
    save_dir = tmp_path / "nested" / "deeper"

    result = downloader.download(REPO, "Q4_K_M", save_dir=save_dir)

    assert save_dir.is_dir()
    assert result.save_dir == save_dir
    assert result.primary_file == save_dir / Q4_FILE
    downloader.close()


def test_storage_ensure_dirs_and_default_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    storage = _FakeStorage(tmp_path / "base")
    api = _FakeApi(GGUF_FILES, SIZES)
    calls: list[dict] = []
    downloader = ModelDownloader(storage=storage)
    monkeypatch.setattr(dl_mod, "HfApi", lambda **api_kwargs: api)
    monkeypatch.setattr(dl_mod, "http_get", _fake_http_get_factory(SIZES, calls))

    result = downloader.download(REPO, "Q4_K_M")

    expected_dir = tmp_path / "base" / "Qwen2.5-7B-Instruct-Q4_K_M"
    assert storage.calls == [expected_dir]
    assert result.save_dir == expected_dir
    assert expected_dir.is_dir()
    downloader.close()


def test_progress_callback_is_triggered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, _, _ = _make_downloader(monkeypatch, tmp_path)
    events: list[DownloadProgress] = []

    downloader.download(
        REPO, "Q4_K_M", save_dir=tmp_path / "m", on_progress=events.append
    )

    assert len(events) >= 2, "进度回调至少应触发多次"
    assert any(0 < event.percent < 100 for event in events), "缺少中间进度"
    final = events[-1]
    assert final.status == "completed"
    assert final.percent == pytest.approx(100.0)
    assert final.bytes_downloaded == final.total_bytes == 400
    assert final.files_completed == final.files_total == 1
    assert all(event.speed_mb_s >= 0 for event in events)
    assert all(event.file_name == Q4_FILE for event in events)
    downloader.close()


def test_progress_bytes_are_monotonic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, _, _ = _make_downloader(monkeypatch, tmp_path)
    events: list[DownloadProgress] = []

    downloader.download(
        REPO, "Q4_K_M", save_dir=tmp_path / "m", on_progress=events.append
    )

    bytes_seq = [event.bytes_downloaded for event in events]
    assert bytes_seq == sorted(bytes_seq), "已下载字节数不应回退"
    downloader.close()


def test_license_agreement_required(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, api, calls = _make_downloader(monkeypatch, tmp_path)

    with pytest.raises(LicenseAgreementRequired) as excinfo:
        downloader.download(
            REPO,
            "Q4_K_M",
            save_dir=tmp_path / "m",
            requires_agreement=True,
            model_license="Llama 3.1 Community License",
        )

    assert excinfo.value.repo_id == REPO
    assert excinfo.value.quant_type == "Q4_K_M"
    assert excinfo.value.model_license == "Llama 3.1 Community License"
    assert api.list_calls == [], "许可未确认前不应触网"
    assert calls == []
    downloader.close()


def test_license_accepted_allows_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, _, calls = _make_downloader(monkeypatch, tmp_path)

    result = downloader.download(
        REPO,
        "Q4_K_M",
        save_dir=tmp_path / "m",
        requires_agreement=True,
        license_accepted=True,
    )

    assert len(calls) == 1
    assert result.primary_file.exists()
    downloader.close()


def test_missing_quant_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, api, calls = _make_downloader(monkeypatch, tmp_path)

    with pytest.raises(ModelFileNotFoundError) as excinfo:
        downloader.download(REPO, "Q2_K", save_dir=tmp_path / "m")

    assert "Q2_K" in str(excinfo.value)
    assert calls == []
    downloader.close()


def test_sharded_quant_downloads_all_parts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    files = [
        "qwen2.5-14b-instruct-q4_k_m-00001-of-00002.gguf",
        "qwen2.5-14b-instruct-q4_k_m-00002-of-00002.gguf",
        "qwen2.5-14b-instruct-q5_k_m.gguf",
    ]
    sizes = {files[0]: 100, files[1]: 120}
    downloader, _, calls = _make_downloader(
        monkeypatch, tmp_path, files=files, sizes=sizes
    )

    result = downloader.download(REPO, "Q4_K_M", save_dir=tmp_path / "m")

    assert len(result.files) == 2
    assert [call["filename"] for call in calls] == files[:2]
    assert [call["resume_size"] for call in calls] == [0, 0]
    downloader.close()


def test_match_quant_boundaries() -> None:
    files = [
        "x-iq4_k_m.gguf",       # IQ4 不应被 Q4_K_M 误匹配
        "x-q4_k_m.gguf",
        "x-q4_k_m-00001-of-00002.gguf",
        "x-q5_k_m.gguf",
        "x.safetensors",
    ]
    matched = ModelDownloader.match_gguf_files(files, "Q4_K_M")
    assert matched == ["x-q4_k_m-00001-of-00002.gguf", "x-q4_k_m.gguf"]


def test_match_is_case_insensitive() -> None:
    assert ModelDownloader.match_gguf_files(["a-Q4_K_M.gguf"], "q4_k_m") == ["a-Q4_K_M.gguf"]


def test_slug_naming() -> None:
    assert (
        ModelDownloader._slug(REPO, "Q4_K_M") == "Qwen2.5-7B-Instruct-Q4_K_M"
    )


def test_mirror_default_and_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    original = os.environ.get("HF_ENDPOINT")
    try:
        config = ConfigManager(tmp_path / "settings.json")
        downloader = ModelDownloader(base_dir=tmp_path, config=config)
        assert downloader.endpoint == dl_mod.MIRROR_ENDPOINT
        assert os.environ["HF_ENDPOINT"] == dl_mod.MIRROR_ENDPOINT

        downloader.use_official_source()
        assert downloader.endpoint == dl_mod.OFFICIAL_ENDPOINT
        assert os.environ["HF_ENDPOINT"] == dl_mod.OFFICIAL_ENDPOINT

        downloader.set_endpoint("https://example.com/")
        assert downloader.endpoint == "https://example.com"
        assert os.environ["HF_ENDPOINT"] == "https://example.com"

        downloader.use_mirror_source()
        assert downloader.endpoint == dl_mod.MIRROR_ENDPOINT
        downloader.close()
    finally:
        if original is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = original


def test_async_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, _, _ = _make_downloader(monkeypatch, tmp_path)

    handle = downloader.download_async(REPO, "Q4_K_M", save_dir=tmp_path / "async")
    result = handle.result()

    assert handle.done is True
    assert result.primary_file.exists()
    downloader.close()


def test_resume_from_existing_part(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, _, calls = _make_downloader(monkeypatch, tmp_path)
    target = tmp_path / "resume"
    target.mkdir()
    part = target / (Q4_FILE + ".part")
    part.write_bytes(b"x" * 150)
    events: list[DownloadProgress] = []

    result = downloader.download(
        REPO, "Q4_K_M", save_dir=target, on_progress=events.append
    )

    assert calls[0]["resume_size"] == 150
    assert result.primary_file.read_bytes() == b"x" * 400
    assert not part.exists()
    assert events and events[0].percent == pytest.approx(37.5)
    downloader.close()


def test_cancel_keeps_part_for_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, _, _ = _make_downloader(monkeypatch, tmp_path)
    target = tmp_path / "cancel"
    target.mkdir()
    event = threading.Event()

    def fake_http_get(url, temp_file, *, resume_size=0, tqdm_class=None, **kwargs):
        bar = tqdm_class(total=400, initial=0)
        temp_file.write(b"x" * 100)
        temp_file.flush()
        event.set()
        bar.update(100)
        bar.close()

    monkeypatch.setattr(dl_mod, "http_get", fake_http_get)

    with pytest.raises(DownloadCancelled):
        downloader.download(
            REPO, "Q4_K_M", save_dir=target, cancel_event=event
        )

    part = target / (Q4_FILE + ".part")
    assert part.exists()
    assert part.stat().st_size == 100
    assert not (target / Q4_FILE).exists()
    downloader.close()


def test_cancel_before_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    downloader, api, calls = _make_downloader(monkeypatch, tmp_path)
    event = threading.Event()
    event.set()

    with pytest.raises(DownloadCancelled):
        downloader.download(REPO, "Q4_K_M", save_dir=tmp_path / "m", cancel_event=event)

    assert api.list_calls == []
    assert calls == []
    downloader.close()


def test_downloader_module_has_no_gui_dependency() -> None:
    source = Path(dl_mod.__file__).read_text(encoding="utf-8")
    for banned in ("PySide6", "QApplication", "QMessageBox", "QFileDialog"):
        assert banned not in source, f"downloader.py 不应依赖 GUI: {banned}"


def test_endpoint_rewrites_hub_url(tmp_path: Path) -> None:
    """镜像端点必须真正作用到 hf_hub_url（否则会请求 huggingface.co）。"""
    from huggingface_hub import hf_hub_url

    downloader = ModelDownloader(
        base_dir=tmp_path,
        config=ConfigManager(tmp_path / "settings.json"),
    )
    try:
        url = hf_hub_url(
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "x.gguf", endpoint=downloader.endpoint
        )
        assert url.startswith(MIRROR_ENDPOINT)
        assert os.environ.get("HF_ENDPOINT") == MIRROR_ENDPOINT

        downloader.use_official_source()
        url = hf_hub_url(
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF", "x.gguf", endpoint=downloader.endpoint
        )
        assert url.startswith(OFFICIAL_ENDPOINT)
    finally:
        downloader.use_mirror_source()
        downloader.close()


def test_endpoint_from_official_config(tmp_path: Path) -> None:
    """配置为官方源时，环境变量与下载端点都必须切到 huggingface.co。"""
    config = ConfigManager(tmp_path / "settings.json")
    config.save(
        AppConfig(use_mirror=False, download_source="official")
    )

    downloader = ModelDownloader(base_dir=tmp_path, config=config)
    try:
        assert downloader.endpoint == OFFICIAL_ENDPOINT
        assert downloader.use_mirror is False
        assert os.environ["HF_ENDPOINT"] == OFFICIAL_ENDPOINT
        from huggingface_hub import hf_hub_url

        url = hf_hub_url(
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "x.gguf",
            endpoint=downloader.endpoint,
        )
        assert url.startswith(OFFICIAL_ENDPOINT)
    finally:
        downloader.close()


def test_reload_config_switches_source(tmp_path: Path) -> None:
    config = ConfigManager(tmp_path / "settings.json")
    downloader = ModelDownloader(base_dir=tmp_path, config=config)
    try:
        assert downloader.endpoint == MIRROR_ENDPOINT

        config.save(AppConfig(use_mirror=False, download_source="official"))
        downloader.reload_config()

        assert downloader.endpoint == OFFICIAL_ENDPOINT
        assert os.environ["HF_ENDPOINT"] == OFFICIAL_ENDPOINT
    finally:
        downloader.close()


def test_xet_is_disabled(tmp_path: Path) -> None:
    """镜像不代理 Xet token 接口，必须禁用 Xet 走普通 HTTP。"""
    import huggingface_hub.constants as constants

    downloader = ModelDownloader(
        base_dir=tmp_path,
        config=ConfigManager(tmp_path / "settings.json"),
    )
    try:
        assert constants.HF_HUB_DISABLE_XET is True
        assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
    finally:
        downloader.close()


# --------------------------------------------------------------------------
# 本地断点 / 完成状态检测（不联网）
# --------------------------------------------------------------------------


def _inspect_downloader(tmp_path: Path) -> ModelDownloader:
    return ModelDownloader(
        base_dir=tmp_path,
        config=ConfigManager(tmp_path / "settings.json"),
    )


def test_inspect_local_missing_dir(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M")
        assert state.status == LOCAL_NONE
        assert state.save_dir == tmp_path / "Qwen2.5-7B-Instruct-Q4_K_M"
        assert state.files == ()
        assert state.primary_file is None
    finally:
        downloader.close()


def test_inspect_local_empty_dir(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    target = downloader.default_save_dir(REPO, "Q4_K_M")
    target.mkdir(parents=True)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M")
        assert state.status == LOCAL_NONE
    finally:
        downloader.close()


def test_inspect_local_partial_incomplete(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    target = downloader.default_save_dir(REPO, "Q4_K_M")
    cache = target / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "a1b2c3d4.etag123.incomplete").write_bytes(b"x" * 4096)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M")
        assert state.status == LOCAL_PARTIAL
        assert state.is_partial is True
        assert state.partial_bytes == 4096
        assert state.partial_mb == pytest.approx(4096 / (1024 * 1024), abs=0.01)
        assert state.primary_file is None
    finally:
        downloader.close()


def test_inspect_local_partial_part_files(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    target = downloader.default_save_dir(REPO, "Q4_K_M")
    target.mkdir(parents=True)
    (target / "model.gguf.part").write_bytes(b"x" * 100)
    (target / "other.partial").write_bytes(b"x" * 50)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M")
        assert state.status == LOCAL_PARTIAL
        assert state.partial_bytes == 150
        assert len(state.partial_files) == 2
    finally:
        downloader.close()


def test_inspect_local_complete(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    target = downloader.default_save_dir(REPO, "Q4_K_M")
    target.mkdir(parents=True)
    model = target / Q4_FILE
    model.write_bytes(b"x" * 2048)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M")
        assert state.status == LOCAL_COMPLETE
        assert state.is_complete is True
        assert state.primary_file == model
        assert state.total_bytes == 2048
        assert state.partial_bytes == 0
    finally:
        downloader.close()


def test_inspect_local_complete_plus_incomplete_is_partial(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    target = downloader.default_save_dir(REPO, "Q4_K_M")
    target.mkdir(parents=True)
    (target / "qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf").write_bytes(
        b"x" * 1000
    )
    cache = target / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "part2.etag.incomplete").write_bytes(b"x" * 500)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M")
        assert state.status == LOCAL_PARTIAL
        assert len(state.files) == 1
        assert state.total_bytes == 1500
    finally:
        downloader.close()


def test_inspect_local_ignores_other_quant(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    target = downloader.default_save_dir(REPO, "Q4_K_M")
    target.mkdir(parents=True)
    (target / "qwen2.5-7b-instruct-q5_k_m.gguf").write_bytes(b"x" * 100)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M")
        assert state.status == LOCAL_NONE
        assert state.files == ()
    finally:
        downloader.close()


def test_inspect_local_custom_save_dir(tmp_path: Path) -> None:
    downloader = _inspect_downloader(tmp_path)
    custom = tmp_path / "E" / "custom"
    custom.mkdir(parents=True)
    (custom / Q4_FILE).write_bytes(b"x" * 10)
    try:
        state = downloader.inspect_local(REPO, "Q4_K_M", save_dir=custom)
        assert state.status == LOCAL_COMPLETE
        assert state.save_dir == custom
    finally:
        downloader.close()


# --------------------------------------------------------------------------
# 多源适配器与工厂
# --------------------------------------------------------------------------


def test_factory_returns_hf_adapters(tmp_path: Path) -> None:
    config = ConfigManager(tmp_path / "settings.json")

    mirror = DownloaderFactory.create(
        "hf-mirror", config=config, base_dir=tmp_path
    )
    try:
        assert isinstance(mirror, HFDownloader)
        assert mirror.source == "hf-mirror"
        assert mirror.endpoint == MIRROR_ENDPOINT
    finally:
        mirror.close()

    official = DownloaderFactory.create(
        "hf-official", config=config, base_dir=tmp_path
    )
    try:
        assert isinstance(official, HFDownloader)
        assert official.source == "hf-official"
        assert official.endpoint == OFFICIAL_ENDPOINT
    finally:
        official.close()


def test_factory_returns_modelscope_adapter(tmp_path: Path) -> None:
    config = ConfigManager(tmp_path / "settings.json")
    downloader = DownloaderFactory.create(
        "modelscope", config=config, base_dir=tmp_path
    )
    try:
        assert isinstance(downloader, ModelScopeDownloader)
        assert downloader.source == "modelscope"
        assert downloader.endpoint.startswith("https://modelscope.cn")
    finally:
        downloader.close()


def test_factory_reads_source_from_config(tmp_path: Path) -> None:
    config = ConfigManager(tmp_path / "settings.json")
    config.save(AppConfig(download_source="modelscope"))

    downloader = DownloaderFactory.create(config=config, base_dir=tmp_path)
    try:
        assert isinstance(downloader, ModelScopeDownloader)
    finally:
        downloader.close()


def test_modelscope_file_url_shape(tmp_path: Path) -> None:
    downloader = ModelScopeDownloader(base_dir=tmp_path)
    try:
        url = downloader._file_url(
            "qwen/Qwen2.5-7B-Instruct-GGUF",
            "qwen2.5-7b-instruct-q4_k_m.gguf",
        )
        assert url.startswith(
            "https://modelscope.cn/api/v1/models/qwen/Qwen2.5-7B-Instruct-GGUF/repo"
        )
        assert "Revision=master" in url
        assert "FilePath=qwen2.5-7b-instruct-q4_k_m.gguf" in url
    finally:
        downloader.close()


def test_modelscope_download_attempt_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO", logger="src.core.downloader")
    downloader = ModelScopeDownloader(base_dir=tmp_path)
    filename = "qwen2.5-7b-instruct-q4_k_m.gguf"
    monkeypatch.setattr(
        downloader, "_model_files", lambda model_id: {filename: 100}
    )

    def fake_download(session, model_id, name, target, **kwargs):
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 100)
        return path

    monkeypatch.setattr(downloader, "_download_file", fake_download)
    try:
        result = downloader.download(
            REPO,
            "Q4_K_M",
            modelscope_repo_id="qwen/Qwen2.5-7B-Instruct-GGUF",
        )
    finally:
        downloader.close()

    assert "尝试使用 ModelScope 下载 qwen/Qwen2.5-7B-Instruct-GGUF" in (
        caplog.text
    )
    assert result.repo_id == "qwen/Qwen2.5-7B-Instruct-GGUF"
    assert result.primary_file.exists()


# --------------------------------------------------------------------------
# 全网搜索：按文件树显式下载任意 GGUF（可能不带量化名）
# --------------------------------------------------------------------------


def test_explicit_file_name_downloads_without_quant_matching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    filename = "sub/custom-model.gguf"
    downloader, api, calls = _make_downloader(
        monkeypatch,
        tmp_path,
        files=[filename],
        sizes={filename: 123},
    )
    save_dir = tmp_path / "remote"

    result = downloader.download(
        REPO,
        "GGUF",
        save_dir=save_dir,
        file_names=[filename],
    )

    assert [call["filename"] for call in calls] == [filename]
    assert api.list_calls == []  # 已由文件树确认，不再二次扫描量化
    assert result.files == (save_dir / "sub" / "custom-model.gguf",)
    assert result.primary_file.read_bytes() == b"x" * 123
    downloader.close()


def test_explicit_file_name_rejects_path_traversal(tmp_path: Path) -> None:
    downloader = ModelDownloader(base_dir=tmp_path)
    try:
        with pytest.raises(ValueError, match="非法"):
            downloader.download(
                REPO,
                "GGUF",
                save_dir=tmp_path / "bad",
                file_names=["../escape.gguf"],
            )
    finally:
        downloader.close()


def test_inspect_local_matches_explicit_file_names(tmp_path: Path) -> None:
    downloader = ModelDownloader(base_dir=tmp_path)
    save_dir = tmp_path / "remote"
    save_dir.mkdir()
    (save_dir / "other.gguf").write_bytes(b"x" * 10)
    (save_dir / "custom-model.gguf").write_bytes(b"x" * 20)
    try:
        state = downloader.inspect_local(
            REPO,
            "GGUF",
            save_dir=save_dir,
            file_names=["custom-model.gguf"],
        )
    finally:
        downloader.close()

    assert state.is_complete is True
    assert [path.name for path in state.files] == ["custom-model.gguf"]


def test_modelscope_explicit_file_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloader = ModelScopeDownloader(base_dir=tmp_path)
    filename = "nested/custom-model.gguf"
    monkeypatch.setattr(
        downloader, "_model_files", lambda model_id: {filename: 77}
    )

    def fake_download(session, model_id, name, target, **kwargs):
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 77)
        return path

    monkeypatch.setattr(downloader, "_download_file", fake_download)
    try:
        result = downloader.download(
            REPO,
            "GGUF",
            save_dir=tmp_path / "ms",
            modelscope_repo_id="qwen/Qwen2.5-7B-Instruct-GGUF",
            file_names=[filename],
        )
    finally:
        downloader.close()

    assert result.primary_file == tmp_path / "ms" / "nested" / "custom-model.gguf"
    assert result.primary_file.exists()


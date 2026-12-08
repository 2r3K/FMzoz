"""下载流程 UI 测试（全部 mock，不访问网络、不落盘）。"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from src.core.downloader import (  # noqa: E402
    DownloadCancelled,
    DownloadError,
    DownloadProgress,
    DownloadResult,
    LOCAL_COMPLETE,
    LOCAL_NONE,
    LOCAL_PARTIAL,
    LocalModelState,
    ModelDownloader,
)
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.recommender import ModelRecommender  # noqa: E402
from src.core.storage import StorageDecision  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeHandle:
    def __init__(self) -> None:
        self._done = False
        self._result: DownloadResult | None = None
        self._error: BaseException | None = None
        self.cancel_calls = 0

    @property
    def done(self) -> bool:
        return self._done

    def cancel(self) -> None:
        self.cancel_calls += 1

    def complete(self, result: DownloadResult) -> None:
        self._result = result
        self._done = True

    def fail(self, exc: BaseException) -> None:
        self._error = exc
        self._done = True

    def result(self) -> DownloadResult:
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


class FakeDownloader:
    def __init__(self) -> None:
        self.handle = FakeHandle()
        self.calls: list[dict] = []
        self.local_state: LocalModelState | None = None

    def default_save_dir(
        self,
        repo_id: str,
        quant_type: str,
        model_name: str | None = None,
        *,
        base_dir=None,
    ) -> Path:
        base = Path(base_dir) if base_dir is not None else Path("D:/AI_Base/fmzoz_models")
        return base / f"{model_name or 'model'}-{quant_type}"

    def inspect_local(self, repo_id: str, quant_type: str, **kwargs) -> LocalModelState:
        if self.local_state is not None:
            return self.local_state
        return LocalModelState(
            status=LOCAL_NONE,
            save_dir=self.default_save_dir(
                repo_id, quant_type, kwargs.get("model_name"), base_dir=kwargs.get("save_dir")
            ),
        )

    def download_async(self, repo_id: str, quant_type: str, **kwargs):
        self.calls.append({"repo_id": repo_id, "quant_type": quant_type, **kwargs})
        return self.handle

    def close(self) -> None:
        pass


def _hardware() -> HardwareInfo:
    return HardwareInfo(
        cpu_name="11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz",
        ram_total_gb=15.85,
        ram_available_gb=6.65,
        gpu_name="NVIDIA GeForce RTX 3050 Ti Laptop GPU",
        vram_total_gb=4.0,
        vram_available_gb=3.07,
        has_cuda=True,
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        has_nvidia_gpu=True,
        gpu_vendor="NVIDIA",
        gpu_source="nvidia-smi",
    )


def _decision(
    *,
    needs_confirmation: bool = False,
    needs_warning: bool = False,
    base_path: Path = Path("D:/AI_Base/fmzoz_models"),
) -> StorageDecision:
    return StorageDecision(
        base_path=base_path,
        use_non_system_drive=True,
        needs_confirmation=needs_confirmation,
        needs_warning=needs_warning,
        reason="测试数据",
        recommended_drive="D:",
    )


def _window(
    app: QApplication,
    *,
    needs_confirmation: bool = False,
    needs_warning: bool = False,
    requires_agreement: bool = False,
) -> tuple[MainWindow, FakeDownloader, object]:
    downloader = FakeDownloader()
    window = MainWindow(auto_scan=False, downloader=downloader)
    hardware = _hardware()
    decision = _decision(
        needs_confirmation=needs_confirmation, needs_warning=needs_warning
    )
    plan = ModelRecommender().plan(hardware)

    if requires_agreement:
        licensed = replace(
            plan.items[0],
            requires_agreement=True,
            model_license="Llama 3.1 Community License",
        )
        plan = replace(plan, items=(licensed,) + plan.items[1:])

    window._on_hardware_ready(hardware)
    window._on_storage_ready(decision)
    window._on_plan_ready(plan)

    # 默认自动放行弹窗；需要测试取消时再覆盖
    window._ask_storage_target = lambda default: default
    window._ask_license = lambda rec: True
    return window, downloader, plan


def _progress(percent: float = 37.2, speed: float = 2.5) -> DownloadProgress:
    return DownloadProgress(
        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        quant_type="Q4_K_M",
        file_name="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        bytes_downloaded=400_000_000,
        total_bytes=1_020_000_000,
        percent=percent,
        speed_mb_s=speed,
        eta_seconds=60.0,
        files_completed=0,
        files_total=1,
        status="downloading",
    )


def test_download_starts_and_updates_progress(app: QApplication) -> None:
    window, downloader, plan = _window(app)
    recommendation = plan.items[1]  # 1.5B 流畅退路

    window._on_download_requested(recommendation)

    assert len(downloader.calls) == 1
    call = downloader.calls[0]
    assert call["repo_id"] == recommendation.repo_id
    assert call["quant_type"] == recommendation.quant
    assert call["save_dir"] == str(Path("D:/AI_Base/fmzoz_models") / "Qwen2.5-1.5B-Instruct-Q4_K_M")
    assert not window.progress_bar.isHidden()
    assert window.cards[1].download_button.text() == "取消"
    assert "开始下载" in window.status_label.text()
    assert window.cards[0].download_button.isEnabled() is False
    assert window.cards[1].progress_panel.isHidden() is False
    assert window.search_edit.isEnabled() is False
    assert window.refresh_button.isEnabled() is False

    window._on_download_progress(_progress())

    assert window.progress_bar.value() == 37
    assert window.cards[1].progress_bar.value() == 372
    assert window.cards[1].progress_percent.text() == "37.2%"
    assert "381.5 MB" in window.cards[1].progress_detail.text()
    assert "972.7 MB" in window.cards[1].progress_detail.text()
    assert "2.50 MB/s" in window.cards[1].progress_detail.text()
    status = window.status_label.text()
    assert "37.2%" in status
    assert "2.50 MB/s" in status
    window.close()


def test_storage_confirmation_can_choose_custom_path(app: QApplication) -> None:
    window, downloader, plan = _window(app, needs_confirmation=True)
    custom = Path("E:/Models/fmzoz")
    window._ask_storage_target = lambda default: custom

    window._on_download_requested(plan.items[0])

    assert downloader.calls[0]["save_dir"] == str(custom)
    window.close()


def test_storage_confirmation_cancel_aborts(app: QApplication) -> None:
    window, downloader, plan = _window(app, needs_confirmation=True)
    window._ask_storage_target = lambda default: None

    window._on_download_requested(plan.items[0])

    assert downloader.calls == []
    assert "取消" in window.status_label.text()
    window.close()


def test_license_required_blocks_download(app: QApplication) -> None:
    window, downloader, plan = _window(app, requires_agreement=True)
    window._ask_license = lambda rec: False

    window._on_download_requested(plan.items[0])

    assert downloader.calls == []
    assert "未同意" in window.status_label.text()
    window.close()


def test_license_accepted_is_forwarded(app: QApplication) -> None:
    window, downloader, plan = _window(app, requires_agreement=True)

    window._on_download_requested(plan.items[0])

    call = downloader.calls[0]
    assert call["requires_agreement"] is True
    assert call["license_accepted"] is True
    window.close()


def test_no_confirmation_skips_dialog(app: QApplication) -> None:
    window, downloader, plan = _window(app)

    called: list[Path] = []
    window._ask_storage_target = lambda default: called.append(default) or default

    window._on_download_requested(plan.items[0])

    assert called == []
    assert len(downloader.calls) == 1
    window.close()


def test_completion_switches_to_open_folder(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window, downloader, plan = _window(app)
    recommendation = plan.items[0]
    save_dir = tmp_path / "Qwen2.5-7B-Instruct-Q4_K_M"
    save_dir.mkdir()
    model = save_dir / "model.gguf"
    model.write_bytes(b"x" * 10)

    window._on_download_requested(recommendation)
    downloader.handle.complete(
        DownloadResult(
            repo_id=recommendation.repo_id,
            quant_type=recommendation.quant,
            save_dir=save_dir,
            files=(save_dir / "model.gguf",),
            total_bytes=123,
            elapsed_s=1.2,
            endpoint="https://hf-mirror.com",
        )
    )
    window._poll_download()

    assert window.cards[0].download_button.text() == "打开文件夹"
    assert "完成" in window.status_label.text()
    assert "下载完成" in window.cards[0].progress_title.text()
    assert window.cards[0].progress_bar.property("state") == "complete"
    assert window.search_edit.isEnabled() is True
    assert window.refresh_button.isEnabled() is True

    opened: list[str] = []
    monkeypatch.setattr(
        window, "_reveal_in_explorer", lambda path: opened.append(str(path))
    )
    window.cards[0].download_button.click()

    assert opened == [str(save_dir / "model.gguf")]
    window.close()


def test_cancel_resets_card(app: QApplication) -> None:
    window, downloader, plan = _window(app)
    recommendation = plan.items[0]

    window._on_download_requested(recommendation)
    window._on_cancel_requested(recommendation)

    assert downloader.handle.cancel_calls == 1
    assert window.status_label.text() == "正在取消下载…"

    downloader.handle.fail(DownloadCancelled("取消"))
    window._poll_download()

    assert window.cards[0].download_button.text() == "下载"
    assert "取消" in window.status_label.text()
    assert window.progress_bar.isHidden()
    window.close()


def test_download_error_shows_banner(app: QApplication) -> None:
    window, downloader, plan = _window(app)

    window._on_download_requested(plan.items[0])
    downloader.handle.fail(DownloadError("网络断开"))
    window._poll_download()

    assert not window.error_banner.isHidden()
    assert "网络断开" in window.error_banner.text()
    assert window.cards[0].download_button.text() == "下载"
    assert window.status_label.text() == "下载失败"
    window.close()


def test_second_download_is_rejected_while_active(app: QApplication) -> None:
    window, downloader, plan = _window(app)

    window._on_download_requested(plan.items[0])
    window._on_download_requested(plan.items[1])

    assert len(downloader.calls) == 1
    assert "已有下载任务" in window.status_label.text()
    window.close()


# --------------------------------------------------------------------------
# 断点续传 / 已完成状态
# --------------------------------------------------------------------------


def test_partial_download_prompts_and_resumes(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    window, downloader, plan = _window(app)
    recommendation = plan.items[0]
    downloader.local_state = LocalModelState(
        status=LOCAL_PARTIAL,
        save_dir=Path("D:/AI_Base/fmzoz_models/partial"),
        partial_bytes=3 * 1024 * 1024,
    )
    prompts: list[LocalModelState] = []
    window._ask_resume = lambda state: prompts.append(state) or True

    window._on_download_requested(recommendation)

    assert len(prompts) == 1
    assert prompts[0].is_partial is True
    assert len(downloader.calls) == 1
    assert window.status_label.text().startswith("继续下载")
    window.close()


def test_partial_download_can_be_cancelled(app: QApplication) -> None:
    window, downloader, plan = _window(app)
    downloader.local_state = LocalModelState(
        status=LOCAL_PARTIAL,
        save_dir=Path("D:/AI_Base/fmzoz_models/partial"),
        partial_bytes=1024,
    )
    window._ask_resume = lambda state: False

    window._on_download_requested(plan.items[0])

    assert downloader.calls == []
    assert window.status_label.text() == "已取消下载"
    window.close()


def test_card_shows_resume_hint(app: QApplication) -> None:
    window, downloader, plan = _window(app)
    downloader.local_state = LocalModelState(
        status=LOCAL_PARTIAL,
        save_dir=Path("D:/AI_Base/fmzoz_models/partial"),
        partial_bytes=2 * 1024 * 1024,
    )

    window._apply_local_state(window.cards[0], plan.items[0])

    card = window.cards[0]
    assert card.download_button.text() == "继续下载"
    assert not card.resume_hint.isHidden()
    assert "断点续传" in card.resume_hint.text()
    assert "2.0 MB" in card.resume_hint.text()
    window.close()


def _real_window(
    app: QApplication, tmp_path: Path
) -> tuple[MainWindow, ModelDownloader, object]:
    downloader = ModelDownloader(base_dir=tmp_path)
    window = MainWindow(auto_scan=False, downloader=downloader)
    hardware = _hardware()
    plan = ModelRecommender().plan(hardware)
    window._on_hardware_ready(hardware)
    window._on_storage_ready(_decision(base_path=tmp_path))
    window._ask_storage_target = lambda default: default
    window._ask_license = lambda rec: True
    return window, downloader, plan


def _completed_model(
    downloader: ModelDownloader, recommendation
) -> tuple[Path, Path]:
    save_dir = downloader.default_save_dir(
        recommendation.repo_id, recommendation.quant, recommendation.model_name
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    model = save_dir / "qwen2.5-instruct-q4_k_m.gguf"
    model.write_bytes(b"x" * 2048)
    return save_dir, model


def test_completed_model_shows_open_on_render(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window, downloader, plan = _real_window(app, tmp_path)
    recommendation = plan.items[0]
    save_dir, model = _completed_model(downloader, recommendation)

    window._on_plan_ready(plan)

    card = window.cards[0]
    assert card.download_button.text() == "打开文件夹"
    assert card.resume_hint.isHidden()
    assert card.download_button.toolTip() == str(model)

    opened: list[str] = []
    monkeypatch.setattr(
        window, "_reveal_in_explorer", lambda path: opened.append(str(path))
    )
    card.download_button.click()
    assert opened == [str(model)]
    window.close()


def test_click_download_on_completed_opens_directly(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window, downloader, plan = _real_window(app, tmp_path)
    recommendation = plan.items[0]
    save_dir, model = _completed_model(downloader, recommendation)
    window._on_plan_ready(plan)

    opened: list[str] = []
    monkeypatch.setattr(
        window, "_reveal_in_explorer", lambda path: opened.append(str(path))
    )

    window._on_download_requested(recommendation)

    assert opened == [str(model)]
    assert "下载完成" in window.status_label.text()
    assert window._active_handle is None
    window.close()


def test_open_folder_directory_uses_startfile(
    app: QApplication, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window, _, _ = _window(app)
    target = tmp_path / "some_dir"
    target.mkdir()
    opened: list[str] = []
    monkeypatch.setattr(
        os, "startfile", lambda path: opened.append(path), raising=False
    )

    window._open_folder(str(target))

    assert opened == [str(target)]
    window.close()

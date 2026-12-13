"""全网搜索 UI 测试（全部 Mock，不访问网络、不真正下载）。"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QThread, Signal  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

import src.ui.main_window as main_window_module  # noqa: E402
from src.core.config import AppConfig, ConfigManager  # noqa: E402
from src.core.downloader import LOCAL_NONE, LocalModelState  # noqa: E402
from src.core.hardware import HardwareInfo  # noqa: E402
from src.core.library import LocalModelManager  # noqa: E402
from src.core.recommender import ModelRecommender  # noqa: E402
from src.core.remote_search import HF_MIRROR_ENDPOINT, RemoteFeedPage, RemotePage  # noqa: E402
from src.core.storage import StorageDecision  # noqa: E402
from src.ui.main_window import MainWindow  # noqa: E402
from src.ui.widgets.gguf_dialog import GGUFSelectionDialog  # noqa: E402
from src.ui.widgets.model_card import ElidedLabel  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    yield instance


class FakeHandle:
    def __init__(self) -> None:
        self.done = False

    def cancel(self) -> None:
        pass

    def result(self):
        raise AssertionError("本测试不轮询结果")


class FakeDownloader:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.handle = FakeHandle()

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
        cpu_name="i5-11400H",
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        gpu_name="RTX 3050 Ti",
        vram_total_gb=4.0,
        vram_available_gb=3.0,
        has_cuda=True,
    )


def _remote_item(
    repo_id: str = "Qwen/Qwen3-8B-GGUF",
    *,
    source: str = "huggingface",
    downloads: int = 1_234_567,
) -> dict[str, object]:
    return {
        "repo_id": repo_id,
        "downloads": downloads,
        "last_modified": "2026-09-29T15:06:22.000Z",
        "tags": ["gguf", "text-generation", "license:apache-2.0"],
        "source": source,
        "source_label": "ModelScope" if source == "modelscope" else "HuggingFace",
    }


def _window(factory=None) -> tuple[MainWindow, FakeDownloader]:
    downloader = FakeDownloader()
    window = MainWindow(
        auto_scan=False,
        downloader=downloader,
        remote_searcher_factory=factory or (lambda: None),
    )
    hardware = _hardware()
    window._on_hardware_ready(hardware)
    window._on_storage_ready(
        StorageDecision(
            base_path=Path("D:/AI_Base/fmzoz_models"),
            use_non_system_drive=True,
            needs_confirmation=False,
            needs_warning=False,
            reason="测试",
        )
    )
    window._on_plan_ready(ModelRecommender().plan(hardware))
    window._ask_license = lambda rec: True
    window._ask_storage_target = lambda default: default
    return window, downloader


def _remote_window() -> tuple[MainWindow, FakeDownloader]:
    window, downloader = _window()
    window.search_mode.setCurrentIndex(1)
    window._on_remote_results("qwen", [_remote_item()])
    assert len(window.cards) == 1
    return window, downloader


def _variant(name: str = "model-Q4_K_M.gguf", quant: str = "Q4_K_M"):
    return {
        "files": [name],
        "size": 4_000_000_000,
        "quant": quant,
        "file_count": 1,
        "label": f"{quant} · 3.7 GB",
    }


def test_mode_switch_shows_remote_prompt_and_placeholder(app: QApplication) -> None:
    window, _ = _window()
    assert window.search_mode.count() == 3
    assert window.search_mode.itemText(0) == "本地推荐"
    assert window.search_mode.itemText(1) == "全网搜索"
    assert window.search_mode.itemText(2) == "全网智能匹配"

    window.search_mode.setCurrentIndex(1)

    assert window.cards == ()
    assert "回车" in window.search_edit.placeholderText()
    empty = window._cards_layout.itemAt(0).widget()
    assert empty is not None
    assert empty.objectName() == "remotePrompt"
    assert window.count_label.text() == "全网搜索"
    window.close()


def test_tech_tag_pills_show_in_remote_modes_and_are_multi_select(
    app: QApplication,
) -> None:
    window, _ = _window(lambda: _FakeSearcher(hf_count=0, ms_count=0))
    assert window.tech_tag_bar.isHidden() is True

    window.search_mode.setCurrentIndex(1)
    assert window.tech_tag_bar.isHidden() is False
    labels = [button.text() for button in window._tech_tag_buttons.values()]
    assert labels == ["蒸馏", "量化", "剪枝", "全量微调", "LoRA微调", "指令微调"]
    assert window.selected_tech_tags() == ()

    window._tech_tag_buttons["distill"].click()
    window._tech_tag_buttons["lora"].click()
    assert window.selected_tech_tags() == ("distill", "lora")
    assert "蒸馏" in window.status_label.text()
    assert "LoRA微调" in window.status_label.text()

    window.search_mode.setCurrentIndex(2)
    app.processEvents()
    assert window.tech_tag_bar.isHidden() is False
    assert window.selected_tech_tags() == ("distill", "lora")
    worker = window._remote_worker
    if worker is not None:
        _wait(app, lambda: not worker.isRunning())
        app.processEvents()
    window.close()


def test_result_card_shows_chinese_tech_tags(app: QApplication) -> None:
    window, _ = _remote_window()
    window._on_remote_results(
        "Qwen",
        [
            _remote_item("org/Qwen3-8B-Distill-LoRA-Instruct-GGUF"),
        ],
    )
    card = window.cards[0]
    tags = card.findChild(QLabel, "cardTechTags")

    assert tags is not None
    assert "[蒸馏]" in tags.text()
    assert "[量化]" in tags.text()
    assert "[LoRA微调]" in tags.text()
    assert "[指令微调]" in tags.text()
    window.close()


def test_selected_tags_are_forwarded_to_remote_feed(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_window_module, "RemoteSearchWorker", _FakeRemoteWorker)
    window, _ = _window(lambda: _FakeSearcher(hf_count=0, ms_count=0))
    window.search_mode.setCurrentIndex(1)
    window.search_edit.setText("Qwen")
    window._tech_tag_buttons["distill"].click()
    window._tech_tag_buttons["lora"].click()

    window._start_remote_search()
    app.processEvents()

    assert window._remote_feed is not None
    assert window._remote_feed.tech_tags == ("distill", "lora")
    assert "技术标签「蒸馏、LoRA微调」" in window.summary_label.text()
    worker = window._remote_worker
    assert worker is not None
    worker.gate.set()
    _wait(app, lambda: not worker.isRunning())
    app.processEvents()
    window.close()


class _FakeSearcher:
    def __init__(self, hf_count: int = 16, ms_count: int = 16) -> None:
        self.hf_count = hf_count
        self.ms_count = ms_count
        self.closed = False

    @staticmethod
    def _items(count: int, source: str) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "repo_id": f"org/Qwen2.5-7B-Instruct-GGUF-{source}-{index}",
                "downloads": 1000 - index,
                "last_modified": "2026-01-01",
                "tags": ["gguf", "Q4_K_M"],
                "source": source,
                "source_label": "ModelScope" if source == "modelscope" else "HuggingFace",
            }
            for index in range(count)
        )

    def search_hf_page(self, query: str, *, limit: int = 20, cursor=None, **kwargs):
        return RemotePage(items=self._items(self.hf_count, "huggingface"))

    def search_modelscope_page(
        self, query: str, *, limit: int = 20, page: int = 1, **kwargs
    ):
        return RemotePage(items=self._items(self.ms_count, "modelscope"))

    def close(self) -> None:
        self.closed = True


def test_smart_mode_auto_loads_30_plus_and_marks_roles(
    app: QApplication,
) -> None:
    searcher = _FakeSearcher(hf_count=16, ms_count=16)
    window, _ = _window(lambda: searcher)

    window.search_mode.setCurrentIndex(2)
    _wait(app, lambda: len(window.cards) >= 30, timeout=5.0)

    assert window._remote_smart is True
    assert len(window.cards) == 30
    assert window.count_label.text() == "已加载 30 个智能匹配结果"
    assert "智能匹配" in window.summary_label.text()
    assert window.search_edit.isEnabled() is False
    assert window.search_button.text() == "重新匹配"
    roles = {card.recommendation.role for card in window.cards}
    assert "recommended" in roles
    assert all(card.recommendation.params_b == 7.0 for card in window.cards)
    window.close()


def test_remote_over_limit_download_is_blocked(
    app: QApplication,
) -> None:
    window, _ = _remote_window()
    recommendation = window._remote_to_recommendation(
        {
            "repo_id": "org/DeepSeek-14B-Instruct-GGUF",
            "downloads": 10,
            "last_modified": "2026-01-01",
            "tags": ["gguf", "Q4_K_M"],
            "source": "huggingface",
            "source_label": "HuggingFace",
        }
    )
    seen: list[object] = []

    def ask(_rec, risk):
        seen.append(risk)
        return False

    window._ask_remote_download_risk = ask
    window._on_download_requested(recommendation)

    assert seen
    assert getattr(seen[0], "needs_warning", False) is True
    assert window._remote_file_worker is None
    assert "已取消下载" in window.status_label.text()
    window.close()


def test_remote_results_render_source_downloads_and_update(app: QApplication) -> None:
    window, _ = _remote_window()
    card = window.cards[0]

    assert card.recommendation.is_remote is True
    assert card.recommendation.role == "remote"
    assert card.recommendation.source == "huggingface"
    assert "已加载 1 个全网结果" == window.count_label.text()
    assert "HuggingFace 1" in window.summary_label.text()

    source = card.findChild(QLabel, "cardSourceBadge")
    assert source is not None
    assert source.text() == "来自 HuggingFace"
    metric_values = [
        label.text() for label in card.findChildren(QLabel, "metricValue")
    ]
    assert "123.5 万" in metric_values
    assert "2026-09-29" in metric_values
    assert "HuggingFace" in metric_values
    window.close()


def test_modelscope_result_is_labeled(app: QApplication) -> None:
    window, _ = _remote_window()
    window._on_remote_results(
        "qwen",
        [_remote_item("qwen/Qwen3-8B-GGUF", source="modelscope", downloads=42)],
    )
    card = window.cards[0]
    source = card.findChild(QLabel, "cardSourceBadge")

    assert source is not None
    assert source.text() == "来自 ModelScope"
    assert card.recommendation.source_label == "ModelScope"
    window.close()


def test_remote_failure_shows_network_message(app: QApplication) -> None:
    window, _ = _remote_window()

    window._on_remote_failed("网络请求失败，请稍后再试")

    assert window.error_banner.isHidden() is False
    assert "网络请求失败，请稍后再试" in window.error_banner.text()
    assert window.cards == ()
    empty = window._cards_layout.itemAt(0).widget()
    assert empty is not None
    assert "网络请求失败" in empty.text()
    assert window.count_label.text() == "全网搜索失败"
    window.close()


def test_remote_empty_result_shows_hint(app: QApplication) -> None:
    window, _ = _remote_window()

    window._on_remote_results("nothing", [])

    assert window.cards == ()
    assert window.count_label.text() == "0 个全网结果"
    empty = window._cards_layout.itemAt(0).widget()
    assert empty is not None
    assert "没有找到" in empty.text()
    window.close()


def test_gguf_selection_dialog_lists_versions(app: QApplication) -> None:
    dialog = GGUFSelectionDialog(
        "Qwen/Qwen3-8B-GGUF",
        [_variant(), _variant("model-Q8_0.gguf", "Q8_0")],
    )

    title = dialog.findChild(QLabel, "ggufDialogTitle")
    assert title is not None
    assert "检测到多个 GGUF 文件，请选择要下载的版本" in title.text()
    assert dialog.list_widget.count() == 2
    assert dialog.selected_variant is not None
    assert dialog.selected_variant["quant"] == "Q4_K_M"
    assert "model-Q4_K_M.gguf" in dialog.detail.text()

    dialog.list_widget.setCurrentRow(1)
    assert dialog.selected_variant is not None
    assert dialog.selected_variant["quant"] == "Q8_0"
    assert "model-Q8_0.gguf" in dialog.detail.text()
    dialog.close()


def test_single_gguf_starts_download_with_explicit_file(app: QApplication) -> None:
    window, downloader = _remote_window()
    recommendation = window.cards[0].recommendation

    window._on_remote_files_ready(recommendation, [_variant()])

    assert len(downloader.calls) == 1
    call = downloader.calls[0]
    assert call["quant_type"] == "Q4_K_M"
    assert call["file_names"] == ["model-Q4_K_M.gguf"]
    assert call["repo_id"] == "Qwen/Qwen3-8B-GGUF"
    assert window.cards[0].download_button.text() == "取消"
    assert window.search_edit.isEnabled() is False
    assert window.search_mode.isEnabled() is False
    window.close()


def test_multiple_gguf_asks_and_uses_selected_version(app: QApplication) -> None:
    window, downloader = _remote_window()
    recommendation = window.cards[0].recommendation
    seen: list[list[dict]] = []
    window._ask_remote_variant = lambda rec, variants: seen.append(variants) or variants[1]

    window._on_remote_files_ready(
        recommendation,
        [_variant(), _variant("model-Q8_0.gguf", "Q8_0")],
    )

    assert len(seen) == 1
    assert len(seen[0]) == 2
    assert downloader.calls[0]["file_names"] == ["model-Q8_0.gguf"]
    assert downloader.calls[0]["quant_type"] == "Q8_0"
    window.close()


def test_multiple_gguf_cancel_does_not_download(app: QApplication) -> None:
    window, downloader = _remote_window()
    recommendation = window.cards[0].recommendation
    window._ask_remote_variant = lambda rec, variants: None

    window._on_remote_files_ready(
        recommendation,
        [_variant(), _variant("model-Q8_0.gguf", "Q8_0")],
    )

    assert downloader.calls == []
    assert window.cards[0].download_button.text() == "下载"
    assert window.status_label.text() == "已取消下载"
    window.close()


def test_empty_gguf_list_shows_clear_error(app: QApplication) -> None:
    window, downloader = _remote_window()
    recommendation = window.cards[0].recommendation

    window._on_remote_files_ready(recommendation, [])

    assert downloader.calls == []
    assert window.cards[0].download_button.text() == "下载"
    assert window.error_banner.isHidden() is False
    assert "没有可下载的 GGUF" in window.error_banner.text()
    window.close()


def test_file_tree_network_failure_resets_card(app: QApplication) -> None:
    window, downloader = _remote_window()
    card = window.cards[0]
    card.set_resolving()

    window._on_remote_files_failed("网络请求失败，请稍后再试")

    assert downloader.calls == []
    assert card.download_button.text() == "下载"
    assert card.download_button.isEnabled() is True
    assert window.error_banner.isHidden() is False
    assert "网络请求失败，请稍后再试" in window.error_banner.text()
    window.close()


class _FakeRemoteWorker(QThread):
    results_ready = Signal(str, object)
    partial = Signal(str)
    failed = Signal(str)

    def __init__(self, parent=None, *, feed) -> None:
        super().__init__(parent)
        self.query = feed.query
        self.gate = threading.Event()

    def run(self) -> None:
        self.gate.wait(5)
        self.results_ready.emit(self.query, [])


def test_enter_starts_background_search_and_spinner(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_window_module, "RemoteSearchWorker", _FakeRemoteWorker)
    window, _ = _window()
    window.search_mode.setCurrentIndex(1)
    window.search_edit.setText("qwen")

    window._start_remote_search()
    app.processEvents()

    worker = window._remote_worker
    assert worker is not None
    assert window.remote_spinner.spinning is True
    assert window.search_edit.isEnabled() is False
    assert window.search_button.isEnabled() is False
    assert window.search_mode.isEnabled() is False
    assert window.refresh_button.isEnabled() is False
    assert "正在连接" in window.count_label.text()

    worker.gate.set()
    _wait(app, lambda: not worker.isRunning())
    app.processEvents()

    assert window.remote_spinner.spinning is False
    assert window.search_edit.isEnabled() is True
    assert window.search_button.isEnabled() is True
    assert window.search_mode.isEnabled() is True
    assert window.refresh_button.isEnabled() is True
    window.close()


class _FakeFeed:
    def __init__(self, page=None, error: str | None = None) -> None:
        self.page = page
        self.error = error
        self.load_calls = 0
        self.closed = False

    def load_more(self):
        self.load_calls += 1
        if self.error is not None:
            raise RuntimeError(self.error)
        return self.page

    def close(self) -> None:
        self.closed = True


class _FakeLoadWorker(QThread):
    page_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, parent=None, *, feed) -> None:
        super().__init__(parent)
        self.feed = feed
        self.gate = threading.Event()

    def run(self) -> None:
        self.gate.wait(5)
        try:
            self.page_ready.emit(self.feed.load_more())
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


def _page_items(count: int, start: int = 0):
    return [
        _remote_item(
            f"org/model-{i}-GGUF",
            downloads=10000 - i,
        )
        for i in range(start, start + count)
    ]


def _page_window(count: int = 20) -> tuple[MainWindow, FakeDownloader]:
    window, downloader = _window()
    window.search_mode.setCurrentIndex(1)
    items = _page_items(count)
    window._on_remote_results(
        "qwen",
        RemoteFeedPage(tuple(items), has_more=True, total=count + 5),
    )
    return window, downloader


def test_initial_loading_has_centered_animated_spinner(app: QApplication) -> None:
    window, _ = _window()
    window.search_mode.setCurrentIndex(1)

    window._show_remote_loading("qwen")

    assert window._center_loading_spinner is not None
    assert window._center_loading_spinner.spinning is True
    titles = window.findChildren(QLabel, "remoteLoadingTitle")
    assert titles and titles[0].text() == "正在连接全球模型库..."
    assert "正在连接全球模型库" in window.status_label.text()
    window.close()


def test_scroll_to_bottom_loads_five_more_and_animates_footer(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = RemoteFeedPage(
        tuple(_page_items(5, 100)), has_more=True, total=40
    )
    feed = _FakeFeed(page)
    monkeypatch.setattr(main_window_module, "RemoteLoadMoreWorker", _FakeLoadWorker)
    window, _ = _page_window(20)
    window._remote_feed = feed
    window._remote_has_more = True
    window.show()
    app.processEvents()
    QTest.qWait(650)
    bar = window._recommend_scroll.verticalScrollBar()
    bar.setValue(bar.maximum())

    window._on_scroll_value_changed(bar.maximum())
    assert window._load_more_timer.isActive() is True

    window._load_more_timer.stop()
    window._start_load_more()
    app.processEvents()
    worker = window._remote_load_worker
    assert worker is not None
    assert window._remote_footer is not None
    assert window._remote_footer.isHidden() is False
    assert window._load_more_spinner.spinning is True
    assert window._load_more_label.text() == "正在加载更多..."
    assert window.search_edit.isEnabled() is False

    worker.gate.set()
    _wait(app, lambda: not worker.isRunning())
    app.processEvents()

    assert len(window.cards) == 25
    assert "已加载 25 个" in window.count_label.text()
    assert window._remote_footer.isHidden() is True
    assert window.search_edit.isEnabled() is True
    window.close()


def test_load_failure_keeps_cards_and_shows_retry(
    app: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    feed = _FakeFeed(error="offline")
    monkeypatch.setattr(main_window_module, "RemoteLoadMoreWorker", _FakeLoadWorker)
    window, _ = _page_window(20)
    window._remote_feed = feed
    window._remote_has_more = True

    window._start_load_more()
    app.processEvents()
    worker = window._remote_load_worker
    assert worker is not None
    worker.gate.set()
    _wait(app, lambda: not worker.isRunning())
    app.processEvents()

    assert len(window.cards) == 20
    assert window._remote_load_failed is True
    assert window._remote_footer is not None
    assert window._remote_footer.isHidden() is False
    assert window._load_more_retry.isHidden() is False
    assert window._load_more_retry.text() == "加载失败，点击重试"
    assert "加载更多失败" in window.status_label.text()

    feed.error = None
    feed.page = RemoteFeedPage(
        tuple(_page_items(5, 200)), has_more=True, total=40
    )
    window._load_more_retry.click()
    app.processEvents()
    retry_worker = window._remote_load_worker
    assert retry_worker is not None
    retry_worker.gate.set()
    _wait(app, lambda: not retry_worker.isRunning())
    app.processEvents()
    assert len(window.cards) == 25
    window.close()


def test_typing_never_auto_searches_but_button_does(
    app: QApplication,
) -> None:
    window, _ = _window()
    window.search_mode.setCurrentIndex(1)
    calls: list[dict] = []
    window._start_remote_search = lambda **kwargs: calls.append(kwargs)

    window.search_edit.setText("deepseek")
    QTest.qWait(850)
    app.processEvents()
    assert calls == []
    assert window.search_button.text() == "搜索"

    window.search_button.click()
    assert calls == [{"force": True}]
    window.close()


def test_modelscope_source_uses_mirror_for_hf_search(
    app: QApplication, tmp_path: Path
) -> None:
    config = ConfigManager(tmp_path / "settings.json")
    config.save(AppConfig(download_source="modelscope"))
    library = LocalModelManager(base_dir=tmp_path / "models", config=config)
    window = MainWindow(
        auto_scan=False,
        config_manager=config,
        library_manager=library,
    )

    searcher = window._make_remote_searcher()
    try:
        assert searcher.hf_endpoint == HF_MIRROR_ENDPOINT
    finally:
        searcher.close()
        window.close()


def test_long_model_name_is_elided(app: QApplication) -> None:
    full = "Qwen3.8-27B-Coder-Instruct-..." * 5
    label = ElidedLabel(full)
    label.resize(180, 30)
    label.show()
    app.processEvents()

    assert label.full_text == full
    assert label.text().endswith("…")
    assert label.toolTip() == full
    label.close()


def _wait(app: QApplication, predicate, timeout: float = 3.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("等待后台线程结束超时")

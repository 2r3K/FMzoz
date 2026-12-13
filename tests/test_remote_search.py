"""全网搜索数据层测试：全部使用 Mock，不访问真实网络。"""

from __future__ import annotations

import json

import pytest
import requests

from src.core.remote_search import (
    HF_ENDPOINT,
    MODELSCOPE_ENDPOINT,
    NETWORK_ERROR_MESSAGE,
    NoGGUFFilesError,
    RemoteFeed,
    RemotePage,
    RemoteSearchError,
    RemoteSearcher,
    build_search_text,
    detect_tech_tags,
    group_gguf_variants,
    normalise_tech_tags,
    tech_tag_labels,
)


class FakeResponse:
    def __init__(
        self,
        payload,
        *,
        status: int = 200,
        invalid_json: bool = False,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.payload = payload
        self.status_code = status
        self.invalid_json = invalid_json
        self.headers = headers or {}

    def json(self):
        if self.invalid_json:
            raise json.JSONDecodeError("bad", "", 0)
        return self.payload


class FakeSession:
    def __init__(self, responses) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.closed = False
        self.headers: dict[str, str] = {}

    def get(self, url, *, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        if not self._responses:
            raise AssertionError("没有更多 Mock 响应")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self) -> None:
        self.closed = True


class FakeModelScopeApi:
    def __init__(self, files) -> None:
        self.files = files
        self.calls: list[dict] = []

    def get_model_files(self, repo_id, revision="master"):
        self.calls.append({"repo_id": repo_id, "revision": revision})
        if isinstance(self.files, BaseException):
            raise self.files
        return self.files


def _hf_item(index: int, **overrides):
    item = {
        "id": f"org/model-{index}-GGUF",
        "repo_id": f"org/model-{index}-GGUF",
        "downloads": 1000 - index,
        "lastModified": "2026-09-29T15:06:22.000Z",
        "tags": ["gguf", "text-generation", "license:mit"],
        "pipeline_tag": "text-generation",
        "source": "huggingface",
        "source_label": "HuggingFace",
        "last_modified": "2026-09-29T15:06:22.000Z",
    }
    item.update(overrides)
    item["repo_id"] = item["id"]
    return item


def test_hf_search_parses_and_limits_to_20() -> None:
    session = FakeSession([FakeResponse([_hf_item(i) for i in range(30)])])
    searcher = RemoteSearcher(session=session)

    results = searcher.search_hf("qwen")

    assert len(results) == 20
    assert results[0] == {
        "repo_id": "org/model-0-GGUF",
        "downloads": 1000,
        "last_modified": "2026-09-29T15:06:22.000Z",
        "tags": ["gguf", "text-generation", "license:mit"],
        "source": "huggingface",
        "source_label": "HuggingFace",
        "pipeline_tag": "text-generation",
        "tech_tags": ["quantized"],
    }
    call = session.calls[0]
    assert call["url"] == f"{HF_ENDPOINT}/api/models"
    assert call["params"] == {
        "search": "qwen",
        "filter": "gguf",
        "sort": "downloads",
        "direction": -1,
        "limit": 20,
    }
    assert call["timeout"][1] >= 2


def test_hf_search_skips_malformed_entries_and_string_tags() -> None:
    payload = [
        "not-a-dict",
        {"id": "no-slash", "downloads": 1},
        {"id": "org/ok-GGUF", "downloads": "not-int", "tags": "gguf"},
        {"id": "org/no-tags-GGUF"},
    ]
    searcher = RemoteSearcher(session=FakeSession([FakeResponse(payload)]))

    results = searcher.search_hf("ok")

    assert [item["repo_id"] for item in results] == [
        "org/ok-GGUF",
        "org/no-tags-GGUF",
    ]
    assert results[0]["downloads"] == 0
    assert results[0]["tags"] == ["gguf"]
    assert results[0]["last_modified"] == ""


def test_modelscope_search_filters_gguf_and_parses_fields() -> None:
    payload = {
        "success": True,
        "data": {
            "models": [
                {
                    "id": "Qwen/Qwen3-8B-GGUF",
                    "downloads": 12345,
                    "last_modified": "2026-01-02T03:04:05Z",
                    "tags": ["library:gguf", "task:text-generation"],
                },
                {
                    "id": "Qwen/Qwen3-8B",
                    "downloads": 99999,
                    "last_modified": "2026-01-02T03:04:05Z",
                    "tags": ["library:safetensors"],
                },
                {
                    "id": "org/Another-GGUF",
                    "downloads": 5,
                    "tags": [],
                },
            ]
        },
    }
    session = FakeSession([FakeResponse(payload)])
    searcher = RemoteSearcher(session=session)

    results = searcher.search_modelscope("qwen")

    assert [item["repo_id"] for item in results] == [
        "Qwen/Qwen3-8B-GGUF",
        "org/Another-GGUF",
    ]
    assert results[0]["source"] == "modelscope"
    assert results[0]["source_label"] == "ModelScope"
    assert results[0]["downloads"] == 12345
    assert results[0]["last_modified"] == "2026-01-02T03:04:05Z"
    assert "library:gguf" in results[0]["tags"]
    call = session.calls[0]
    assert call["url"] == f"{MODELSCOPE_ENDPOINT}/openapi/v1/models"
    assert call["params"]["search"] == "qwen GGUF"
    assert call["params"]["sort"] == "downloads"
    assert call["params"]["page_size"] == 50
    assert call["params"]["page_number"] == 1


@pytest.mark.parametrize(
    "response",
    [
        requests.Timeout("timed out"),
        requests.ConnectionError("offline"),
        FakeResponse(None, status=500),
        FakeResponse(None, invalid_json=True),
    ],
)
def test_hf_search_network_errors_are_wrapped(response) -> None:
    searcher = RemoteSearcher(session=FakeSession([response]))

    with pytest.raises(RemoteSearchError) as excinfo:
        searcher.search_hf("qwen")

    assert str(excinfo.value)
    assert isinstance(excinfo.value, RemoteSearchError)


def test_network_error_message_is_user_friendly() -> None:
    searcher = RemoteSearcher(
        session=FakeSession([requests.ConnectionError("no network")])
    )

    with pytest.raises(RemoteSearchError, match=NETWORK_ERROR_MESSAGE):
        searcher.search_hf("qwen")


def test_non_list_hf_payload_is_rejected() -> None:
    searcher = RemoteSearcher(session=FakeSession([FakeResponse({"error": "x"})]))

    with pytest.raises(RemoteSearchError, match="无法识别"):
        searcher.search_hf("qwen")


def test_modelscope_empty_and_invalid_payload() -> None:
    empty = RemoteSearcher(
        session=FakeSession([FakeResponse({"data": {"models": []}})])
    )
    assert empty.search_modelscope("qwen") == []

    invalid = RemoteSearcher(session=FakeSession([FakeResponse({"data": []})]))
    with pytest.raises(RemoteSearchError, match="无法识别"):
        invalid.search_modelscope("qwen")


def test_empty_query_returns_empty_without_network() -> None:
    session = FakeSession([])
    searcher = RemoteSearcher(session=session)

    assert searcher.search_hf("   ") == []
    assert searcher.search_modelscope("") == []
    assert session.calls == []


def test_search_all_tolerates_one_source_failure_and_sorts_by_downloads() -> None:
    hf = FakeResponse([_hf_item(0, downloads=10), _hf_item(1, downloads=500)])
    searcher = RemoteSearcher(
        session=FakeSession([hf, FakeResponse(None, status=500)])
    )

    results, errors = searcher.search_all("qwen")

    assert [item["repo_id"] for item in results] == [
        "org/model-1-GGUF",
        "org/model-0-GGUF",
    ]
    assert errors and "ModelScope" in errors[0]


def test_search_all_both_sources_fail_returns_errors() -> None:
    searcher = RemoteSearcher(
        session=FakeSession(
            [
                requests.ConnectionError("offline"),
                requests.Timeout("timeout"),
            ]
        )
    )

    results, errors = searcher.search_all("qwen")

    assert results == []
    assert len(errors) == 2


def test_hf_file_tree_parses_nested_files_and_lfs_size() -> None:
    payload = [
        {"type": "directory", "path": "sub"},
        {
            "type": "file",
            "path": "sub/model.Q4_K_M.gguf",
            "size": 0,
            "lfs": {"size": 4_000_000_000},
        },
        {"type": "file", "path": "README.md", "size": 10},
    ]
    session = FakeSession([FakeResponse(payload)])
    searcher = RemoteSearcher(session=session)

    files = searcher.list_repo_files("huggingface", "org/model-GGUF")

    assert files == [
        {"path": "sub/model.Q4_K_M.gguf", "size": 4_000_000_000},
        {"path": "README.md", "size": 10},
    ]
    call = session.calls[0]
    assert call["url"] == (
        f"{HF_ENDPOINT}/api/models/org/model-GGUF/tree/main"
    )
    assert call["params"] == {"recursive": "true"}


def test_modelscope_file_tree_uses_sdk() -> None:
    api = FakeModelScopeApi(
        [
            {"Path": "model-Q4_K_M.gguf", "Size": 123},
            {"Path": "model-Q8_0.gguf", "Size": 456},
        ]
    )
    searcher = RemoteSearcher(modelscope_api=api)

    files = searcher.list_repo_files("modelscope", "qwen/model-GGUF")

    assert [item["path"] for item in files] == [
        "model-Q4_K_M.gguf",
        "model-Q8_0.gguf",
    ]
    assert files[0]["size"] == 123
    assert api.calls == [{"repo_id": "qwen/model-GGUF", "revision": "master"}]


def test_modelscope_file_tree_error_is_wrapped() -> None:
    searcher = RemoteSearcher(
        modelscope_api=FakeModelScopeApi(requests.ConnectionError("offline"))
    )

    with pytest.raises(RemoteSearchError, match=NETWORK_ERROR_MESSAGE):
        searcher.list_repo_files("modelscope", "qwen/model-GGUF")


def test_gguf_variants_single_and_multiple() -> None:
    single = group_gguf_variants(
        [{"path": "Qwen3-8B-Q4_K_M.gguf", "size": 4_000_000_000}]
    )
    assert len(single) == 1
    assert single[0].quant == "Q4_K_M"
    assert single[0].files == ("Qwen3-8B-Q4_K_M.gguf",)

    multiple = group_gguf_variants(
        [
            {"path": "model-Q4_K_M.gguf", "size": 100},
            {"path": "model-Q8_0.gguf", "size": 200},
            {"path": "README.md", "size": 1},
        ]
    )
    assert [variant.quant for variant in multiple] == ["Q4_K_M", "Q8_0"]
    assert sum(variant.size_bytes for variant in multiple) == 300


def test_gguf_variants_merge_shards() -> None:
    variants = group_gguf_variants(
        [
            {"path": "model-Q4_K_M-00002-of-00002.gguf", "size": 200},
            {"path": "model-Q4_K_M-00001-of-00002.gguf", "size": 100},
            {"path": "model-Q8_0.gguf", "size": 500},
        ]
    )

    assert len(variants) == 2
    sharded = variants[0]
    assert sharded.quant == "Q4_K_M"
    assert sharded.files == (
        "model-Q4_K_M-00001-of-00002.gguf",
        "model-Q4_K_M-00002-of-00002.gguf",
    )
    assert sharded.size_bytes == 300
    assert "2 个分片" in sharded.label


def test_gguf_variants_reject_empty_repo() -> None:
    searcher = RemoteSearcher(
        session=FakeSession(
            [FakeResponse([{"type": "file", "path": "README.md", "size": 1}])]
        )
    )

    with pytest.raises(NoGGUFFilesError):
        searcher.gguf_variants("huggingface", "org/model-GGUF")


def test_invalid_repo_id_is_rejected() -> None:
    searcher = RemoteSearcher(modelscope_api=FakeModelScopeApi([]))

    with pytest.raises(RemoteSearchError, match="不合法"):
        searcher.list_repo_files("modelscope", "../escape")


# --------------------------------------------------------------------------
# 分页 / Infinite Scroll 数据层
# --------------------------------------------------------------------------


def _link(cursor: str) -> str:
    return (
        "<https://huggingface.co/api/models?search=qwen&limit=5"
        f"&cursor={cursor}>; rel=\"next\""
    )


def test_hf_page_uses_link_cursor() -> None:
    first = FakeResponse(
        [_hf_item(0), _hf_item(1)],
        headers={"Link": _link("cursor-abc")},
    )
    second = FakeResponse([_hf_item(2)], headers={})
    session = FakeSession([first, second])
    searcher = RemoteSearcher(session=session)

    page1 = searcher.search_hf_page("qwen", limit=5)
    assert len(page1.items) == 2
    assert page1.has_more is True
    assert page1.next_cursor == "cursor-abc"

    page2 = searcher.search_hf_page(
        "qwen", limit=5, cursor=page1.next_cursor
    )
    assert len(page2.items) == 1
    assert page2.has_more is False
    assert session.calls[0]["params"]["limit"] == 5
    assert session.calls[1]["params"]["cursor"] == "cursor-abc"


def test_modelscope_page_number_and_gguf_query() -> None:
    payload = {
        "data": {
            "models": [
                {
                    "id": f"org/model-{i}-GGUF",
                    "downloads": 100 - i,
                    "tags": ["library:gguf"],
                }
                for i in range(50)
            ],
            "total_count": 120,
        }
    }
    session = FakeSession([FakeResponse(payload)])
    searcher = RemoteSearcher(session=session)

    page = searcher.search_modelscope_page("qwen", limit=5, page=2)

    assert page.has_more is True
    assert page.next_page == 3
    assert len(page.items) == 50
    call = session.calls[0]
    assert call["params"] == {
        "search": "qwen GGUF",
        "sort": "downloads",
        "page_size": 50,
        "page_number": 2,
    }


def test_hf_tag_query_composes_keyword_and_tags() -> None:
    session = FakeSession([FakeResponse([])])
    searcher = RemoteSearcher(session=session)

    searcher.search_hf("Qwen", tech_tags=("distill", "lora"))

    params = session.calls[0]["params"]
    assert params["search"] == "Qwen distill lora"
    assert params["filter"] == "gguf"


def test_modelscope_tag_query_composes_keyword_and_tags() -> None:
    session = FakeSession([FakeResponse({"data": {"models": []}})])
    searcher = RemoteSearcher(session=session)

    searcher.search_modelscope("Qwen", tech_tags=("distill", "instruct"))

    params = session.calls[0]["params"]
    assert params["search"] == "Qwen distill instruct GGUF"


def test_chinese_tag_labels_are_accepted_and_synonyms_collapse() -> None:
    assert normalise_tech_tags(("蒸馏", "LoRA微调", "量化", "量化")) == (
        "distill",
        "lora",
        "quantized",
    )
    assert build_search_text("Qwen", ("蒸馏", "LoRA微调")) == "Qwen distill lora"
    assert tech_tag_labels(("distill", "lora")) == ("蒸馏", "LoRA微调")


def test_no_tags_keeps_legacy_search_text() -> None:
    assert build_search_text("Qwen") == "Qwen"
    assert build_search_text("Qwen", source="modelscope") == "Qwen GGUF"


def test_detect_tech_tags_from_repo_name_and_api_tags() -> None:
    detected = detect_tech_tags(
        "org/Qwen3-8B-Distill-LoRA-Instruct-GGUF",
        ["gguf", "text-generation"],
    )
    assert detected == ("distill", "quantized", "lora", "instruct")

    assert detect_tech_tags("org/Model-Pruned-Sparse", ["sparse"]) == (
        "pruned",
    )
    assert detect_tech_tags("org/Model-Full-Finetune", ["full-finetune"]) == (
        "full_finetune",
    )
    assert detect_tech_tags("org/ChatGLM", []) == ()


class _TagRecordingSearcher:
    def __init__(self) -> None:
        self.hf_calls: list[dict] = []
        self.ms_calls: list[dict] = []

    def search_hf_page(self, query, **kwargs):
        self.hf_calls.append({"query": query, **kwargs})
        return RemotePage()

    def search_modelscope_page(self, query, **kwargs):
        self.ms_calls.append({"query": query, **kwargs})
        return RemotePage()

    def close(self):
        pass


def test_feed_forwards_selected_tags_to_both_sources() -> None:
    searcher = _TagRecordingSearcher()
    feed = RemoteFeed(searcher, "Qwen", tech_tags=("distill", "lora"))

    feed.initial()

    assert searcher.hf_calls[0]["tech_tags"] == ("distill", "lora")
    assert searcher.ms_calls[0]["tech_tags"] == ("distill", "lora")


class _FakeFeedSearcher:
    def __init__(self) -> None:
        self.hf_calls: list[dict] = []
        self.ms_calls: list[dict] = []
        self.fail_load = False
        self.closed = False
        self.hf_pages = [
            RemotePage(
                items=tuple(
                    _hf_item(i, id=f"hf/model-{i}-GGUF", downloads=1000 - i)
                    for i in range(20)
                ),
                has_more=True,
                next_cursor="c1",
            ),
            RemotePage(
                items=tuple(
                    _hf_item(i, id=f"hf/new-{i}-GGUF", downloads=500 - i)
                    for i in range(5)
                ),
                has_more=True,
                next_cursor="c2",
            ),
        ]
        self.ms_pages = [
            RemotePage(
                items=tuple(
                    {
                        "repo_id": f"ms/model-{i}-GGUF",
                        "downloads": 400 - i,
                        "last_modified": "",
                        "tags": ["library:gguf"],
                        "source": "modelscope",
                        "source_label": "ModelScope",
                        "pipeline_tag": "",
                    }
                    for i in range(20)
                ),
                has_more=True,
                next_page=2,
            ),
            RemotePage(
                items=tuple(
                    {
                        "repo_id": f"ms/new-{i}-GGUF",
                        "downloads": 100 - i,
                        "last_modified": "",
                        "tags": ["library:gguf"],
                        "source": "modelscope",
                        "source_label": "ModelScope",
                        "pipeline_tag": "",
                    }
                    for i in range(5)
                ),
                has_more=False,
                next_page=None,
            ),
        ]

    def search_hf_page(self, query, *, limit=20, cursor=None):
        self.hf_calls.append({"limit": limit, "cursor": cursor})
        if cursor is not None and self.fail_load:
            raise RemoteSearchError("offline")
        return self.hf_pages.pop(0) if self.hf_pages else RemotePage()

    def search_modelscope_page(self, query, *, limit=20, page=1):
        self.ms_calls.append({"limit": limit, "page": page})
        if page > 1 and self.fail_load:
            raise RemoteSearchError("offline")
        return self.ms_pages.pop(0) if self.ms_pages else RemotePage()

    def close(self) -> None:
        self.closed = True


def test_feed_initial_20_then_five_per_load() -> None:
    searcher = _FakeFeedSearcher()
    feed = RemoteFeed(searcher, "qwen", initial_size=20, load_size=5)

    first = feed.initial()
    assert len(first.items) == 20
    assert first.total == 40
    assert first.has_more is True
    assert searcher.hf_calls == [{"limit": 20, "cursor": None}]
    assert searcher.ms_calls == [{"limit": 20, "page": 1}]

    more = feed.load_more()
    assert len(more.items) == 5
    assert len(feed._all) == 50
    assert feed.shown == 25
    assert searcher.hf_calls[-1] == {"limit": 5, "cursor": "c1"}
    assert searcher.ms_calls[-1] == {"limit": 5, "page": 2}
    assert more.has_more is True


def test_feed_load_failure_does_not_advance_or_lose_items() -> None:
    searcher = _FakeFeedSearcher()
    feed = RemoteFeed(searcher, "qwen", initial_size=20, load_size=5)
    feed.initial()
    before = list(feed._all)
    searcher.fail_load = True

    with pytest.raises(RemoteSearchError):
        feed.load_more()

    assert feed._all == before
    assert feed.shown == 20

    searcher.fail_load = False
    more = feed.load_more()
    assert len(more.items) == 5
    assert feed.shown == 25


def test_feed_exhausted_has_no_more() -> None:
    class _Exhausted:
        def search_hf_page(self, query, *, limit=20, cursor=None):
            return RemotePage(items=(_hf_item(0, id="hf/only-GGUF"),), has_more=False)

        def search_modelscope_page(self, query, *, limit=20, page=1):
            return RemotePage(items=(), has_more=False)

        def close(self):
            pass

    feed = RemoteFeed(_Exhausted(), "qwen")
    page = feed.initial()

    assert len(page.items) == 1
    assert page.has_more is False
    assert feed.has_more is False

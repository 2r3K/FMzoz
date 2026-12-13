"""V2.0.0.x 云端 API 引擎测试（全部 Mock，不访问网络）。"""

from __future__ import annotations

import json

import pytest
import requests

from src.core.cloud_engine import (
    CloudAuthError,
    CloudConnectionError,
    CloudEngine,
    CloudResponseError,
    CloudTimeoutError,
)


class FakeResponse:
    def __init__(
        self,
        *,
        status: int = 200,
        payload=None,
        lines=None,
        invalid_json: bool = False,
    ) -> None:
        self.status_code = status
        self._payload = payload
        self._lines = list(lines or [])
        self._invalid_json = invalid_json
        self.closed = False

    def json(self):
        if self._invalid_json:
            raise json.JSONDecodeError("bad", "", 0)
        return self._payload

    def iter_lines(self, decode_unicode: bool = True):
        for line in self._lines:
            yield line

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, response=None, error=None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict] = []
        self.closed = False

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response

    def close(self) -> None:
        self.closed = True


def _sse_lines(*texts: str):
    lines = []
    for text in texts:
        lines.append(
            "data: "
            + json.dumps(
                {"choices": [{"delta": {"content": text}}]},
                ensure_ascii=False,
            )
        )
        lines.append("")
    lines.append("data: [DONE]")
    return lines


def test_stream_generate_parses_sse_and_request_body() -> None:
    response = FakeResponse(lines=_sse_lines("你", "好"))
    session = FakeSession(response)
    engine = CloudEngine(
        "https://api.deepseek.com/v1/",
        "sk-secret",
        "deepseek-chat",
        session=session,
    )

    result = list(
        engine.stream_generate(
            [{"role": "user", "content": "hello"}],
            max_tokens=64,
        )
    )

    assert result == ["你", "好"]
    call = session.calls[0]
    assert call["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert call["stream"] is True
    assert call["json"]["model"] == "deepseek-chat"
    assert call["json"]["stream"] is True
    assert call["json"]["max_tokens"] == 64
    assert call["headers"]["Authorization"] == "Bearer sk-secret"
    assert response.closed is True


def test_stream_cancel_stops_after_current_chunk() -> None:
    response = FakeResponse(lines=_sse_lines("第一段", "第二段"))
    engine = CloudEngine(
        "https://api.example.com/v1",
        "sk-secret",
        "model",
        session=FakeSession(response),
    )

    iterator = engine.stream_generate([{"role": "user", "content": "hi"}])
    assert next(iterator) == "第一段"
    engine.cancel()
    assert list(iterator) == []


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, CloudAuthError),
        (403, CloudAuthError),
        (500, CloudResponseError),
    ],
)
def test_stream_http_errors_are_safe(status, expected) -> None:
    engine = CloudEngine(
        "https://api.example.com/v1",
        "sk-secret",
        "model",
        session=FakeSession(FakeResponse(status=status)),
    )

    with pytest.raises(expected) as excinfo:
        list(engine.stream_generate([{"role": "user", "content": "hi"}]))

    assert "sk-secret" not in str(excinfo.value)


def test_timeout_is_wrapped_without_key() -> None:
    engine = CloudEngine(
        "https://api.example.com/v1",
        "sk-secret",
        "model",
        session=FakeSession(error=requests.Timeout("slow")),
    )

    with pytest.raises(CloudTimeoutError) as excinfo:
        list(engine.stream_generate([{"role": "user", "content": "hi"}]))

    assert "sk-secret" not in str(excinfo.value)


def test_connection_error_is_wrapped() -> None:
    engine = CloudEngine(
        "https://api.example.com/v1",
        "sk-secret",
        "model",
        session=FakeSession(error=requests.ConnectionError("offline")),
    )

    with pytest.raises(CloudConnectionError):
        list(engine.stream_generate([{"role": "user", "content": "hi"}]))


def test_fetch_models_parses_ids_and_auth() -> None:
    payload = {
        "data": [
            {"id": "deepseek-chat"},
            {"id": "deepseek-reasoner"},
            "custom-model",
            {"id": "deepseek-chat"},
        ]
    }
    session = FakeSession(FakeResponse(payload=payload))
    models = CloudEngine.fetch_models(
        "https://api.deepseek.com/v1/",
        "sk-secret",
        session=session,
    )

    assert models == ["deepseek-chat", "deepseek-reasoner", "custom-model"]
    call = session.calls[0]
    assert call["url"] == "https://api.deepseek.com/v1/models"
    assert call["headers"]["Authorization"] == "Bearer sk-secret"


def test_fetch_models_auth_error_does_not_leak_key() -> None:
    engine_error = None
    try:
        CloudEngine.fetch_models(
            "https://api.example.com/v1",
            "sk-secret",
            session=FakeSession(FakeResponse(status=401)),
        )
    except CloudAuthError as exc:
        engine_error = exc

    assert engine_error is not None
    assert "sk-secret" not in str(engine_error)


def test_fetch_models_invalid_payload() -> None:
    with pytest.raises(CloudResponseError):
        CloudEngine.fetch_models(
            "https://api.example.com/v1",
            "sk-secret",
            session=FakeSession(FakeResponse(payload={"data": "bad"})),
        )


def test_generate_wrapper_adds_system_prompt_and_joins() -> None:
    response = FakeResponse(lines=_sse_lines("译", "文"))
    engine = CloudEngine(
        "https://api.example.com/v1",
        "sk-secret",
        "model",
        session=FakeSession(response),
    )

    text = engine.generate(
        messages=[{"role": "user", "content": "hello"}],
        system_prompt="翻译",
    )

    assert text == "译文"


def test_repr_redacts_api_key() -> None:
    engine = CloudEngine(
        "https://api.example.com/v1",
        "sk-secret",
        "model",
        session=FakeSession(),
    )

    assert "sk-secret" not in repr(engine)
    assert "redacted" in repr(engine)

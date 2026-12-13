r"""OpenAI 兼容的云端大模型引擎（SSE 流式输出 + 模型列表）。

安全约定
========
- API Key 只放在 ``Authorization`` 请求头里，不拼 URL；
- 任何异常信息、``repr``、日志都不包含 Key；
- UI 层负责把 Key 写进本地配置（落盘时做 Base64 混淆）。
"""

from __future__ import annotations

import json
import threading
from typing import Any, Iterator, Mapping, Sequence

import requests

__all__ = [
    "CloudAuthError",
    "CloudConnectionError",
    "CloudEngine",
    "CloudEngineError",
    "CloudResponseError",
    "CloudTimeoutError",
]


class CloudEngineError(RuntimeError):
    """云端 API 调用失败；消息可直接展示给用户，且不含 API Key。"""


class CloudAuthError(CloudEngineError):
    """401 / 403：Key 无效或没有权限。"""


class CloudTimeoutError(CloudEngineError):
    """连接或读取超时。"""


class CloudConnectionError(CloudEngineError):
    """网络不可达、TLS、代理等连接错误。"""


class CloudResponseError(CloudEngineError):
    """HTTP 4xx/5xx 或返回格式异常。"""


def _normalise_base(base_url: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    if not base:
        raise CloudEngineError("请先在设置中填写云端 API Base URL")
    if not base.lower().startswith(("http://", "https://")):
        raise CloudEngineError("云端 API Base URL 必须以 http:// 或 https:// 开头")
    return base


def _headers(api_key: str) -> dict[str, str]:
    key = (api_key or "").strip()
    if not key:
        raise CloudAuthError("请先在设置中填写云端 API Key")
    return {
        "Authorization": f"Bearer {key}",
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
        "User-Agent": "FMzoz/1.5",
    }


def _status_error(status: int) -> CloudEngineError:
    if status in (401, 403):
        return CloudAuthError(f"API Key 无效或没有权限（HTTP {status}）")
    if status == 429:
        return CloudResponseError("云端 API 请求过于频繁（HTTP 429），请稍后重试")
    if status >= 500:
        return CloudResponseError(f"云端服务暂时不可用（HTTP {status}）")
    return CloudResponseError(f"云端 API 返回错误（HTTP {status}）")


def _delta_text(payload: Any) -> str:
    """从一个 SSE JSON 对象里取 ``choices[0].delta.content``。"""
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    delta = first.get("delta")
    if isinstance(delta, dict):
        content = delta.get("content")
        if isinstance(content, str):
            return content
    # 少数兼容实现直接返回 message.content，不返回 delta。
    message = first.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content
    return ""


class CloudEngine:
    """调用 OpenAI 兼容的 ``/chat/completions`` 与 ``/models``。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        *,
        timeout: float = 90.0,
        session: Any | None = None,
    ) -> None:
        self.base_url = _normalise_base(base_url)
        self.api_key = (api_key or "").strip()
        self.model_name = (model_name or "").strip()
        self.timeout = max(5.0, float(timeout))
        self._session = session
        self._response: Any | None = None
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"CloudEngine(base_url={self.base_url!r}, "
            f"model_name={self.model_name!r}, api_key=<redacted>)"
        )

    def _get_session(self):
        if self._session is None:
            self._session = requests.Session()
        return self._session

    def cancel(self) -> None:
        """取消当前流式请求；下一次读取 SSE 时立即结束。"""
        self._cancel.set()
        with self._lock:
            response = self._response
        if response is not None:
            try:
                response.close()
            except Exception:  # noqa: BLE001 - 取消时的关闭错误忽略
                pass

    def stream_generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> Iterator[str]:
        """SSE 流式请求 ``/chat/completions``，逐段 yield 文本。"""
        self._cancel.clear()
        if not self.model_name:
            raise CloudEngineError("请先在设置中选择一个云端模型")
        if not messages:
            raise CloudEngineError("消息不能为空")

        headers = _headers(self.api_key)
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": [dict(message) for message in messages],
            "stream": True,
            "temperature": float(temperature),
        }
        if max_tokens is not None:
            body["max_tokens"] = max(1, int(max_tokens))

        session = self._get_session()
        try:
            response = session.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=body,
                stream=True,
                timeout=(5.0, float(timeout or self.timeout)),
            )
        except requests.Timeout as exc:
            raise CloudTimeoutError("云端请求超时，请检查网络后重试") from exc
        except (requests.ConnectionError, requests.RequestException, OSError) as exc:
            raise CloudConnectionError(
                "无法连接云端 API，请检查 Base URL、网络或代理"
            ) from exc

        status = int(getattr(response, "status_code", 200))
        if status >= 400:
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass
            raise _status_error(status)

        with self._lock:
            self._response = response
        try:
            try:
                lines = response.iter_lines(decode_unicode=True)
            except TypeError:  # 兼容只接受 bytes 的假 session
                lines = response.iter_lines()
            for raw in lines:
                if self._cancel.is_set():
                    return
                if raw is None:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                line = str(raw).strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                text = _delta_text(payload)
                if text:
                    yield text
        except requests.Timeout as exc:
            raise CloudTimeoutError("云端响应超时，请稍后重试") from exc
        except (requests.ConnectionError, requests.RequestException, OSError) as exc:
            raise CloudConnectionError("云端连接中断，请检查网络后重试") from exc
        finally:
            with self._lock:
                self._response = None
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass

    def generate(
        self,
        prompt: str = "",
        stream: bool = False,
        *,
        messages: Sequence[Mapping[str, str]] | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.7,
        **_: Any,
    ) -> str:
        """兼容本地引擎的便捷接口，供工具集翻译直接复用。"""
        request_messages: list[dict[str, str]] = [
            dict(message) for message in (messages or [])
        ]
        system = (system_prompt or "").strip()
        if system:
            request_messages.insert(0, {"role": "system", "content": system})
        if prompt and not request_messages:
            request_messages.append({"role": "user", "content": prompt})
        return "".join(
            self.stream_generate(
                request_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        )

    @staticmethod
    def fetch_models(
        base_url: str,
        api_key: str,
        *,
        timeout: float = 15.0,
        session: Any | None = None,
    ) -> list[str]:
        """请求 ``/models``，返回模型 id 列表（保持服务端顺序）。"""
        base = _normalise_base(base_url)
        key = (api_key or "").strip()
        if not key:
            raise CloudAuthError("请先在设置中填写云端 API Key")

        client = session or requests.Session()
        try:
            response = client.get(
                f"{base}/models",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Accept": "application/json",
                    "User-Agent": "FMzoz/1.5",
                },
                timeout=(5.0, float(timeout)),
            )
        except requests.Timeout as exc:
            raise CloudTimeoutError("连接云端 API 超时，请检查网络后重试") from exc
        except (requests.ConnectionError, requests.RequestException, OSError) as exc:
            raise CloudConnectionError(
                "无法连接云端 API，请检查 Base URL、网络或代理"
            ) from exc

        status = int(getattr(response, "status_code", 200))
        if status >= 400:
            raise _status_error(status)
        try:
            payload = response.json()
        except Exception as exc:  # noqa: BLE001 - 网关 HTML / 空响应
            raise CloudResponseError("云端返回了无法识别的模型列表") from exc
        if isinstance(payload, dict):
            raw_models = payload.get("data")
            if raw_models is None:
                raw_models = payload.get("models")
        elif isinstance(payload, list):
            raw_models = payload
        else:
            raw_models = None

        if not isinstance(raw_models, list):
            raise CloudResponseError("云端返回了无法识别的模型列表")
        models: list[str] = []
        for item in raw_models:
            if isinstance(item, str):
                model_id = item.strip()
            elif isinstance(item, dict):
                model_id = str(item.get("id") or item.get("name") or "").strip()
            else:
                model_id = ""
            if model_id and model_id not in models:
                models.append(model_id)
        if not models:
            raise CloudResponseError("云端没有返回可用模型")
        return models

    def close(self) -> None:
        self.cancel()
        session = self._session
        self._session = None
        if session is not None:
            try:
                session.close()
            except Exception:  # noqa: BLE001
                pass

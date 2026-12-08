#!/usr/bin/env python3
r"""全网搜索网络自检 / 自动修复。

用途
----
其他用户遇到“HuggingFace 网络请求失败”时，通常不是代码问题，而是：

1. 设置里的下载源是 ModelScope，但旧逻辑误用了 huggingface.co；
2. hf-mirror.com / huggingface.co 其中一个不可达；
3. 本地代理端口没启动、被占用或被防火墙拦截。

本脚本会实测三个端点，自动选择可用的 HuggingFace 搜索端点并写回配置。
默认只诊断；加 ``--fix`` 才会修改配置。Windows 可直接双击
``scripts/fix_network.bat``。

示例
----
    python scripts/network_doctor.py
    python scripts/network_doctor.py --fix
    python scripts/network_doctor.py --fix --json
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Mapping
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import (  # noqa: E402
    DOWNLOAD_SOURCE_HF_MIRROR,
    DOWNLOAD_SOURCE_HF_OFFICIAL,
    DOWNLOAD_SOURCE_MODELSCOPE,
    ConfigManager,
)

__all__ = [
    "EndpointProbe",
    "ProxyInfo",
    "apply_fix",
    "choose_download_source",
    "inspect_proxies",
    "is_local_port_open",
    "main",
    "probe_endpoint",
]

TIMEOUT = 8.0
USER_AGENT = "FMzoz-NetworkDoctor/1.0"

ENDPOINTS = (
    (
        "hf-mirror",
        "HuggingFace 国内镜像",
        "https://hf-mirror.com/api/models?search=qwen&filter=gguf&limit=1",
    ),
    (
        "hf-official",
        "HuggingFace 官方",
        "https://huggingface.co/api/models?search=qwen&filter=gguf&limit=1",
    ),
    (
        "modelscope",
        "ModelScope 魔搭",
        "https://modelscope.cn/openapi/v1/models?search=qwen&page_size=1",
    ),
)


@dataclass(frozen=True)
class EndpointProbe:
    key: str
    label: str
    url: str
    ok: bool
    status: int = 0
    latency_ms: int = 0
    error: str = ""


@dataclass(frozen=True)
class ProxyInfo:
    env_key: str
    value: str
    host: str
    port: int
    local: bool
    reachable: bool | None = None

    @property
    def issue(self) -> bool:
        return self.local and self.reachable is False


def _has_proxy_env() -> bool:
    return any(
        os.environ.get(key)
        for key in (
            "HTTPS_PROXY",
            "https_proxy",
            "HTTP_PROXY",
            "http_proxy",
            "ALL_PROXY",
            "all_proxy",
        )
    )


def probe_endpoint(
    key: str,
    label: str,
    url: str,
    *,
    timeout: float = TIMEOUT,
) -> EndpointProbe:
    """发一个很小的 GET，确认端点是否可访问。"""
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    started = time.monotonic()
    # 没有代理时先探 TCP 443，端口被防火墙挡住可以 4 秒内失败，
    # 不必等 urllib 的整段超时。
    if not _has_proxy_env():
        parsed = urlparse(url)
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        try:
            with socket.create_connection(
                (host, port), timeout=min(4.0, timeout)
            ):
                pass
        except OSError as exc:
            elapsed = int((time.monotonic() - started) * 1000)
            return EndpointProbe(
                key=key,
                label=label,
                url=url,
                ok=False,
                latency_ms=elapsed,
                error=f"TCP {host}:{port} 不可达: {exc}",
            )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read(512)
            status = int(getattr(response, "status", 200) or 200)
            elapsed = int((time.monotonic() - started) * 1000)
            return EndpointProbe(
                key=key,
                label=label,
                url=url,
                ok=200 <= status < 400,
                status=status,
                latency_ms=elapsed,
            )
    except urllib.error.HTTPError as exc:
        elapsed = int((time.monotonic() - started) * 1000)
        return EndpointProbe(
            key=key,
            label=label,
            url=url,
            ok=False,
            status=int(exc.code),
            latency_ms=elapsed,
            error=f"HTTP {exc.code}",
        )
    except Exception as exc:  # noqa: BLE001 - 网络诊断必须覆盖所有异常
        elapsed = int((time.monotonic() - started) * 1000)
        return EndpointProbe(
            key=key,
            label=label,
            url=url,
            ok=False,
            latency_ms=elapsed,
            error=f"{type(exc).__name__}: {exc}",
        )


def is_local_port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def inspect_proxies(
    environ: Mapping[str, str] | None = None,
    *,
    port_checker: Callable[[str, int], bool] = is_local_port_open,
) -> list[ProxyInfo]:
    """检查代理环境变量；本地代理端口未监听时给出明确告警。"""
    env = os.environ if environ is None else environ
    keys = (
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
    )
    seen: set[str] = set()
    results: list[ProxyInfo] = []
    for key in keys:
        raw = str(env.get(key) or "").strip()
        if not raw or raw in seen:
            continue
        seen.add(raw)
        parsed = urlparse(raw if "://" in raw else f"http://{raw}")
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        local = host.lower() in {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
        reachable = port_checker(host, port) if local else None
        results.append(
            ProxyInfo(
                env_key=key,
                value=raw,
                host=host,
                port=port,
                local=local,
                reachable=reachable,
            )
        )
    return results


def choose_download_source(
    mirror_ok: bool,
    official_ok: bool,
    current: str = "",
) -> str | None:
    """选择能恢复 HF 搜索的下载源；两个 HF 都不可达时返回 None。"""
    current = (current or "").strip()
    if current == DOWNLOAD_SOURCE_MODELSCOPE:
        # ModelScope 用户的全网搜索已经走 hf-mirror；镜像可用时不需要改设置。
        if mirror_ok:
            return DOWNLOAD_SOURCE_MODELSCOPE
        if official_ok:
            return DOWNLOAD_SOURCE_HF_OFFICIAL
        return DOWNLOAD_SOURCE_MODELSCOPE
    if current == DOWNLOAD_SOURCE_HF_MIRROR and mirror_ok:
        return DOWNLOAD_SOURCE_HF_MIRROR
    if current == DOWNLOAD_SOURCE_HF_OFFICIAL and official_ok:
        return DOWNLOAD_SOURCE_HF_OFFICIAL
    if mirror_ok:
        return DOWNLOAD_SOURCE_HF_MIRROR
    if official_ok:
        return DOWNLOAD_SOURCE_HF_OFFICIAL
    return None


def apply_fix(
    source: str,
    *,
    config_path: str | os.PathLike[str] | None = None,
) -> tuple[str, str, Path]:
    """把推荐源写入配置，保留模型路径/手动目录等其它设置。"""
    manager = ConfigManager(config_path)
    current = manager.load()
    old = current.download_source
    updated = replace(
        current,
        download_source=source,
        use_mirror=source == DOWNLOAD_SOURCE_HF_MIRROR,
    )
    path = manager.save(updated)
    return old, updated.download_source, path


def _print_report(
    probes: list[EndpointProbe],
    proxies: list[ProxyInfo],
    selected: str | None,
    current: str,
    fixed: tuple[str, str, Path] | None,
) -> None:
    print("FMzoz 全网搜索网络自检")
    print("=" * 52)
    for probe in probes:
        mark = "OK  " if probe.ok else "FAIL"
        detail = f"{probe.latency_ms} ms"
        if probe.status:
            detail += f" · HTTP {probe.status}"
        if probe.error:
            detail += f" · {probe.error}"
        print(f"[{mark}] {probe.label:<18} {detail}")
    print("-" * 52)
    if not proxies:
        print("代理：未检测到 HTTP(S)_PROXY / ALL_PROXY")
    else:
        for proxy in proxies:
            if proxy.local and proxy.reachable is False:
                print(
                    f"[WARN] {proxy.env_key}={proxy.value} → "
                    f"{proxy.host}:{proxy.port} 未监听，可能是代理未启动或端口冲突"
                )
            elif proxy.local:
                print(
                    f"[OK]   {proxy.env_key}={proxy.value} → "
                    f"本地端口 {proxy.port} 可连接"
                )
            else:
                print(f"[INFO] {proxy.env_key}={proxy.value}（非本地代理）")
    print("-" * 52)
    print(f"当前下载源：{current}")
    if selected is None:
        print("HuggingFace 两个端点均不可达；暂不修改设置。")
        print("建议：检查代理/防火墙，或先用 ModelScope 结果。")
    elif fixed is not None:
        old, new, path = fixed
        print(f"已自动调整：{old} → {new}")
        print(f"配置已写入：{path}")
        print("重启 FMzoz 后生效（设置页也会显示新下载源）。")
    elif selected == current:
        print(f"当前源可用，无需调整：{selected}")
    else:
        print(f"建议切换到：{selected}")
        print("如需自动修复，请运行：python scripts/network_doctor.py --fix")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FMzoz 全网搜索网络自检 / 自动修复")
    parser.add_argument(
        "--fix",
        action="store_true",
        help="把可用的 HuggingFace 源写入 settings.json",
    )
    parser.add_argument(
        "--json", action="store_true", help="输出 JSON，便于自动化调用"
    )
    parser.add_argument(
        "--timeout", type=float, default=TIMEOUT, help="单次探测超时秒数"
    )
    parser.add_argument(
        "--config", default=None, help="自定义 settings.json 路径（测试用）"
    )
    args = parser.parse_args(argv)

    manager = ConfigManager(args.config)
    current = manager.load().download_source
    probes = [
        probe_endpoint(key, label, url, timeout=max(2.0, args.timeout))
        for key, label, url in ENDPOINTS
    ]
    by_key = {probe.key: probe.ok for probe in probes}
    proxies = inspect_proxies()
    selected = choose_download_source(
        by_key.get("hf-mirror", False),
        by_key.get("hf-official", False),
        current,
    )
    fixed = None
    if args.fix and selected is not None and selected != current:
        fixed = apply_fix(selected, config_path=args.config)

    if args.json:
        payload = {
            "current_source": current,
            "recommended_source": selected,
            "fixed": fixed is not None,
            "config_path": str(manager.config_path),
            "probes": [asdict(probe) for probe in probes],
            "proxies": [asdict(proxy) for proxy in proxies],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_report(probes, proxies, selected, current, fixed)

    if selected is None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

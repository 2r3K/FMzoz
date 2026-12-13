r"""云端服务商预设与自定义槽位（纯数据层，不依赖 GUI）。

设置页的“服务提供商”下拉框、配置迁移和 API Base URL 自动填充都从这里取
唯一事实来源。所有预设均为 OpenAI 兼容接口，但各自的 Base URL 不同，因此
用户只需要选择厂商，程序即可填入正确的地址。

自定义槽位固定为 ``custom_1`` ~ ``custom_5``。它们本身没有默认地址，用户
填写的 URL 会按槽位分别保存在配置中，切换槽位或重启软件后都能恢复。
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CUSTOM_SLOT_KEYS",
    "CUSTOM_SLOT_LABELS",
    "DEFAULT_PROVIDER_KEY",
    "PRESET_PROVIDERS",
    "PROVIDERS",
    "PROVIDER_KEYS",
    "CloudProvider",
    "all_providers",
    "default_base_url",
    "find_provider_by_base",
    "get_provider",
    "is_custom_provider",
    "is_preset_provider",
    "normalize_provider_key",
    "provider_choices",
    "provider_label",
]

DEFAULT_PROVIDER_KEY = "deepseek"
CUSTOM_SLOT_KEYS = tuple(f"custom_{index}" for index in range(1, 6))
CUSTOM_SLOT_LABELS = tuple(
    f"自定义 {index}" for index in range(1, 6)
)


@dataclass(frozen=True)
class CloudProvider:
    """一个云端服务商选项。"""

    key: str
    label: str
    base_url: str
    console_url: str = ""
    is_custom: bool = False

    @property
    def is_preset(self) -> bool:
        return not self.is_custom


PRESET_PROVIDERS: tuple[CloudProvider, ...] = (
    CloudProvider(
        key="deepseek",
        label="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        console_url="https://platform.deepseek.com/api_keys",
    ),
    CloudProvider(
        key="zhipu",
        label="智谱 AI (GLM)",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        console_url="https://open.bigmodel.cn/usercenter/apikeys",
    ),
    CloudProvider(
        key="moonshot",
        label="月之暗面 (Kimi)",
        base_url="https://api.moonshot.cn/v1",
        console_url="https://platform.moonshot.cn/console/api-keys",
    ),
    CloudProvider(
        key="minimax",
        label="MiniMax",
        base_url="https://api.minimax.chat/v1",
        console_url="https://platform.minimaxi.com/user-center/basic-information/interface-key",
    ),
    CloudProvider(
        key="dashscope",
        label="阿里云百炼 (通义千问)",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        console_url="https://bailian.console.aliyun.com/",
    ),
    CloudProvider(
        key="volcengine",
        label="火山引擎 (字节豆包)",
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        console_url="https://console.volcengine.com/ark",
    ),
    CloudProvider(
        key="qianfan",
        label="百度千帆 (文心一言)",
        base_url="https://qianfan.baidubce.com/v2",
        console_url=(
            "https://console.bce.baidu.com/qianfan/ais/console/"
            "applicationConsole/application"
        ),
    ),
)

CUSTOM_PROVIDERS: tuple[CloudProvider, ...] = tuple(
    CloudProvider(
        key=key,
        label=label,
        base_url="",
        is_custom=True,
    )
    for key, label in zip(CUSTOM_SLOT_KEYS, CUSTOM_SLOT_LABELS)
)

PROVIDERS: tuple[CloudProvider, ...] = PRESET_PROVIDERS + CUSTOM_PROVIDERS
PROVIDER_KEYS: tuple[str, ...] = tuple(provider.key for provider in PROVIDERS)
_PROVIDER_MAP: dict[str, CloudProvider] = {
    provider.key: provider for provider in PROVIDERS
}
_PRESET_BY_BASE: dict[str, CloudProvider] = {
    provider.base_url.rstrip("/"): provider for provider in PRESET_PROVIDERS
}


def all_providers() -> tuple[CloudProvider, ...]:
    """返回下拉框显示顺序：7 个预设 + 5 个自定义槽位。"""
    return PROVIDERS


def provider_choices() -> tuple[tuple[str, str], ...]:
    """返回 ``(key, label)``，便于 UI 直接填充 QComboBox。"""
    return tuple((provider.key, provider.label) for provider in PROVIDERS)


def get_provider(key: str | None) -> CloudProvider | None:
    """按 key 查找服务商；未知 key 返回 ``None``。"""
    if not isinstance(key, str):
        return None
    return _PROVIDER_MAP.get(key.strip().lower())


def normalize_provider_key(value: str | None) -> str:
    """把任意字符串收敛成合法 provider key；未知值返回空串。"""
    provider = get_provider(value)
    return provider.key if provider is not None else ""


def provider_label(key: str | None) -> str:
    provider = get_provider(key)
    return provider.label if provider is not None else ""


def is_custom_provider(key: str | None) -> bool:
    provider = get_provider(key)
    return bool(provider is not None and provider.is_custom)


def is_preset_provider(key: str | None) -> bool:
    provider = get_provider(key)
    return bool(provider is not None and provider.is_preset)


def find_provider_by_base(base_url: str | None) -> CloudProvider | None:
    """按 Base URL 反查预设厂商（兼容旧配置迁移）。"""
    if not isinstance(base_url, str):
        return None
    normalized = base_url.strip().rstrip("/")
    if not normalized:
        return None
    return _PRESET_BY_BASE.get(normalized)


def default_base_url(provider_key: str | None = None) -> str:
    """预设厂商的固定地址；自定义槽位返回空串。"""
    provider = get_provider(provider_key or DEFAULT_PROVIDER_KEY)
    return provider.base_url if provider is not None else ""

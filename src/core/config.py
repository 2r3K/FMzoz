r"""用户设置持久化（纯逻辑层，不 import 任何 GUI 代码）。

设置文件固定保存在应用配置目录的 ``configs`` 子目录中：

    %LOCALAPPDATA%\fmzoz\configs\settings.json

之所以不放在模型目录下，是因为 ``model_save_path`` 本身就是配置项，
放在模型目录会产生“配置跟着模型目录跑”的循环依赖。模型目录仍由
``StorageManager`` 的 ``ensure_dirs()`` 维护，二者互不影响。

JSON 损坏 / 不可读时自动备份为 ``settings.json.corrupt`` 并重置默认值。
"""

from __future__ import annotations

import base64
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .personas import CUSTOM_PERSONA_KEY, DEFAULT_PERSONA_KEY, PERSONAS
from .knowledge import MAX_FOLDERS
from .cloud_providers import (
    CUSTOM_SLOT_KEYS,
    DEFAULT_PROVIDER_KEY,
    default_base_url,
    find_provider_by_base,
    get_provider,
    normalize_provider_key,
)

__all__ = [
    "AppConfig",
    "ConfigError",
    "ConfigManager",
    "DEFAULT_CONFIG_DIR",
    "DEFAULT_FILENAME",
    "DEFAULT_CLOUD_API_BASE",
    "DEFAULT_PROVIDER_KEY",
    "DOWNLOAD_SOURCE_HF_MIRROR",
    "DOWNLOAD_SOURCE_HF_OFFICIAL",
    "DOWNLOAD_SOURCE_MIRROR",
    "DOWNLOAD_SOURCE_MODELSCOPE",
    "DOWNLOAD_SOURCE_OFFICIAL",
    "decode_api_key",
    "encode_api_key",
    "normalize_source",
]

DEFAULT_CLOUD_API_BASE = default_base_url(DEFAULT_PROVIDER_KEY)

DOWNLOAD_SOURCE_HF_MIRROR = "hf-mirror"
DOWNLOAD_SOURCE_HF_OFFICIAL = "hf-official"
DOWNLOAD_SOURCE_MODELSCOPE = "modelscope"

# 兼容旧配置/旧调用方的短名
DOWNLOAD_SOURCE_MIRROR = DOWNLOAD_SOURCE_HF_MIRROR
DOWNLOAD_SOURCE_OFFICIAL = DOWNLOAD_SOURCE_HF_OFFICIAL

VALID_SOURCES = {
    DOWNLOAD_SOURCE_HF_MIRROR,
    DOWNLOAD_SOURCE_HF_OFFICIAL,
    DOWNLOAD_SOURCE_MODELSCOPE,
}
_SOURCE_ALIASES = {
    "mirror": DOWNLOAD_SOURCE_HF_MIRROR,
    "hf-mirror": DOWNLOAD_SOURCE_HF_MIRROR,
    "hf_mirror": DOWNLOAD_SOURCE_HF_MIRROR,
    "official": DOWNLOAD_SOURCE_HF_OFFICIAL,
    "hf-official": DOWNLOAD_SOURCE_HF_OFFICIAL,
    "hf_official": DOWNLOAD_SOURCE_HF_OFFICIAL,
    "hf": DOWNLOAD_SOURCE_HF_OFFICIAL,
    "huggingface": DOWNLOAD_SOURCE_HF_OFFICIAL,
    "modelscope": DOWNLOAD_SOURCE_MODELSCOPE,
    "model-scope": DOWNLOAD_SOURCE_MODELSCOPE,
    "ms": DOWNLOAD_SOURCE_MODELSCOPE,
}

_API_KEY_PREFIX = "b64:"


def encode_api_key(api_key: str | None) -> str:
    """配置落盘时做 Base64 混淆；空 Key 仍保持空串。"""
    value = (api_key or "").strip()
    if not value:
        return ""
    return _API_KEY_PREFIX + base64.b64encode(value.encode("utf-8")).decode("ascii")


def decode_api_key(raw: str | None) -> str:
    """读取 ``b64:`` 混淆 Key；兼容早期明文 Key 与损坏值。"""
    value = (raw or "").strip()
    if not value:
        return ""
    if not value.startswith(_API_KEY_PREFIX):
        return value
    encoded = value[len(_API_KEY_PREFIX) :]
    try:
        return base64.b64decode(encoded, validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return ""


def _normalize_cloud_base(value: Any) -> str:
    """云端 Base URL 只接受 http(s)，去尾斜杠并限制长度。"""
    if not isinstance(value, str):
        return ""
    normalized = value.strip().rstrip("/")
    if not normalized.lower().startswith(("http://", "https://")):
        return ""
    return normalized[:500]


def normalize_source(
    value: str | None, *, default: str = DOWNLOAD_SOURCE_HF_MIRROR
) -> str:
    """把任意下载源字符串收敛成规范值。"""
    if isinstance(value, str):
        source = _SOURCE_ALIASES.get(value.strip().lower())
        if source:
            return source
    return default

DEFAULT_FILENAME = "settings.json"
DEFAULT_CONFIG_DIR = (
    Path(
        os.environ.get("LOCALAPPDATA")
        or (Path.home() / "AppData" / "Local")
    )
    / "fmzoz"
    / "configs"
)


class ConfigError(RuntimeError):
    """配置文件写入失败。"""


@dataclass
class AppConfig:
    """可持久化的用户设置。"""

    model_save_path: str = ""
    use_mirror: bool = True
    download_source: str = DOWNLOAD_SOURCE_HF_MIRROR
    # 用户手动导入的模型目录（与默认下载目录相互独立，不移动原文件）。
    manual_scan_dirs: list[str] = field(default_factory=list)
    # 实验室量化页最近一次选择的输入目录（不会扫描其它磁盘根目录）。
    quantizer_input_dir: str = ""
    # 关闭实验室 Mock：硬件不足时也尝试真实执行（会先弹窗确认）。
    lab_force_real: bool = False
    # 实验室真实子进程长时间无输出时自动安全中断，防止卡死。
    lab_emergency_brake: bool = True
    # 首次启动欢迎提示只显示一次。
    first_run_tip_shown: bool = False
    # 对话角色人设：default / doctor / firefighter / lawyer / custom。
    persona_key: str = DEFAULT_PERSONA_KEY
    custom_persona_prompt: str = ""
    # 本地知识库文件夹（最多 10 个；空列表表示未启用）。
    knowledge_dirs: list[str] = field(default_factory=list)
    # 云端 OpenAI 兼容 API。
    # cloud_provider 是服务商 key（deepseek / custom_1 ...）；cloud_api_base
    # 永远是当前生效的地址。自定义槽位的地址另存于 cloud_custom_bases，
    # 这样在 5 个槽位之间切换或重启后都能恢复各自填写的 URL。
    cloud_provider: str = DEFAULT_PROVIDER_KEY
    cloud_api_base: str = DEFAULT_CLOUD_API_BASE
    cloud_custom_bases: dict[str, str] = field(default_factory=dict)
    cloud_api_key: str = ""
    cloud_selected_model: str = ""

    @property
    def provider(self) -> str:
        """配置文件中 ``provider`` 字段的只读别名。"""
        return self.cloud_provider

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # 落盘时混淆 Key；内存中的 AppConfig 仍是明文，UI/请求直接使用。
        data["cloud_api_key"] = encode_api_key(self.cloud_api_key)
        # 配置文件里使用更直观的 provider 字段；同时兼容内部旧命名。
        data["provider"] = data.pop("cloud_provider")
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        return ConfigManager.normalize(data)


class ConfigManager:
    """JSON 配置读写；损坏文件自动回退默认值。"""

    def __init__(self, config_path: str | os.PathLike[str] | None = None) -> None:
        self._path = (
            Path(config_path).expanduser()
            if config_path is not None
            else DEFAULT_CONFIG_DIR / DEFAULT_FILENAME
        )

    @property
    def config_path(self) -> Path:
        return self._path

    @staticmethod
    def defaults() -> AppConfig:
        return AppConfig()

    @staticmethod
    def normalize(data: dict[str, Any]) -> AppConfig:
        """把任意 JSON 对象收敛成合法配置（坏值不抛异常）。"""
        raw_path = data.get("model_save_path", "")
        model_save_path = raw_path.strip() if isinstance(raw_path, str) else ""

        raw_dirs = data.get("manual_scan_dirs", [])
        if isinstance(raw_dirs, str):
            raw_dirs = [raw_dirs]
        manual_scan_dirs: list[str] = []
        seen_dirs: set[str] = set()
        if isinstance(raw_dirs, list):
            for item in raw_dirs:
                if not isinstance(item, str):
                    continue
                value = item.strip()
                if not value:
                    continue
                key = os.path.normcase(os.path.abspath(value))
                if key in seen_dirs:
                    continue
                seen_dirs.add(key)
                manual_scan_dirs.append(value)

        raw_quantizer_input = data.get("quantizer_input_dir", "")
        quantizer_input_dir = (
            raw_quantizer_input.strip()
            if isinstance(raw_quantizer_input, str)
            else ""
        )

        raw_force_real = data.get("lab_force_real", False)
        lab_force_real = (
            raw_force_real if isinstance(raw_force_real, bool) else False
        )
        raw_emergency_brake = data.get("lab_emergency_brake", True)
        lab_emergency_brake = (
            raw_emergency_brake
            if isinstance(raw_emergency_brake, bool)
            else True
        )

        raw_source = data.get("download_source")
        source = (
            raw_source.strip().lower()
            if isinstance(raw_source, str)
            else ""
        )
        source = _SOURCE_ALIASES.get(source, "")
        if not source:
            raw_mirror = data.get("use_mirror", True)
            use_mirror = raw_mirror if isinstance(raw_mirror, bool) else True
            source = (
                DOWNLOAD_SOURCE_MIRROR if use_mirror else DOWNLOAD_SOURCE_OFFICIAL
            )
        # download_source 是唯一事实来源，保持 use_mirror 与之一致
        use_mirror = source == DOWNLOAD_SOURCE_MIRROR
        raw_tip_shown = data.get("first_run_tip_shown", False)
        first_run_tip_shown = (
            raw_tip_shown if isinstance(raw_tip_shown, bool) else bool(raw_tip_shown)
        )
        raw_persona = data.get("persona_key", DEFAULT_PERSONA_KEY)
        persona_key = (
            raw_persona.strip()
            if isinstance(raw_persona, str)
            else DEFAULT_PERSONA_KEY
        )
        if persona_key not in PERSONAS:
            persona_key = DEFAULT_PERSONA_KEY
        raw_custom = data.get("custom_persona_prompt", "")
        custom_persona_prompt = (
            raw_custom.strip() if isinstance(raw_custom, str) else ""
        )[:4000]
        if persona_key == CUSTOM_PERSONA_KEY and not custom_persona_prompt:
            persona_key = DEFAULT_PERSONA_KEY

        raw_knowledge = data.get("knowledge_dirs", [])
        if isinstance(raw_knowledge, str):
            raw_knowledge = [raw_knowledge]
        knowledge_dirs: list[str] = []
        seen_knowledge: set[str] = set()
        if isinstance(raw_knowledge, list):
            for item in raw_knowledge:
                if not isinstance(item, str):
                    continue
                value = item.strip()
                if not value:
                    continue
                key = os.path.normcase(os.path.abspath(value))
                if key in seen_knowledge:
                    continue
                seen_knowledge.add(key)
                knowledge_dirs.append(value)
                if len(knowledge_dirs) >= MAX_FOLDERS:
                    break

        # 自定义槽位各自保存一份 URL，切换槽位/重启后都能恢复。
        custom_bases: dict[str, str] = {}
        raw_custom_bases = data.get("cloud_custom_bases", {})
        if isinstance(raw_custom_bases, dict):
            for key in CUSTOM_SLOT_KEYS:
                normalized = _normalize_cloud_base(raw_custom_bases.get(key))
                if normalized:
                    custom_bases[key] = normalized

        raw_cloud_base = _normalize_cloud_base(data.get("cloud_api_base", ""))

        # provider 是首选事实来源；兼容云端字段名和旧配置（只有 Base URL）。
        provider = normalize_provider_key(data.get("cloud_provider"))
        if not provider:
            provider = normalize_provider_key(data.get("provider"))
        if not provider:
            matched = find_provider_by_base(raw_cloud_base)
            if matched is not None:
                provider = matched.key
            elif raw_cloud_base:
                # 旧版本保存的未知地址自动归入“自定义 1”，不丢失用户输入。
                provider = CUSTOM_SLOT_KEYS[0]
            else:
                provider = DEFAULT_PROVIDER_KEY
        elif (
            provider == DEFAULT_PROVIDER_KEY
            and raw_cloud_base
            and raw_cloud_base != DEFAULT_CLOUD_API_BASE
        ):
            # AppConfig 的 provider 有默认值。仅设置 cloud_api_base 的旧调用方
            # 会带着默认 deepseek 落盘；此时按地址反推，避免自定义地址被覆盖。
            matched = find_provider_by_base(raw_cloud_base)
            provider = (
                matched.key if matched is not None else CUSTOM_SLOT_KEYS[0]
            )

        provider_info = get_provider(provider)
        if provider_info is not None and provider_info.is_custom:
            if raw_cloud_base:
                custom_bases[provider] = raw_cloud_base
            cloud_api_base = raw_cloud_base or custom_bases.get(provider, "")
        else:
            # 预设厂商以内置地址为准，避免旧配置里的错误/过期地址残留。
            cloud_api_base = (
                provider_info.base_url
                if provider_info is not None
                else DEFAULT_CLOUD_API_BASE
            )

        cloud_api_key = decode_api_key(data.get("cloud_api_key", ""))
        raw_cloud_model = data.get("cloud_selected_model", "")
        cloud_selected_model = (
            raw_cloud_model.strip()
            if isinstance(raw_cloud_model, str)
            else ""
        )[:200]

        return AppConfig(
            model_save_path=model_save_path,
            use_mirror=use_mirror,
            download_source=source,
            manual_scan_dirs=manual_scan_dirs,
            quantizer_input_dir=quantizer_input_dir,
            lab_force_real=lab_force_real,
            lab_emergency_brake=lab_emergency_brake,
            first_run_tip_shown=first_run_tip_shown,
            persona_key=persona_key,
            custom_persona_prompt=custom_persona_prompt,
            knowledge_dirs=knowledge_dirs,
            cloud_provider=provider,
            cloud_api_base=cloud_api_base,
            cloud_custom_bases=custom_bases,
            cloud_api_key=cloud_api_key,
            cloud_selected_model=cloud_selected_model,
        )

    def load(self) -> AppConfig:
        """读取配置；文件不存在或损坏时返回默认值。"""
        if not self._path.is_file():
            return self.defaults()

        try:
            # utf-8-sig 兼容记事本保存的 BOM，避免误判为损坏配置
            text = self._path.read_text(encoding="utf-8-sig")
            data = json.loads(text)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return self._reset_corrupt()

        if not isinstance(data, dict):
            return self._reset_corrupt()
        try:
            return self.normalize(data)
        except (TypeError, ValueError):
            return self._reset_corrupt()

    def save(self, config: AppConfig | None = None) -> Path:
        """原子写入配置；失败抛 :class:`ConfigError`。"""
        config = config or self.defaults()
        normalized = self.normalize(config.to_dict())
        payload = json.dumps(
            normalized.to_dict(), ensure_ascii=False, indent=2
        ) + "\n"

        temp = self._path.with_name(self._path.name + ".tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temp.write_text(payload, encoding="utf-8")
            os.replace(temp, self._path)
        except OSError as exc:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            raise ConfigError(f"无法保存设置：{self._path}（{exc}）") from exc
        return self._path

    # ---------- 损坏兜底 ----------

    def _reset_corrupt(self) -> AppConfig:
        """备份损坏文件并写回默认配置，避免每次启动都报错。"""
        try:
            if self._path.is_file():
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                backup = self._path.with_name(
                    f"{self._path.name}.corrupt-{stamp}"
                )
                shutil.copy2(self._path, backup)
        except OSError:
            pass

        config = self.defaults()
        try:
            self.save(config)
        except ConfigError:
            pass
        return config

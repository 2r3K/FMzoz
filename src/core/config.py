r"""用户设置持久化（纯逻辑层，不 import 任何 GUI 代码）。

设置文件固定保存在应用配置目录的 ``configs`` 子目录中：

    %LOCALAPPDATA%\fmzoz\configs\settings.json

之所以不放在模型目录下，是因为 ``model_save_path`` 本身就是配置项，
放在模型目录会产生“配置跟着模型目录跑”的循环依赖。模型目录仍由
``StorageManager`` 的 ``ensure_dirs()`` 维护，二者互不影响。

JSON 损坏 / 不可读时自动备份为 ``settings.json.corrupt`` 并重置默认值。
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "AppConfig",
    "ConfigError",
    "ConfigManager",
    "DEFAULT_CONFIG_DIR",
    "DEFAULT_FILENAME",
    "DOWNLOAD_SOURCE_HF_MIRROR",
    "DOWNLOAD_SOURCE_HF_OFFICIAL",
    "DOWNLOAD_SOURCE_MIRROR",
    "DOWNLOAD_SOURCE_MODELSCOPE",
    "DOWNLOAD_SOURCE_OFFICIAL",
    "normalize_source",
]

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
    # 首次启动欢迎提示只显示一次。
    first_run_tip_shown: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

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
        return AppConfig(
            model_save_path=model_save_path,
            use_mirror=use_mirror,
            download_source=source,
            manual_scan_dirs=manual_scan_dirs,
            first_run_tip_shown=first_run_tip_shown,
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

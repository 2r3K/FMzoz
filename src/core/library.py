r"""本地模型库（纯逻辑层，不 import 任何 GUI 代码）。

职责：
1. 从 :class:`StorageManager` 读取用户设定的模型根目录（也支持测试时注入 ``base_dir``）；
2. 递归扫描默认目录 + 用户手动导入的任意目录（跳过 ``.cache`` / 隐藏目录）；
3. 解析模型名称、量化、文件大小、绝对路径和修改时间；
4. 手动导入目录只记录路径并持久化到配置，不移动用户原文件；
5. 安全删除：只允许删除默认目录或手动导入目录内、后缀为 ``.gguf`` 的普通文件，
   拒绝穿越目录、符号链接逃逸和任意路径删除。

UI 层只消费 :class:`LocalModel` 列表，不参与磁盘操作。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import ConfigManager
from .model_files import (
    is_auxiliary_gguf,
    is_scan_root_allowed,
    is_valid_gguf,
)
from .storage import StorageManager

__all__ = [
    "GB",
    "LibraryError",
    "LocalModel",
    "LocalModelManager",
    "UnsafeDeleteError",
]

GB = 1024 ** 3

# 量化后缀：Q4_K_M / IQ4_XS / Q8_0 / F16 / BF16 ...
_QUANT_RE = re.compile(
    r"[-_.](?P<quant>"
    r"(?:I?Q\d+(?:_[A-Z0-9]+)*|F16|F32|BF16|FP16|FP32)"
    r")$",
    re.IGNORECASE,
)
# 分片后缀：-00001-of-00002
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
# 不参与命名的目录（下载器的缓存、通用分组目录）
_GENERIC_DIRS = {".cache", "models", "downloads", "gguf", "ggufs"}


class LibraryError(RuntimeError):
    """本地模型库操作失败（扫描 / 删除）。"""


class UnsafeDeleteError(LibraryError):
    """拒绝删除模型根目录之外的路径。"""


@dataclass(frozen=True)
class LocalModel:
    """一个已下载的 GGUF 模型文件。"""

    name: str
    path: Path
    size_bytes: int
    modified_at: datetime
    quant: str = ""

    @property
    def folder(self) -> Path:
        return self.path.parent

    @property
    def size_gb(self) -> float:
        return round(self.size_bytes / GB, 2)

    @property
    def size_text(self) -> str:
        """给 UI 用的可读大小（GB / MB / KB）。"""
        if self.size_bytes >= GB:
            return f"{self.size_bytes / GB:.2f} GB"
        if self.size_bytes >= 1024 ** 2:
            return f"{self.size_bytes / (1024 ** 2):.1f} MB"
        return f"{self.size_bytes / 1024:.1f} KB"

    @property
    def modified_text(self) -> str:
        return self.modified_at.strftime("%Y-%m-%d %H:%M")


class LocalModelManager:
    """扫描并管理本地模型目录。"""

    def __init__(
        self,
        storage: StorageManager | None = None,
        *,
        base_dir: str | os.PathLike[str] | None = None,
        config: ConfigManager | None = None,
    ) -> None:
        if storage is None and base_dir is None:
            storage = StorageManager(config=config)
        self._storage = storage
        self._base_dir = (
            Path(base_dir).expanduser() if base_dir is not None else None
        )
        self._config = config
        self._manual_dirs: list[Path] = []
        if config is not None:
            try:
                loaded_dirs = config.load().manual_scan_dirs
                for item in loaded_dirs:
                    if not item.strip():
                        continue
                    resolved = Path(item).expanduser().resolve()
                    if not is_scan_root_allowed(resolved):
                        continue
                    self._manual_dirs.append(resolved)
                if len(self._manual_dirs) != len(loaded_dirs):
                    # 旧版本可能保存了 D:\ 之类的磁盘根目录。扫描整个盘
                    # 既慢又会把无关文件扫进来；启动时自动清理该配置项，
                    # 不删除用户磁盘上的任何模型文件。
                    try:
                        self._save_manual_dirs()
                    except LibraryError:
                        pass
            except Exception:  # noqa: BLE001 - 配置损坏不应阻断默认模型库
                self._manual_dirs = []

    # ---------- 路径 ----------

    @property
    def manual_dirs(self) -> tuple[Path, ...]:
        """用户手动导入的目录（只记录路径，不移动原文件）。"""
        return tuple(self._manual_dirs)

    def library_root(self) -> Path:
        """当前模型根目录（绝对路径）。

        每次调用都重新询问 ``StorageManager``，这样用户将来修改存储设置后，
        模型库页面无需重启即可生效。
        """
        if self._base_dir is not None:
            return self._base_dir.resolve()
        if self._storage is None:
            raise LibraryError("未提供 storage 或 base_dir，无法确定模型目录")
        return Path(self._storage.recommend().base_path).expanduser().resolve()

    # ---------- 扫描 ----------

    def scan(self) -> list[LocalModel]:
        """递归扫描默认模型目录，返回按修改时间倒序排列的模型列表。"""
        return self._scan_root(self.library_root())

    def manual_scan_dir(self, path: str | os.PathLike[str]) -> list[LocalModel]:
        """扫描用户指定的任意目录（含子目录），不移动、不删除原文件。

        这是“导入本地模型”的底层能力：只读扫描，返回 :class:`LocalModel`。
        目录不存在或不是目录时抛 :class:`LibraryError`。
        """
        root = Path(path).expanduser()
        try:
            root = root.resolve()
        except OSError as exc:
            raise LibraryError(f"无法访问目录：{path}（{exc}）") from exc
        if not root.is_dir():
            raise LibraryError(f"目录不存在或不可访问：{root}")
        if not is_scan_root_allowed(root):
            raise LibraryError(
                "不能扫描磁盘根目录，请选择具体的模型文件夹"
            )
        return self._scan_root(root)

    def add_manual_dir(self, path: str | os.PathLike[str]) -> Path:
        """把目录加入导入列表并持久化；重复导入是幂等的。"""
        target = Path(path).expanduser()
        try:
            target = target.resolve()
        except OSError as exc:
            raise LibraryError(f"无法访问目录：{path}（{exc}）") from exc
        if not target.is_dir():
            raise LibraryError(f"目录不存在或不可访问：{target}")
        if not is_scan_root_allowed(target):
            raise LibraryError(
                "不能导入磁盘根目录，请选择具体存放 GGUF 的文件夹"
            )
        target_key = os.path.normcase(str(target))
        if not any(
            os.path.normcase(str(item)) == target_key for item in self._manual_dirs
        ):
            self._manual_dirs.append(target)
        self._save_manual_dirs()
        return target

    def scan_all(self) -> list[LocalModel]:
        """扫描默认目录 + 所有手动导入目录，按绝对路径去重后排序。"""
        models = list(self.scan())
        for root in self._manual_dirs:
            if root.is_dir():
                models.extend(self._scan_root(root))
        unique: dict[str, LocalModel] = {}
        for model in models:
            unique[os.path.normcase(str(model.path))] = model
        result = list(unique.values())
        result.sort(
            key=lambda model: (-model.modified_at.timestamp(), model.name.lower())
        )
        return result

    def _scan_root(self, root: Path) -> list[LocalModel]:
        """扫描一个根目录的内部实现。"""
        try:
            root = root.expanduser().resolve()
        except OSError:
            return []
        if not root.is_dir() or not is_scan_root_allowed(root):
            return []

        models: list[LocalModel] = []
        for dirpath, dirnames, filenames in os.walk(root):
            # 跳过 huggingface 缓存和隐藏目录，避免把下载中间态当成模型
            dirnames[:] = [
                name
                for name in dirnames
                if name != ".cache" and not name.startswith(".")
            ]
            current = Path(dirpath)
            for filename in filenames:
                if not filename.lower().endswith(".gguf"):
                    continue
                if is_auxiliary_gguf(filename, include_projector=True):
                    continue
                path = current / filename
                try:
                    if not path.is_file():
                        continue
                    stat = path.stat()
                    resolved = path.resolve()
                except OSError:
                    continue
                if not is_valid_gguf(resolved):
                    continue

                name, quant = self._parse_name(path, root)
                try:
                    modified = datetime.fromtimestamp(stat.st_mtime)
                except (OverflowError, OSError, ValueError):
                    modified = datetime.fromtimestamp(0)
                models.append(
                    LocalModel(
                        name=name,
                        path=resolved,
                        size_bytes=int(stat.st_size),
                        modified_at=modified,
                        quant=quant,
                    )
                )

        models.sort(
            key=lambda model: (-model.modified_at.timestamp(), model.name.lower())
        )
        return models

    def _save_manual_dirs(self) -> None:
        if self._config is None:
            return
        try:
            config = self._config.load()
            config.manual_scan_dirs = [str(path) for path in self._manual_dirs]
            self._config.save(config)
        except Exception as exc:  # noqa: BLE001
            raise LibraryError(f"保存导入目录失败：{exc}") from exc

    @classmethod
    def _parse_name(cls, path: Path, root: Path) -> tuple[str, str]:
        """优先从模型目录名解析，回退到文件名；同时提取量化。"""
        folder = path.parent
        use_folder = (
            folder != root
            and folder.name not in _GENERIC_DIRS
            and not folder.name.startswith(".")
        )
        raw = folder.name if use_folder else path.stem

        raw = _SHARD_RE.sub("", raw)
        # 去掉 -GGUF / _GGUF 尾巴（有些仓库目录名是 Model-GGUF-Q4_K_M）
        raw = re.sub(r"[-_.]GGUF$", "", raw, flags=re.IGNORECASE)
        quant = ""
        match = _QUANT_RE.search(raw)
        if match:
            quant = match.group("quant").upper()
            raw = raw[: match.start()]

        name = raw.strip(" -_.") or path.stem
        return name, quant

    # ---------- 删除 ----------

    def delete_model(self, path: str | os.PathLike[str]) -> Path:
        """删除根目录内的单个 ``.gguf`` 文件（不做递归删除）。

        安全边界：目标 resolve 后必须仍位于 ``library_root()`` 内，
        且必须是普通 ``.gguf`` 文件；否则抛 :class:`UnsafeDeleteError`。
        """
        root = self.library_root()
        try:
            target = Path(path).resolve(strict=True)
        except OSError as exc:
            raise LibraryError(f"模型文件不存在或无法访问：{path}") from exc

        allowed_roots = [root, *self._manual_dirs]
        if not any(target.is_relative_to(item) for item in allowed_roots):
            raise UnsafeDeleteError(f"拒绝删除模型目录之外的文件：{target}")
        if target.suffix.lower() != ".gguf":
            raise UnsafeDeleteError(f"只允许删除 .gguf 文件：{target}")
        if not target.is_file():
            raise LibraryError(f"不是普通文件，无法删除：{target}")

        try:
            target.unlink()
        except OSError as exc:
            raise LibraryError(f"删除失败：{target}（{exc}）") from exc
        return target

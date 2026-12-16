r"""本地模型库测试（全部使用临时目录，不碰真实模型）。"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.config import AppConfig, ConfigManager
from src.core.library import (
    LibraryError,
    LocalModelManager,
    UnsafeDeleteError,
)
from tests.weight_helpers import write_fake_weight


def _write(path: Path, size: int) -> Path:
    return write_fake_weight(path, size)


def test_scan_missing_root_returns_empty(tmp_path: Path) -> None:
    manager = LocalModelManager(base_dir=tmp_path / "missing")
    assert manager.scan() == []
    assert manager.library_root() == (tmp_path / "missing").resolve()


def test_scan_empty_root_returns_empty(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    manager = LocalModelManager(base_dir=root)
    assert manager.scan() == []


def test_scan_parses_name_size_path_and_time(tmp_path: Path) -> None:
    root = tmp_path / "models"
    q4 = _write(
        root / "Qwen2.5-7B-Instruct-Q4_K_M" / "qwen2.5-7b-instruct-q4_k_m.gguf",
        2048,
    )
    _write(root / "Llama-3.2-3B-Instruct-Q5_K_M" / "llama-3.2-3b.gguf", 4096)
    _write(root / "tiny.gguf", 10)
    timestamp = datetime(2026, 12, 7, 10, 30).timestamp()
    os.utime(q4, (timestamp, timestamp))

    manager = LocalModelManager(base_dir=root)
    models = manager.scan()

    assert len(models) == 3
    q4_model = next(model for model in models if model.path == q4.resolve())
    assert q4_model.name == "Qwen2.5-7B-Instruct"
    assert q4_model.quant == "Q4_K_M"
    assert q4_model.size_bytes == 2048
    assert q4_model.size_text == "2.0 KB"
    assert q4_model.path.is_absolute()
    assert q4_model.folder == q4.parent.resolve()
    assert q4_model.modified_at.strftime("%Y-%m-%d %H:%M") == "2026-12-07 10:30"

    # 根目录文件用文件名命名；子目录用目录命名
    tiny = next(model for model in models if model.path.name == "tiny.gguf")
    assert tiny.name == "tiny"
    llama = next(model for model in models if "llama" in model.path.name)
    assert llama.name == "Llama-3.2-3B-Instruct"
    assert llama.quant == "Q5_K_M"

    # 按修改时间倒序
    assert models[0].modified_at >= models[-1].modified_at


def test_scan_skips_part_files_and_hidden_cache(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _write(root / "Qwen2.5-1.5B-Q4_K_M" / "qwen.gguf", 100)
    _write(root / "Qwen2.5-1.5B-Q4_K_M" / "qwen.gguf.part", 50)
    _write(root / ".cache" / "hash" / "cached.gguf", 50)
    _write(root / ".hidden" / "secret.gguf", 50)
    _write(root / "README.txt", 10)

    models = LocalModelManager(base_dir=root).scan()

    assert len(models) == 1
    assert models[0].path.name == "qwen.gguf"


def test_scan_rejects_corrupt_and_auxiliary_gguf(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _write(root / "Qwen2.5-7B-Q4_K_M" / "qwen.gguf", 2048)
    (root / "corrupt.gguf").write_bytes(b"NOT-A-GGUF" * 16)
    _write(root / "llama.cpp" / "ggml-vocab-qwen2.gguf", 2048)
    _write(root / "qwen2-vl" / "mmproj-Qwen2-VL-Q8_0.gguf", 2048)

    models = LocalModelManager(base_dir=root).scan()

    assert [model.path.name for model in models] == ["qwen.gguf"]


def test_manual_scan_rejects_drive_root(tmp_path: Path) -> None:
    manager = LocalModelManager(base_dir=tmp_path / "models")
    drive_root = Path(tmp_path.anchor)

    with pytest.raises(LibraryError, match="磁盘根目录"):
        manager.manual_scan_dir(drive_root)
    with pytest.raises(LibraryError, match="磁盘根目录"):
        manager.add_manual_dir(drive_root)


def test_drive_root_is_removed_from_saved_manual_dirs(
    tmp_path: Path,
) -> None:
    default_root = tmp_path / "default"
    external = tmp_path / "external"
    external.mkdir()
    config = ConfigManager(tmp_path / "settings.json")
    config.save(
        AppConfig(
            manual_scan_dirs=[str(Path(tmp_path.anchor)), str(external)]
        )
    )

    manager = LocalModelManager(base_dir=default_root, config=config)

    assert manager.manual_dirs == (external.resolve(),)
    assert config.load().manual_scan_dirs == [str(external.resolve())]


def test_scan_supports_storage_manager(tmp_path: Path) -> None:
    root = tmp_path / "from_storage"
    _write(root / "model.gguf", 123)

    class FakeStorage:
        def recommend(self):
            return SimpleNamespace(base_path=root)

    manager = LocalModelManager(storage=FakeStorage())
    models = manager.scan()

    assert manager.library_root() == root.resolve()
    assert len(models) == 1


def test_delete_model_removes_only_target(tmp_path: Path) -> None:
    root = tmp_path / "models"
    target = _write(root / "Qwen-Q4_K_M" / "qwen.gguf", 100)
    keep = _write(root / "Other-Q4_K_M" / "other.gguf", 100)

    manager = LocalModelManager(base_dir=root)
    deleted = manager.delete_model(target)

    assert deleted == target.resolve()
    assert not target.exists()
    assert keep.exists()
    assert len(manager.scan()) == 1


def test_delete_rejects_path_outside_root(tmp_path: Path) -> None:
    root = tmp_path / "models"
    root.mkdir()
    outside = _write(tmp_path / "outside.gguf", 100)

    manager = LocalModelManager(base_dir=root)
    with pytest.raises(UnsafeDeleteError):
        manager.delete_model(outside)

    assert outside.exists()


def test_delete_rejects_non_gguf(tmp_path: Path) -> None:
    root = tmp_path / "models"
    note = _write(root / "notes.txt", 10)
    manager = LocalModelManager(base_dir=root)

    with pytest.raises(UnsafeDeleteError):
        manager.delete_model(note)
    assert note.exists()


def test_delete_missing_file_raises_library_error(tmp_path: Path) -> None:
    manager = LocalModelManager(base_dir=tmp_path / "models")
    with pytest.raises(LibraryError):
        manager.delete_model(tmp_path / "missing.gguf")


def test_manual_scan_dir_recurses_without_moving_files(tmp_path: Path) -> None:
    default_root = tmp_path / "default"
    external = tmp_path / "external"
    inside = _write(external / "Qwen2.5-7B-Instruct-Q4_K_M" / "qwen.gguf", 128)
    _write(external / "ignore.txt", 10)
    _write(default_root / "Default-Q4_K_M" / "default.gguf", 64)
    manager = LocalModelManager(base_dir=default_root)

    models = manager.manual_scan_dir(external)

    assert [model.path for model in models] == [inside.resolve()]
    assert inside.exists(), "导入目录只能扫描，不能移动/删除原文件"


def test_manual_scan_dir_persists_in_config_and_scan_all(tmp_path: Path) -> None:
    default_root = tmp_path / "default"
    external = tmp_path / "external models"
    inside = _write(external / "DeepSeek-R1-Q4_K_M" / "model.gguf", 256)
    _write(default_root / "Default-Q4_K_M" / "default.gguf", 64)
    config = ConfigManager(tmp_path / "settings.json")
    manager = LocalModelManager(base_dir=default_root, config=config)

    added = manager.add_manual_dir(external)

    assert added == external.resolve()
    assert manager.manual_dirs == (external.resolve(),)
    assert config.load().manual_scan_dirs == [str(external.resolve())]

    restored = LocalModelManager(base_dir=default_root, config=config)
    paths = {model.path for model in restored.scan_all()}
    assert inside.resolve() in paths
    assert any("default.gguf" in str(path) for path in paths)

    assert restored.add_manual_dir(external) == external.resolve()
    assert len(restored.manual_dirs) == 1


def test_manual_scan_dir_rejects_missing_directory(tmp_path: Path) -> None:
    manager = LocalModelManager(base_dir=tmp_path / "default")

    with pytest.raises(LibraryError):
        manager.manual_scan_dir(tmp_path / "missing")

    with pytest.raises(LibraryError):
        manager.add_manual_dir(tmp_path / "missing")


def test_delete_is_allowed_inside_imported_directory(tmp_path: Path) -> None:
    external = tmp_path / "external"
    path = _write(external / "Qwen-Q4_K_M" / "model.gguf", 32)
    manager = LocalModelManager(base_dir=tmp_path / "default")
    manager.add_manual_dir(external)

    manager.delete_model(path)

    assert not path.exists()

r"""本地权重文件的轻量识别工具。

扫描器不能只看扩展名：游戏/软件的普通 ``.bin``、llama.cpp 的词表测试
GGUF、缺失投影器的 mmproj 文件都不是可用的聊天模型。这里用尽量少的
头部读取完成过滤，避免把整个磁盘的杂项文件当成模型。
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

__all__ = [
    "MAX_SAFETENSORS_HEADER_BYTES",
    "MAX_TORCH_PICKLE_SNIFF_BYTES",
    "is_auxiliary_gguf",
    "is_scan_root_allowed",
    "is_supported_weight_file",
    "is_valid_gguf",
    "looks_like_safetensors",
    "looks_like_torch_weight",
]

MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
MAX_TORCH_PICKLE_SNIFF_BYTES = 64 * 1024

# llama.cpp 自带的词表测试文件；不是独立模型。
_VOCAB_GGUF = re.compile(r"^ggml-vocab-.*\.gguf$", re.IGNORECASE)
# 多模态投影器需要配合主模型使用，不能作为聊天模型单独加载。
_PROJECTOR_GGUF = re.compile(r"^mmproj[-_].*\.gguf$", re.IGNORECASE)


def is_auxiliary_gguf(
    filename: str, *, include_projector: bool = False
) -> bool:
    """判断 GGUF 是否只是词表/投影器等辅助文件。"""
    name = Path(filename).name
    if _VOCAB_GGUF.match(name):
        return True
    return include_projector and bool(_PROJECTOR_GGUF.match(name))


def is_scan_root_allowed(path: str | Path) -> bool:
    """拒绝磁盘根目录，防止一次扫描遍历整个盘符。"""
    candidate = Path(path).expanduser()
    try:
        candidate = candidate.resolve()
    except OSError:
        pass
    return candidate.parent != candidate


def is_valid_gguf(path: str | Path) -> bool:
    """检查 GGUF 魔数；读不到或不是普通文件时返回 False。"""
    try:
        candidate = Path(path)
        if not candidate.is_file():
            return False
        with candidate.open("rb") as handle:
            return handle.read(4) == b"GGUF"
    except OSError:
        return False


def looks_like_safetensors(path: str | Path, size: int | None = None) -> bool:
    """检查 Safetensors 头长、JSON 结构和张量偏移是否自洽。"""
    candidate = Path(path)
    try:
        if size is None:
            size = candidate.stat().st_size
        with candidate.open("rb") as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                return False
            header_length = int.from_bytes(raw_length, "little")
            if header_length < 2 or header_length > MAX_SAFETENSORS_HEADER_BYTES:
                return False
            if header_length > size - 8:
                return False
            header = handle.read(header_length)
    except OSError:
        return False
    if len(header) != header_length:
        return False
    try:
        data = json.loads(header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict) or not data:
        return False
    data_size = size - 8 - header_length
    tensors = 0
    for name, entry in data.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            return False
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            return False
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) for value in offsets)
        ):
            return False
        start, end = offsets
        if start < 0 or end < start or end > data_size:
            return False
        tensors += 1
    return tensors > 0


def looks_like_torch_weight(path: str | Path) -> bool:
    """识别 torch.save 的新式 zip 与旧式 pickle 权重。"""
    candidate = Path(path)
    try:
        with candidate.open("rb") as handle:
            prefix = handle.read(4)
            if prefix.startswith(b"PK\x03\x04") or prefix.startswith(
                b"PK\x05\x06"
            ):
                with zipfile.ZipFile(candidate) as archive:
                    names = archive.namelist()
                return any(
                    name.endswith("/data.pkl")
                    or name.endswith("/constants.pkl")
                    or name in {"data.pkl", "constants.pkl"}
                    for name in names
                )
            if prefix and prefix[0] == 0x80:
                handle.seek(0)
                sample = handle.read(MAX_TORCH_PICKLE_SNIFF_BYTES).lower()
                return b"torch" in sample or b"_rebuild_tensor" in sample
    except (OSError, ValueError, zipfile.BadZipFile):
        return False
    return False


def is_supported_weight_file(
    path: str | Path, suffix: str, size: int
) -> bool:
    """按后缀选择对应的轻量文件头校验。"""
    if size < 4:
        return False
    normalized = suffix.lower()
    if normalized == ".gguf":
        return is_valid_gguf(path)
    if normalized == ".safetensors":
        return looks_like_safetensors(path, size)
    if normalized in {".bin", ".pth", ".pt", ".ckpt"}:
        return looks_like_torch_weight(path)
    return False

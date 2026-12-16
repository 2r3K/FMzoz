"""生成带合法文件头的轻量模型权重，供扫描测试使用。"""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path


def write_safetensors(path: Path, size: int = 2048) -> Path:
    """写一个最小合法 safetensors：8 字节头长 + JSON 头 + 数据区。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps(
        {
            "demo.weight": {
                "dtype": "F16",
                "shape": [1, 1],
                "data_offsets": [0, 2],
            }
        },
        separators=(",", ":"),
    ).encode("utf-8")
    payload = b"\x00\x00"
    body = struct.pack("<Q", len(header)) + header + payload
    if len(body) < size:
        body += b"\x00" * (size - len(body))
    path.write_bytes(body)
    return path


def write_torch_zip(path: Path, size: int = 2048) -> Path:
    """写一个只含 data.pkl 的 zip，模拟 torch.save 的新格式权重。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/data.pkl", b"\x80\x02demo")
    return path


def write_fake_weight(path: Path, size: int = 2048) -> Path:
    """按扩展名写入可通过扫描器文件头校验的模型文件。"""
    suffix = path.suffix.lower()
    if suffix == ".gguf":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GGUF" + b"\x00" * max(0, size - 4))
        return path
    if suffix == ".safetensors":
        return write_safetensors(path, size)
    if suffix in {".bin", ".pth", ".pt", ".ckpt"}:
        return write_torch_zip(path, size)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path

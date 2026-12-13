r"""本地推理引擎单元测试（不加载真实模型，不依赖 llama_cpp 安装）。"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

import src.core.engine as engine_module
from src.core.engine import (
    EngineLoadError,
    EngineNotLoadedError,
    EngineUnavailableError,
    InferencePlan,
    LocalEngine,
    plan_inference,
    read_gguf_metadata,
)
from src.core.hardware import HardwareInfo


def _hardware(vram: float = 4.0, cuda: bool = True, ram: float = 15.85) -> HardwareInfo:
    return HardwareInfo(
        cpu_name="Intel Core i5-11400H",
        ram_total_gb=ram,
        ram_available_gb=round(ram * 0.4, 2),
        gpu_name="NVIDIA GeForce RTX 3050 Ti Laptop GPU",
        vram_total_gb=vram,
        vram_available_gb=round(vram * 0.7, 2),
        has_cuda=cuda,
        cpu_physical_cores=6,
        cpu_logical_cores=12,
        has_nvidia_gpu=cuda,
        gpu_vendor="NVIDIA" if cuda else "",
        gpu_source="nvidia-smi" if cuda else "none",
    )


def _write_gguf(path: Path, entries: list[tuple[str, int, object]]) -> Path:
    """写一个最小 GGUF 头 + 元数据（tensor_count=0）。"""

    def string(value: str) -> bytes:
        raw = value.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    def value(kind: int, payload: object) -> bytes:
        if kind == 4:
            return struct.pack("<I", int(payload))
        if kind == 8:
            return string(str(payload))
        if kind == 9:
            element_type, values = payload  # type: ignore[misc]
            out = struct.pack("<IQ", int(element_type), len(values))
            for item in values:
                out += value(int(element_type), item)
            return out
        raise AssertionError(kind)

    body = bytearray()
    for key, kind, payload in entries:
        body += string(key)
        body += struct.pack("<I", kind)
        body += value(kind, payload)
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries))
    path.write_bytes(header + bytes(body))
    return path


def test_read_gguf_metadata_extracts_layers_and_context(tmp_path: Path) -> None:
    model = _write_gguf(
        tmp_path / "tiny.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 32),
            ("llama.context_length", 4, 8192),
            (
                "tokenizer.ggml.tokens",
                9,
                (8, ["hello", "world", "extra"]),
            ),
        ],
    )

    metadata = read_gguf_metadata(model)

    assert metadata["general.architecture"] == "llama"
    assert metadata["llama.block_count"] == 32
    assert metadata["llama.context_length"] == 8192
    # 大数组不应把整个词表读进内存；这里只验证解析没有越界
    assert "tokenizer.ggml.tokens" not in metadata


def test_read_gguf_metadata_rejects_non_gguf(tmp_path: Path) -> None:
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"not a model")

    with pytest.raises(engine_module.GGUFError):
        read_gguf_metadata(path)


def test_plan_4gb_puts_about_20_layers() -> None:
    # 4 GB 显存、4.4 GB 的 7B Q4：预留 30% 后约 20 层
    plan = plan_inference(
        _hardware(4.0),
        int(4.4 * 1024 ** 3),
        {
            "general.architecture": "llama",
            "llama.block_count": 32,
            "llama.context_length": 8192,
        },
        gpu_offload_supported=True,
    )

    assert plan.backend == "GPU"
    assert plan.n_gpu_layers == 20
    assert 0 < plan.n_gpu_layers < plan.block_count
    assert plan.n_ctx == 4096
    assert plan.n_threads == 6
    assert "20/32" in plan.describe()


def test_plan_16gb_offloads_all_layers() -> None:
    plan = plan_inference(
        _hardware(16.0),
        int(4.4 * 1024 ** 3),
        {"llama.block_count": 32, "llama.context_length": 8192},
        gpu_offload_supported=True,
    )

    assert plan.backend == "GPU"
    assert plan.n_gpu_layers == -1
    assert "全部 32 层" in plan.describe()


def test_plan_cpu_when_no_cuda_or_cpu_only_backend() -> None:
    model = int(4.4 * 1024 ** 3)
    no_gpu = plan_inference(_hardware(0.0, cuda=False), model)
    cpu_only = plan_inference(
        _hardware(4.0, cuda=True), model, gpu_offload_supported=False
    )

    assert no_gpu.backend == "CPU"
    assert no_gpu.n_gpu_layers == 0
    assert "未检测到" in no_gpu.reason
    assert cpu_only.backend == "CPU"
    assert cpu_only.n_gpu_layers == 0
    assert "CPU-only" in cpu_only.reason


def test_plan_respects_model_context_limit_and_overrides() -> None:
    plan = plan_inference(
        _hardware(16.0),
        int(1024 ** 3),
        {"llama.block_count": 32, "llama.context_length": 2048},
        gpu_offload_supported=True,
        n_ctx=8192,
        n_threads=3,
        n_gpu_layers=4,
    )

    assert plan.n_ctx == 2048
    assert plan.n_threads == 3
    assert plan.n_gpu_layers == 4


class _FakeLlama:
    metadata = {
        "tokenizer.chat_template": "{{ messages }}",
        "llama.block_count": "32",
    }

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.closed = False
        self.chat_calls: list[dict] = []
        self.completion_calls: list[dict] = []

    def create_chat_completion(self, **kwargs):
        self.chat_calls.append(kwargs)
        return iter(
            [
                {"choices": [{"delta": {"content": "你"}}]},
                {"choices": [{"delta": {"content": "好"}}]},
            ]
        )

    def create_completion(self, **kwargs):
        self.completion_calls.append(kwargs)
        return iter(
            [
                {"choices": [{"text": "hello"}]},
                {"choices": [{"text": " world"}]},
            ]
        )

    def close(self) -> None:
        self.closed = True


class _FakeModule:
    __version__ = "0.3.38"

    @staticmethod
    def llama_supports_gpu_offload() -> bool:
        return True

    Llama = _FakeLlama


def _fake_engine(tmp_path: Path, **kwargs) -> tuple[LocalEngine, _FakeLlama]:
    model = _write_gguf(
        tmp_path / "model.gguf",
        [
            ("general.architecture", 8, "llama"),
            ("llama.block_count", 4, 32),
            ("llama.context_length", 4, 8192),
        ],
    )
    engine = LocalEngine(
        model,
        hardware=_hardware(4.0),
        metadata_reader=read_gguf_metadata,
        **kwargs,
    )
    engine_module._import_llama = lambda: _FakeModule  # type: ignore[assignment]
    info = engine.load()
    fake = engine._llm  # noqa: SLF001 - 测试内部工厂
    return engine, fake


def test_engine_loads_with_auto_gpu_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = engine_module._import_llama
    try:
        engine, fake = _fake_engine(tmp_path)
        assert fake.kwargs["n_gpu_layers"] == -1  # 小文件在 4GB 显存下全量
        assert fake.kwargs["n_ctx"] == 4096
        assert fake.kwargs["n_threads"] == 6
        assert engine.info is not None
        assert engine.info.plan.backend == "GPU"
    finally:
        engine_module._import_llama = original  # type: ignore[assignment]
        engine.unload()


def test_engine_streaming_chat_and_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = engine_module._import_llama
    try:
        engine, fake = _fake_engine(tmp_path)
        pieces = list(
            engine.generate(
                "你好",
                stream=True,
                messages=[{"role": "user", "content": "你好"}],
            )
        )
        assert pieces == ["你", "好"]
        assert fake.chat_calls[0]["messages"] == [{"role": "user", "content": "你好"}]

        stream = engine.generate("x", stream=True)
        assert next(stream) == "hello"
        engine.stop()
        assert list(stream) == []

        # 没有 messages 时走原始 completion，方便测试 / 非对话用途
        assert engine.generate("hello", stream=False) == "hello world"
    finally:
        engine_module._import_llama = original  # type: ignore[assignment]
        engine.unload()


def test_engine_injects_persona_system_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = engine_module._import_llama
    try:
        engine, fake = _fake_engine(tmp_path)
        list(
            engine.generate(
                "你好",
                messages=[
                    {"role": "system", "content": "基础系统提示"},
                    {"role": "user", "content": "你好"},
                ],
                system_prompt="你是一个全科医生。",
            )
        )
        messages = fake.chat_calls[0]["messages"]
        assert messages[0]["role"] == "system"
        assert messages[0]["content"].startswith("[系统指令]\n")
        assert "你是一个全科医生。" in messages[0]["content"]
        assert messages[0]["content"].endswith("[/系统指令]\n\n基础系统提示")

        engine.generate(
            "原始问题",
            stream=False,
            system_prompt="你是一个消防员。",
        )
        prompt = fake.completion_calls[-1]["prompt"]
        assert prompt.startswith("[系统指令]\n你是一个消防员。\n[/系统指令]")
        assert "原始问题" in prompt
    finally:
        engine_module._import_llama = original  # type: ignore[assignment]
        engine.unload()


def test_engine_non_stream_and_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = engine_module._import_llama
    try:
        engine, fake = _fake_engine(tmp_path)
        assert engine.generate("hello", stream=False) == "hello world"
        engine.unload()
        assert fake.closed is True
        assert engine.is_loaded is False
        with pytest.raises(EngineNotLoadedError):
            engine.generate("x")
    finally:
        engine_module._import_llama = original  # type: ignore[assignment]


def test_engine_rejects_missing_file(tmp_path: Path) -> None:
    engine = LocalEngine(tmp_path / "missing.gguf")
    with pytest.raises(EngineLoadError):
        engine.load()


def test_engine_reports_install_hint_when_llama_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _write_gguf(
        tmp_path / "model.gguf",
        [("general.architecture", 8, "llama"), ("llama.block_count", 4, 32)],
    )
    engine = LocalEngine(model)
    monkeypatch.setattr(
        engine_module,
        "_import_llama",
        lambda: (_ for _ in ()).throw(EngineUnavailableError("未安装")),
    )
    with pytest.raises(EngineUnavailableError, match="未安装"):
        engine.load()


def test_inference_plan_describe_cpu() -> None:
    plan = InferencePlan(
        n_gpu_layers=0,
        n_ctx=4096,
        n_threads=6,
        n_batch=512,
        backend="CPU",
        gpu_offload=False,
        block_count=32,
        model_size_gb=1.0,
        vram_gb=0.0,
        reason="CPU",
    )
    assert plan.describe() == "CPU · 上下文 4096 · 6 线程"

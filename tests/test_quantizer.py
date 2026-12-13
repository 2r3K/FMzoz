"""V2.0.0 实验室量化器（Mock）测试。"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.quantizer import (
    MODE_REAL,
    QUANT_FORMATS,
    SIMULATION_NOTICE,
    QuantizationCancelled,
    QuantizerEngine,
    QuantizerError,
    QuantizerToolchainError,
)


def _write_model(path: Path, size: int = 2048) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_scan_finds_non_gguf_models_and_ignores_other_files(
    tmp_path: Path,
) -> None:
    _write_model(tmp_path / "DeepSeek-R1-7B-FP16" / "model.safetensors")
    _write_model(tmp_path / "Qwen2.5-14B-BF16" / "pytorch_model.bin")
    _write_model(tmp_path / "legacy" / "weights.pth")
    _write_model(tmp_path / "legacy" / "checkpoint.ckpt")
    _write_model(tmp_path / "legacy" / "ignore.gguf")
    _write_model(tmp_path / "legacy" / "notes.txt")
    _write_model(tmp_path / ".cache" / "hidden.safetensors")

    models = QuantizerEngine().scan_models(tmp_path)

    names = {model.name for model in models}
    formats = {model.format_label for model in models}
    assert names == {
        "DeepSeek-R1-7B-FP16",
        "Qwen2.5-14B-BF16",
        "legacy",
    }
    assert formats == {"SAFETENSORS", "BIN", "PTH", "CKPT"}
    assert all(model.path.suffix.lower() != ".gguf" for model in models)
    assert all(model.size_bytes > 0 for model in models)
    assert all("hidden" not in str(model.path) for model in models)


def test_scan_deduplicates_roots_and_skips_missing(tmp_path: Path) -> None:
    root = tmp_path / "models"
    _write_model(root / "demo" / "model.safetensors")

    models = QuantizerEngine().scan_models(
        [root, root, tmp_path / "missing"]
    )

    assert len(models) == 1
    assert models[0].name == "demo"


def test_simulated_quantization_writes_mock_gguf(
    tmp_path: Path,
) -> None:
    model_path = _write_model(
        tmp_path / "models" / "DeepSeek-R1-7B-FP16" / "model.safetensors"
    )
    engine = QuantizerEngine(duration_seconds=0.0)
    model = engine.scan_models(model_path.parent)[0]
    progress: list[int] = []
    logs: list[str] = []
    output_dir = tmp_path / "output"

    result = engine.start_quantization(
        model,
        output_dir,
        "q4_k_m",
        on_progress=lambda percent, message: (
            progress.append(percent),
            logs.append(message) if message else None,
        ),
    )

    assert result == output_dir / "DeepSeek-R1-7B-FP16-Q4_K_M.gguf"
    assert result.is_file()
    assert result.stat().st_size == engine.simulated_file_bytes
    data = result.read_bytes()
    assert data.startswith(b"GGUF")
    assert b"FMZOZ_SIMULATED_QUANTIZATION" in data
    assert b"NOT-A-REAL-GGUF-MODEL" in data
    assert progress[0] == 0
    assert progress[-1] == 100
    assert progress == sorted(progress)
    assert "正在加载模型权重..." in logs
    assert "正在计算张量缩放因子..." in logs
    assert "正在执行 Q4_K_M 矩阵压缩..." in logs
    assert "正在写入 GGUF 文件头..." in logs
    assert any("量化成功" in line for line in logs)
    assert SIMULATION_NOTICE in " ".join(logs)


def test_quantization_accepts_plain_path(tmp_path: Path) -> None:
    model = _write_model(tmp_path / "fp16" / "model.safetensors")
    engine = QuantizerEngine(duration_seconds=0.0)

    result = engine.start_quantization(model, tmp_path / "out", "Q8_0")

    assert result.name == "model-Q8_0.gguf"
    assert result.is_file()


def test_invalid_format_and_missing_input_are_rejected(
    tmp_path: Path,
) -> None:
    model = _write_model(tmp_path / "model.safetensors")
    engine = QuantizerEngine(duration_seconds=0.0)

    with pytest.raises(QuantizerError):
        engine.start_quantization(model, tmp_path / "out", "Q2_K")
    with pytest.raises(QuantizerError):
        engine.start_quantization(
            tmp_path / "missing.safetensors", tmp_path / "out", "Q4_K_M"
        )


def test_cancel_prevents_output_file(tmp_path: Path) -> None:
    model = _write_model(tmp_path / "model.safetensors")
    engine = QuantizerEngine(duration_seconds=0.0)
    cancel = threading.Event()
    cancel.set()
    output_dir = tmp_path / "out"

    with pytest.raises(QuantizationCancelled):
        engine.start_quantization(
            model, output_dir, "Q4_K_M", cancel_event=cancel
        )

    assert not (output_dir / "model-Q4_K_M.gguf").exists()


def test_quant_formats_are_exposed() -> None:
    assert QUANT_FORMATS[0] == "Q4_K_M"
    assert "Q5_K_M" in QUANT_FORMATS
    assert "Q8_0" in QUANT_FORMATS


def test_real_quantize_requires_gguf_input(tmp_path: Path) -> None:
    model = _write_model(tmp_path / "model.safetensors")
    tool = tmp_path / "llama-quantize.exe"
    tool.write_bytes(b"fake")
    engine = QuantizerEngine(
        duration_seconds=0.0, llama_quantize_path=tool
    )

    with pytest.raises(QuantizerToolchainError, match="GGUF 输入"):
        engine.real_quantize(
            model,
            tmp_path / "out" / "model-Q4_K_M.gguf",
            "Q4_K_M",
        )


def test_real_quantize_invokes_subprocess_runner(
    tmp_path: Path,
) -> None:
    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF-f16")
    tool = tmp_path / "llama-quantize.exe"
    tool.write_bytes(b"fake")
    output = tmp_path / "out" / "model-f16-Q4_K_M.gguf"
    calls: list[list[str]] = []

    def fake_runner(command, **kwargs):
        calls.append(list(command))
        Path(command[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[2]).write_bytes(b"GGUF-real")
        return SimpleNamespace(
            returncode=0,
            stdout="llama_model_quantize: done",
            stderr="",
        )

    engine = QuantizerEngine(
        duration_seconds=0.0,
        llama_quantize_path=tool,
        subprocess_runner=fake_runner,
    )
    logs: list[str] = []
    result = engine.start_quantization(
        source,
        tmp_path / "out",
        "q4_k_m",
        mode=MODE_REAL,
        on_progress=lambda percent, message: (
            logs.append(message) if message else None
        ),
    )

    assert result == output
    assert output.read_bytes() == b"GGUF-real"
    assert calls and calls[0][0] == str(tool)
    assert calls[0][1] == str(source)
    assert calls[0][2] == str(output)
    assert calls[0][3] == "Q4_K_M"
    assert any("真实模式" in line for line in logs)
    assert any("真实量化完成" in line for line in logs)


def test_real_quantize_failure_is_reported(tmp_path: Path) -> None:
    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF-f16")
    tool = tmp_path / "llama-quantize.exe"
    tool.write_bytes(b"fake")

    def failing_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=2,
            stdout="",
            stderr="unsupported tensor type",
        )

    engine = QuantizerEngine(
        duration_seconds=0.0,
        llama_quantize_path=tool,
        subprocess_runner=failing_runner,
    )

    with pytest.raises(QuantizerToolchainError, match="unsupported tensor"):
        engine.real_quantize(
            source,
            tmp_path / "out" / "model-Q4_K_M.gguf",
            "Q4_K_M",
        )


def test_real_toolchain_missing_is_explicit(tmp_path: Path) -> None:
    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF-f16")
    engine = QuantizerEngine(
        duration_seconds=0.0,
        llama_quantize_path=tmp_path / "missing-llama-quantize.exe",
    )

    assert engine.real_toolchain_available is False
    with pytest.raises(QuantizerToolchainError, match="llama-quantize"):
        engine.real_quantize(
            source,
            tmp_path / "out" / "model-Q4_K_M.gguf",
            "Q4_K_M",
        )


def test_real_quantize_streams_subprocess_output(
    tmp_path: Path, monkeypatch
) -> None:
    import src.core.quantizer as quantizer_module

    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF-f16")
    tool = tmp_path / "llama-quantize.exe"
    tool.write_bytes(b"fake")
    output = tmp_path / "out" / "model-f16-Q4_K_M.gguf"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"GGUF-real")

    class _Stream:
        def __init__(self) -> None:
            self._lines = [
                "llama_model_quantize: loading\n",
                "llama_model_quantize: done\n",
            ]

        def readline(self) -> str:
            return self._lines.pop(0) if self._lines else ""

        def close(self) -> None:
            pass

    class _Process:
        def __init__(self) -> None:
            self.stdout = _Stream()
            self.returncode = 0

        def wait(self, timeout=None) -> int:
            return 0

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

    monkeypatch.setattr(
        quantizer_module.subprocess, "Popen", lambda *a, **k: _Process()
    )
    logs: list[str] = []
    progress: list[int] = []
    engine = QuantizerEngine(
        duration_seconds=0.0, llama_quantize_path=tool
    )
    result = engine.real_quantize(
        source,
        output,
        "Q4_K_M",
        on_progress=lambda percent, message: (
            progress.append(percent),
            logs.append(message) if message else None,
        ),
    )

    assert result == output
    assert "llama_model_quantize: loading" in logs
    assert "llama_model_quantize: done" in logs
    assert any(percent > 10 for percent in progress)
    assert "真实量化完成" in logs[-1]

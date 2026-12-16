"""V2.1.0 实验室量化器（Mock）测试。"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.quantizer import (
    MODE_REAL,
    QUANT_FORMATS,
    SIMULATION_NOTICE,
    QuantizationCancelled,
    QuantizationEmergencyBrake,
    QuantizerEngine,
    QuantizerError,
    QuantizerToolchainError,
)
from src.core.stall_watchdog import (
    EMERGENCY_BRAKE_DISABLED_MESSAGE,
    emergency_brake_interrupted_message,
    emergency_brake_warning,
)
from tests.weight_helpers import write_fake_weight


def _write_model(path: Path, size: int = 2048) -> Path:
    return write_fake_weight(path, size)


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


def test_scan_filters_non_model_files_by_header(tmp_path: Path) -> None:
    root = tmp_path / "models"
    valid = _write_model(root / "Qwen2.5-7B" / "model.safetensors")
    valid_gguf = _write_model(root / "Qwen2.5-7B" / "model-f16.gguf")
    # 截图里出现的 SketchUp / Steam 普通 .bin：后缀像模型，内容不是。
    (root / "SketchUp" / "LayOut").mkdir(parents=True)
    (root / "SketchUp" / "LayOut" / "snapshot_blob.bin").write_bytes(
        b"\x00" * 64
    )
    (root / "Steam" / "controller").mkdir(parents=True)
    (root / "Steam" / "controller" / "controller_base.bin").write_bytes(
        b"NOT-A-MODEL" * 8
    )
    (root / "bad").mkdir()
    (root / "bad" / "broken.safetensors").write_bytes(b"x" * 2048)
    (root / "bad" / "fake.gguf").write_bytes(b"NOPE" + b"\x00" * 2044)
    _write_model(root / "llama.cpp" / "models" / "ggml-vocab-qwen2.gguf")

    engine = QuantizerEngine()
    models = engine.scan_models(root, include_gguf=True)

    assert {model.path for model in models} == {valid, valid_gguf}
    assert all(model.name == "Qwen2.5-7B" for model in models)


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
        Path(command[2]).write_bytes(b"GGUF" + b"\x00" * 4092)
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
    assert output.read_bytes() == b"GGUF" + b"\x00" * 4092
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
    output.write_bytes(b"GGUF" + b"\x00" * 4092)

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


def _write_batch(path: Path, body: str) -> Path:
    path.write_text(
        "@echo off\r\n" + body.replace("\n", "\r\n"),
        encoding="ascii",
    )
    return path


@pytest.mark.skipif(os.name != "nt", reason="Windows batch mock only")
def test_real_quantize_batch_streams_and_validates_output(
    tmp_path: Path,
) -> None:
    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF" + b"\x00" * 4092)
    tool = _write_batch(
        tmp_path / "llama-quantize.bat",
        "echo llama_model_quantize: loading %~nx1\n"
        "echo llama_model_quantize: target %3\n"
        'copy /Y "%~1" "%~2" >nul\n'
        "echo llama_model_quantize: done\n"
        "exit /b 0\n",
    )
    output = tmp_path / "out" / "model-Q4_K_M.gguf"
    logs: list[str] = []
    progress: list[int] = []
    engine = QuantizerEngine(duration_seconds=0.0)

    assert engine.resolve_llama_quantize(dlc_path=tmp_path) == tool
    result = engine.real_quantize(
        source,
        output,
        "Q4_K_M",
        dlc_path=tmp_path,
        on_progress=lambda percent, message: (
            progress.append(percent),
            logs.append(message) if message else None,
        ),
    )

    assert result == output
    assert output.read_bytes()[:4] == b"GGUF"
    assert output.stat().st_size == source.stat().st_size
    assert "llama_model_quantize: loading model-f16.gguf" in logs
    assert "llama_model_quantize: done" in logs
    assert any(percent > 10 for percent in progress)


@pytest.mark.skipif(os.name != "nt", reason="Windows batch mock only")
def test_real_quantize_batch_error_code_is_reported(
    tmp_path: Path,
) -> None:
    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF" + b"\x00" * 4092)
    tool = _write_batch(
        tmp_path / "llama-quantize.bat",
        "echo llama_model_quantize: unsupported tensor type 1>&2\n"
        "exit /b 3\n",
    )
    engine = QuantizerEngine(
        duration_seconds=0.0, llama_quantize_path=tool
    )

    with pytest.raises(
        QuantizerToolchainError, match="unsupported tensor type"
    ):
        engine.real_quantize(
            source,
            tmp_path / "out" / "model-Q4_K_M.gguf",
            "Q4_K_M",
        )


@pytest.mark.skipif(os.name != "nt", reason="Windows batch mock only")
def test_real_quantize_batch_validates_output_file(
    tmp_path: Path,
) -> None:
    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF" + b"\x00" * 4092)
    no_output = _write_batch(
        tmp_path / "no-output.bat",
        "echo fake success\n"
        "exit /b 0\n",
    )
    engine = QuantizerEngine(
        duration_seconds=0.0, llama_quantize_path=no_output
    )
    with pytest.raises(QuantizerToolchainError, match="未生成输出文件"):
        engine.real_quantize(
            source,
            tmp_path / "out" / "missing.gguf",
            "Q4_K_M",
        )

    tiny = _write_batch(
        tmp_path / "tiny.bat",
        'echo GGUFtiny> "%~2"\n'
        "exit /b 0\n",
    )
    engine = QuantizerEngine(
        duration_seconds=0.0, llama_quantize_path=tiny
    )
    with pytest.raises(QuantizerToolchainError, match="过小"):
        engine.real_quantize(
            source,
            tmp_path / "out" / "tiny.gguf",
            "Q4_K_M",
        )


def test_real_quantize_cancel_terminates_process(
    tmp_path: Path, monkeypatch
) -> None:
    import src.core.quantizer as quantizer_module

    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF" + b"\x00" * 4092)
    tool = tmp_path / "llama-quantize.exe"
    tool.write_bytes(b"fake")

    class _SlowStream:
        def __init__(self) -> None:
            self._first = True

        def readline(self) -> str:
            if self._first:
                self._first = False
                return "llama_model_quantize: starting\n"
            time.sleep(5)
            return ""

        def close(self) -> None:
            pass

    class _Process:
        def __init__(self) -> None:
            self.stdout = _SlowStream()
            self.returncode = 0
            self.terminated = False
            self.killed = False

        def wait(self, timeout=None) -> int:
            return 0

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

    process = _Process()
    monkeypatch.setattr(
        quantizer_module.subprocess, "Popen", lambda *a, **k: process
    )
    cancel = threading.Event()

    def on_progress(percent: int, message: str) -> None:
        if "starting" in message:
            cancel.set()

    engine = QuantizerEngine(
        duration_seconds=0.0, llama_quantize_path=tool
    )
    with pytest.raises(QuantizationCancelled):
        engine.real_quantize(
            source,
            tmp_path / "out" / "cancel.gguf",
            "Q4_K_M",
            cancel_event=cancel,
            on_progress=on_progress,
        )
    assert process.terminated is True
    assert not (tmp_path / "out" / "cancel.gguf").exists()


def _quantizer_asset_paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    source = tmp_path / "model-f16.gguf"
    source.write_bytes(b"GGUF-f16")
    tool = tmp_path / "llama-quantize.exe"
    tool.write_bytes(b"fake")
    output = tmp_path / "out" / "model-f16-Q4_K_M.gguf"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"GGUF" + b"\x00" * 4092)
    return source, tool, output


def test_quantizer_emergency_brake_does_not_interrupt_continuous_output(
    tmp_path: Path, monkeypatch
) -> None:
    import src.core.quantizer as quantizer_module

    source, tool, output = _quantizer_asset_paths(tmp_path)

    class _Stream:
        def __init__(self) -> None:
            self._count = 0

        def readline(self) -> str:
            if self._count >= 6:
                return ""
            self._count += 1
            time.sleep(0.15)
            return f"llama_model_quantize: line {self._count}\n"

        def close(self) -> None:
            pass

    class _Process:
        def __init__(self) -> None:
            self.stdout = _Stream()
            self.terminated = False

        def poll(self) -> None:
            return None

        def wait(self, timeout=None) -> int:
            return 0

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            pass

    process = _Process()
    monkeypatch.setattr(
        quantizer_module.subprocess, "Popen", lambda *a, **k: process
    )
    logs: list[str] = []
    engine = QuantizerEngine(
        duration_seconds=0.0,
        llama_quantize_path=tool,
        emergency_brake=True,
        stall_timeout_seconds=0.5,
    )

    result = engine.real_quantize(
        source,
        output,
        "Q4_K_M",
        on_progress=lambda p, m: logs.append(m) if m else None,
    )

    assert result == output
    assert process.terminated is False
    assert not any("正在尝试安全中断" in line for line in logs)


def test_quantizer_emergency_brake_interrupts_silent_process(
    tmp_path: Path, monkeypatch
) -> None:
    import src.core.quantizer as quantizer_module

    source, tool, output = _quantizer_asset_paths(tmp_path)

    class _Stream:
        def __init__(self) -> None:
            self._stop = threading.Event()

        def readline(self) -> str:
            self._stop.wait(5)
            return ""

        def close(self) -> None:
            pass

        def stop(self) -> None:
            self._stop.set()

    class _Process:
        def __init__(self) -> None:
            self.stdout = _Stream()
            self.returncode: int | None = None
            self.terminated = False

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout=None) -> int:
            if self.returncode is None:
                raise RuntimeError("process still running")
            return int(self.returncode)

        def terminate(self) -> None:
            self.terminated = True
            self.returncode = 1
            self.stdout.stop()

        def kill(self) -> None:
            self.terminated = True
            self.returncode = 1
            self.stdout.stop()

    process = _Process()
    monkeypatch.setattr(
        quantizer_module.subprocess, "Popen", lambda *a, **k: process
    )
    logs: list[str] = []
    engine = QuantizerEngine(
        duration_seconds=0.0,
        llama_quantize_path=tool,
        emergency_brake=True,
        stall_timeout_seconds=0.2,
    )

    with pytest.raises(QuantizationEmergencyBrake) as caught:
        engine.real_quantize(
            source,
            output,
            "Q4_K_M",
            on_progress=lambda p, m: logs.append(m) if m else None,
        )

    assert str(caught.value) == emergency_brake_interrupted_message(0.2)
    assert emergency_brake_warning(0.2) in logs
    assert process.terminated is True
    assert not any(
        thread.name == "fmzoz-stall-watchdog" and thread.is_alive()
        for thread in threading.enumerate()
    )


def test_quantizer_emergency_brake_disabled_waits_and_prints_notice(
    tmp_path: Path, monkeypatch
) -> None:
    import src.core.quantizer as quantizer_module

    source, tool, output = _quantizer_asset_paths(tmp_path)

    class _Stream:
        def __init__(self) -> None:
            self._first = True

        def readline(self) -> str:
            if not self._first:
                return ""
            self._first = False
            time.sleep(0.6)
            return "llama_model_quantize: quietly finished\n"

        def close(self) -> None:
            pass

    class _Process:
        def __init__(self) -> None:
            self.stdout = _Stream()
            self.terminated = False

        def poll(self) -> None:
            return None

        def wait(self, timeout=None) -> int:
            return 0

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            pass

    process = _Process()
    monkeypatch.setattr(
        quantizer_module.subprocess, "Popen", lambda *a, **k: process
    )
    logs: list[str] = []
    engine = QuantizerEngine(
        duration_seconds=0.0,
        llama_quantize_path=tool,
        emergency_brake=False,
        stall_timeout_seconds=0.1,
    )

    result = engine.real_quantize(
        source,
        output,
        "Q4_K_M",
        on_progress=lambda p, m: logs.append(m) if m else None,
    )

    assert result == output
    assert process.terminated is False
    assert EMERGENCY_BRAKE_DISABLED_MESSAGE in logs
    assert not any("正在尝试安全中断" in line for line in logs)

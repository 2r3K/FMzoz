"""V2.0.0 模型剪枝 Mock 任务与参数测试。"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.core.pruner import (
    METHOD_L1,
    METHOD_MAGNITUDE,
    MODE_MOCK,
    MODE_REAL,
    PruningCancelled,
    PruningError,
    PruningJob,
)


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_mock_pruning_logs_and_writes_file(tmp_path: Path) -> None:
    model = _write(tmp_path / "models" / "Qwen2.5-7B-Instruct.gguf")
    output_dir = tmp_path / "pruned"
    logs: list[str] = []
    progress: list[int] = []
    job = PruningJob(
        input_model_path=str(model),
        output_dir=str(output_dir),
        pruning_method=METHOD_L1,
        target_sparsity=0.5,
        mode=MODE_MOCK,
        duration_seconds=0.0,
    )

    result = job.run(
        on_progress=lambda percent, message: (
            progress.append(percent),
            logs.append(message) if message else None,
        )
    )

    assert result == output_dir / "Qwen2.5-7B-Instruct-sparsity-50.gguf"
    assert result.is_file()
    assert result.stat().st_size == 48 * 1024
    data = result.read_bytes()
    assert data.startswith(b"GGUF")
    assert b"FMZOZ_SIMULATED_PRUNING" in data
    assert progress[0] == 0 and progress[-1] == 100
    joined = "\n".join(logs)
    assert "Analyzing weight distribution of 291 layers" in joined
    assert "Applying L1 Norm pruning with 50% sparsity" in joined
    assert "Removed 1,245,678,912 parameters" in joined
    assert "Accuracy degradation may occur" in joined
    assert "Pruning complete" in joined


def test_high_sparsity_adds_extra_warning(tmp_path: Path) -> None:
    model = _write(tmp_path / "model.gguf")
    logs: list[str] = []
    result = PruningJob(
        input_model_path=str(model),
        output_dir=str(tmp_path / "out"),
        pruning_method=METHOD_MAGNITUDE,
        target_sparsity=0.9,
        duration_seconds=0.0,
    ).run(
        on_progress=lambda percent, message: (
            logs.append(message) if message else None
        )
    )

    assert result.name == "model-sparsity-90.gguf"
    assert any("Sparsity above 80%" in line for line in logs)


def test_real_mode_raises_not_implemented(tmp_path: Path) -> None:
    model = _write(tmp_path / "model.gguf")
    job = PruningJob(
        input_model_path=str(model),
        output_dir=str(tmp_path / "out"),
        pruning_method=METHOD_L1,
        target_sparsity=0.3,
        mode=MODE_REAL,
        duration_seconds=0.0,
    )

    with pytest.raises(NotImplementedError, match="Neural Compressor"):
        job.run()


def test_invalid_method_and_sparsity_are_rejected(tmp_path: Path) -> None:
    model = _write(tmp_path / "model.gguf")
    with pytest.raises(PruningError, match="未知剪枝方法"):
        PruningJob(
            input_model_path=str(model),
            output_dir=str(tmp_path / "out"),
            pruning_method="magic",
        ).run()
    with pytest.raises(PruningError, match="target_sparsity"):
        PruningJob(
            input_model_path=str(model),
            output_dir=str(tmp_path / "out"),
            target_sparsity=1.0,
        ).run()


def test_cancel_prevents_output_file(tmp_path: Path) -> None:
    model = _write(tmp_path / "model.gguf")
    cancel = threading.Event()
    cancel.set()
    output_dir = tmp_path / "cancel"
    job = PruningJob(
        input_model_path=str(model),
        output_dir=str(output_dir),
        duration_seconds=0.0,
    )

    with pytest.raises(PruningCancelled):
        job.run(cancel_event=cancel)

    assert not list(output_dir.glob("*.gguf"))

"""V2.0.0 全量微调 Mock 任务、参数防呆与真实接口预留测试。"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.core.fine_tuner import (
    DEFAULT_LEARNING_RATE,
    FULL_FINETUNE_WARNING,
    FullFineTuneCancelled,
    FullFineTuneError,
    FullFineTuningJob,
    MODE_MOCK,
    MODE_REAL,
    estimate_full_ft_vram_gb,
    format_learning_rate,
)


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    _write(root / "train.jsonl", b'{"text": "hello"}\n')
    _write(root / "notes.txt", b"sample")
    return root


def test_mock_full_finetune_logs_and_writes_placeholder(
    tmp_path: Path,
) -> None:
    model = _write(
        tmp_path / "models" / "Qwen2.5-7B-Instruct.gguf", b"m" * 4096
    )
    output_dir = tmp_path / "full-ft"
    logs: list[str] = []
    progress: list[int] = []
    job = FullFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(output_dir),
        learning_rate=DEFAULT_LEARNING_RATE,
        epochs=3,
        mode=MODE_MOCK,
        duration_seconds=0.0,
    )

    result = job.run(
        on_progress=lambda percent, message: (
            progress.append(percent),
            logs.append(message) if message else None,
        )
    )

    assert result == output_dir / "Qwen2.5-7B-Instruct-full-ft.gguf"
    assert result.is_file()
    assert result.stat().st_size == 64 * 1024
    data = result.read_bytes()
    assert data.startswith(b"GGUF")
    assert b"FMZOZ_SIMULATED_FULL_FINETUNE" in data
    assert b"epochs=3" in data
    assert progress[0] == 0 and progress[-1] == 100

    assert logs[0] == (
        "[INFO] Initializing full parameter updates for 7B model..."
    )
    joined = "\n".join(logs)
    assert "[WARN] Full fine-tuning requires ~56GB VRAM" in joined
    assert "for weights + gradients + optimizer states." in joined
    assert "[INFO] Epoch 1/3 | Loss: 1.245 | LR: 2e-5" in joined
    assert "[INFO] Epoch 3/3 | Loss: 0.518 | LR: 2e-5" in joined
    assert "[WARN] Simulating highly intensive matrix multiplications..." in joined
    assert "Converting merged weights to GGUF placeholder" in joined
    assert logs[-1] == (
        "[INFO] Full fine-tuning simulated successfully. "
        "Real training requires cloud A100/H100 clusters."
    )


def test_full_finetune_vram_estimate_and_lr_format() -> None:
    assert estimate_full_ft_vram_gb(7.0) == 56
    assert estimate_full_ft_vram_gb(1.5) == 12
    assert estimate_full_ft_vram_gb(0.0) == 56
    assert format_learning_rate(2e-5) == "2e-5"
    assert format_learning_rate(1e-4) == "1e-4"
    assert "80GB" in FULL_FINETUNE_WARNING
    assert "死机" in FULL_FINETUNE_WARNING


def test_epochs_and_learning_rate_are_reflected_in_logs(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "models" / "student-1.5b.gguf")
    logs: list[str] = []
    result = FullFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(tmp_path / "out"),
        learning_rate=5e-5,
        epochs=2,
        duration_seconds=0.0,
    ).run(
        on_progress=lambda percent, message: (
            logs.append(message) if message else None
        )
    )

    assert result.name == "student-1.5b-full-ft.gguf"
    joined = "\n".join(logs)
    assert "Initializing full parameter updates for 1.5B model" in joined
    assert "requires ~12GB VRAM" in joined
    assert "Epoch 1/2 | Loss: 1.245 | LR: 5e-5" in joined
    assert "Epoch 2/2 | Loss: 0.842 | LR: 5e-5" in joined


def test_real_mode_raises_not_implemented_with_training_stack(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "model.gguf")
    job = FullFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(tmp_path / "out"),
        learning_rate=2e-5,
        epochs=3,
        mode=MODE_REAL,
        duration_seconds=0.0,
    )

    with pytest.raises(NotImplementedError) as caught:
        job.run()
    message = str(caught.value)
    assert "transformers.Trainer" in message
    assert "DeepSpeed" in message
    assert "fp16" in message and "bf16" in message
    assert "未来版本" in message
    assert not list((tmp_path / "out").glob("*.gguf"))


def test_invalid_dataset_learning_rate_and_epochs_are_rejected(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "model.gguf")
    dataset = _dataset(tmp_path)
    empty_dataset = tmp_path / "empty-dataset"
    empty_dataset.mkdir()
    with pytest.raises(FullFineTuneError, match="未找到 .jsonl"):
        FullFineTuningJob(
            base_model_path=str(model),
            dataset_dir=str(empty_dataset),
            output_dir=str(tmp_path / "out1"),
        ).run()
    with pytest.raises(FullFineTuneError, match="learning_rate"):
        FullFineTuningJob(
            base_model_path=str(model),
            dataset_dir=str(dataset),
            output_dir=str(tmp_path / "out2"),
            learning_rate=0.0,
        ).run()
    with pytest.raises(FullFineTuneError, match="epochs"):
        FullFineTuningJob(
            base_model_path=str(model),
            dataset_dir=str(dataset),
            output_dir=str(tmp_path / "out3"),
            epochs=0,
        ).run()


def test_cancel_prevents_output_file(tmp_path: Path) -> None:
    model = _write(tmp_path / "model.gguf")
    cancel = threading.Event()
    cancel.set()
    output_dir = tmp_path / "cancel"
    job = FullFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(output_dir),
        learning_rate=2e-5,
        epochs=3,
        duration_seconds=0.0,
    )

    with pytest.raises(FullFineTuneCancelled):
        job.run(cancel_event=cancel)

    assert not list(output_dir.glob("*.gguf"))

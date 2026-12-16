"""V2.2.0 指令微调 Mock 任务、LoRA 参数与真实链路前置条件测试。"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.core.fine_tuner import (
    INSTRUCTION_FINETUNE_GUIDE,
    INSTRUCTION_LORA_RANKS,
    InstructionFineTuneCancelled,
    InstructionFineTuneError,
    InstructionFineTuningJob,
    MODE_MOCK,
    MODE_REAL,
)
from src.core.runtime_manager import RuntimeManager


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "instructions"
    _write(
        root / "train.jsonl",
        b'{"instruction": "hello", "output": "hi"}\n',
    )
    _write(root / "extra.txt", b"sample")
    return root


def test_mock_instruction_logs_and_writes_gguf(tmp_path: Path) -> None:
    model = _write(
        tmp_path / "models" / "Qwen2.5-7B-Instruct.gguf",
        b"m" * 4096,
    )
    output_dir = tmp_path / "instruct"
    logs: list[str] = []
    progress: list[int] = []
    job = InstructionFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(output_dir),
        lora_rank=16,
        learning_rate=1e-4,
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

    expected = (
        output_dir / "qwen2.5-7b-instruct-instruct-lora-r16.gguf"
    )
    assert result == expected
    assert result.is_file()
    assert result.stat().st_size == 64 * 1024
    data = result.read_bytes()
    assert data.startswith(b"GGUF")
    assert b"FMZOZ_SIMULATED_INSTRUCTION_FINETUNE" in data
    assert b"lora_rank=16" in data
    assert progress[0] == 0 and progress[-1] == 100

    assert logs[0] == (
        "[INFO] Formatting instruction dataset into "
        "prompt-completion pairs..."
    )
    joined = "\n".join(logs)
    assert "[INFO] Injecting LoRA adapters with rank=16..." in joined
    assert (
        "[INFO] Trainable params: 21.5M || All params: 7.6B || "
        "Trainable%: 0.28%" in joined
    )
    assert (
        "[INFO] Epoch 1/3 | CrossEntropy Loss: 0.825 | LR: 1e-4"
        in joined
    )
    assert (
        "[INFO] Epoch 3/3 | CrossEntropy Loss: 0.438 | LR: 1e-4"
        in joined
    )
    assert "[INFO] Saving instruction-tuned model to " in joined
    assert "qwen2.5-7b-instruct-instruct-lora-r16.gguf" in joined
    assert logs[-1] == (
        "[INFO] Instruction fine-tuning simulated successfully. "
        "Adapter ready for local assistant deployment."
    )


def test_lora_rank_and_learning_rate_change_trainable_params(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "models" / "Qwen2.5-7B-Instruct.gguf")
    logs: list[str] = []
    result = InstructionFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(tmp_path / "out"),
        lora_rank=8,
        learning_rate=2e-5,
        epochs=2,
        duration_seconds=0.0,
    ).run(
        on_progress=lambda percent, message: (
            logs.append(message) if message else None
        )
    )

    assert result.name.endswith("-instruct-lora-r8.gguf")
    joined = "\n".join(logs)
    assert "Injecting LoRA adapters with rank=8" in joined
    assert "Trainable params: 10.8M || All params: 7.6B" in joined
    assert "Trainable%: 0.14%" in joined
    assert "Epoch 1/2 | CrossEntropy Loss: 0.825 | LR: 2e-5" in joined
    assert "Epoch 2/2 | CrossEntropy Loss: 0.612 | LR: 2e-5" in joined
    assert INSTRUCTION_LORA_RANKS == (8, 16, 32, 64)
    assert "仅需 8GB 显存" in INSTRUCTION_FINETUNE_GUIDE


def test_real_mode_without_heavy_dlc_errors_instead_of_mock(
    tmp_path: Path,
) -> None:
    model = tmp_path / "Qwen2-1.5B"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    job = InstructionFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(tmp_path / "out"),
        lora_rank=16,
        learning_rate=1e-4,
        epochs=3,
        mode=MODE_REAL,
        duration_seconds=0.0,
        runtime_manager=RuntimeManager(
            state_path=tmp_path / "runtime.json"
        ),
    )

    with pytest.raises(InstructionFineTuneError) as caught:
        job.run()
    message = str(caught.value)
    assert "未找到重型训练 DLC" in message
    assert "heavy_worker.py" in message
    assert not list((tmp_path / "out").glob("*.gguf"))
    assert not (tmp_path / "out" / "adapter_config.json").exists()


def test_invalid_rank_dataset_learning_rate_and_epochs_are_rejected(
    tmp_path: Path,
) -> None:
    model = _write(tmp_path / "model.gguf")
    dataset = _dataset(tmp_path)
    with pytest.raises(InstructionFineTuneError, match="lora_rank"):
        InstructionFineTuningJob(
            base_model_path=str(model),
            dataset_dir=str(dataset),
            output_dir=str(tmp_path / "out1"),
            lora_rank=12,
        ).run()
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InstructionFineTuneError, match="未找到 .jsonl"):
        InstructionFineTuningJob(
            base_model_path=str(model),
            dataset_dir=str(empty),
            output_dir=str(tmp_path / "out2"),
        ).run()
    with pytest.raises(InstructionFineTuneError, match="learning_rate"):
        InstructionFineTuningJob(
            base_model_path=str(model),
            dataset_dir=str(dataset),
            output_dir=str(tmp_path / "out3"),
            learning_rate=0.0,
        ).run()
    with pytest.raises(InstructionFineTuneError, match="epochs"):
        InstructionFineTuningJob(
            base_model_path=str(model),
            dataset_dir=str(dataset),
            output_dir=str(tmp_path / "out4"),
            epochs=0,
        ).run()


def test_cancel_prevents_output_file(tmp_path: Path) -> None:
    model = _write(tmp_path / "model.gguf")
    cancel = threading.Event()
    cancel.set()
    output_dir = tmp_path / "cancel"
    job = InstructionFineTuningJob(
        base_model_path=str(model),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(output_dir),
        lora_rank=16,
        learning_rate=1e-4,
        epochs=3,
        duration_seconds=0.0,
    )

    with pytest.raises(InstructionFineTuneCancelled):
        job.run(cancel_event=cancel)

    assert not list(output_dir.glob("*.gguf"))

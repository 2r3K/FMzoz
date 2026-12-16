"""V2.1.0 模型蒸馏 Mock 任务与参数防呆测试。"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from src.core.distiller import (
    MODE_MOCK,
    MODE_REAL,
    STRATEGY_ATTENTION,
    STRATEGY_STANDARD,
    DistillationCancelled,
    DistillationError,
    DistillationJob,
    DistillModelInfo,
    dataset_files,
    model_parameter_billions,
    validate_teacher_student,
)


def _write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _models(tmp_path: Path) -> tuple[Path, Path]:
    teacher = _write(tmp_path / "models" / "Qwen2.5-7B-Instruct.gguf")
    student = _write(tmp_path / "models" / "Qwen2.5-1.5B-Instruct.gguf")
    return teacher, student


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    _write(root / "train.jsonl", b'{"text": "hello"}\n')
    _write(root / "notes.txt", b"sample")
    return root


def test_parameter_parser_and_dataset_scan(tmp_path: Path) -> None:
    assert model_parameter_billions("Qwen2.5-7B-Instruct") == 7.0
    assert model_parameter_billions("student-0.5b.gguf") == 0.5
    assert model_parameter_billions("model-1.5B") == 1.5
    assert model_parameter_billions("unknown-model") == 0.0
    root = _dataset(tmp_path)
    assert len(dataset_files(root)) == 2


def test_teacher_student_guard() -> None:
    teacher = DistillModelInfo("teacher-7B", Path("teacher"), 7.0, 100)
    student = DistillModelInfo("student-1.5B", Path("student"), 1.5, 50)

    assert validate_teacher_student(teacher, student)[0] is True
    ok, message = validate_teacher_student(student, teacher)
    assert ok is False
    assert "教师模型参数应大于学生模型" in message
    same = DistillModelInfo("same", Path("same"), 1.0, 10)
    assert validate_teacher_student(same, same)[0] is False


def test_mock_distillation_logs_and_writes_gguf(tmp_path: Path) -> None:
    teacher_path, student_path = _models(tmp_path)
    dataset = _dataset(tmp_path)
    output_dir = tmp_path / "output"
    logs: list[str] = []
    progress: list[int] = []
    job = DistillationJob(
        teacher_model_path=str(teacher_path),
        student_model_path=str(student_path),
        dataset_dir=str(dataset),
        output_dir=str(output_dir),
        strategy=STRATEGY_ATTENTION,
        mode=MODE_MOCK,
        duration_seconds=0.0,
    )

    result = job.run(
        on_progress=lambda percent, message: (
            progress.append(percent),
            logs.append(message) if message else None,
        )
    )

    assert result == output_dir / (
        "Qwen2.5-1.5B-Instruct-distilled-attention_transfer.gguf"
    )
    assert result.is_file()
    assert result.stat().st_size == 48 * 1024
    data = result.read_bytes()
    assert data.startswith(b"GGUF")
    assert b"FMZOZ_SIMULATED_DISTILLATION" in data
    assert progress[0] == 0 and progress[-1] == 100
    joined = "\n".join(logs)
    assert "[INFO] Loading dataset... found" in joined
    assert "[WARN] CUDA Out of Memory detected" in joined
    assert "Epoch 1/3 | Loss:" in joined
    assert "Epoch 3/3 | Loss:" in joined
    assert "Distillation complete" in joined


def test_real_mode_without_heavy_dlc_is_reported(tmp_path: Path) -> None:
    teacher_path, student_path = _models(tmp_path)
    job = DistillationJob(
        teacher_model_path=str(teacher_path),
        student_model_path=str(student_path),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(tmp_path / "out"),
        strategy=STRATEGY_STANDARD,
        mode=MODE_REAL,
        duration_seconds=0.0,
    )

    with pytest.raises(DistillationError, match="未找到重型训练 DLC"):
        job.run()


def test_invalid_teacher_or_dataset_is_rejected(tmp_path: Path) -> None:
    teacher_path, student_path = _models(tmp_path)
    with pytest.raises(DistillationError, match="参数应大于"):
        DistillationJob(
            teacher_model_path=str(student_path),
            student_model_path=str(teacher_path),
            dataset_dir=str(_dataset(tmp_path)),
            output_dir=str(tmp_path / "out"),
        ).run()
    with pytest.raises(DistillationError, match="未找到 .jsonl"):
        DistillationJob(
            teacher_model_path=str(teacher_path),
            student_model_path=str(student_path),
            dataset_dir=str(tmp_path / "empty-dataset"),
            output_dir=str(tmp_path / "out"),
        ).run()


def test_cancel_prevents_output_file(tmp_path: Path) -> None:
    teacher_path, student_path = _models(tmp_path)
    cancel = threading.Event()
    cancel.set()
    output_dir = tmp_path / "cancel-out"
    job = DistillationJob(
        teacher_model_path=str(teacher_path),
        student_model_path=str(student_path),
        dataset_dir=str(_dataset(tmp_path)),
        output_dir=str(output_dir),
        mode=MODE_MOCK,
        duration_seconds=0.0,
    )

    with pytest.raises(DistillationCancelled):
        job.run(cancel_event=cancel)

    assert not list(output_dir.glob("*.gguf"))

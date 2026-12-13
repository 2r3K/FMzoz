"""V2.0.0 实验室微调/剪枝/蒸馏骨架测试。"""

from __future__ import annotations

import pytest

from src.core.capability import CapabilityManager
from src.core.distiller import (
    DistillationConfig,
    Distiller,
    DistillNotImplementedError,
)
from src.core.fine_tuner import (
    FineTuner,
    FullFineTuneConfig,
    LoraConfig,
    VectorTuneConfig,
)
from src.core.hardware import HardwareInfo
from src.core.pruner import PruneConfig, Pruner, PruneNotImplementedError


def _hardware(vram: float, ram: float) -> HardwareInfo:
    return HardwareInfo(
        ram_total_gb=ram,
        vram_total_gb=vram,
        has_cuda=True,
        has_nvidia_gpu=True,
        gpu_name="GPU",
    )


def test_fine_tuner_capability_gates() -> None:
    low = FineTuner(CapabilityManager(_hardware(4.0, 16.0)))
    mid = FineTuner(CapabilityManager(_hardware(8.0, 32.0)))
    high = FineTuner(CapabilityManager(_hardware(24.0, 64.0)))

    assert low.can_run_lora() is False
    assert mid.can_run_lora() is True
    assert mid.can_run_vector() is True
    assert mid.can_run_full() is False
    assert high.can_run_full() is True

    with pytest.raises(NotImplementedError, match="门槛"):
        low.start_lora(LoraConfig())
    with pytest.raises(NotImplementedError, match="peft"):
        mid.start_lora(LoraConfig())
    with pytest.raises(NotImplementedError, match="Trainer"):
        high.start_full(FullFineTuneConfig())
    with pytest.raises(NotImplementedError, match="sentence-transformers"):
        mid.start_vector(VectorTuneConfig())


def test_pruner_configuration_and_gate() -> None:
    low = Pruner(CapabilityManager(_hardware(4.0, 16.0)))
    high = Pruner(CapabilityManager(_hardware(24.0, 64.0)))

    assert low.can_run() is False
    assert high.can_run() is True
    with pytest.raises(ValueError, match="sparsity"):
        high.start(PruneConfig(sparsity=1.0))
    with pytest.raises(PruneNotImplementedError, match="门槛"):
        low.start(PruneConfig(sparsity=0.3))
    with pytest.raises(PruneNotImplementedError, match="torch"):
        high.start(PruneConfig(sparsity=0.3))


def test_distiller_teacher_student_configuration() -> None:
    low = Distiller(CapabilityManager(_hardware(4.0, 16.0)))
    high = Distiller(CapabilityManager(_hardware(24.0, 64.0)))

    assert low.can_run() is False
    assert high.can_run() is True
    with pytest.raises(ValueError, match="教师模型"):
        high.start(DistillationConfig(student_model="student"))
    with pytest.raises(ValueError, match="学生模型"):
        high.start(DistillationConfig(teacher_model="teacher"))
    with pytest.raises(ValueError, match="alpha"):
        high.start(
            DistillationConfig(
                teacher_model="teacher",
                student_model="student",
                alpha=1.0,
            )
        )
    with pytest.raises(DistillNotImplementedError, match="门槛"):
        low.start(
            DistillationConfig(
                teacher_model="teacher",
                student_model="student",
            )
        )
    with pytest.raises(DistillNotImplementedError, match="logits"):
        high.start(
            DistillationConfig(
                teacher_model="teacher",
                student_model="student",
            )
        )

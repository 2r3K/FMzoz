r"""实验室模型蒸馏：Mock 任务 + 重型 DLC 真实训练。

- Mock 模式：低/中配机器使用，12 秒模拟教师软标签、学生反向传播，
  输出 Loss/Epoch/LR 日志，并写出几十 KB 的占位 .gguf；
- Real 模式：通过重型 DLC 的 ``heavy_worker.py --task distill`` 执行真实
  教师/学生蒸馏。教师前向在 ``torch.no_grad()`` 下生成软标签，学生用
  KL 散度 + 交叉熵训练；支持 standard_kd / feature_alignment /
  attention_transfer。缺少依赖或模型/数据不合法时输出中文错误，绝不回退 Mock。

真实蒸馏通常需要 torch、transformers、datasets、accelerate；
可选依赖 neural-compressor 只影响剪枝增强，不会影响本模块。
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .capability import FEATURE_DISTILL, CapabilityManager
from .heavy_runner import HeavyTrainingConfig
from .heavy_task import (
    execute_heavy_task,
    validate_causal_model_output,
)

__all__ = [
    "DISTILL_STRATEGIES",
    "MODE_MOCK",
    "MODE_REAL",
    "STRATEGY_ATTENTION",
    "STRATEGY_FEATURE",
    "STRATEGY_LABELS",
    "STRATEGY_STANDARD",
    "DistillModelInfo",
    "DistillationConfig",
    "DistillationError",
    "DistillationJob",
    "DistillationCancelled",
    "Distiller",
    "dataset_files",
    "model_parameter_billions",
    "validate_teacher_student",
]

MODE_MOCK = "mock"
MODE_REAL = "real"

STRATEGY_STANDARD = "standard_kd"
STRATEGY_FEATURE = "feature_alignment"
STRATEGY_ATTENTION = "attention_transfer"
DISTILL_STRATEGIES = (
    STRATEGY_STANDARD,
    STRATEGY_FEATURE,
    STRATEGY_ATTENTION,
)
STRATEGY_LABELS = {
    STRATEGY_STANDARD: "标准 KD",
    STRATEGY_FEATURE: "特征对齐",
    STRATEGY_ATTENTION: "注意力迁移",
}

DEFAULT_DURATION_SECONDS = 12.0
SIMULATED_FILE_BYTES = 48 * 1024
SUPPORTED_DATASET_SUFFIXES = (".jsonl", ".txt")
_ILLEGAL_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_PARAM_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z])"
)


class DistillationError(RuntimeError):
    """蒸馏参数错误。"""


class DistillationCancelled(RuntimeError):
    """用户中止了模拟蒸馏任务。"""


class DistillNotImplementedError(NotImplementedError):
    """旧版 Distiller 门面的占位错误；真实执行请使用 DistillationJob。"""


@dataclass(frozen=True)
class DistillModelInfo:
    """用于教师/学生下拉框与参数比较的模型信息。"""

    name: str
    path: Path
    params_b: float
    size_bytes: int = 0

    @property
    def label(self) -> str:
        if self.params_b > 0:
            scale = f"{self.params_b:g}B"
        else:
            scale = "参数未知"
        return f"{self.name}  ·  {scale}"


def model_parameter_billions(value: str | os.PathLike[str]) -> float:
    """从模型名/路径中解析 7B、1.5B、0.5B 等参数规模。"""
    text = str(value)
    matches = _PARAM_RE.findall(text)
    if not matches:
        return 0.0
    try:
        # 目录名可能同时包含 7B 和 1.5B，优先取最大的参数标注。
        return max(float(item) for item in matches)
    except ValueError:
        return 0.0


def dataset_files(dataset_dir: str | os.PathLike[str]) -> list[Path]:
    """递归查找数据集目录中的 .jsonl / .txt 文件。"""
    root = Path(dataset_dir).expanduser()
    if not root.is_dir():
        return []
    found: list[Path] = []
    for path in root.rglob("*"):
        try:
            if path.is_file() and path.suffix.lower() in SUPPORTED_DATASET_SUFFIXES:
                found.append(path)
        except OSError:
            continue
    return found


def _model_info(path_value: str | os.PathLike[str]) -> DistillModelInfo:
    path = Path(path_value).expanduser()
    name = path.stem if path.suffix else path.name
    if path.is_dir():
        name = path.name
        size = 0
    else:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
    return DistillModelInfo(
        name=name or "未命名模型",
        path=path,
        params_b=model_parameter_billions(name or str(path)),
        size_bytes=size,
    )


def validate_teacher_student(
    teacher: DistillModelInfo, student: DistillModelInfo
) -> tuple[bool, str]:
    """教师必须比学生大；优先比较参数量，未知时回退文件大小。"""
    if teacher.path == student.path:
        return False, "⚠️ 教师模型和学生模型不能是同一个文件。"
    if teacher.params_b > 0 and student.params_b > 0:
        if teacher.params_b <= student.params_b:
            return False, "⚠️ 教师模型参数应大于学生模型，请重新选择。"
        return True, ""
    if teacher.size_bytes > 0 and student.size_bytes > 0:
        if teacher.size_bytes <= student.size_bytes:
            return False, "⚠️ 教师模型参数应大于学生模型，请重新选择。"
        return True, ""
    return True, ""


@dataclass(frozen=True)
class DistillationConfig:
    teacher_model: str = ""
    student_model: str = ""
    dataset_path: str = ""
    output_dir: str = ""
    strategy: str = STRATEGY_STANDARD
    temperature: float = 2.0
    alpha: float = 0.5
    learning_rate: float = 5e-5
    epochs: int = 3
    batch_size: int = 1
    extra: dict[str, object] = field(default_factory=dict)


@dataclass
class DistillationJob:
    """一次蒸馏任务，可由 UI QThread 调用 :meth:`run`。"""

    teacher_model_path: str
    student_model_path: str
    dataset_dir: str
    output_dir: str
    strategy: str = STRATEGY_STANDARD
    mode: str = MODE_MOCK
    duration_seconds: float = DEFAULT_DURATION_SECONDS
    simulated_file_bytes: int = SIMULATED_FILE_BYTES
    force_real: bool = False
    dlc_path: str = ""
    python_executable: str = ""
    runtime_manager: Any | None = field(
        default=None, repr=False, compare=False
    )
    temperature: float = 2.0
    alpha: float = 0.5
    learning_rate: float = 5e-5
    epochs: int = 3
    batch_size: int = 1
    max_length: int = 2048
    emergency_brake: bool = True
    stall_timeout_seconds: float | None = None

    def run(
        self,
        *,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        """执行 Mock 或 Real 蒸馏。"""
        teacher = _model_info(self.teacher_model_path)
        student = _model_info(self.student_model_path)
        if not teacher.path.exists():
            raise DistillationError(f"教师模型不存在：{teacher.path}")
        if not student.path.exists():
            raise DistillationError(f"学生模型不存在：{student.path}")
        ok, message = validate_teacher_student(teacher, student)
        if not ok:
            raise DistillationError(message)
        files = dataset_files(self.dataset_dir)
        if not files:
            raise DistillationError(
                "数据集目录中未找到 .jsonl 或 .txt 文件"
            )
        strategy = str(self.strategy or STRATEGY_STANDARD).strip()
        if strategy not in DISTILL_STRATEGIES:
            raise DistillationError(f"未知蒸馏策略：{self.strategy}")

        output_dir = Path(self.output_dir).expanduser()
        if output_dir.exists() and not output_dir.is_dir():
            raise DistillationError(f"输出路径不是文件夹：{output_dir}")
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise DistillationError(f"无法创建输出目录：{output_dir}（{exc}）") from exc

        mode = str(self.mode or MODE_MOCK).lower()
        if mode not in (MODE_MOCK, MODE_REAL):
            raise DistillationError(f"未知蒸馏模式：{self.mode}")
        if mode == MODE_REAL or bool(self.force_real):
            return self._run_real(
                teacher,
                student,
                strategy,
                output_dir,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )
        return self._run_mock(
            teacher,
            student,
            files,
            strategy,
            output_dir,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def _run_real(
        self,
        teacher: DistillModelInfo,
        student: DistillModelInfo,
        strategy: str,
        output_dir: Path,
        *,
        on_progress: Callable[[int, str], None] | None,
        cancel_event: threading.Event | None,
    ) -> Path:
        """通过重型 DLC 的 heavy_worker.py 执行真实蒸馏。"""
        config = HeavyTrainingConfig(
            task="distill",
            teacher_model_path=str(teacher.path),
            student_model_path=str(student.path),
            dataset_dir=str(Path(self.dataset_dir).expanduser()),
            output_dir=str(output_dir),
            strategy=strategy,
            temperature=float(self.temperature),
            alpha=float(self.alpha),
            epochs=int(self.epochs),
            learning_rate=float(self.learning_rate),
            batch_size=int(self.batch_size),
            max_length=int(self.max_length),
        )
        info = (
            f"[INFO] teacher={teacher.path} | student={student.path} | "
            f"dataset={self.dataset_dir} | strategy={strategy} | "
            f"temperature={self.temperature} | alpha={self.alpha} | "
            f"epochs={self.epochs} | lr={self.learning_rate:g}"
        )
        return execute_heavy_task(
            config,
            dlc_path=self.dlc_path,
            python_executable=self.python_executable,
            runtime_manager=self.runtime_manager,
            on_progress=on_progress,
            cancel_event=cancel_event,
            label="蒸馏",
            start_message="正在启动真实模型蒸馏…",
            info_message=info,
            validate_output=lambda root: validate_causal_model_output(
                root,
                label="蒸馏",
                error_cls=DistillationError,
            ),
            error_cls=DistillationError,
            cancel_cls=DistillationCancelled,
            output_dir=output_dir,
            emergency_brake=self.emergency_brake,
            stall_timeout_seconds=self.stall_timeout_seconds,
        )

    def _run_mock(
        self,
        teacher: DistillModelInfo,
        student: DistillModelInfo,
        files: list[Path],
        strategy: str,
        output_dir: Path,
        *,
        on_progress: Callable[[int, str], None] | None,
        cancel_event: threading.Event | None,
    ) -> Path:
        samples = max(100, len(files) * 2000)
        total_steps = 60
        interval = max(0.0, float(self.duration_seconds)) / total_steps
        safe_student = self._safe_name(student.name)
        output_path = output_dir / (
            f"{safe_student}-distilled-{strategy}.gguf"
        )
        schedule = self._log_schedule(teacher, student, samples, strategy)
        self._emit(on_progress, 0, "")
        next_log = 0
        for step in range(1, total_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise DistillationCancelled("蒸馏已中止")
            percent = int(round(step * 100 / total_steps))
            message = ""
            while (
                next_log < len(schedule)
                and percent >= schedule[next_log][0]
            ):
                message = schedule[next_log][1]
                next_log += 1
            self._emit(on_progress, percent, message)
            if interval > 0:
                if cancel_event is not None:
                    if cancel_event.wait(interval):
                        raise DistillationCancelled("蒸馏已中止")
                else:
                    threading.Event().wait(interval)

        self._write_simulated_file(
            output_path, teacher, student, strategy
        )
        self._emit(
            on_progress,
            100,
            f"[INFO] Distillation complete. Output: {output_path.name} "
            f"({self.simulated_file_bytes // 1024} KB simulated GGUF)",
        )
        return output_path

    @staticmethod
    def _log_schedule(
        teacher: DistillModelInfo,
        student: DistillModelInfo,
        samples: int,
        strategy: str,
    ) -> list[tuple[int, str]]:
        labels = STRATEGY_LABELS.get(strategy, strategy)
        logs: list[tuple[int, str]] = [
            (0, f"[INFO] Loading dataset... found {samples:,} samples"),
            (
                4,
                f"[INFO] Initializing teacher model ({teacher.name})...",
            ),
            (
                8,
                f"[INFO] Initializing student model ({student.name})...",
            ),
            (
                12,
                "[WARN] CUDA Out of Memory detected. "
                "Falling back to CPU-simulated distillation.",
            ),
            (
                16,
                f"[INFO] Distillation strategy: {labels} | "
                "temperature=2.0 | alpha=0.5",
            ),
        ]
        losses = (0.850, 0.612, 0.478, 0.392, 0.315, 0.268, 0.231, 0.198)
        for index, (percent, loss) in enumerate(
            zip(range(20, 44, 3), losses)
        ):
            epoch = 1
            acc = 72 + index * 2
            lr = 5e-5 * (0.95 ** index)
            logs.append(
                (
                    percent,
                    f"[INFO] Epoch {epoch}/3 | Loss: {loss:.3f} | "
                    f"Acc: {acc}% | LR: {lr:.1e}",
                )
            )
        logs.append((45, "[INFO] Epoch 1/3 complete | eval_loss: 0.171"))
        for index, percent in enumerate((50, 56, 62, 68)):
            epoch = 2
            loss = 0.171 - index * 0.018
            logs.append(
                (
                    percent,
                    f"[INFO] Epoch {epoch}/3 | Loss: {loss:.3f} | "
                    f"Acc: {87 + index * 2}% | LR: {5e-5 * 0.5:.1e}",
                )
            )
        logs.append((70, "[INFO] Epoch 2/3 complete | eval_loss: 0.094"))
        for index, percent in enumerate((74, 79, 84, 88)):
            epoch = 3
            loss = 0.094 - index * 0.014
            logs.append(
                (
                    percent,
                    f"[INFO] Epoch {epoch}/3 | Loss: {loss:.3f} | "
                    f"Acc: {92 + index}% | LR: {5e-5 * 0.25:.1e}",
                )
            )
        logs.extend(
            (
                (91, "[INFO] Epoch 3/3 complete | eval_loss: 0.042"),
                (94, "[INFO] Writing distilled student weights..."),
                (97, "[INFO] Writing GGUF header + simulated tensors..."),
            )
        )
        return logs

    def _write_simulated_file(
        self,
        output_path: Path,
        teacher: DistillModelInfo,
        student: DistillModelInfo,
        strategy: str,
    ) -> None:
        metadata = (
            "FMZOZ_SIMULATED_DISTILLATION\n"
            f"teacher={teacher.name}\n"
            f"student={student.name}\n"
            f"strategy={strategy}\n"
            "notice=NOT-A-REAL-GGUF-MODEL\n"
        ).encode("utf-8")
        body = b"GGUF" + b"\x03\x00\x00\x00" + metadata
        payload = body + b"\x00" * max(
            0, int(self.simulated_file_bytes) - len(body)
        )
        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            raise DistillationError(
                f"写入蒸馏输出失败：{output_path}（{exc}）"
            ) from exc

    @staticmethod
    def _emit(
        callback: Callable[[int, str], None] | None,
        percent: int,
        message: str,
    ) -> None:
        if callback is not None:
            callback(max(0, min(100, int(percent))), message)

    @staticmethod
    def _safe_name(value: str) -> str:
        name = _ILLEGAL_FILENAME.sub("_", value).strip().strip(".")
        name = re.sub(r"\s+", "-", name)
        return name[:100] or "student"


class Distiller:
    """教师-学生蒸馏接口门面（保留旧接口）。"""

    EXTERNAL_DEPENDENCIES = (
        "transformers",
        "datasets",
        "accelerate",
    )

    def __init__(self, capability: CapabilityManager | None = None) -> None:
        self._capability = capability or CapabilityManager(None)

    @property
    def capability(self) -> CapabilityManager:
        return self._capability

    def can_run(self) -> bool:
        return self._capability.can_run(FEATURE_DISTILL)

    def start(self, config: DistillationConfig) -> Path:
        if not config.teacher_model.strip():
            raise ValueError("必须填写教师模型")
        if not config.student_model.strip():
            raise ValueError("必须填写学生模型")
        if not 0.0 < float(config.alpha) < 1.0:
            raise ValueError("alpha 必须在 0 和 1 之间")
        if not self.can_run():
            raise DistillNotImplementedError(
                "当前硬件未达到蒸馏门槛（需要高配机器）"
            )
        raise DistillNotImplementedError(
            "旧版 Distiller 门面不直接执行训练；请使用实验室蒸馏页面，"
            "通过 heavy_worker.py 与教师 logits 蒸馏执行真实训练"
        )

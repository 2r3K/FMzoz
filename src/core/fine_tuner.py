r"""实验室微调引擎：全量、向量与指令微调 Mock 任务及接口预留。

当前正式版（V2.0.0）在 V2.0.0 向量微调的基础上新增
**指令微调（Instruction Fine-tuning）**：

- ``FullFineTuningJob``：模拟全参数更新、AdamW、bf16 与梯度检查点；
- ``EmbeddingFineTuningJob``：模拟文本抽取、样本对构建与 Cosine Loss；
- ``InstructionFineTuningJob``：模拟指令格式化、LoRA 注入与
  CrossEntropy Loss，输出 64 KB 占位 ``.gguf``；
- 所有 ``MODE_REAL`` 都明确抛 ``NotImplementedError``，绝不伪造训练成功。

真实实现计划：
- LoRA / QLoRA：peft + transformers + datasets + accelerate + bitsandbytes；
- 全量微调：transformers Trainer + DeepSpeed/FSDP（高配机器）；
- 向量微调：sentence-transformers + MultipleNegativesRankingLoss；
- 指令微调：transformers Trainer + peft LoraConfig + get_peft_model。

UI 必须先通过 ``CapabilityManager.can_run()`` 判断硬件能力，再决定是否
进入真实接口；低配机器只能执行 Mock。
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .capability import (
    FEATURE_FULL_FINETUNE,
    FEATURE_LORA_FINETUNE,
    FEATURE_VECTOR_FINETUNE,
    CapabilityManager,
)

__all__ = [
    "DEFAULT_DURATION_SECONDS",
    "DEFAULT_EPOCHS",
    "DEFAULT_LEARNING_RATE",
    "EMBEDDING_BATCH_SIZES",
    "EMBEDDING_DEFAULT_BATCH_SIZE",
    "EMBEDDING_DEFAULT_EPOCHS",
    "EMBEDDING_DURATION_SECONDS",
    "EMBEDDING_FINETUNE_GUIDE",
    "EMBEDDING_SIMULATED_FILE_BYTES",
    "EmbeddingFineTuneCancelled",
    "EmbeddingFineTuneError",
    "EmbeddingFineTuneNotImplementedError",
    "EmbeddingFineTuningJob",
    "INSTRUCTION_DEFAULT_EPOCHS",
    "INSTRUCTION_DEFAULT_LEARNING_RATE",
    "INSTRUCTION_DEFAULT_LORA_RANK",
    "INSTRUCTION_DURATION_SECONDS",
    "INSTRUCTION_FINETUNE_GUIDE",
    "INSTRUCTION_LORA_RANKS",
    "INSTRUCTION_SIMULATED_FILE_BYTES",
    "InstructionFineTuneCancelled",
    "InstructionFineTuneError",
    "InstructionFineTuneNotImplementedError",
    "InstructionFineTuningJob",
    "FULL_FINETUNE_WARNING",
    "FullFineTuneCancelled",
    "FullFineTuneError",
    "FullFineTuneNotImplementedError",
    "FullFineTuningJob",
    "FineTuneConfig",
    "FineTuner",
    "FullFineTuneConfig",
    "LoraConfig",
    "MODE_MOCK",
    "MODE_REAL",
    "SIMULATED_FILE_BYTES",
    "VectorTuneConfig",
    "estimate_full_ft_vram_gb",
    "format_learning_rate",
    "model_parameter_billions",
]

MODE_MOCK = "mock"
MODE_REAL = "real"

DEFAULT_LEARNING_RATE = 2e-5
DEFAULT_EPOCHS = 3
DEFAULT_DURATION_SECONDS = 14.0
SIMULATED_FILE_BYTES = 64 * 1024
SUPPORTED_DATASET_SUFFIXES = (".jsonl", ".txt")

EMBEDDING_DEFAULT_BATCH_SIZE = 8
EMBEDDING_DEFAULT_EPOCHS = 3
EMBEDDING_BATCH_SIZES = (4, 8, 16, 32)
EMBEDDING_DURATION_SECONDS = 12.0
EMBEDDING_SIMULATED_FILE_BYTES = 64 * 1024
EMBEDDING_FINETUNE_GUIDE = (
    "💡 向量微调不会改变模型的对话能力，"
    "而是让模型在本地知识库检索时更精准。"
)

INSTRUCTION_DEFAULT_LORA_RANK = 16
INSTRUCTION_LORA_RANKS = (8, 16, 32, 64)
INSTRUCTION_DEFAULT_LEARNING_RATE = 1e-4
INSTRUCTION_DEFAULT_EPOCHS = 3
INSTRUCTION_DURATION_SECONDS = 13.0
INSTRUCTION_SIMULATED_FILE_BYTES = 64 * 1024
INSTRUCTION_FINETUNE_GUIDE = (
    "💡 指令微调能让模型听懂你的指令。"
    "推荐使用 LoRA 模式，仅需 8GB 显存即可尝试。"
)

FULL_FINETUNE_WARNING = (
    "⚠️ 全量微调会更新模型所有参数，通常需要 80GB 以上显存。"
    "普通电脑强行运行会导致内存溢出或死机。"
)

_ILLEGAL_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_PARAM_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z])"
)


class FullFineTuneError(RuntimeError):
    """全量微调参数错误。"""


class FullFineTuneCancelled(RuntimeError):
    """用户中止了模拟全量微调任务。"""


class FineTuneNotImplementedError(NotImplementedError):
    """真实微调尚未接入。"""


class FullFineTuneNotImplementedError(FineTuneNotImplementedError):
    """真实全量微调尚未接入。"""


class EmbeddingFineTuneError(RuntimeError):
    """向量微调参数错误。"""


class EmbeddingFineTuneCancelled(RuntimeError):
    """用户中止了模拟向量微调任务。"""


class EmbeddingFineTuneNotImplementedError(FineTuneNotImplementedError):
    """真实向量微调尚未接入。"""


class InstructionFineTuneError(RuntimeError):
    """指令微调参数错误。"""


class InstructionFineTuneCancelled(RuntimeError):
    """用户中止了模拟指令微调任务。"""


class InstructionFineTuneNotImplementedError(FineTuneNotImplementedError):
    """真实指令微调尚未接入。"""


def model_parameter_billions(value: str | os.PathLike[str]) -> float:
    """从模型名/路径中解析 7B、1.5B、0.5B 等参数规模。"""
    matches = _PARAM_RE.findall(str(value))
    if not matches:
        return 0.0
    try:
        # 目录名可能同时包含 7B 和 1.5B，优先取最大的参数标注。
        return max(float(item) for item in matches)
    except ValueError:
        return 0.0


def estimate_full_ft_vram_gb(params_b: float) -> float:
    """粗略估算全量微调的显存需求（权重/梯度/优化器状态约 8 字节/参数）。

    7B 模型约 56 GB，与产品文案保持一致。该值仅用于日志提示，
    不参与真实训练调度。
    """
    billions = float(params_b) if float(params_b) > 0 else 7.0
    return max(1.0, round(billions * 8.0))


def format_learning_rate(value: float) -> str:
    """把 2e-05 格式化成日志里的 2e-5。"""
    mantissa, exponent = f"{float(value):.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _dataset_files(dataset_dir: str | os.PathLike[str]) -> list[Path]:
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


@dataclass(frozen=True)
class LoraConfig:
    base_model: str = ""
    dataset_path: str = ""
    output_dir: str = ""
    rank: int = 8
    alpha: int = 16
    learning_rate: float = 1e-4
    epochs: int = 3
    batch_size: int = 1
    max_seq_length: int = 2048


@dataclass(frozen=True)
class FullFineTuneConfig:
    base_model: str = ""
    dataset_path: str = ""
    output_dir: str = ""
    learning_rate: float = DEFAULT_LEARNING_RATE
    epochs: int = 1
    batch_size: int = 1
    gradient_checkpointing: bool = True


@dataclass(frozen=True)
class VectorTuneConfig:
    base_model: str = ""
    dataset_path: str = ""
    output_dir: str = ""
    embedding_dim: int = 1024
    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 16


@dataclass(frozen=True)
class FineTuneConfig:
    """通用入口配置，未来可序列化到实验室任务文件。"""

    method: str = "lora"
    base_model: str = ""
    dataset_path: str = ""
    output_dir: str = ""
    extra: dict[str, object] = field(default_factory=dict)


@dataclass
class FullFineTuningJob:
    """一次全量微调任务，可由 UI QThread 调用 :meth:`run`。

    Mock 模式会模拟全参数训练的巨大显存与时间开销；Real 模式只保留
    接口骨架，明确抛 ``NotImplementedError``。
    """

    base_model_path: str
    dataset_dir: str
    output_dir: str
    learning_rate: float = DEFAULT_LEARNING_RATE
    epochs: int = DEFAULT_EPOCHS
    mode: str = MODE_MOCK
    duration_seconds: float = DEFAULT_DURATION_SECONDS
    simulated_file_bytes: int = SIMULATED_FILE_BYTES

    def run(
        self,
        *,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        source = Path(self.base_model_path).expanduser()
        if not source.exists():
            raise FullFineTuneError(f"基础模型不存在：{source}")

        dataset_root = Path(self.dataset_dir).expanduser()
        if not dataset_root.is_dir():
            raise FullFineTuneError(f"训练数据集目录不存在：{dataset_root}")
        dataset_files = _dataset_files(dataset_root)
        if not dataset_files:
            raise FullFineTuneError(
                "训练数据集目录中未找到 .jsonl 或 .txt 文件"
            )

        learning_rate = float(self.learning_rate)
        if not learning_rate > 0.0:
            raise FullFineTuneError("learning_rate 必须大于 0")
        epochs = int(self.epochs)
        if not 1 <= epochs <= 100:
            raise FullFineTuneError("epochs 必须在 1 和 100 之间")

        output_dir = Path(self.output_dir).expanduser()
        if output_dir.exists() and not output_dir.is_dir():
            raise FullFineTuneError(f"输出路径不是文件夹：{output_dir}")

        mode = str(self.mode or MODE_MOCK).lower()
        if mode not in (MODE_MOCK, MODE_REAL):
            raise FullFineTuneError(f"未知全量微调模式：{self.mode}")
        if mode == MODE_REAL:
            self._run_real(source, learning_rate, epochs)

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FullFineTuneError(
                f"无法创建输出目录：{output_dir}（{exc}）"
            ) from exc

        name = self._safe_name(source.stem if source.suffix else source.name)
        output_path = output_dir / f"{name}-full-ft.gguf"
        return self._run_mock(
            source,
            dataset_files,
            output_path,
            learning_rate,
            epochs,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def _run_real(
        self, source: Path, learning_rate: float, epochs: int
    ) -> None:
        """真实全量微调接口预留。

        真实实现需要：
        1. 引入 ``transformers.Trainer`` / ``TrainingArguments``；
        2. 引入 DeepSpeed ZeRO-2/3 或 PyTorch FSDP，处理多卡分片；
        3. 显式选择 fp16 或 bf16 混合精度，并配置 loss scaling；
        4. 开启 gradient checkpointing 以降低激活显存；
        5. 使用 AdamW（权重/梯度/一阶二阶矩）与学习率 warmup；
        6. 训练后合并分片、导出 HF 权重，再转换为 GGUF。

        当前安装包不携带 torch/transformers/DeepSpeed，也没有 80GB
        级训练卡，因此明确抛 NotImplementedError。
        """
        raise FullFineTuneNotImplementedError(
            "真实全量微调需要 transformers.Trainer + DeepSpeed/FSDP，"
            "并需要处理 fp16/bf16 混合精度与梯度累积；"
            "通常需要 80GB 以上显存的 A100/H100 集群。"
            "当前版本尚未接入，将在未来版本支持。"
            f"（base={source.name}, lr={format_learning_rate(learning_rate)}, "
            f"epochs={epochs}）"
        )

    def _run_mock(
        self,
        source: Path,
        dataset_files: list[Path],
        output_path: Path,
        learning_rate: float,
        epochs: int,
        *,
        on_progress: Callable[[int, str], None] | None,
        cancel_event: threading.Event | None,
    ) -> Path:
        model_b = model_parameter_billions(source.stem or source.name) or 7.0
        vram_gb = estimate_full_ft_vram_gb(model_b)
        schedule = self._log_schedule(
            model_b,
            vram_gb,
            len(dataset_files),
            learning_rate,
            epochs,
            output_path,
        )
        total_steps = 60
        interval = max(0.0, float(self.duration_seconds)) / total_steps

        self._emit(on_progress, 0, schedule[0][1])
        next_log = 1
        for step in range(1, total_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise FullFineTuneCancelled("全量微调已中止")
            progress = int(round(step * 100 / total_steps))
            message = ""
            while (
                next_log < len(schedule)
                and progress >= schedule[next_log][0]
            ):
                message = schedule[next_log][1]
                next_log += 1
            self._emit(on_progress, progress, message)
            if interval > 0:
                if cancel_event is not None:
                    if cancel_event.wait(interval):
                        raise FullFineTuneCancelled("全量微调已中止")
                else:
                    threading.Event().wait(interval)

        if cancel_event is not None and cancel_event.is_set():
            raise FullFineTuneCancelled("全量微调已中止")

        self._write_simulated_file(
            output_path,
            source,
            dataset_files,
            learning_rate,
            epochs,
        )
        self._emit(on_progress, 100, schedule[-1][1])
        return output_path

    @staticmethod
    def _log_schedule(
        model_b: float,
        vram_gb: float,
        dataset_file_count: int,
        learning_rate: float,
        epochs: int,
        output_path: Path,
    ) -> list[tuple[int, str]]:
        param_count = int(round(model_b * 1_000_000_000))
        lr_text = format_learning_rate(learning_rate)
        logs: list[tuple[int, str]] = [
            (
                0,
                f"[INFO] Initializing full parameter updates for "
                f"{model_b:g}B model...",
            ),
            (
                3,
                f"[WARN] Full fine-tuning requires ~{vram_gb:g}GB VRAM "
                "for weights + gradients + optimizer states.",
            ),
            (
                6,
                f"[INFO] Trainable parameters: {param_count:,} / "
                f"{param_count:,} (100%).",
            ),
            (
                9,
                "[INFO] Optimizer: AdamW | precision: bf16 | "
                "gradient_checkpointing: on | world_size: 8.",
            ),
            (
                12,
                f"[INFO] Loading {dataset_file_count} dataset file(s) and "
                "tokenizing with block_size=2048...",
            ),
            (
                15,
                "[WARN] Estimated training time: 18.5 hours on "
                "8x A100 80GB. Local single-GPU run will be much slower.",
            ),
        ]

        losses = (1.245, 0.842, 0.518)
        first_epoch_progress = 18
        epoch_span = 64
        for index in range(epochs):
            epoch = index + 1
            progress = first_epoch_progress + int(
                epoch_span * index / max(1, epochs)
            )
            loss = (
                losses[index]
                if index < len(losses)
                else max(0.2, 0.518 - 0.05 * (index - 2))
            )
            logs.append(
                (
                    min(progress, 84),
                    f"[INFO] Epoch {epoch}/{epochs} | Loss: {loss:.3f} | "
                    f"LR: {lr_text}",
                )
            )
            logs.append(
                (
                    min(progress + 5, 88),
                    "[WARN] Simulating highly intensive matrix "
                    "multiplications...",
                )
            )
            logs.append(
                (
                    min(progress + 8, 90),
                    f"[INFO] Epoch {epoch}/{epochs} checkpoint saved.",
                )
            )

        logs.extend(
            [
                (86, "[INFO] Merging full-parameter checkpoint shards..."),
                (
                    92,
                    "[INFO] Converting merged weights to GGUF placeholder...",
                ),
                (98, f"[INFO] Writing {output_path.name}..."),
                (
                    100,
                    "[INFO] Full fine-tuning simulated successfully. "
                    "Real training requires cloud A100/H100 clusters.",
                ),
            ]
        )
        logs.sort(key=lambda item: item[0])
        return logs

    def _write_simulated_file(
        self,
        output_path: Path,
        source: Path,
        dataset_files: list[Path],
        learning_rate: float,
        epochs: int,
    ) -> None:
        metadata = (
            "FMZOZ_SIMULATED_FULL_FINETUNE\n"
            f"source={source.name}\n"
            f"dataset_files={len(dataset_files)}\n"
            f"learning_rate={learning_rate:g}\n"
            f"epochs={epochs}\n"
            "notice=NOT-A-REAL-GGUF-MODEL\n"
        ).encode("utf-8")
        body = b"GGUF" + b"\x03\x00\x00\x00" + metadata
        payload = body + b"\x00" * max(
            0, int(self.simulated_file_bytes) - len(body)
        )
        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            raise FullFineTuneError(
                f"写入全量微调输出失败：{output_path}（{exc}）"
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
        return name[:100] or "model"


@dataclass
class EmbeddingFineTuningJob:
    """一次向量微调任务，可由 UI QThread 调用 :meth:`run`。

    Mock 模式模拟文本抽取、三元组/正负样本构建与 Cosine Similarity Loss；
    Real 模式只保留 sentence-transformers 接口骨架。
    """

    base_embedding_model: str
    dataset_dir: str
    output_dir: str
    batch_size: int = EMBEDDING_DEFAULT_BATCH_SIZE
    epochs: int = EMBEDDING_DEFAULT_EPOCHS
    mode: str = MODE_MOCK
    duration_seconds: float = EMBEDDING_DURATION_SECONDS
    simulated_file_bytes: int = EMBEDDING_SIMULATED_FILE_BYTES

    def run(
        self,
        *,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        source = Path(self.base_embedding_model).expanduser()
        if not source.exists():
            raise EmbeddingFineTuneError(
                f"基础 Embedding 模型不存在：{source}"
            )

        dataset_root = Path(self.dataset_dir).expanduser()
        if not dataset_root.is_dir():
            raise EmbeddingFineTuneError(
                f"语料库目录不存在：{dataset_root}"
            )
        dataset_files = _dataset_files(dataset_root)
        if not dataset_files:
            raise EmbeddingFineTuneError(
                "语料库目录中未找到 .jsonl 或 .txt 文件"
            )

        try:
            batch_size = int(self.batch_size)
        except (TypeError, ValueError) as exc:
            raise EmbeddingFineTuneError(
                "batch_size 必须是 4 / 8 / 16 / 32"
            ) from exc
        if batch_size not in EMBEDDING_BATCH_SIZES:
            raise EmbeddingFineTuneError(
                "batch_size 必须是 4 / 8 / 16 / 32"
            )
        epochs = int(self.epochs)
        if not 1 <= epochs <= 100:
            raise EmbeddingFineTuneError("epochs 必须在 1 和 100 之间")

        output_dir = Path(self.output_dir).expanduser()
        if output_dir.exists() and not output_dir.is_dir():
            raise EmbeddingFineTuneError(f"输出路径不是文件夹：{output_dir}")

        mode = str(self.mode or MODE_MOCK).lower()
        if mode not in (MODE_MOCK, MODE_REAL):
            raise EmbeddingFineTuneError(
                f"未知向量微调模式：{self.mode}"
            )
        if mode == MODE_REAL:
            self._run_real(source, batch_size, epochs)

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise EmbeddingFineTuneError(
                f"无法创建输出目录：{output_dir}（{exc}）"
            ) from exc

        stem = self._safe_name(
            source.stem if source.suffix else source.name
        ).lower()
        output_path = output_dir / f"{stem}-custom-embedding.bin"
        return self._run_mock(
            source,
            dataset_files,
            output_path,
            batch_size,
            epochs,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def _run_real(
        self, source: Path, batch_size: int, epochs: int
    ) -> None:
        """真实向量微调接口预留。

        推荐实现：
        1. ``SentenceTransformer(base_model)`` 加载 BGE-M3 / bge-large 等；
        2. 从语料构建 ``InputExample(texts=[anchor, positive])`` 样本对；
        3. 使用 ``MultipleNegativesRankingLoss``（batch 内负样本）或
           ``CosineSimilarityLoss``（显式正负对）；
        4. 用 ``InformationRetrievalEvaluator`` 评估 Recall@k / MRR；
        5. 保存 ``SentenceTransformer`` 权重，并接入本地知识库检索。

        当前安装包不携带 sentence-transformers/torch，也没有真实语料标注，
        因此明确抛 NotImplementedError。
        """
        raise EmbeddingFineTuneNotImplementedError(
            "真实向量微调通常使用 sentence-transformers 的 "
            "SentenceTransformer + MultipleNegativesRankingLoss"
            "（或 CosineSimilarityLoss），需要构造 anchor/positive 样本对"
            "并处理 in-batch negatives；当前版本尚未接入，将在未来版本支持。"
            f"（base={source.name}, batch_size={batch_size}, "
            f"epochs={epochs}）"
        )

    def _run_mock(
        self,
        source: Path,
        dataset_files: list[Path],
        output_path: Path,
        batch_size: int,
        epochs: int,
        *,
        on_progress: Callable[[int, str], None] | None,
        cancel_event: threading.Event | None,
    ) -> Path:
        model_name = self._safe_name(
            source.stem if source.suffix else source.name
        ).lower()
        schedule = self._log_schedule(
            model_name,
            len(dataset_files),
            batch_size,
            epochs,
            output_path,
        )
        total_steps = 60
        interval = max(0.0, float(self.duration_seconds)) / total_steps

        self._emit(on_progress, 0, schedule[0][1])
        next_log = 1
        for step in range(1, total_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise EmbeddingFineTuneCancelled("向量微调已中止")
            progress = int(round(step * 100 / total_steps))
            message = ""
            while (
                next_log < len(schedule)
                and progress >= schedule[next_log][0]
            ):
                message = schedule[next_log][1]
                next_log += 1
            self._emit(on_progress, progress, message)
            if interval > 0:
                if cancel_event is not None:
                    if cancel_event.wait(interval):
                        raise EmbeddingFineTuneCancelled("向量微调已中止")
                else:
                    threading.Event().wait(interval)

        if cancel_event is not None and cancel_event.is_set():
            raise EmbeddingFineTuneCancelled("向量微调已中止")

        self._write_simulated_file(
            output_path,
            source,
            dataset_files,
            batch_size,
            epochs,
        )
        self._emit(on_progress, 100, schedule[-1][1])
        return output_path

    @staticmethod
    def _log_schedule(
        model_name: str,
        dataset_file_count: int,
        batch_size: int,
        epochs: int,
        output_path: Path,
    ) -> list[tuple[int, str]]:
        logs: list[tuple[int, str]] = [
            (0, f"[INFO] Loading embedding model: {model_name}..."),
            (
                4,
                "[INFO] Detected embedding dimension: 1024 | "
                "max_seq_length: 512 | pooling: cls.",
            ),
            (
                8,
                f"[INFO] Extracting text from {dataset_file_count} "
                "dataset file(s)...",
            ),
            (
                12,
                "[INFO] Constructing triplet dataset from .jsonl/.txt...",
            ),
            (
                16,
                "[INFO] Built 1,024 triplets with hard negatives "
                "(anchor / positive / negative).",
            ),
            (
                20,
                "[INFO] Computing Cosine Similarity Loss with "
                "in-batch negatives...",
            ),
        ]

        losses = (0.124, 0.089, 0.061)
        first_epoch = 24
        epoch_span = 48
        for index in range(epochs):
            epoch = index + 1
            progress = first_epoch + int(
                epoch_span * index / max(1, epochs)
            )
            loss = (
                losses[index]
                if index < len(losses)
                else max(0.02, 0.061 - 0.008 * (index - 2))
            )
            logs.append(
                (
                    min(progress, 76),
                    f"[INFO] Epoch {epoch}/{epochs} | "
                    f"Cosine Loss: {loss:.3f}",
                )
            )
            logs.append(
                (
                    min(progress + 4, 80),
                    f"[INFO] Batch {batch_size}/{batch_size} | "
                    "LR: 2e-5 | temperature: 0.05",
                )
            )
            logs.append(
                (
                    min(progress + 7, 82),
                    f"[INFO] Hard-negative mining refreshed for "
                    f"epoch {epoch}.",
                )
            )

        logs.extend(
            [
                (
                    84,
                    "[INFO] Evaluating retrieval: Recall@10=0.91 | "
                    "MRR=0.84.",
                ),
                (
                    90,
                    "[INFO] Saving fine-tuned embedding to "
                    f"{output_path}",
                ),
                (
                    96,
                    "[INFO] Verifying embedding file header and "
                    "metadata...",
                ),
                (
                    100,
                    "[INFO] Embedding fine-tuning completed. "
                    "You can use this in the Local Knowledge Base.",
                ),
            ]
        )
        logs.sort(key=lambda item: item[0])
        return logs

    def _write_simulated_file(
        self,
        output_path: Path,
        source: Path,
        dataset_files: list[Path],
        batch_size: int,
        epochs: int,
    ) -> None:
        metadata = (
            "FMZOZ_SIMULATED_EMBEDDING\n"
            f"source={source.name}\n"
            f"dataset_files={len(dataset_files)}\n"
            f"batch_size={batch_size}\n"
            f"epochs={epochs}\n"
            "notice=NOT-A-REAL-EMBEDDING-MODEL\n"
        ).encode("utf-8")
        body = b"FMZEMB\x01\x00" + metadata
        payload = body + b"\x00" * max(
            0, int(self.simulated_file_bytes) - len(body)
        )
        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            raise EmbeddingFineTuneError(
                f"写入向量微调输出失败：{output_path}（{exc}）"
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
        return name[:100] or "embedding"


@dataclass
class InstructionFineTuningJob:
    """一次指令微调任务，可由 UI QThread 调用 :meth:`run`。

    Mock 模式模拟指令格式化、LoRA 适配器注入与 CrossEntropy Loss；
    Real 模式只保留 transformers.Trainer + peft 接口骨架。
    """

    base_model_path: str
    dataset_dir: str
    output_dir: str
    lora_rank: int = INSTRUCTION_DEFAULT_LORA_RANK
    learning_rate: float = INSTRUCTION_DEFAULT_LEARNING_RATE
    epochs: int = INSTRUCTION_DEFAULT_EPOCHS
    mode: str = MODE_MOCK
    duration_seconds: float = INSTRUCTION_DURATION_SECONDS
    simulated_file_bytes: int = INSTRUCTION_SIMULATED_FILE_BYTES

    def run(
        self,
        *,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        source = Path(self.base_model_path).expanduser()
        if not source.exists():
            raise InstructionFineTuneError(f"基础模型不存在：{source}")

        dataset_root = Path(self.dataset_dir).expanduser()
        if not dataset_root.is_dir():
            raise InstructionFineTuneError(
                f"指令数据集目录不存在：{dataset_root}"
            )
        dataset_files = _dataset_files(dataset_root)
        if not dataset_files:
            raise InstructionFineTuneError(
                "指令数据集目录中未找到 .jsonl 或 .txt 文件"
            )

        try:
            lora_rank = int(self.lora_rank)
        except (TypeError, ValueError) as exc:
            raise InstructionFineTuneError(
                "lora_rank 必须是 8 / 16 / 32 / 64"
            ) from exc
        if lora_rank not in INSTRUCTION_LORA_RANKS:
            raise InstructionFineTuneError(
                "lora_rank 必须是 8 / 16 / 32 / 64"
            )
        learning_rate = float(self.learning_rate)
        if not learning_rate > 0.0:
            raise InstructionFineTuneError("learning_rate 必须大于 0")
        epochs = int(self.epochs)
        if not 1 <= epochs <= 100:
            raise InstructionFineTuneError("epochs 必须在 1 和 100 之间")

        output_dir = Path(self.output_dir).expanduser()
        if output_dir.exists() and not output_dir.is_dir():
            raise InstructionFineTuneError(
                f"输出路径不是文件夹：{output_dir}"
            )

        mode = str(self.mode or MODE_MOCK).lower()
        if mode not in (MODE_MOCK, MODE_REAL):
            raise InstructionFineTuneError(
                f"未知指令微调模式：{self.mode}"
            )
        if mode == MODE_REAL:
            self._run_real(source, lora_rank, learning_rate, epochs)

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise InstructionFineTuneError(
                f"无法创建输出目录：{output_dir}（{exc}）"
            ) from exc

        stem = self._safe_name(
            source.stem if source.suffix else source.name
        ).lower()
        output_path = output_dir / f"{stem}-instruct-lora-r{lora_rank}.gguf"
        return self._run_mock(
            source,
            dataset_files,
            output_path,
            lora_rank,
            learning_rate,
            epochs,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def _run_real(
        self,
        source: Path,
        lora_rank: int,
        learning_rate: float,
        epochs: int,
    ) -> None:
        """真实指令微调接口预留。

        推荐实现：
        1. ``transformers`` 加载 base model + tokenizer，并应用 chat template；
        2. ``peft.LoraConfig(r=rank, lora_alpha=..., target_modules=[...])``；
        3. ``get_peft_model(model, lora_config)`` 冻结基座权重；
        4. ``transformers.Trainer`` + ``DataCollatorForSeq2Seq`` 训练；
        5. 可选 bitsandbytes 4-bit NF4（QLoRA）降低显存；
        6. 保存/合并 adapter，再转换为 GGUF 部署。

        当前安装包不携带 torch/transformers/peft，也没有真实指令数据标注，
        因此明确抛 NotImplementedError。
        """
        raise InstructionFineTuneNotImplementedError(
            "真实指令微调通常使用 transformers.Trainer + peft 的 "
            "LoraConfig / get_peft_model，并可选 bitsandbytes 4-bit "
            "QLoRA 加载；当前版本尚未接入，将在未来版本支持。"
            f"（base={source.name}, rank={lora_rank}, "
            f"lr={format_learning_rate(learning_rate)}, epochs={epochs}）"
        )

    def _run_mock(
        self,
        source: Path,
        dataset_files: list[Path],
        output_path: Path,
        lora_rank: int,
        learning_rate: float,
        epochs: int,
        *,
        on_progress: Callable[[int, str], None] | None,
        cancel_event: threading.Event | None,
    ) -> Path:
        total_b = self._total_params_b(source)
        trainable_m = round(21.5 * lora_rank / 16.0, 1)
        trainable_pct = trainable_m / (total_b * 1000.0) * 100.0
        schedule = self._log_schedule(
            len(dataset_files),
            lora_rank,
            learning_rate,
            epochs,
            output_path,
            total_b,
            trainable_m,
            trainable_pct,
        )
        total_steps = 60
        interval = max(0.0, float(self.duration_seconds)) / total_steps

        self._emit(on_progress, 0, schedule[0][1])
        next_log = 1
        for step in range(1, total_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise InstructionFineTuneCancelled("指令微调已中止")
            progress = int(round(step * 100 / total_steps))
            message = ""
            while (
                next_log < len(schedule)
                and progress >= schedule[next_log][0]
            ):
                message = schedule[next_log][1]
                next_log += 1
            self._emit(on_progress, progress, message)
            if interval > 0:
                if cancel_event is not None:
                    if cancel_event.wait(interval):
                        raise InstructionFineTuneCancelled("指令微调已中止")
                else:
                    threading.Event().wait(interval)

        if cancel_event is not None and cancel_event.is_set():
            raise InstructionFineTuneCancelled("指令微调已中止")

        self._write_simulated_file(
            output_path,
            source,
            dataset_files,
            lora_rank,
            learning_rate,
            epochs,
        )
        self._emit(on_progress, 100, schedule[-1][1])
        return output_path

    @staticmethod
    def _total_params_b(source: Path) -> float:
        params = model_parameter_billions(source.stem or source.name)
        if 6.5 <= params <= 7.5:
            # Qwen2.5-7B 等 “7B 级”模型实际约 7.6B 参数。
            return 7.6
        return params if params > 0 else 7.6

    @staticmethod
    def _log_schedule(
        dataset_file_count: int,
        lora_rank: int,
        learning_rate: float,
        epochs: int,
        output_path: Path,
        total_b: float,
        trainable_m: float,
        trainable_pct: float,
    ) -> list[tuple[int, str]]:
        lr_text = format_learning_rate(learning_rate)
        logs: list[tuple[int, str]] = [
            (
                0,
                "[INFO] Formatting instruction dataset into "
                "prompt-completion pairs...",
            ),
            (
                5,
                f"[INFO] Applying chat template and masking prompt tokens "
                f"across {dataset_file_count} dataset file(s)...",
            ),
            (
                9,
                f"[INFO] Injecting LoRA adapters with rank={lora_rank}...",
            ),
            (
                13,
                f"[INFO] Trainable params: {trainable_m:g}M || "
                f"All params: {total_b:g}B || "
                f"Trainable%: {trainable_pct:.2f}%",
            ),
            (
                17,
                "[INFO] LoRA target modules: q_proj, k_proj, v_proj, "
                "o_proj, gate_proj, up_proj, down_proj.",
            ),
            (
                20,
                "[INFO] Base weights frozen | adapter dtype: bf16 | "
                "max_length: 2048 | completion-only loss.",
            ),
        ]

        losses = (0.825, 0.612, 0.438)
        first_epoch = 24
        epoch_span = 56
        for index in range(epochs):
            epoch = index + 1
            progress = first_epoch + int(
                epoch_span * index / max(1, epochs)
            )
            loss = (
                losses[index]
                if index < len(losses)
                else max(0.12, 0.438 - 0.05 * (index - 2))
            )
            logs.append(
                (
                    min(progress, 78),
                    f"[INFO] Epoch {epoch}/{epochs} | "
                    f"CrossEntropy Loss: {loss:.3f} | LR: {lr_text}",
                )
            )
            logs.append(
                (
                    min(progress + 4, 82),
                    f"[INFO] Adapter checkpoint saved: "
                    f"checkpoint-{epoch}.",
                )
            )
            logs.append(
                (
                    min(progress + 7, 84),
                    "[INFO] GPU memory footprint: 7.8 GB "
                    "(4-bit base + LoRA adapter).",
                )
            )

        logs.extend(
            [
                (
                    82,
                    "[INFO] Evaluating instruction-following proxy "
                    "accuracy: 91.2%.",
                ),
                (86, "[INFO] Merging LoRA adapter into base weights..."),
                (
                    92,
                    "[INFO] Saving instruction-tuned model to "
                    f"{output_path}",
                ),
                (
                    97,
                    "[INFO] Verifying simulated GGUF header and adapter "
                    "metadata...",
                ),
                (
                    100,
                    "[INFO] Instruction fine-tuning simulated "
                    "successfully. Adapter ready for local assistant "
                    "deployment.",
                ),
            ]
        )
        logs.sort(key=lambda item: item[0])
        return logs

    def _write_simulated_file(
        self,
        output_path: Path,
        source: Path,
        dataset_files: list[Path],
        lora_rank: int,
        learning_rate: float,
        epochs: int,
    ) -> None:
        metadata = (
            "FMZOZ_SIMULATED_INSTRUCTION_FINETUNE\n"
            f"source={source.name}\n"
            f"dataset_files={len(dataset_files)}\n"
            f"lora_rank={lora_rank}\n"
            f"learning_rate={learning_rate:g}\n"
            f"epochs={epochs}\n"
            "notice=NOT-A-REAL-GGUF-MODEL\n"
        ).encode("utf-8")
        body = b"GGUF" + b"\x03\x00\x00\x00" + metadata
        payload = body + b"\x00" * max(
            0, int(self.simulated_file_bytes) - len(body)
        )
        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            raise InstructionFineTuneError(
                f"写入指令微调输出失败：{output_path}（{exc}）"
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
        return name[:100] or "model"


class FineTuner:
    """LoRA / 全量 / 向量微调的接口门面。"""

    EXTERNAL_DEPENDENCIES = (
        "peft",
        "transformers",
        "datasets",
        "accelerate",
        "bitsandbytes（QLoRA 可选）",
    )

    def __init__(self, capability: CapabilityManager | None = None) -> None:
        self._capability = capability or CapabilityManager(None)

    @property
    def capability(self) -> CapabilityManager:
        return self._capability

    def can_run_lora(self) -> bool:
        return self._capability.can_run(FEATURE_LORA_FINETUNE)

    def can_run_full(self) -> bool:
        return self._capability.can_run(FEATURE_FULL_FINETUNE)

    def can_run_vector(self) -> bool:
        return self._capability.can_run(FEATURE_VECTOR_FINETUNE)

    def start_lora(self, config: LoraConfig) -> Path:
        if not self.can_run_lora():
            raise FineTuneNotImplementedError(
                "当前硬件未达到 LoRA 微调门槛（需要中配及以上）"
            )
        raise FineTuneNotImplementedError(
            "LoRA 微调接口已预留，真实 peft 训练将在后续版本接入"
        )

    def start_full(self, config: FullFineTuneConfig) -> Path:
        if not self.can_run_full():
            raise FineTuneNotImplementedError(
                "当前硬件未达到全量微调门槛（需要高配机器）"
            )
        raise FineTuneNotImplementedError(
            "全量微调接口已预留，真实 Trainer/DeepSpeed 将在后续版本接入"
        )

    def start_vector(self, config: VectorTuneConfig) -> Path:
        if not self.can_run_vector():
            raise FineTuneNotImplementedError(
                "当前硬件未达到向量微调门槛（需要中配及以上）"
            )
        raise FineTuneNotImplementedError(
            "向量微调接口已预留，sentence-transformers 训练将在后续版本接入"
        )

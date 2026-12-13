r"""实验室模型剪枝：Mock 任务 + 真实接口预留。

- Mock：低/中配机器，12 秒模拟权重分析、重要性评分、剪除连接与重新打包，
  终端输出层数、被移除参数数量、精度警告，最后写 48 KB 占位 GGUF；
- Real：高配机器预留 Neural Compressor / torch.nn.utils.prune 接口；
  当前明确抛 NotImplementedError，绝不伪造剪枝成功。

真实实现通常需要 torch、transformers、datasets、accelerate，
并需要校准数据与后续微调来恢复精度。
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .capability import FEATURE_PRUNE, CapabilityManager

__all__ = [
    "DEFAULT_SPARSITY",
    "HIGH_SPARSITY_THRESHOLD",
    "HIGH_SPARSITY_WARNING",
    "MODE_MOCK",
    "MODE_REAL",
    "PRUNE_METHODS",
    "PRUNE_METHOD_LABELS",
    "PruneConfig",
    "PruneNotImplementedError",
    "PruningCancelled",
    "PruningError",
    "PruningJob",
    "Pruner",
]

MODE_MOCK = "mock"
MODE_REAL = "real"

METHOD_L1 = "l1_norm"
METHOD_MAGNITUDE = "magnitude"
METHOD_RANDOM = "random"
PRUNE_METHODS = (METHOD_L1, METHOD_MAGNITUDE, METHOD_RANDOM)
PRUNE_METHOD_LABELS = {
    METHOD_L1: "L1 Norm",
    METHOD_MAGNITUDE: "Magnitude",
    METHOD_RANDOM: "Random",
}

DEFAULT_SPARSITY = 0.5
HIGH_SPARSITY_THRESHOLD = 0.8
HIGH_SPARSITY_WARNING = (
    "⚠️ 超过 80% 的稀疏度可能会导致模型完全失去回答能力（变成智障）。"
    "建议配合后续微调使用。"
)
DEFAULT_DURATION_SECONDS = 12.0
SIMULATED_FILE_BYTES = 48 * 1024
_ILLEGAL_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_BASE_PARAMS = 2_491_357_824


class PruningError(RuntimeError):
    """剪枝参数错误。"""


class PruningCancelled(RuntimeError):
    """用户中止了模拟剪枝任务。"""


class PruneNotImplementedError(NotImplementedError):
    """真实剪枝尚未接入。"""


@dataclass(frozen=True)
class PruneConfig:
    model_path: str = ""
    output_dir: str = ""
    method: str = METHOD_MAGNITUDE
    sparsity: float = DEFAULT_SPARSITY
    target_layers: tuple[str, ...] = ()
    calibration_dataset: str = ""
    preserve_embeddings: bool = True
    extra: dict[str, object] = field(default_factory=dict)


@dataclass
class PruningJob:
    """一次剪枝任务，可由 UI QThread 调用 :meth:`run`。"""

    input_model_path: str
    output_dir: str
    pruning_method: str = METHOD_L1
    target_sparsity: float = DEFAULT_SPARSITY
    mode: str = MODE_MOCK
    duration_seconds: float = DEFAULT_DURATION_SECONDS
    simulated_file_bytes: int = SIMULATED_FILE_BYTES

    def run(
        self,
        *,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        source = Path(self.input_model_path).expanduser()
        if not source.exists():
            raise PruningError(f"待剪枝模型不存在：{source}")
        method = str(self.pruning_method or METHOD_L1).strip()
        if method not in PRUNE_METHODS:
            raise PruningError(f"未知剪枝方法：{self.pruning_method}")
        sparsity = float(self.target_sparsity)
        if not 0.0 <= sparsity < 1.0:
            raise PruningError("target_sparsity 必须在 0 和 1 之间")

        output_dir = Path(self.output_dir).expanduser()
        if output_dir.exists() and not output_dir.is_dir():
            raise PruningError(f"输出路径不是文件夹：{output_dir}")
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PruningError(f"无法创建输出目录：{output_dir}（{exc}）") from exc

        mode = str(self.mode or MODE_MOCK).lower()
        if mode == MODE_REAL:
            self._run_real(source, method, sparsity)
        if mode not in (MODE_MOCK, MODE_REAL):
            raise PruningError(f"未知剪枝模式：{self.mode}")

        percent = int(round(sparsity * 100))
        name = self._safe_name(
            source.stem if source.suffix else source.name
        )
        output_path = output_dir / f"{name}-sparsity-{percent}.gguf"
        return self._run_mock(
            source,
            output_path,
            method,
            sparsity,
            percent,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def _run_real(
        self, source: Path, method: str, sparsity: float
    ) -> None:
        """真实剪枝接口预留。

        推荐实现：
        1. Neural Compressor / torch.nn.utils.prune 构建稀疏掩码；
        2. 使用校准数据集评估每层敏感度；
        3. 结构化剪枝时同步裁剪注意力头 / FFN 通道；
        4. 导出 GGUF（需要额外转换工具链）；
        5. 建议配合 LoRA/全量微调恢复精度。

        当前安装包不携带 torch/Neural Compressor，也没有校准流程，
        因此明确抛 NotImplementedError。
        """
        raise NotImplementedError(
            "真实剪枝需要 Neural Compressor 或 torch.nn.utils.prune，"
            "并需要校准数据与后续微调；将在未来版本支持。"
            f"（input={source.name}, method={method}, "
            f"sparsity={sparsity:.0%}）"
        )

    def _run_mock(
        self,
        source: Path,
        output_path: Path,
        method: str,
        sparsity: float,
        percent: int,
        *,
        on_progress: Callable[[int, str], None] | None,
        cancel_event: threading.Event | None,
    ) -> Path:
        schedule = self._log_schedule(
            source, method, sparsity, percent, output_path
        )
        total_steps = 60
        interval = max(0.0, float(self.duration_seconds)) / total_steps
        self._emit(on_progress, 0, "")
        next_log = 0
        for step in range(1, total_steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise PruningCancelled("剪枝已中止")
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
                        raise PruningCancelled("剪枝已中止")
                else:
                    threading.Event().wait(interval)

        self._write_simulated_file(
            output_path, source, method, sparsity
        )
        self._emit(
            on_progress,
            100,
            f"[INFO] Pruning complete. Output: {output_path.name} "
            f"({self.simulated_file_bytes // 1024} KB simulated GGUF)",
        )
        return output_path

    @staticmethod
    def _log_schedule(
        source: Path,
        method: str,
        sparsity: float,
        percent: int,
        output_path: Path,
    ) -> list[tuple[int, str]]:
        removed = int(_BASE_PARAMS * sparsity)
        label = PRUNE_METHOD_LABELS.get(method, method)
        logs = [
            (0, "[INFO] Analyzing weight distribution of 291 layers..."),
            (5, "[INFO] Loading tensor index and layer metadata..."),
            (10, "[INFO] Estimated parameter count: 2,491,357,824"),
            (
                16,
                f"[INFO] Applying {label} pruning with {percent}% sparsity...",
            ),
            (24, "[INFO] Computing weight importance scores..."),
            (34, "[INFO] Ranking channels by L1 / magnitude..."),
            (
                44,
                f"[INFO] Removed {removed:,} parameters.",
            ),
            (52, "[INFO] Masking attention heads and FFN channels..."),
            (
                60,
                "[WARN] Accuracy degradation may occur. "
                "Proceed with fine-tuning after pruning.",
            ),
            (70, "[INFO] Rebuilding sparse tensors..."),
            (80, "[INFO] Repacking GGUF metadata and tensor layout..."),
            (90, f"[INFO] Writing {output_path.name}..."),
            (96, "[INFO] Verifying simulated GGUF header..."),
        ]
        if sparsity > HIGH_SPARSITY_THRESHOLD:
            logs.append(
                (
                    62,
                    "[WARN] Sparsity above 80% may destroy model capability.",
                )
            )
            logs.sort(key=lambda item: item[0])
        return logs

    def _write_simulated_file(
        self,
        output_path: Path,
        source: Path,
        method: str,
        sparsity: float,
    ) -> None:
        metadata = (
            "FMZOZ_SIMULATED_PRUNING\n"
            f"source={source.name}\n"
            f"method={method}\n"
            f"sparsity={sparsity:.2f}\n"
            "notice=NOT-A-REAL-GGUF-MODEL\n"
        ).encode("utf-8")
        body = b"GGUF" + b"\x03\x00\x00\x00" + metadata
        payload = body + b"\x00" * max(
            0, int(self.simulated_file_bytes) - len(body)
        )
        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            raise PruningError(
                f"写入剪枝输出失败：{output_path}（{exc}）"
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


class Pruner:
    """模型剪枝接口门面（保留旧接口）。"""

    EXTERNAL_DEPENDENCIES = (
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "neural-compressor",
    )

    def __init__(self, capability: CapabilityManager | None = None) -> None:
        self._capability = capability or CapabilityManager(None)

    @property
    def capability(self) -> CapabilityManager:
        return self._capability

    def can_run(self) -> bool:
        return self._capability.can_run(FEATURE_PRUNE)

    def start(self, config: PruneConfig) -> Path:
        if not 0.0 <= float(config.sparsity) < 1.0:
            raise ValueError("sparsity 必须在 0 和 1 之间")
        if not self.can_run():
            raise PruneNotImplementedError(
                "当前硬件未达到剪枝门槛（需要高配机器）"
            )
        raise PruneNotImplementedError(
            "剪枝接口已预留，真实 Neural Compressor/torch 剪枝将在后续版本接入"
        )

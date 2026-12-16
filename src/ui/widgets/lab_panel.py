r"""实验室（Lab）：量化、蒸馏、剪枝、全量/向量/指令微调 UI 入口。

- 低配机器自动进入 Mock 演示，绝不伪装成真实训练/量化；
- QThread 驱动进度条与滚动日志，界面不卡死；
- Mock 任务写出带明确标记的占位 GGUF 文件；
- 真实量化由 DLC 内的 llama-quantize.exe 执行，Popen 实时日志；
- 指令/LoRA 由重型训练 DLC 的 heavy_worker.py 执行真实训练；
- 其他真实训练链路按 DLC/硬件能力逐步解锁，未接入时明确报错。
"""

from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ...core.capability import (
    FEATURE_DISTILL,
    FEATURE_FULL_FINETUNE,
    FEATURE_LORA_FINETUNE,
    FEATURE_PRUNE,
    FEATURE_REAL_QUANTIZE,
    FEATURE_VECTOR_FINETUNE,
    TIER_HIGH,
    TIER_LOW,
    TIER_MID,
    CapabilityManager,
)
from ...core.distiller import (
    DISTILL_STRATEGIES,
    MODE_MOCK as DISTILL_MODE_MOCK,
    MODE_REAL as DISTILL_MODE_REAL,
    STRATEGY_LABELS,
    STRATEGY_STANDARD,
    DistillModelInfo,
    DistillationCancelled,
    DistillationError,
    DistillationJob,
    dataset_files,
    model_parameter_billions,
    validate_teacher_student,
)
from ...core.fine_tuner import (
    DEFAULT_EPOCHS as FULL_DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE as FULL_DEFAULT_LR,
    EMBEDDING_BATCH_SIZES,
    EMBEDDING_DEFAULT_BATCH_SIZE,
    EMBEDDING_DEFAULT_EPOCHS,
    EMBEDDING_FINETUNE_GUIDE,
    FULL_FINETUNE_WARNING,
    INSTRUCTION_DEFAULT_EPOCHS,
    INSTRUCTION_DEFAULT_LEARNING_RATE,
    INSTRUCTION_DEFAULT_LORA_RANK,
    INSTRUCTION_FINETUNE_GUIDE,
    INSTRUCTION_LORA_RANKS,
    MODE_MOCK as FULL_MODE_MOCK,
    MODE_REAL as FULL_MODE_REAL,
    EmbeddingFineTuneCancelled,
    EmbeddingFineTuneError,
    EmbeddingFineTuningJob,
    FullFineTuneCancelled,
    FullFineTuneError,
    FullFineTuningJob,
    InstructionFineTuneCancelled,
    InstructionFineTuneError,
    InstructionFineTuningJob,
    MODE_MOCK as EMBEDDING_MODE_MOCK,
    MODE_REAL as EMBEDDING_MODE_REAL,
    MODE_MOCK as INSTRUCTION_MODE_MOCK,
    MODE_REAL as INSTRUCTION_MODE_REAL,
)
from ...core.pruner import (
    DEFAULT_SPARSITY,
    HIGH_SPARSITY_THRESHOLD,
    HIGH_SPARSITY_WARNING,
    MODE_MOCK as PRUNE_MODE_MOCK,
    MODE_REAL as PRUNE_MODE_REAL,
    PRUNE_METHODS,
    PRUNE_METHOD_LABELS,
    PruningCancelled,
    PruningError,
    PruningJob,
)
from ...core.quantizer import (
    DEFAULT_FORMAT,
    MODE_MOCK,
    MODE_REAL,
    QUANT_FORMATS,
    QuantizableModel,
    QuantizationCancelled,
    QuantizerEngine,
    QuantizerError,
)
from ...core.runtime_manager import (
    RuntimeManager,
    RuntimeStatus,
)

__all__ = ["LabPanel"]

LAB_WARNING = (
    "⚠️ 实验性功能：量化/蒸馏/剪枝/全量微调/向量微调极其消耗 CPU/GPU 资源，"
    "且极易崩溃。请确保有足够的硬盘空间。"
)
LAB_DEMO_BANNER = (
    "⚠️ 当前硬件算力受限，实验室功能已进入【演示模拟模式】。"
    "如需真实执行，请使用更高配置的机器。"
)
LAB_FORCE_REAL_BANNER = (
    "⚠️ 已开启强制真实模式：实验室将尝试真实执行，"
    "低配电脑可能失败，请谨慎使用。"
)
FORCE_REAL_TITLE = "强制真实模式"
FORCE_REAL_CONFIRM_TEXT = (
    "检测到当前硬件配置可能不足以运行真实任务（如显存 4GB），"
    "继续可能导致卡顿、失败或内存溢出。是否强行继续？"
)
FORCE_REAL_EMERGENCY_HINT = (
    "已开启紧急制动，若任务卡死将自动中断；可在设置中关闭。"
)
FORCE_REAL_CONTINUE_TEXT = "强行继续"
FORCE_REAL_CANCEL_TEXT = "取消"
FORCE_REAL_MISSING_QUANTIZE = (
    "缺少 llama-quantize.exe，请导入对应 DLC 后再试。"
)
FORCE_REAL_MISSING_HEAVY = (
    "缺少重型训练引擎组件（python_env / heavy_worker.py，兼容 trainer_worker.py），"
    "请导入重型训练 DLC 后再试。"
)
FORCE_REAL_HEAVY_UNUSABLE = (
    "重型训练 DLC 环境不可用：{reason}。请修复环境或重新导入 DLC 后再试。"
)
RUNTIME_READY_BANNER = "🟢 真实引擎已就绪，将执行真实任务"
HEAVY_READY_BANNER = (
    "🟢 重型训练引擎就绪，硬件已达标，可执行蒸馏 / 剪枝 / 全量 / "
    "向量 / 指令训练"
)
ALL_IN_ONE_READY_BANNER = (
    "🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练"
)
HEAVY_FAILED_BANNER = (
    "⚠️ 重型训练引擎已导入，但 Python 环境校验失败"
)
RUNTIME_MISSING_BANNER = (
    "⚠️ 检测到您的硬件可以运行真实任务，请先下载安装引擎包"
)
RUNTIME_INCOMPLETE_BANNER = (
    "⚠️ 真实引擎包已安装，但安装不完整，请重新下载安装"
)
RUNTIME_PATH_LOST_BANNER = (
    "⚠️ 检测到之前的真实引擎路径已失效，已自动为您卸载。"
    "请重新导入 DLC。"
)
RUNTIME_BUTTON_TEXT = "📂 导入真实引擎 (DLC)"
RUNTIME_INSTALLED_TEXT = "✅ 真实引擎已安装"
RUNTIME_UNLOAD_TEXT = "⏏️ 卸载引擎"
RUNTIME_COMPONENT_HINT = (
    "请确保你下载的 DLC 包含对应的重型引擎"
    "（量化版仅几 MB，训练版约数 GB）"
)
RUNTIME_IMPORT_ERROR = (
    "导入失败：未检测到合法的引擎组件，"
    "请确保下载了正确的 DLC 并完整解压。"
)
RUNTIME_ROOT_HINT = "请选择解压后的引擎包文件夹"
RUNTIME_HELP_TEXT = (
    "💡 为什么需要导入？为了保持主程序轻量，"
    "重型训练引擎（约数 GB）以 DLC 形式独立提供。"
)
LAB_SUBTITLE = (
    "// FMZOZ LAB · EXPERIMENTAL MODULES · "
    "量化、蒸馏、剪枝、全量微调、向量微调与指令微调六实验模块；"
    "Mock 模式不调用真实 C++/CUDA 训练工具链，真实接口按硬件能力分级解锁。"
)
LAB_TAGLINE = (
    "FMzoz Lab：大模型全生命周期管理，从下载到微调，一站式闭环。"
)
COMPONENT_FEATURE_LABELS = {
    "llama.cpp": "真实 GGUF 量化",
    "llama_quantize": "真实 GGUF 量化",
    "llama-quantize": "真实 GGUF 量化",
    "llama-quantize.exe": "真实 GGUF 量化",
    "python_runtime": "Python 转换/训练环境",
    "python_env": "重型训练 Python 环境",
    "heavy_worker.py": "真实训练工作单元",
    "heavy_task.py": "训练任务公共调度层",
    "torch": "PyTorch",
    "transformers": "Transformers",
    "peft": "LoRA/微调",
    "lora": "LoRA/微调",
    "datasets": "训练数据集",
    "bitsandbytes": "4-bit/8-bit 量化",
    "cuda": "CUDA 加速",
    "accelerate": "混合精度/加速",
    "safetensors": "Safetensors 权重",
    "sentence-transformers": "向量微调",
    "neural-compressor": "神经压缩剪枝",
}


def describe_dlc_components(
    components: tuple[str, ...],
) -> tuple[str, str]:
    """返回 (组件列表, 支持功能) 的人类可读文案。"""
    raw = [str(item).strip() for item in components if str(item).strip()]
    features: list[str] = []
    for component in raw:
        label = COMPONENT_FEATURE_LABELS.get(component.lower())
        if label and label not in features:
            features.append(label)
    return (
        "、".join(raw) if raw else "未声明",
        "、".join(features) if features else "按组件声明",
    )


class _QuantizeWorker(QThread):
    """后台执行模拟量化，把引擎回调转成 Qt 信号。"""

    progress = Signal(int)
    log = Signal(str)
    completed = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self,
        engine: QuantizerEngine,
        model: QuantizableModel,
        output_dir: str,
        target_format: str,
        mode: str = MODE_MOCK,
        dlc_path: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._engine = engine
        self._model = model
        self._output_dir = output_dir
        self._target_format = target_format
        self._mode = mode
        self._dlc_path = dlc_path
        self._cancel = threading.Event()

    def run(self) -> None:
        try:
            output_path = self._engine.start_quantization(
                self._model,
                self._output_dir,
                self._target_format,
                mode=self._mode,
                on_progress=self._on_progress,
                cancel_event=self._cancel,
                dlc_path=self._dlc_path or None,
            )
        except QuantizationCancelled:
            self.cancelled.emit()
        except QuantizerError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - 后台线程不把异常抛给主线程
            self.failed.emit(f"量化失败：{exc}")
        else:
            self.completed.emit(str(output_path))

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress.emit(int(percent))
        if message:
            self.log.emit(message)

    def cancel(self) -> None:
        self._cancel.set()


class _DistillWorker(QThread):
    """后台执行蒸馏任务；Mock 与 Real 都由 DistillationJob 决定。"""

    progress = Signal(int)
    log = Signal(str)
    completed = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, job: DistillationJob, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._job = job
        self._cancel = threading.Event()

    def run(self) -> None:
        try:
            output_path = self._job.run(
                on_progress=self._on_progress,
                cancel_event=self._cancel,
            )
        except DistillationCancelled:
            self.cancelled.emit()
        except NotImplementedError as exc:
            self.failed.emit(str(exc))
        except DistillationError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - 后台线程不抛给主线程
            self.failed.emit(f"蒸馏失败：{exc}")
        else:
            self.completed.emit(str(output_path))

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress.emit(int(percent))
        if message:
            self.log.emit(message)

    def cancel(self) -> None:
        self._cancel.set()


class _PruneWorker(QThread):
    """后台执行剪枝任务；Mock 与 Real 由 PruningJob 决定。"""

    progress = Signal(int)
    log = Signal(str)
    completed = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(self, job: PruningJob, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._job = job
        self._cancel = threading.Event()

    def run(self) -> None:
        try:
            output_path = self._job.run(
                on_progress=self._on_progress,
                cancel_event=self._cancel,
            )
        except PruningCancelled:
            self.cancelled.emit()
        except NotImplementedError as exc:
            self.failed.emit(str(exc))
        except PruningError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - 后台线程不抛给主线程
            self.failed.emit(f"剪枝失败：{exc}")
        else:
            self.completed.emit(str(output_path))

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress.emit(int(percent))
        if message:
            self.log.emit(message)

    def cancel(self) -> None:
        self._cancel.set()


class _FullFTWorker(QThread):
    """后台执行全量微调任务；Mock 与 Real 由 FullFineTuningJob 决定。"""

    progress = Signal(int)
    log = Signal(str)
    completed = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self, job: FullFineTuningJob, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._job = job
        self._cancel = threading.Event()

    def run(self) -> None:
        try:
            output_path = self._job.run(
                on_progress=self._on_progress,
                cancel_event=self._cancel,
            )
        except FullFineTuneCancelled:
            self.cancelled.emit()
        except NotImplementedError as exc:
            self.failed.emit(str(exc))
        except FullFineTuneError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - 后台线程不抛给主线程
            self.failed.emit(f"全量微调失败：{exc}")
        else:
            self.completed.emit(str(output_path))

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress.emit(int(percent))
        if message:
            self.log.emit(message)

    def cancel(self) -> None:
        self._cancel.set()


class _EmbeddingWorker(QThread):
    """后台执行向量微调任务；Mock 与 Real 由 EmbeddingFineTuningJob 决定。"""

    progress = Signal(int)
    log = Signal(str)
    completed = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self, job: EmbeddingFineTuningJob, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._job = job
        self._cancel = threading.Event()

    def run(self) -> None:
        try:
            output_path = self._job.run(
                on_progress=self._on_progress,
                cancel_event=self._cancel,
            )
        except EmbeddingFineTuneCancelled:
            self.cancelled.emit()
        except NotImplementedError as exc:
            self.failed.emit(str(exc))
        except EmbeddingFineTuneError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - 后台线程不抛给主线程
            self.failed.emit(f"向量微调失败：{exc}")
        else:
            self.completed.emit(str(output_path))

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress.emit(int(percent))
        if message:
            self.log.emit(message)

    def cancel(self) -> None:
        self._cancel.set()


class _InstructionWorker(QThread):
    """后台执行指令微调任务；Mock 与 Real 由 InstructionFineTuningJob 决定。"""

    progress = Signal(int)
    log = Signal(str)
    completed = Signal(str)
    cancelled = Signal()
    failed = Signal(str)

    def __init__(
        self, job: InstructionFineTuningJob, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._job = job
        self._cancel = threading.Event()

    def run(self) -> None:
        try:
            output_path = self._job.run(
                on_progress=self._on_progress,
                cancel_event=self._cancel,
            )
        except InstructionFineTuneCancelled:
            self.cancelled.emit()
        except NotImplementedError as exc:
            self.failed.emit(str(exc))
        except InstructionFineTuneError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 - 后台线程不抛给主线程
            self.failed.emit(f"指令微调失败：{exc}")
        else:
            self.completed.emit(str(output_path))

    def _on_progress(self, percent: int, message: str) -> None:
        self.progress.emit(int(percent))
        if message:
            self.log.emit(message)

    def cancel(self) -> None:
        self._cancel.set()


class _LabScanWorker(QThread):
    """后台扫描本地模型，避免页面切换时 UI 卡顿。"""

    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        library_manager: Any,
        engine: QuantizerEngine,
        roots: list[Path],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("labScanWorker")
        self._library = library_manager
        self._engine = engine
        self._roots = roots

    def run(self) -> None:
        found: dict[str, tuple[str, str]] = {}
        errors: list[str] = []
        if self._library is not None:
            try:
                for model in self._library.scan_all():
                    found[str(model.path).lower()] = (
                        str(model.path),
                        str(model.name),
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"模型库扫描失败：{exc}")
        try:
            for model in self._engine.scan_models(self._roots):
                found[str(model.path).lower()] = (
                    str(model.path),
                    str(model.name),
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"目录扫描失败：{exc}")
        if not found and errors:
            self.failed.emit("；".join(errors))
        else:
            self.completed.emit(list(found.values()))


class LabPanel(QWidget):
    """实验室导航页：六个模块覆盖量化、压缩与微调全生命周期。"""

    status_message = Signal(str)
    quantization_finished = Signal(str)

    def __init__(
        self,
        library_manager: Any | None = None,
        parent: QWidget | None = None,
        *,
        config_manager: Any | None = None,
        quantizer: QuantizerEngine | None = None,
        hardware: Any | None = None,
        capability: CapabilityManager | None = None,
        distill_duration_seconds: float = 12.0,
        prune_duration_seconds: float = 12.0,
        full_duration_seconds: float = 14.0,
        embedding_duration_seconds: float = 12.0,
        instruction_duration_seconds: float = 13.0,
        runtime_manager: RuntimeManager | None = None,
        instruction_python_executable: str | None = None,
        worker_python_executable: str | None = None,
    ) -> None:
        super().__init__(parent)
        self._library_manager = library_manager
        self._config_manager = config_manager
        self._instruction_python_executable = str(
            instruction_python_executable or worker_python_executable or ""
        )
        self._worker_python_executable = str(
            worker_python_executable or instruction_python_executable or ""
        )
        self._engine = quantizer or QuantizerEngine()
        self._distill_duration_seconds = max(
            0.0, float(distill_duration_seconds)
        )
        self._prune_duration_seconds = max(
            0.0, float(prune_duration_seconds)
        )
        self._full_duration_seconds = max(
            0.0, float(full_duration_seconds)
        )
        self._embedding_duration_seconds = max(
            0.0, float(embedding_duration_seconds)
        )
        self._instruction_duration_seconds = max(
            0.0, float(instruction_duration_seconds)
        )
        self._lab_force_real = False
        self._lab_emergency_brake = True
        if self._config_manager is not None:
            try:
                config = self._config_manager.load()
                self._lab_force_real = bool(config.lab_force_real)
                self._lab_emergency_brake = bool(
                    getattr(config, "lab_emergency_brake", True)
                )
            except Exception:  # noqa: BLE001 - 配置损坏回退默认值
                self._lab_force_real = False
                self._lab_emergency_brake = True
        set_emergency_brake = getattr(
            self._engine, "set_emergency_brake", None
        )
        if callable(set_emergency_brake):
            set_emergency_brake(self._lab_emergency_brake)
        self._capability = capability or CapabilityManager(
            hardware, force_real=self._lab_force_real
        )
        self._capability.set_force_real(self._lab_force_real)
        self._models: list[QuantizableModel] = []
        self._selected_model: QuantizableModel | None = None
        self._worker: _QuantizeWorker | None = None
        self._last_output: Path | None = None
        self._started_at = 0.0
        self._active_mode = MODE_MOCK
        self._distill_worker: _DistillWorker | None = None
        self._distill_last_output: Path | None = None
        self._distill_started_at = 0.0
        self._distill_models: list[DistillModelInfo] = []
        self._distill_teacher: DistillModelInfo | None = None
        self._distill_student: DistillModelInfo | None = None
        self._distill_mode = DISTILL_MODE_MOCK
        self._prune_worker: _PruneWorker | None = None
        self._prune_last_output: Path | None = None
        self._prune_started_at = 0.0
        self._prune_models: list[DistillModelInfo] = []
        self._prune_selected: DistillModelInfo | None = None
        self._prune_mode = PRUNE_MODE_MOCK
        self._full_worker: _FullFTWorker | None = None
        self._full_last_output: Path | None = None
        self._full_started_at = 0.0
        self._full_models: list[DistillModelInfo] = []
        self._full_selected: DistillModelInfo | None = None
        self._full_mode = FULL_MODE_MOCK
        self._embedding_worker: _EmbeddingWorker | None = None
        self._embedding_last_output: Path | None = None
        self._embedding_started_at = 0.0
        self._embedding_models: list[DistillModelInfo] = []
        self._embedding_selected: DistillModelInfo | None = None
        self._embedding_mode = EMBEDDING_MODE_MOCK
        self._instruction_worker: _InstructionWorker | None = None
        self._instruction_last_output: Path | None = None
        self._instruction_started_at = 0.0
        self._instruction_models: list[DistillModelInfo] = []
        self._instruction_selected: DistillModelInfo | None = None
        self._instruction_mode = INSTRUCTION_MODE_MOCK
        self._runtime_manager = runtime_manager or RuntimeManager()
        self._runtime_status: RuntimeStatus = (
            self._runtime_manager.detect()
        )
        self._scan_worker: _LabScanWorker | None = None

        self.setObjectName("labPanel")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.capability_label = QLabel("")
        self.capability_label.setObjectName("labCapabilityBanner")
        self.capability_label.setWordWrap(True)
        root.addWidget(self.capability_label)

        self.capability_detail_label = QLabel("")
        self.capability_detail_label.setObjectName("labCapabilityDetail")
        self.capability_detail_label.setWordWrap(True)
        root.addWidget(self.capability_detail_label)

        self.warning_label = QLabel(LAB_WARNING)
        self.warning_label.setObjectName("labWarning")
        self.warning_label.setWordWrap(True)

        runtime_row = QHBoxLayout()
        runtime_row.setSpacing(8)
        runtime_row.addWidget(self.warning_label, 1)
        self.runtime_button = QPushButton(RUNTIME_BUTTON_TEXT)
        self.runtime_button.setObjectName("labRuntimeButton")
        self.runtime_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.runtime_button.setMinimumHeight(30)
        self.runtime_button.setToolTip(
            "选择已完整解压的 FMzoz 真实引擎 DLC 文件夹。"
        )
        self.runtime_button.clicked.connect(self.import_runtime_pack)
        runtime_row.addWidget(self.runtime_button)
        self.runtime_unload_button = QPushButton(RUNTIME_UNLOAD_TEXT)
        self.runtime_unload_button.setObjectName("labRuntimeUnloadButton")
        self.runtime_unload_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.runtime_unload_button.setMinimumHeight(30)
        self.runtime_unload_button.hide()
        self.runtime_unload_button.clicked.connect(self.unload_runtime_pack)
        runtime_row.addWidget(self.runtime_unload_button)
        root.addLayout(runtime_row)

        self.runtime_component_hint = QLabel(RUNTIME_COMPONENT_HINT)
        self.runtime_component_hint.setObjectName("labRuntimeHint")
        self.runtime_component_hint.setWordWrap(True)
        root.addWidget(self.runtime_component_hint)

        self.runtime_status_label = QLabel("")
        self.runtime_status_label.setObjectName("labRuntimeStatus")
        self.runtime_status_label.setWordWrap(True)
        self.runtime_status_label.hide()
        root.addWidget(self.runtime_status_label)

        self.runtime_manifest_label = QLabel("")
        self.runtime_manifest_label.setObjectName("labRuntimeManifest")
        self.runtime_manifest_label.setWordWrap(True)
        self.runtime_manifest_label.hide()
        root.addWidget(self.runtime_manifest_label)

        self.runtime_help_label = QLabel(RUNTIME_HELP_TEXT)
        self.runtime_help_label.setObjectName("labRuntimeHint")
        self.runtime_help_label.setWordWrap(True)
        root.addWidget(self.runtime_help_label)

        self.scan_loading_label = QLabel(
            "正在扫描本地模型，请稍候…"
        )
        self.scan_loading_label.setObjectName("labScanHint")
        self.scan_loading_label.hide()
        root.addWidget(self.scan_loading_label)

        self.scan_progress = QProgressBar()
        self.scan_progress.setObjectName("labScanProgress")
        self.scan_progress.setRange(0, 0)
        self.scan_progress.setFormat("正在扫描本地模型，请稍候…")
        self.scan_progress.setTextVisible(True)
        self.scan_progress.setFixedHeight(20)
        self.scan_progress.hide()
        root.addWidget(self.scan_progress)
        self._update_capability_labels()

        self.page_stack = QStackedWidget(self)
        self.page_stack.setObjectName("labStack")
        self.entry_page = self._build_entry_page()
        self.quantizer_page = self._build_quantizer_page()
        self.distiller_page = self._build_distiller_page()
        self.pruner_page = self._build_pruner_page()
        self.full_page = self._build_full_finetune_page()
        self.embedding_page = self._build_embedding_page()
        self.instruction_page = self._build_instruction_page()
        self.page_stack.addWidget(self.entry_page)
        self.page_stack.addWidget(self.quantizer_page)
        self.page_stack.addWidget(self.distiller_page)
        self.page_stack.addWidget(self.pruner_page)
        self.page_stack.addWidget(self.full_page)
        self.page_stack.addWidget(self.embedding_page)
        self.page_stack.addWidget(self.instruction_page)
        root.addWidget(self.page_stack, 1)

        self.page_stack.setCurrentWidget(self.entry_page)
        self._update_capability_labels()

    # ------------------------------------------------------------------
    # 入口页
    # ------------------------------------------------------------------

    def _build_entry_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("labEntryPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        hero = QFrame(page)
        hero.setObjectName("labHero")
        hero.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        hero_layout = QVBoxLayout(hero)
        hero_layout.setContentsMargins(30, 26, 30, 28)
        hero_layout.setSpacing(12)

        eyebrow = QLabel("// FMZOZ LAB / EXPERIMENTAL DIVISION")
        eyebrow.setObjectName("labEyebrow")
        hero_layout.addWidget(eyebrow)

        title = QLabel("🧪 实验室")
        title.setObjectName("labHeroTitle")
        hero_layout.addWidget(title)

        subtitle = QLabel(LAB_SUBTITLE)
        subtitle.setObjectName("labHeroSubtitle")
        subtitle.setWordWrap(True)
        hero_layout.addWidget(subtitle)

        module_row = QHBoxLayout()
        module_row.setSpacing(12)
        self.open_quantizer_button = QPushButton("⚗️ 模型量化器")
        self.open_quantizer_button.setObjectName("labEntryButton")
        self.open_quantizer_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.open_quantizer_button.setFixedHeight(64)
        self.open_quantizer_button.clicked.connect(self.show_quantizer)
        module_row.addWidget(self.open_quantizer_button, 1)

        self.open_distill_button = QPushButton("⚗️ 模型蒸馏")
        self.open_distill_button.setObjectName("labDistillEntryButton")
        self.open_distill_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.open_distill_button.setFixedHeight(64)
        self.open_distill_button.clicked.connect(self.show_distiller)
        module_row.addWidget(self.open_distill_button, 1)

        self.open_prune_button = QPushButton("✂️ 模型剪枝")
        self.open_prune_button.setObjectName("labPruneEntryButton")
        self.open_prune_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_prune_button.setFixedHeight(64)
        self.open_prune_button.clicked.connect(self.show_pruner)
        module_row.addWidget(self.open_prune_button, 1)

        self.open_full_button = QPushButton("🧠 全量微调")
        self.open_full_button.setObjectName("labFullEntryButton")
        self.open_full_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_full_button.setFixedHeight(64)
        self.open_full_button.clicked.connect(self.show_full_finetuner)
        module_row.addWidget(self.open_full_button, 1)

        self.open_embedding_button = QPushButton("📐 向量微调")
        self.open_embedding_button.setObjectName("labEmbeddingEntryButton")
        self.open_embedding_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.open_embedding_button.setFixedHeight(64)
        self.open_embedding_button.clicked.connect(
            self.show_embedding_finetuner
        )
        module_row.addWidget(self.open_embedding_button, 1)

        self.open_instruction_button = QPushButton("📝 指令微调")
        self.open_instruction_button.setObjectName(
            "labInstructionEntryButton"
        )
        self.open_instruction_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.open_instruction_button.setFixedHeight(64)
        self.open_instruction_button.clicked.connect(
            self.show_instruction_finetuner
        )
        module_row.addWidget(self.open_instruction_button, 1)
        hero_layout.addLayout(module_row)

        self.hero_tagline = QLabel(LAB_TAGLINE)
        self.hero_tagline.setObjectName("labHeroTagline")
        self.hero_tagline.setWordWrap(True)
        hero_layout.addWidget(self.hero_tagline)

        note = QLabel(
            "六个实验模块覆盖模型量化、压缩与微调；"
            "Mock 输出均带标记，绝不伪装成真实训练结果。"
        )
        note.setObjectName("labHeroNote")
        note.setWordWrap(True)
        hero_layout.addWidget(note)

        layout.addWidget(hero)

        terminal = QFrame(page)
        terminal.setObjectName("labTerminalCard")
        terminal.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        term_layout = QVBoxLayout(terminal)
        term_layout.setContentsMargins(20, 16, 20, 16)
        term_layout.setSpacing(6)
        prompt = QLabel("lab@fmzoz:~$ lab --experimental")
        prompt.setObjectName("labTerminalPrompt")
        term_layout.addWidget(prompt)
        for text in (
            "> 读取模型目录 · 识别 safetensors / pth / bin / gguf",
            "> QThread 进度回放 · 滚动日志 · 真实文件落盘",
            "> 真实量化：DLC 热插拔 llama-quantize.exe · Popen 实时日志",
        ):
            line = QLabel(text)
            line.setObjectName("labTerminalLine")
            term_layout.addWidget(line)
        layout.addWidget(terminal)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------
    # 量化器页
    # ------------------------------------------------------------------

    def _build_quantizer_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("labQuantizerPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        self.back_button = QPushButton("← 返回实验室")
        self.back_button.setObjectName("labBackButton")
        self.back_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_button.clicked.connect(self.show_entry)
        header.addWidget(self.back_button)

        title = QLabel("⚗️ 模型量化器")
        title.setObjectName("labTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.mode_badge = QLabel("DEMO MODE · TIER LOW")
        self.mode_badge.setObjectName("labBadge")
        header.addWidget(self.mode_badge)
        layout.addLayout(header)

        input_row = QHBoxLayout()
        input_row.setSpacing(10)
        input_label = QLabel("输入目录")
        input_label.setObjectName("labFieldLabel")
        input_label.setFixedWidth(100)
        input_row.addWidget(input_label)
        self.input_dir_edit = QLineEdit()
        self.input_dir_edit.setObjectName("labOutputEdit")
        self.input_dir_edit.setPlaceholderText(
            "选择包含模型的文件夹，例如 D:\\Models\\Qwen2.5-7B…"
        )
        self.input_dir_edit.setText(self._default_quantizer_input_dir())
        input_row.addWidget(self.input_dir_edit, 1)
        self.choose_input_button = QPushButton("选择文件夹")
        self.choose_input_button.setObjectName("labSecondaryButton")
        self.choose_input_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.choose_input_button.clicked.connect(self.choose_input_dir)
        input_row.addWidget(self.choose_input_button)
        layout.addLayout(input_row)

        model_row = QHBoxLayout()
        model_row.setSpacing(10)
        model_label = QLabel("本地模型")
        model_label.setObjectName("labFieldLabel")
        model_label.setFixedWidth(100)
        model_row.addWidget(model_label)
        self.model_combo = QComboBox()
        self.model_combo.setObjectName("labCombo")
        self.model_combo.setMinimumHeight(32)
        self.model_combo.addItem("请选择模型…", "")
        self.model_combo.currentIndexChanged.connect(
            self._on_model_selected
        )
        model_row.addWidget(self.model_combo, 1)
        self.scan_button = QPushButton("扫描目录")
        self.scan_button.setObjectName("labScanButton")
        self.scan_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.scan_button.setFixedHeight(36)
        self.scan_button.clicked.connect(self.scan_models)
        model_row.addWidget(self.scan_button)
        layout.addLayout(model_row)

        self.model_detail_label = QLabel(
            "选择一个模型文件夹后点击“扫描目录”。"
        )
        self.model_detail_label.setObjectName("labScanStatus")
        self.model_detail_label.setWordWrap(True)
        layout.addWidget(self.model_detail_label)

        self.scan_status_label = QLabel(
            "尚未扫描。只扫描上面选择的输入目录；不会遍历整个磁盘。"
        )
        self.scan_status_label.setObjectName("labScanStatus")
        self.scan_status_label.setWordWrap(True)
        layout.addWidget(self.scan_status_label)

        self.options_frame = QFrame(page)
        self.options_frame.setObjectName("labOptionsCard")
        self.options_frame.setAttribute(
            Qt.WidgetAttribute.WA_StyledBackground, True
        )
        options = QVBoxLayout(self.options_frame)
        options.setContentsMargins(14, 10, 14, 12)
        options.setSpacing(6)
        self.options_frame.hide()

        format_row = QHBoxLayout()
        format_row.setSpacing(10)
        format_label = QLabel("目标量化格式")
        format_label.setObjectName("labFieldLabel")
        format_label.setFixedWidth(100)
        format_row.addWidget(format_label)
        self.format_combo = QComboBox()
        self.format_combo.setObjectName("labCombo")
        for fmt in QUANT_FORMATS:
            self.format_combo.addItem(fmt, fmt)
        self.format_combo.setCurrentIndex(
            max(0, self.format_combo.findData(DEFAULT_FORMAT))
        )
        format_row.addWidget(self.format_combo)
        format_row.addStretch(1)
        options.addLayout(format_row)

        output_row = QHBoxLayout()
        output_row.setSpacing(10)
        output_label = QLabel("输出目录")
        output_label.setObjectName("labFieldLabel")
        output_label.setFixedWidth(100)
        output_row.addWidget(output_label)
        self.output_edit = QLineEdit()
        self.output_edit.setObjectName("labOutputEdit")
        self.output_edit.setPlaceholderText("选择量化输出目录…")
        output_row.addWidget(self.output_edit, 1)
        self.choose_output_button = QPushButton("选择文件夹")
        self.choose_output_button.setObjectName("labSecondaryButton")
        self.choose_output_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.choose_output_button.clicked.connect(self.choose_output_dir)
        output_row.addWidget(self.choose_output_button)
        options.addLayout(output_row)

        self.start_button = QPushButton("🚀 开始量化")
        self.start_button.setObjectName("labStartButton")
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.setFixedHeight(46)
        self.start_button.clicked.connect(self.start_quantization)
        options.addWidget(self.start_button)
        layout.addWidget(self.options_frame)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        progress_label = QLabel("进度")
        progress_label.setObjectName("labFieldLabel")
        progress_label.setFixedWidth(100)
        progress_row.addWidget(progress_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("labProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        progress_row.addWidget(self.progress_bar, 1)
        self.percent_label = QLabel("0%")
        self.percent_label.setObjectName("labPercent")
        self.percent_label.setFixedWidth(48)
        progress_row.addWidget(self.percent_label)
        self.stop_button = QPushButton("中止")
        self.stop_button.setObjectName("labStopButton")
        self.stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_button.clicked.connect(self.cancel_quantization)
        self.stop_button.hide()
        progress_row.addWidget(self.stop_button)
        layout.addLayout(progress_row)

        log_header = QHBoxLayout()
        log_title = QLabel(">_ 量化日志 / LIVE STREAM")
        log_title.setObjectName("labLogTitle")
        log_header.addWidget(log_title)
        log_header.addStretch(1)
        self.log_hint = QLabel("GGUF 输出 · 真实落盘")
        self.log_hint.setObjectName("labLogHint")
        log_header.addWidget(self.log_hint)
        layout.addLayout(log_header)

        self.log_edit = QPlainTextEdit()
        self.log_edit.setObjectName("labLog")
        self.log_edit.setReadOnly(True)
        self.log_edit.setPlaceholderText(
            "> 等待量化任务…\n> 选择模型后点击“🚀 开始量化”"
        )
        self.log_edit.setMinimumHeight(100)
        self.log_edit.setMaximumHeight(170)
        layout.addWidget(self.log_edit, 1)

        self.success_label = QLabel("")
        self.success_label.setObjectName("labSuccess")
        self.success_label.setWordWrap(True)
        self.success_label.hide()
        layout.addWidget(self.success_label)
        return page

    # ------------------------------------------------------------------
    # 蒸馏器页
    # ------------------------------------------------------------------

    def _build_distiller_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("labDistillerPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        back = QPushButton("← 返回实验室")
        back.setObjectName("labBackButton")
        back.setCursor(Qt.CursorShape.PointingHandCursor)
        back.clicked.connect(self.show_entry)
        header.addWidget(back)
        title = QLabel("⚗️ 模型蒸馏")
        title.setObjectName("labTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.distill_mode_badge = QLabel("DEMO MODE · TIER LOW")
        self.distill_mode_badge.setObjectName("labBadge")
        header.addWidget(self.distill_mode_badge)
        layout.addLayout(header)

        form = QFrame(page)
        form.setObjectName("labOptionsCard")
        form.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(14, 10, 14, 10)
        form_layout.setSpacing(6)

        teacher_row = QHBoxLayout()
        teacher_row.setSpacing(8)
        teacher_label = QLabel("教师模型（建议 7B+）")
        teacher_label.setObjectName("labFieldLabel")
        teacher_label.setFixedWidth(150)
        teacher_row.addWidget(teacher_label)
        self.teacher_combo = QComboBox()
        self.teacher_combo.setObjectName("labCombo")
        self.teacher_combo.setMinimumWidth(300)
        self.teacher_combo.currentIndexChanged.connect(
            self._on_distill_model_changed
        )
        teacher_row.addWidget(self.teacher_combo, 1)
        self.teacher_browse = QPushButton("浏览…")
        self.teacher_browse.setObjectName("labSecondaryButton")
        self.teacher_browse.clicked.connect(
            lambda: self._browse_distill_model("teacher")
        )
        teacher_row.addWidget(self.teacher_browse)
        self.teacher_dir_browse = QPushButton("选择目录…")
        self.teacher_dir_browse.setObjectName("labSecondaryButton")
        self.teacher_dir_browse.setToolTip(
            "真实蒸馏选择 HuggingFace 教师模型目录"
        )
        self.teacher_dir_browse.clicked.connect(
            lambda: self._browse_distill_model_dir("teacher")
        )
        teacher_row.addWidget(self.teacher_dir_browse)
        form_layout.addLayout(teacher_row)

        student_row = QHBoxLayout()
        student_row.setSpacing(8)
        student_label = QLabel("学生模型（建议 0.5B/1.5B）")
        student_label.setObjectName("labFieldLabel")
        student_label.setFixedWidth(150)
        student_row.addWidget(student_label)
        self.student_combo = QComboBox()
        self.student_combo.setObjectName("labCombo")
        self.student_combo.setMinimumWidth(300)
        self.student_combo.currentIndexChanged.connect(
            self._on_distill_model_changed
        )
        student_row.addWidget(self.student_combo, 1)
        self.student_browse = QPushButton("浏览…")
        self.student_browse.setObjectName("labSecondaryButton")
        self.student_browse.clicked.connect(
            lambda: self._browse_distill_model("student")
        )
        student_row.addWidget(self.student_browse)
        self.student_dir_browse = QPushButton("选择目录…")
        self.student_dir_browse.setObjectName("labSecondaryButton")
        self.student_dir_browse.setToolTip(
            "真实蒸馏选择 HuggingFace 学生模型目录"
        )
        self.student_dir_browse.clicked.connect(
            lambda: self._browse_distill_model_dir("student")
        )
        student_row.addWidget(self.student_dir_browse)
        form_layout.addLayout(student_row)

        dataset_row = QHBoxLayout()
        dataset_row.setSpacing(8)
        dataset_label = QLabel("训练数据集")
        dataset_label.setObjectName("labFieldLabel")
        dataset_label.setFixedWidth(150)
        dataset_row.addWidget(dataset_label)
        self.dataset_edit = QLineEdit()
        self.dataset_edit.setObjectName("labOutputEdit")
        self.dataset_edit.setPlaceholderText("包含 .jsonl / .txt 的文件夹")
        self.dataset_edit.textChanged.connect(self._on_distill_model_changed)
        dataset_row.addWidget(self.dataset_edit, 1)
        dataset_browse = QPushButton("选择文件夹")
        dataset_browse.setObjectName("labSecondaryButton")
        dataset_browse.clicked.connect(self._browse_distill_dataset)
        dataset_row.addWidget(dataset_browse)
        form_layout.addLayout(dataset_row)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        output_label = QLabel("输出目录")
        output_label.setObjectName("labFieldLabel")
        output_label.setFixedWidth(150)
        output_row.addWidget(output_label)
        self.distill_output_edit = QLineEdit()
        self.distill_output_edit.setObjectName("labOutputEdit")
        self.distill_output_edit.setPlaceholderText("蒸馏输出目录")
        self.distill_output_edit.textChanged.connect(
            self._on_distill_model_changed
        )
        output_row.addWidget(self.distill_output_edit, 1)
        output_browse = QPushButton("选择文件夹")
        output_browse.setObjectName("labSecondaryButton")
        output_browse.clicked.connect(self._browse_distill_output)
        output_row.addWidget(output_browse)
        form_layout.addLayout(output_row)

        strategy_row = QHBoxLayout()
        strategy_row.setSpacing(8)
        strategy_label = QLabel("蒸馏策略")
        strategy_label.setObjectName("labFieldLabel")
        strategy_label.setFixedWidth(150)
        strategy_row.addWidget(strategy_label)
        self.strategy_combo = QComboBox()
        self.strategy_combo.setObjectName("labCombo")
        for key in DISTILL_STRATEGIES:
            self.strategy_combo.addItem(STRATEGY_LABELS[key], key)
        strategy_row.addWidget(self.strategy_combo)
        self.distill_refresh = QPushButton("刷新模型列表")
        self.distill_refresh.setObjectName("labSecondaryButton")
        self.distill_refresh.clicked.connect(self.scan_distill_models)
        strategy_row.addWidget(self.distill_refresh)
        strategy_row.addStretch(1)
        form_layout.addLayout(strategy_row)

        self.distill_error_label = QLabel("")
        self.distill_error_label.setObjectName("labDistillError")
        self.distill_error_label.setWordWrap(True)
        self.distill_error_label.hide()
        form_layout.addWidget(self.distill_error_label)

        self.distill_start_button = QPushButton("⚗️ 开始蒸馏")
        self.distill_start_button.setObjectName("labDistillButton")
        self.distill_start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.distill_start_button.setFixedHeight(48)
        self.distill_start_button.setEnabled(False)
        self.distill_start_button.clicked.connect(self.start_distillation)
        form_layout.addWidget(self.distill_start_button)
        layout.addWidget(form)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        progress_label = QLabel("进度")
        progress_label.setObjectName("labFieldLabel")
        progress_label.setFixedWidth(100)
        progress_row.addWidget(progress_label)
        self.distill_progress = QProgressBar()
        self.distill_progress.setObjectName("labProgress")
        self.distill_progress.setRange(0, 100)
        self.distill_progress.setValue(0)
        self.distill_progress.setTextVisible(False)
        progress_row.addWidget(self.distill_progress, 1)
        self.distill_percent = QLabel("0%")
        self.distill_percent.setObjectName("labPercent")
        self.distill_percent.setFixedWidth(48)
        progress_row.addWidget(self.distill_percent)
        self.distill_stop_button = QPushButton("中止")
        self.distill_stop_button.setObjectName("labStopButton")
        self.distill_stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.distill_stop_button.clicked.connect(self.cancel_distillation)
        self.distill_stop_button.hide()
        progress_row.addWidget(self.distill_stop_button)
        layout.addLayout(progress_row)

        log_header = QHBoxLayout()
        log_title = QLabel(">_ 蒸馏终端 / LIVE TERMINAL")
        log_title.setObjectName("labLogTitle")
        log_header.addWidget(log_title)
        log_header.addStretch(1)
        self.distill_log_hint = QLabel("MOCK: 48 KB 占位 GGUF")
        self.distill_log_hint.setObjectName("labLogHint")
        log_header.addWidget(self.distill_log_hint)
        layout.addLayout(log_header)

        self.distill_log_edit = QPlainTextEdit()
        self.distill_log_edit.setObjectName("labLog")
        self.distill_log_edit.setReadOnly(True)
        self.distill_log_edit.setPlaceholderText(
            "> 等待蒸馏任务…\n> 选择教师/学生模型、数据集与输出目录后开始"
        )
        self.distill_log_edit.setMinimumHeight(120)
        layout.addWidget(self.distill_log_edit, 1)

        self.distill_success_label = QLabel("")
        self.distill_success_label.setObjectName("labSuccess")
        self.distill_success_label.setWordWrap(True)
        self.distill_success_label.hide()
        layout.addWidget(self.distill_success_label)
        return page

    # ------------------------------------------------------------------
    # 剪枝器页
    # ------------------------------------------------------------------

    def _build_pruner_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("labPrunerPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        back = QPushButton("← 返回实验室")
        back.setObjectName("labBackButton")
        back.setCursor(Qt.CursorShape.PointingHandCursor)
        back.clicked.connect(self.show_entry)
        header.addWidget(back)
        title = QLabel("✂️ 模型剪枝")
        title.setObjectName("labTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.prune_mode_badge = QLabel("DEMO MODE · TIER LOW")
        self.prune_mode_badge.setObjectName("labBadge")
        header.addWidget(self.prune_mode_badge)
        layout.addLayout(header)

        form = QFrame(page)
        form.setObjectName("labOptionsCard")
        form.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(14, 10, 14, 10)
        form_layout.setSpacing(6)

        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_label = QLabel("待剪枝模型")
        model_label.setObjectName("labFieldLabel")
        model_label.setFixedWidth(130)
        model_row.addWidget(model_label)
        self.prune_model_combo = QComboBox()
        self.prune_model_combo.setObjectName("labCombo")
        self.prune_model_combo.setMinimumWidth(300)
        self.prune_model_combo.currentIndexChanged.connect(
            self._on_prune_selection_changed
        )
        model_row.addWidget(self.prune_model_combo, 1)
        self.prune_browse_button = QPushButton("浏览…")
        self.prune_browse_button.setObjectName("labSecondaryButton")
        self.prune_browse_button.clicked.connect(self._browse_prune_model)
        model_row.addWidget(self.prune_browse_button)
        self.prune_browse_dir_button = QPushButton("选择目录…")
        self.prune_browse_dir_button.setObjectName("labSecondaryButton")
        self.prune_browse_dir_button.setToolTip(
            "真实剪枝选择 HuggingFace 模型目录"
        )
        self.prune_browse_dir_button.clicked.connect(
            self._browse_prune_model_dir
        )
        model_row.addWidget(self.prune_browse_dir_button)
        form_layout.addLayout(model_row)

        method_row = QHBoxLayout()
        method_row.setSpacing(8)
        method_label = QLabel("剪枝策略")
        method_label.setObjectName("labFieldLabel")
        method_label.setFixedWidth(130)
        method_row.addWidget(method_label)
        self.prune_method_combo = QComboBox()
        self.prune_method_combo.setObjectName("labCombo")
        for key in PRUNE_METHODS:
            self.prune_method_combo.addItem(
                PRUNE_METHOD_LABELS[key], key
            )
        method_row.addWidget(self.prune_method_combo)
        self.prune_refresh_button = QPushButton("刷新模型列表")
        self.prune_refresh_button.setObjectName("labSecondaryButton")
        self.prune_refresh_button.clicked.connect(self.scan_prune_models)
        method_row.addWidget(self.prune_refresh_button)
        method_row.addStretch(1)
        form_layout.addLayout(method_row)

        sparsity_row = QHBoxLayout()
        sparsity_row.setSpacing(8)
        sparsity_label = QLabel("目标稀疏度")
        sparsity_label.setObjectName("labFieldLabel")
        sparsity_label.setFixedWidth(130)
        sparsity_row.addWidget(sparsity_label)
        self.prune_sparsity_slider = QSlider(Qt.Orientation.Horizontal)
        self.prune_sparsity_slider.setObjectName("labSparsitySlider")
        self.prune_sparsity_slider.setRange(0, 90)
        self.prune_sparsity_slider.setValue(int(DEFAULT_SPARSITY * 100))
        self.prune_sparsity_slider.setSingleStep(5)
        self.prune_sparsity_slider.setPageStep(5)
        self.prune_sparsity_slider.valueChanged.connect(
            self._on_prune_sparsity_changed
        )
        sparsity_row.addWidget(self.prune_sparsity_slider, 1)
        self.prune_sparsity_label = QLabel("50%")
        self.prune_sparsity_label.setObjectName("labPercent")
        self.prune_sparsity_label.setFixedWidth(48)
        sparsity_row.addWidget(self.prune_sparsity_label)
        form_layout.addLayout(sparsity_row)

        self.prune_warning_label = QLabel(HIGH_SPARSITY_WARNING)
        self.prune_warning_label.setObjectName("labPruneWarning")
        self.prune_warning_label.setWordWrap(True)
        self.prune_warning_label.hide()
        form_layout.addWidget(self.prune_warning_label)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        output_label = QLabel("输出目录")
        output_label.setObjectName("labFieldLabel")
        output_label.setFixedWidth(130)
        output_row.addWidget(output_label)
        self.prune_output_edit = QLineEdit()
        self.prune_output_edit.setObjectName("labOutputEdit")
        self.prune_output_edit.setPlaceholderText("剪枝输出目录")
        self.prune_output_edit.textChanged.connect(
            self._on_prune_selection_changed
        )
        output_row.addWidget(self.prune_output_edit, 1)
        self.prune_output_browse = QPushButton("选择文件夹")
        self.prune_output_browse.setObjectName("labSecondaryButton")
        self.prune_output_browse.clicked.connect(self._browse_prune_output)
        output_row.addWidget(self.prune_output_browse)
        form_layout.addLayout(output_row)

        self.prune_start_button = QPushButton("✂️ 开始剪枝")
        self.prune_start_button.setObjectName("labPruneButton")
        self.prune_start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prune_start_button.setFixedHeight(48)
        self.prune_start_button.setEnabled(False)
        self.prune_start_button.clicked.connect(self.start_pruning)
        form_layout.addWidget(self.prune_start_button)
        layout.addWidget(form)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        progress_label = QLabel("进度")
        progress_label.setObjectName("labFieldLabel")
        progress_label.setFixedWidth(100)
        progress_row.addWidget(progress_label)
        self.prune_progress = QProgressBar()
        self.prune_progress.setObjectName("labProgress")
        self.prune_progress.setRange(0, 100)
        self.prune_progress.setValue(0)
        self.prune_progress.setTextVisible(False)
        progress_row.addWidget(self.prune_progress, 1)
        self.prune_percent = QLabel("0%")
        self.prune_percent.setObjectName("labPercent")
        self.prune_percent.setFixedWidth(48)
        progress_row.addWidget(self.prune_percent)
        self.prune_stop_button = QPushButton("中止")
        self.prune_stop_button.setObjectName("labStopButton")
        self.prune_stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prune_stop_button.clicked.connect(self.cancel_pruning)
        self.prune_stop_button.hide()
        progress_row.addWidget(self.prune_stop_button)
        layout.addLayout(progress_row)

        log_header = QHBoxLayout()
        log_title = QLabel(">_ 剪枝终端 / LIVE TERMINAL")
        log_title.setObjectName("labLogTitle")
        log_header.addWidget(log_title)
        log_header.addStretch(1)
        self.prune_log_hint = QLabel("MOCK: 48 KB 占位 GGUF")
        self.prune_log_hint.setObjectName("labLogHint")
        log_header.addWidget(self.prune_log_hint)
        layout.addLayout(log_header)

        self.prune_log_edit = QPlainTextEdit()
        self.prune_log_edit.setObjectName("labLog")
        self.prune_log_edit.setReadOnly(True)
        self.prune_log_edit.setPlaceholderText(
            "> 等待剪枝任务…\n> 选择模型、策略与稀疏度后开始"
        )
        self.prune_log_edit.setMinimumHeight(110)
        layout.addWidget(self.prune_log_edit, 1)

        self.prune_success_label = QLabel("")
        self.prune_success_label.setObjectName("labSuccess")
        self.prune_success_label.setWordWrap(True)
        self.prune_success_label.hide()
        layout.addWidget(self.prune_success_label)
        return page

    # ------------------------------------------------------------------
    # 全量微调页
    # ------------------------------------------------------------------

    def _build_full_finetune_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("labFullPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        back = QPushButton("← 返回实验室")
        back.setObjectName("labBackButton")
        back.setCursor(Qt.CursorShape.PointingHandCursor)
        back.clicked.connect(self.show_entry)
        header.addWidget(back)
        title = QLabel("🧠 全量微调")
        title.setObjectName("labTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.full_mode_badge = QLabel("DEMO MODE · TIER LOW")
        self.full_mode_badge.setObjectName("labBadge")
        header.addWidget(self.full_mode_badge)
        layout.addLayout(header)

        form = QFrame(page)
        form.setObjectName("labOptionsCard")
        form.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(14, 10, 14, 10)
        form_layout.setSpacing(6)

        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_label = QLabel("基础模型")
        model_label.setObjectName("labFieldLabel")
        model_label.setFixedWidth(130)
        model_row.addWidget(model_label)
        self.full_model_combo = QComboBox()
        self.full_model_combo.setObjectName("labCombo")
        self.full_model_combo.setMinimumWidth(300)
        self.full_model_combo.currentIndexChanged.connect(
            self._on_full_selection_changed
        )
        model_row.addWidget(self.full_model_combo, 1)
        self.full_model_browse = QPushButton("浏览…")
        self.full_model_browse.setObjectName("labSecondaryButton")
        self.full_model_browse.clicked.connect(self._browse_full_model)
        model_row.addWidget(self.full_model_browse)
        self.full_model_dir_browse = QPushButton("选择目录…")
        self.full_model_dir_browse.setObjectName("labSecondaryButton")
        self.full_model_dir_browse.setToolTip(
            "真实全量微调选择 HuggingFace 模型目录"
        )
        self.full_model_dir_browse.clicked.connect(
            self._browse_full_model_dir
        )
        model_row.addWidget(self.full_model_dir_browse)
        self.full_refresh_button = QPushButton("刷新模型列表")
        self.full_refresh_button.setObjectName("labSecondaryButton")
        self.full_refresh_button.clicked.connect(self.scan_full_models)
        model_row.addWidget(self.full_refresh_button)
        form_layout.addLayout(model_row)

        dataset_row = QHBoxLayout()
        dataset_row.setSpacing(8)
        dataset_label = QLabel("训练数据集")
        dataset_label.setObjectName("labFieldLabel")
        dataset_label.setFixedWidth(130)
        dataset_row.addWidget(dataset_label)
        self.full_dataset_edit = QLineEdit()
        self.full_dataset_edit.setObjectName("labOutputEdit")
        self.full_dataset_edit.setPlaceholderText(
            "包含 .jsonl / .txt 的训练数据集文件夹"
        )
        self.full_dataset_edit.textChanged.connect(
            self._on_full_selection_changed
        )
        dataset_row.addWidget(self.full_dataset_edit, 1)
        dataset_browse = QPushButton("选择文件夹")
        dataset_browse.setObjectName("labSecondaryButton")
        dataset_browse.clicked.connect(self._browse_full_dataset)
        dataset_row.addWidget(dataset_browse)
        form_layout.addLayout(dataset_row)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        output_label = QLabel("输出目录")
        output_label.setObjectName("labFieldLabel")
        output_label.setFixedWidth(130)
        output_row.addWidget(output_label)
        self.full_output_edit = QLineEdit()
        self.full_output_edit.setObjectName("labOutputEdit")
        self.full_output_edit.setPlaceholderText("全量微调输出目录")
        self.full_output_edit.textChanged.connect(
            self._on_full_selection_changed
        )
        output_row.addWidget(self.full_output_edit, 1)
        output_browse = QPushButton("选择文件夹")
        output_browse.setObjectName("labSecondaryButton")
        output_browse.clicked.connect(self._browse_full_output)
        output_row.addWidget(output_browse)
        form_layout.addLayout(output_row)

        params_row = QHBoxLayout()
        params_row.setSpacing(8)
        params_label = QLabel("训练参数")
        params_label.setObjectName("labFieldLabel")
        params_label.setFixedWidth(130)
        params_row.addWidget(params_label)
        lr_label = QLabel("学习率")
        lr_label.setObjectName("labInlineLabel")
        params_row.addWidget(lr_label)
        self.full_lr_combo = QComboBox()
        self.full_lr_combo.setObjectName("labCombo")
        for label, value in (
            ("1e-5", 1e-5),
            ("2e-5", 2e-5),
            ("3e-5", 3e-5),
            ("5e-5", 5e-5),
            ("1e-4", 1e-4),
        ):
            self.full_lr_combo.addItem(label, value)
        index = self.full_lr_combo.findData(FULL_DEFAULT_LR)
        self.full_lr_combo.setCurrentIndex(max(0, index))
        params_row.addWidget(self.full_lr_combo)
        epochs_label = QLabel("训练轮数")
        epochs_label.setObjectName("labInlineLabel")
        params_row.addWidget(epochs_label)
        self.full_epochs_spin = QSpinBox()
        self.full_epochs_spin.setObjectName("labSpin")
        self.full_epochs_spin.setRange(1, 10)
        self.full_epochs_spin.setValue(FULL_DEFAULT_EPOCHS)
        self.full_epochs_spin.setSuffix(" 轮")
        params_row.addWidget(self.full_epochs_spin)
        params_row.addStretch(1)
        form_layout.addLayout(params_row)

        self.full_error_label = QLabel("")
        self.full_error_label.setObjectName("labDistillError")
        self.full_error_label.setWordWrap(True)
        self.full_error_label.hide()
        form_layout.addWidget(self.full_error_label)

        self.full_warning_label = QLabel(FULL_FINETUNE_WARNING)
        self.full_warning_label.setObjectName("labFullWarning")
        self.full_warning_label.setWordWrap(True)
        form_layout.addWidget(self.full_warning_label)

        self.full_start_button = QPushButton("🔥 开始全量微调")
        self.full_start_button.setObjectName("labFullButton")
        self.full_start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.full_start_button.setFixedHeight(48)
        self.full_start_button.setEnabled(False)
        self.full_start_button.clicked.connect(self.start_full_finetune)
        form_layout.addWidget(self.full_start_button)
        layout.addWidget(form)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        progress_label = QLabel("进度")
        progress_label.setObjectName("labFieldLabel")
        progress_label.setFixedWidth(100)
        progress_row.addWidget(progress_label)
        self.full_progress = QProgressBar()
        self.full_progress.setObjectName("labProgress")
        self.full_progress.setRange(0, 100)
        self.full_progress.setValue(0)
        self.full_progress.setTextVisible(False)
        progress_row.addWidget(self.full_progress, 1)
        self.full_percent = QLabel("0%")
        self.full_percent.setObjectName("labPercent")
        self.full_percent.setFixedWidth(48)
        progress_row.addWidget(self.full_percent)
        self.full_stop_button = QPushButton("中止")
        self.full_stop_button.setObjectName("labStopButton")
        self.full_stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.full_stop_button.clicked.connect(self.cancel_full_finetune)
        self.full_stop_button.hide()
        progress_row.addWidget(self.full_stop_button)
        layout.addLayout(progress_row)

        log_header = QHBoxLayout()
        log_title = QLabel(">_ 全量微调终端 / LIVE TERMINAL")
        log_title.setObjectName("labLogTitle")
        log_header.addWidget(log_title)
        log_header.addStretch(1)
        self.full_log_hint = QLabel("MOCK: 64 KB 占位 GGUF")
        self.full_log_hint.setObjectName("labLogHint")
        log_header.addWidget(self.full_log_hint)
        layout.addLayout(log_header)

        self.full_log_edit = QPlainTextEdit()
        self.full_log_edit.setObjectName("labLog")
        self.full_log_edit.setReadOnly(True)
        self.full_log_edit.setPlaceholderText(
            "> 等待全量微调任务…\n"
            "> 选择基础模型、数据集与输出目录后开始"
        )
        self.full_log_edit.setMinimumHeight(100)
        layout.addWidget(self.full_log_edit, 1)

        self.full_success_label = QLabel("")
        self.full_success_label.setObjectName("labSuccess")
        self.full_success_label.setWordWrap(True)
        self.full_success_label.hide()
        layout.addWidget(self.full_success_label)
        return page

    # ------------------------------------------------------------------
    # 向量微调页
    # ------------------------------------------------------------------

    def _build_embedding_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("labEmbeddingPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        back = QPushButton("← 返回实验室")
        back.setObjectName("labBackButton")
        back.setCursor(Qt.CursorShape.PointingHandCursor)
        back.clicked.connect(self.show_entry)
        header.addWidget(back)
        title = QLabel("📐 向量微调")
        title.setObjectName("labTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.embedding_mode_badge = QLabel("DEMO MODE · TIER LOW")
        self.embedding_mode_badge.setObjectName("labBadge")
        header.addWidget(self.embedding_mode_badge)
        layout.addLayout(header)

        self.embedding_guide_label = QLabel(EMBEDDING_FINETUNE_GUIDE)
        self.embedding_guide_label.setObjectName("labEmbeddingGuide")
        self.embedding_guide_label.setWordWrap(True)
        layout.addWidget(self.embedding_guide_label)

        form = QFrame(page)
        form.setObjectName("labOptionsCard")
        form.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(14, 10, 14, 10)
        form_layout.setSpacing(6)

        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_label = QLabel("基础 Embedding 模型")
        model_label.setObjectName("labFieldLabel")
        model_label.setFixedWidth(160)
        model_row.addWidget(model_label)
        self.embedding_model_combo = QComboBox()
        self.embedding_model_combo.setObjectName("labCombo")
        self.embedding_model_combo.setMinimumWidth(300)
        self.embedding_model_combo.currentIndexChanged.connect(
            self._on_embedding_selection_changed
        )
        model_row.addWidget(self.embedding_model_combo, 1)
        self.embedding_model_browse = QPushButton("浏览…")
        self.embedding_model_browse.setObjectName("labSecondaryButton")
        self.embedding_model_browse.clicked.connect(
            self._browse_embedding_model
        )
        model_row.addWidget(self.embedding_model_browse)
        self.embedding_model_dir_browse = QPushButton("选择目录…")
        self.embedding_model_dir_browse.setObjectName("labSecondaryButton")
        self.embedding_model_dir_browse.setToolTip(
            "真实向量微调选择 SentenceTransformer / HuggingFace 模型目录"
        )
        self.embedding_model_dir_browse.clicked.connect(
            self._browse_embedding_model_dir
        )
        model_row.addWidget(self.embedding_model_dir_browse)
        self.embedding_refresh_button = QPushButton("刷新模型列表")
        self.embedding_refresh_button.setObjectName("labSecondaryButton")
        self.embedding_refresh_button.clicked.connect(
            self.scan_embedding_models
        )
        model_row.addWidget(self.embedding_refresh_button)
        form_layout.addLayout(model_row)

        dataset_row = QHBoxLayout()
        dataset_row.setSpacing(8)
        dataset_label = QLabel("语料库文件夹")
        dataset_label.setObjectName("labFieldLabel")
        dataset_label.setFixedWidth(160)
        dataset_row.addWidget(dataset_label)
        self.embedding_dataset_edit = QLineEdit()
        self.embedding_dataset_edit.setObjectName("labOutputEdit")
        self.embedding_dataset_edit.setPlaceholderText(
            "包含 .jsonl / .txt 的本地知识库语料文件夹"
        )
        self.embedding_dataset_edit.textChanged.connect(
            self._on_embedding_selection_changed
        )
        dataset_row.addWidget(self.embedding_dataset_edit, 1)
        dataset_browse = QPushButton("选择文件夹")
        dataset_browse.setObjectName("labSecondaryButton")
        dataset_browse.clicked.connect(self._browse_embedding_dataset)
        dataset_row.addWidget(dataset_browse)
        form_layout.addLayout(dataset_row)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        output_label = QLabel("输出目录")
        output_label.setObjectName("labFieldLabel")
        output_label.setFixedWidth(160)
        output_row.addWidget(output_label)
        self.embedding_output_edit = QLineEdit()
        self.embedding_output_edit.setObjectName("labOutputEdit")
        self.embedding_output_edit.setPlaceholderText("向量模型输出目录")
        self.embedding_output_edit.textChanged.connect(
            self._on_embedding_selection_changed
        )
        output_row.addWidget(self.embedding_output_edit, 1)
        output_browse = QPushButton("选择文件夹")
        output_browse.setObjectName("labSecondaryButton")
        output_browse.clicked.connect(self._browse_embedding_output)
        output_row.addWidget(output_browse)
        form_layout.addLayout(output_row)

        params_row = QHBoxLayout()
        params_row.setSpacing(8)
        params_label = QLabel("训练参数")
        params_label.setObjectName("labFieldLabel")
        params_label.setFixedWidth(160)
        params_row.addWidget(params_label)
        batch_label = QLabel("Batch Size")
        batch_label.setObjectName("labInlineLabel")
        params_row.addWidget(batch_label)
        self.embedding_batch_combo = QComboBox()
        self.embedding_batch_combo.setObjectName("labCombo")
        for size in EMBEDDING_BATCH_SIZES:
            self.embedding_batch_combo.addItem(str(size), size)
        index = self.embedding_batch_combo.findData(
            EMBEDDING_DEFAULT_BATCH_SIZE
        )
        self.embedding_batch_combo.setCurrentIndex(max(0, index))
        params_row.addWidget(self.embedding_batch_combo)
        epochs_label = QLabel("训练轮数")
        epochs_label.setObjectName("labInlineLabel")
        params_row.addWidget(epochs_label)
        self.embedding_epochs_spin = QSpinBox()
        self.embedding_epochs_spin.setObjectName("labSpin")
        self.embedding_epochs_spin.setRange(1, 10)
        self.embedding_epochs_spin.setValue(EMBEDDING_DEFAULT_EPOCHS)
        self.embedding_epochs_spin.setSuffix(" 轮")
        params_row.addWidget(self.embedding_epochs_spin)
        params_row.addStretch(1)
        form_layout.addLayout(params_row)

        self.embedding_error_label = QLabel("")
        self.embedding_error_label.setObjectName("labDistillError")
        self.embedding_error_label.setWordWrap(True)
        self.embedding_error_label.hide()
        form_layout.addWidget(self.embedding_error_label)

        self.embedding_start_button = QPushButton("📐 开始向量微调")
        self.embedding_start_button.setObjectName("labEmbeddingButton")
        self.embedding_start_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.embedding_start_button.setFixedHeight(48)
        self.embedding_start_button.setEnabled(False)
        self.embedding_start_button.clicked.connect(
            self.start_embedding_finetune
        )
        form_layout.addWidget(self.embedding_start_button)
        layout.addWidget(form)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        progress_label = QLabel("进度")
        progress_label.setObjectName("labFieldLabel")
        progress_label.setFixedWidth(100)
        progress_row.addWidget(progress_label)
        self.embedding_progress = QProgressBar()
        self.embedding_progress.setObjectName("labProgress")
        self.embedding_progress.setRange(0, 100)
        self.embedding_progress.setValue(0)
        self.embedding_progress.setTextVisible(False)
        progress_row.addWidget(self.embedding_progress, 1)
        self.embedding_percent = QLabel("0%")
        self.embedding_percent.setObjectName("labPercent")
        self.embedding_percent.setFixedWidth(48)
        progress_row.addWidget(self.embedding_percent)
        self.embedding_stop_button = QPushButton("中止")
        self.embedding_stop_button.setObjectName("labStopButton")
        self.embedding_stop_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.embedding_stop_button.clicked.connect(
            self.cancel_embedding_finetune
        )
        self.embedding_stop_button.hide()
        progress_row.addWidget(self.embedding_stop_button)
        layout.addLayout(progress_row)

        log_header = QHBoxLayout()
        log_title = QLabel(">_ 向量微调终端 / LIVE TERMINAL")
        log_title.setObjectName("labLogTitle")
        log_header.addWidget(log_title)
        log_header.addStretch(1)
        self.embedding_log_hint = QLabel("MOCK: 64 KB 占位 BIN")
        self.embedding_log_hint.setObjectName("labLogHint")
        log_header.addWidget(self.embedding_log_hint)
        layout.addLayout(log_header)

        self.embedding_log_edit = QPlainTextEdit()
        self.embedding_log_edit.setObjectName("labLog")
        self.embedding_log_edit.setReadOnly(True)
        self.embedding_log_edit.setPlaceholderText(
            "> 等待向量微调任务…\n"
            "> 选择 Embedding 模型、语料库与输出目录后开始"
        )
        self.embedding_log_edit.setMinimumHeight(100)
        layout.addWidget(self.embedding_log_edit, 1)

        self.embedding_success_label = QLabel("")
        self.embedding_success_label.setObjectName("labSuccess")
        self.embedding_success_label.setWordWrap(True)
        self.embedding_success_label.hide()
        layout.addWidget(self.embedding_success_label)
        return page

    # ------------------------------------------------------------------
    # 指令微调页
    # ------------------------------------------------------------------

    def _build_instruction_page(self) -> QWidget:
        page = QWidget(self)
        page.setObjectName("labInstructionPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(10)
        back = QPushButton("← 返回实验室")
        back.setObjectName("labBackButton")
        back.setCursor(Qt.CursorShape.PointingHandCursor)
        back.clicked.connect(self.show_entry)
        header.addWidget(back)
        title = QLabel("📝 指令微调")
        title.setObjectName("labTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.instruction_mode_badge = QLabel("DEMO MODE · TIER LOW")
        self.instruction_mode_badge.setObjectName("labBadge")
        header.addWidget(self.instruction_mode_badge)
        layout.addLayout(header)

        self.instruction_guide_label = QLabel(INSTRUCTION_FINETUNE_GUIDE)
        self.instruction_guide_label.setObjectName("labInstructionGuide")
        self.instruction_guide_label.setWordWrap(True)
        layout.addWidget(self.instruction_guide_label)

        form = QFrame(page)
        form.setObjectName("labOptionsCard")
        form.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(14, 10, 14, 10)
        form_layout.setSpacing(6)

        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        model_label = QLabel("基础模型")
        model_label.setObjectName("labFieldLabel")
        model_label.setFixedWidth(130)
        model_row.addWidget(model_label)
        self.instruction_model_combo = QComboBox()
        self.instruction_model_combo.setObjectName("labCombo")
        self.instruction_model_combo.setMinimumWidth(300)
        self.instruction_model_combo.currentIndexChanged.connect(
            self._on_instruction_selection_changed
        )
        model_row.addWidget(self.instruction_model_combo, 1)
        self.instruction_model_browse = QPushButton("浏览…")
        self.instruction_model_browse.setObjectName("labSecondaryButton")
        self.instruction_model_browse.clicked.connect(
            self._browse_instruction_model
        )
        model_row.addWidget(self.instruction_model_browse)
        self.instruction_model_dir_browse = QPushButton("选择目录…")
        self.instruction_model_dir_browse.setObjectName("labSecondaryButton")
        self.instruction_model_dir_browse.setToolTip(
            "真实 LoRA 训练请选择 HuggingFace 模型目录"
            "（包含 config.json 与权重文件）"
        )
        self.instruction_model_dir_browse.clicked.connect(
            self._browse_instruction_model_dir
        )
        model_row.addWidget(self.instruction_model_dir_browse)
        self.instruction_refresh_button = QPushButton("刷新模型列表")
        self.instruction_refresh_button.setObjectName("labSecondaryButton")
        self.instruction_refresh_button.clicked.connect(
            self.scan_instruction_models
        )
        model_row.addWidget(self.instruction_refresh_button)
        form_layout.addLayout(model_row)

        dataset_row = QHBoxLayout()
        dataset_row.setSpacing(8)
        dataset_label = QLabel("指令数据集")
        dataset_label.setObjectName("labFieldLabel")
        dataset_label.setFixedWidth(130)
        dataset_row.addWidget(dataset_label)
        self.instruction_dataset_edit = QLineEdit()
        self.instruction_dataset_edit.setObjectName("labOutputEdit")
        self.instruction_dataset_edit.setPlaceholderText(
            "包含 .jsonl / .txt 的指令数据集文件夹"
        )
        self.instruction_dataset_edit.textChanged.connect(
            self._on_instruction_selection_changed
        )
        dataset_row.addWidget(self.instruction_dataset_edit, 1)
        dataset_browse = QPushButton("选择文件夹")
        dataset_browse.setObjectName("labSecondaryButton")
        dataset_browse.clicked.connect(
            self._browse_instruction_dataset
        )
        dataset_row.addWidget(dataset_browse)
        form_layout.addLayout(dataset_row)

        output_row = QHBoxLayout()
        output_row.setSpacing(8)
        output_label = QLabel("输出目录")
        output_label.setObjectName("labFieldLabel")
        output_label.setFixedWidth(130)
        output_row.addWidget(output_label)
        self.instruction_output_edit = QLineEdit()
        self.instruction_output_edit.setObjectName("labOutputEdit")
        self.instruction_output_edit.setPlaceholderText(
            "指令微调输出目录"
        )
        self.instruction_output_edit.textChanged.connect(
            self._on_instruction_selection_changed
        )
        output_row.addWidget(self.instruction_output_edit, 1)
        output_browse = QPushButton("选择文件夹")
        output_browse.setObjectName("labSecondaryButton")
        output_browse.clicked.connect(self._browse_instruction_output)
        output_row.addWidget(output_browse)
        form_layout.addLayout(output_row)

        params_row = QHBoxLayout()
        params_row.setSpacing(8)
        params_label = QLabel("训练参数")
        params_label.setObjectName("labFieldLabel")
        params_label.setFixedWidth(130)
        params_row.addWidget(params_label)
        rank_label = QLabel("LoRA Rank")
        rank_label.setObjectName("labInlineLabel")
        params_row.addWidget(rank_label)
        self.instruction_rank_combo = QComboBox()
        self.instruction_rank_combo.setObjectName("labCombo")
        for rank in INSTRUCTION_LORA_RANKS:
            self.instruction_rank_combo.addItem(str(rank), rank)
        index = self.instruction_rank_combo.findData(
            INSTRUCTION_DEFAULT_LORA_RANK
        )
        self.instruction_rank_combo.setCurrentIndex(max(0, index))
        params_row.addWidget(self.instruction_rank_combo)
        lr_label = QLabel("学习率")
        lr_label.setObjectName("labInlineLabel")
        params_row.addWidget(lr_label)
        self.instruction_lr_combo = QComboBox()
        self.instruction_lr_combo.setObjectName("labCombo")
        for label, value in (("1e-4", 1e-4), ("2e-5", 2e-5)):
            self.instruction_lr_combo.addItem(label, value)
        index = self.instruction_lr_combo.findData(
            INSTRUCTION_DEFAULT_LEARNING_RATE
        )
        self.instruction_lr_combo.setCurrentIndex(max(0, index))
        params_row.addWidget(self.instruction_lr_combo)
        epochs_label = QLabel("训练轮数")
        epochs_label.setObjectName("labInlineLabel")
        params_row.addWidget(epochs_label)
        self.instruction_epochs_spin = QSpinBox()
        self.instruction_epochs_spin.setObjectName("labSpin")
        self.instruction_epochs_spin.setRange(1, 10)
        self.instruction_epochs_spin.setValue(INSTRUCTION_DEFAULT_EPOCHS)
        self.instruction_epochs_spin.setSuffix(" 轮")
        params_row.addWidget(self.instruction_epochs_spin)
        params_row.addSpacing(8)
        self.instruction_4bit_checkbox = QCheckBox(
            "4-bit QLoRA（低显存可选）"
        )
        self.instruction_4bit_checkbox.setObjectName("labCheck")
        self.instruction_4bit_checkbox.setToolTip(
            "需要 CUDA 与 bitsandbytes；CPU 模式下会自动忽略。"
        )
        self.instruction_4bit_checkbox.setChecked(False)
        params_row.addWidget(self.instruction_4bit_checkbox)
        params_row.addStretch(1)
        form_layout.addLayout(params_row)

        self.instruction_error_label = QLabel("")
        self.instruction_error_label.setObjectName("labDistillError")
        self.instruction_error_label.setWordWrap(True)
        self.instruction_error_label.hide()
        form_layout.addWidget(self.instruction_error_label)

        self.instruction_start_button = QPushButton("📝 开始指令微调")
        self.instruction_start_button.setObjectName("labInstructionButton")
        self.instruction_start_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.instruction_start_button.setFixedHeight(48)
        self.instruction_start_button.setEnabled(False)
        self.instruction_start_button.clicked.connect(
            self.start_instruction_finetune
        )
        form_layout.addWidget(self.instruction_start_button)
        layout.addWidget(form)

        progress_row = QHBoxLayout()
        progress_row.setSpacing(10)
        progress_label = QLabel("进度")
        progress_label.setObjectName("labFieldLabel")
        progress_label.setFixedWidth(100)
        progress_row.addWidget(progress_label)
        self.instruction_progress = QProgressBar()
        self.instruction_progress.setObjectName("labProgress")
        self.instruction_progress.setRange(0, 100)
        self.instruction_progress.setValue(0)
        self.instruction_progress.setTextVisible(False)
        progress_row.addWidget(self.instruction_progress, 1)
        self.instruction_percent = QLabel("0%")
        self.instruction_percent.setObjectName("labPercent")
        self.instruction_percent.setFixedWidth(48)
        progress_row.addWidget(self.instruction_percent)
        self.instruction_stop_button = QPushButton("中止")
        self.instruction_stop_button.setObjectName("labStopButton")
        self.instruction_stop_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.instruction_stop_button.clicked.connect(
            self.cancel_instruction_finetune
        )
        self.instruction_stop_button.hide()
        progress_row.addWidget(self.instruction_stop_button)
        layout.addLayout(progress_row)

        log_header = QHBoxLayout()
        log_title = QLabel(">_ 指令微调终端 / LIVE TERMINAL")
        log_title.setObjectName("labLogTitle")
        log_header.addWidget(log_title)
        log_header.addStretch(1)
        self.instruction_log_hint = QLabel(
            "MOCK: 64 KB 占位 GGUF · REAL: LoRA adapter"
        )
        self.instruction_log_hint.setObjectName("labLogHint")
        log_header.addWidget(self.instruction_log_hint)
        layout.addLayout(log_header)

        self.instruction_log_edit = QPlainTextEdit()
        self.instruction_log_edit.setObjectName("labLog")
        self.instruction_log_edit.setReadOnly(True)
        self.instruction_log_edit.setPlaceholderText(
            "> 等待指令微调任务…\n"
            "> 选择基础模型、指令数据集与输出目录后开始"
        )
        self.instruction_log_edit.setMinimumHeight(100)
        layout.addWidget(self.instruction_log_edit, 1)

        self.instruction_success_label = QLabel("")
        self.instruction_success_label.setObjectName("labSuccess")
        self.instruction_success_label.setWordWrap(True)
        self.instruction_success_label.hide()
        layout.addWidget(self.instruction_success_label)
        return page

    # ------------------------------------------------------------------
    # 页面切换
    # ------------------------------------------------------------------

    @property
    def capability(self) -> CapabilityManager:
        return self._capability

    @property
    def runtime_manager(self) -> RuntimeManager:
        return self._runtime_manager

    @property
    def runtime_status(self) -> RuntimeStatus:
        return self._runtime_manager.detect()

    def set_hardware(self, hardware: Any | None) -> None:
        """硬件扫描结果回填后，动态切换演示/真实模式提示。"""
        self._capability.set_hardware(hardware)
        self._update_capability_labels()

    @property
    def force_real_enabled(self) -> bool:
        return self._lab_force_real

    def set_force_real(self, force_real: bool) -> None:
        """设置页保存后立即调用，不重启即可切换强制真实模式。"""
        self._lab_force_real = bool(force_real)
        self._capability.set_force_real(self._lab_force_real)
        if hasattr(self, "capability_label"):
            self._update_capability_labels()

    @property
    def emergency_brake_enabled(self) -> bool:
        return self._lab_emergency_brake

    def set_emergency_brake(self, enabled: bool) -> None:
        """设置页保存后立即生效；后续真实任务使用新的制动开关。"""
        self._lab_emergency_brake = bool(enabled)
        setter = getattr(self._engine, "set_emergency_brake", None)
        if callable(setter):
            setter(self._lab_emergency_brake)

    def _build_force_real_dialog(
        self, feature_label: str
    ) -> tuple[QMessageBox, Any]:
        """构造“强行继续 / 取消”确认框，便于测试与实际弹出共用。"""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(FORCE_REAL_TITLE)
        box.setText(FORCE_REAL_CONFIRM_TEXT)
        informative = f"即将强制执行：{feature_label}"
        if self._lab_emergency_brake:
            informative += "\n" + FORCE_REAL_EMERGENCY_HINT
        box.setInformativeText(informative)
        continue_button = box.addButton(
            FORCE_REAL_CONTINUE_TEXT, QMessageBox.ButtonRole.AcceptRole
        )
        cancel_button = box.addButton(
            FORCE_REAL_CANCEL_TEXT, QMessageBox.ButtonRole.RejectRole
        )
        box.setDefaultButton(cancel_button)
        return box, continue_button

    def _confirm_force_real(self, feature_label: str) -> bool:
        """强制模式在低配机器上每次执行前要求用户明确确认。"""
        box, continue_button = self._build_force_real_dialog(feature_label)
        box.exec()
        return box.clickedButton() is continue_button

    def _force_real_can_confirm(
        self, feature_name: str, feature_label: str
    ) -> bool:
        """低配确认；硬件达标时不需要弹窗。"""
        if not self._lab_force_real:
            return False
        if self._capability.hardware_can_run(feature_name):
            return True
        return self._confirm_force_real(feature_label)

    def _show_lab_error(self, title: str, message: str) -> None:
        """统一的任务前置条件错误：弹窗 + 状态栏，不静默失败。"""
        self.status_message.emit(f"实验室：{message}")
        QMessageBox.warning(self, title, message)

    def _require_real_component(
        self, runtime: RuntimeStatus, kind: str
    ) -> bool:
        if kind == "quantize":
            if runtime.ready and runtime.llama_quantize is not None:
                return True
            self._show_lab_error(
                "无法执行真实量化", FORCE_REAL_MISSING_QUANTIZE
            )
            return False
        if runtime.heavy_training and runtime.heavy_verified:
            return True
        if runtime.heavy_training:
            reason = runtime.heavy_message or "Python 环境校验失败"
            self._show_lab_error(
                "无法执行真实训练",
                FORCE_REAL_HEAVY_UNUSABLE.format(reason=reason),
            )
        else:
            self._show_lab_error(
                "无法执行真实训练", FORCE_REAL_MISSING_HEAVY
            )
        return False

    def _heavy_components_ready(self, runtime: RuntimeStatus) -> bool:
        return bool(
            runtime.heavy_training
            and runtime.heavy_verified
            and runtime.engine_dir is not None
            and runtime.python_env is not None
            and runtime.trainer_worker is not None
        )

    def _select_worker_mode(
        self,
        *,
        feature_name: str,
        feature_label: str,
        runtime: RuntimeStatus,
    ) -> str | None:
        """为蒸馏/剪枝/全量/向量微调选择真实或 Mock；force 时先确认。"""
        if self._lab_force_real:
            return self._start_real_or_mock(
                feature_name=feature_name,
                feature_label=feature_label,
                runtime=runtime,
                component="heavy",
            )
        if self._heavy_components_ready(
            runtime
        ) and self._capability.hardware_can_run(feature_name):
            return MODE_REAL
        return MODE_MOCK

    def _start_real_or_mock(
        self,
        *,
        feature_name: str,
        feature_label: str,
        runtime: RuntimeStatus,
        component: str,
        allow_mock: bool = True,
    ) -> str | None:
        """返回真实/模拟模式；返回 None 表示强制真实前置条件失败。"""
        if self._lab_force_real:
            if not self._require_real_component(runtime, component):
                return None
            if not self._force_real_can_confirm(feature_name, feature_label):
                self.status_message.emit(
                    f"实验室：已取消强制真实{feature_label}"
                )
                return None
            return MODE_REAL
        if not allow_mock:
            return MODE_REAL
        if self._capability.can_run(feature_name) and runtime.ready:
            return MODE_REAL
        return MODE_MOCK

    def _update_capability_labels(self) -> None:
        report = self._capability.report
        runtime = self._runtime_manager.detect()
        self._runtime_status = runtime

        path_lost = runtime.reason.startswith("原引擎路径已被删除")
        if self._lab_force_real:
            text = LAB_FORCE_REAL_BANNER
            state = "demo"
        elif path_lost:
            text = RUNTIME_PATH_LOST_BANNER
            state = "mid"
        elif report.tier == TIER_LOW:
            text = LAB_DEMO_BANNER
            state = "demo"
        elif runtime.all_in_one and runtime.heavy_verified:
            text = ALL_IN_ONE_READY_BANNER
            state = "real"
        elif runtime.heavy_training and runtime.heavy_verified:
            text = HEAVY_READY_BANNER
            state = "real"
        elif runtime.heavy_training:
            text = HEAVY_FAILED_BANNER
            state = "mid"
        elif runtime.ready:
            text = RUNTIME_READY_BANNER
            state = "real"
        elif runtime.installed:
            text = RUNTIME_INCOMPLETE_BANNER
            state = "mid"
        else:
            text = RUNTIME_MISSING_BANNER
            state = "mid"

        self.capability_label.setText(text)
        self.capability_label.setProperty("state", state)
        self.capability_label.setToolTip(
            f"{report.reason}\n真实引擎 DLC：{runtime.reason}"
        )
        if runtime.all_in_one and runtime.heavy_verified:
            runtime_text = (
                f"全能 DLC v{runtime.version or 'unknown'} · "
                f"CUDA={runtime.cuda_available} · "
                "量化 + python_env/heavy_worker 可用"
            )
        elif runtime.all_in_one:
            runtime_text = (
                "全能 DLC 已导入但训练环境不可用："
                f"{runtime.heavy_message or runtime.reason}"
            )
        elif runtime.heavy_training and runtime.heavy_verified:
            runtime_text = (
                f"重型训练 DLC v{runtime.version or 'unknown'} · "
                f"CUDA={runtime.cuda_available} · "
                "python_env/heavy_worker 可用"
            )
        elif runtime.heavy_training:
            runtime_text = (
                "重型训练 DLC 已导入但环境不可用："
                f"{runtime.heavy_message or runtime.reason}"
            )
        elif runtime.ready:
            runtime_text = (
                f"真实引擎 DLC v{runtime.version or 'unknown'} 已就绪"
                " · 已接通：真实 GGUF 量化；训练适配器按 DLC 版本扩展"
            )
        elif runtime.installed:
            runtime_text = f"真实引擎 DLC 不完整：{runtime.reason}"
        else:
            runtime_text = (
                "真实引擎 DLC 未导入（强制真实任务将因缺少组件报错）"
                if self._lab_force_real
                else "真实引擎 DLC 未导入（真实任务仍使用 Mock）"
            )
        detail = f"{report.tier_label} · {report.reason} · "
        if self._lab_force_real:
            detail += "强制真实模式已开启（跳过硬件门控） · "
        else:
            real_features = self._capability.available_real_features()
            feature_text = (
                "、".join(real_features)
                if real_features
                else "无（仅模拟演示）"
            )
            detail += f"硬件允许功能：{feature_text} · "
        self.capability_detail_label.setText(detail + runtime_text)
        if runtime.installed:
            components_text, support_text = describe_dlc_components(
                runtime.components
            )
            type_line = (
                "类型：全能 DLC（All-in-One：训练 + 量化）\n"
                if runtime.all_in_one
                else ""
            )
            self.runtime_manifest_label.setText(
                f"📦 已安装 DLC  v{runtime.version or 'unknown'}\n"
                f"{type_line}"
                f"组件：{components_text}\n"
                f"支持：{support_text}"
            )
            self.runtime_manifest_label.setToolTip(
                str(runtime.engine_dir or "")
            )
            self.runtime_manifest_label.show()
        else:
            self.runtime_manifest_label.hide()

        if self._lab_force_real:
            badge_text = f"FORCED REAL · TIER {report.tier.upper()}"
        elif report.tier == TIER_LOW:
            badge_text = "DEMO MODE · TIER LOW"
        elif runtime.all_in_one and runtime.heavy_verified:
            badge_text = f"ALL-IN-ONE · TIER {report.tier.upper()}"
        elif runtime.all_in_one:
            badge_text = "ALL-IN-ONE CHECK FAILED"
        elif runtime.heavy_training and runtime.heavy_verified:
            badge_text = f"HEAVY MODE · TIER {report.tier.upper()}"
        elif runtime.heavy_training:
            badge_text = "HEAVY CHECK FAILED"
        elif runtime.ready:
            badge_text = f"REAL MODE · TIER {report.tier.upper()}"
        elif report.tier == TIER_HIGH:
            badge_text = "ENGINE MISSING · TIER HIGH"
        else:
            badge_text = "PARTIAL · TIER MID"
        for name in (
            "mode_badge",
            "distill_mode_badge",
            "prune_mode_badge",
            "full_mode_badge",
            "embedding_mode_badge",
            "instruction_mode_badge",
        ):
            badge = getattr(self, name, None)
            if badge is None:
                continue
            badge.setText(badge_text)
            badge.setProperty("state", state)
            style = badge.style()
            style.unpolish(badge)
            style.polish(badge)

        if hasattr(self, "runtime_button"):
            heavy_ok = (
                runtime.heavy_training and runtime.heavy_verified
            )
            installed_ok = runtime.ready and (
                not runtime.heavy_training or heavy_ok
            )
            if installed_ok:
                self.runtime_button.setText(RUNTIME_INSTALLED_TEXT)
                self.runtime_button.setEnabled(False)
            else:
                self.runtime_button.setText(
                    "📂 重新导入真实引擎 (DLC)"
                    if runtime.installed
                    else RUNTIME_BUTTON_TEXT
                )
                self.runtime_button.setEnabled(True)
            self.runtime_button.setProperty(
                "state", "installed" if installed_ok else "download"
            )
            button_style = self.runtime_button.style()
            button_style.unpolish(self.runtime_button)
            button_style.polish(self.runtime_button)
            if hasattr(self, "runtime_unload_button"):
                self.runtime_unload_button.setVisible(runtime.installed)
                self.runtime_unload_button.setEnabled(runtime.installed)

        for widget in (self.capability_label, self.capability_detail_label):
            style = widget.style()
            style.unpolish(widget)
            style.polish(widget)

        if (
            hasattr(self, "runtime_status_label")
            and runtime.reason.startswith("原引擎路径已被删除")
        ):
            self.runtime_status_label.setProperty("state", "error")
            self.runtime_status_label.setText(
                "⚠️ 原引擎路径已被删除，状态已重置；请重新导入真实引擎 DLC。"
            )
            self.runtime_status_label.show()
            self._restyle_runtime_status()

    def import_runtime_pack(self) -> None:
        """选择已解压的真实引擎 DLC 文件夹并导入。"""
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择已解压的真实引擎 DLC 文件夹",
            "",
        )
        if chosen:
            self.import_runtime_dir(chosen)

    def import_runtime_dir(self, dir_path: str) -> bool:
        """校验并导入指定 DLC 目录；供 UI 与测试复用。"""
        self.runtime_status_label.setProperty("state", "running")
        self.runtime_status_label.setText("正在校验引擎完整性...")
        self.runtime_status_label.show()
        self._restyle_runtime_status()
        QApplication.processEvents()

        if self._runtime_manager.import_engine_dir(dir_path):
            status = self._runtime_manager.detect()
            if status.heavy_training and not status.heavy_verified:
                target = "全能 DLC" if status.all_in_one else "重型训练"
                message = (
                    f"{target}环境校验失败："
                    + (status.heavy_message or "无法导入 torch/transformers")
                )
                self.runtime_status_label.setProperty("state", "error")
                self.runtime_status_label.setText(
                    f"❌ {message}\n"
                    + self._runtime_manager.last_debug_text
                )
                self.runtime_status_label.show()
                self._restyle_runtime_status()
                self._update_capability_labels()
                QMessageBox.warning(
                    self,
                    "全能环境不可用"
                    if status.all_in_one
                    else "重型环境不可用",
                    message,
                )
                self.status_message.emit(
                    f"实验室：{target}环境校验失败"
                )
                return True
            self.runtime_status_label.setProperty("state", "success")
            if status.all_in_one:
                suffix = f"（全能 DLC，CUDA={status.cuda_available}）"
            elif status.heavy_training:
                suffix = f"（重型训练，CUDA={status.cuda_available}）"
            else:
                suffix = ""
            component_text = "、".join(status.components) or "未声明"
            self.runtime_status_label.setText(
                f"✅ 真实引擎 DLC 导入成功：{status.engine_dir}{suffix}\n"
                f"v{status.version or 'unknown'} · 组件：{component_text}"
            )
            self.runtime_status_label.show()
            self._restyle_runtime_status()
            self._update_capability_labels()
            self.status_message.emit("实验室：真实引擎 DLC 导入成功")
            return True

        error = self._runtime_manager.last_error
        if "全能 DLC 缺少核心组件" in error:
            message = error
        elif RUNTIME_ROOT_HINT in error:
            message = RUNTIME_ROOT_HINT
        else:
            message = RUNTIME_IMPORT_ERROR
        self.runtime_status_label.setProperty("state", "error")
        self.runtime_status_label.setText(
            f"❌ {message}\n{self._runtime_manager.last_debug_text}"
        )
        self.runtime_status_label.show()
        self._restyle_runtime_status()
        QMessageBox.warning(self, "导入失败", message)
        self.status_message.emit("实验室：真实引擎 DLC 导入失败")
        return False

    def unload_runtime_pack(self) -> None:
        """确认后卸载引擎挂载状态，不删除用户 DLC 文件。"""
        if not self._runtime_manager.detect().installed:
            self._update_capability_labels()
            return
        answer = QMessageBox.question(
            self,
            "卸载引擎",
            "确定要卸载当前的真实引擎吗？卸载后，实验室功能将恢复为演示模拟模式。"
            "（您的 DLC 文件不会被删除）",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if not self._runtime_manager.unload_engine():
            message = (
                "卸载失败："
                + (self._runtime_manager.last_error or "无法写入状态文件")
            )
            self.runtime_status_label.setProperty("state", "error")
            self.runtime_status_label.setText(f"❌ {message}")
            self.runtime_status_label.show()
            self._restyle_runtime_status()
            QMessageBox.warning(self, "卸载失败", message)
            return
        self.runtime_status_label.setProperty("state", "running")
        self.runtime_status_label.setText(
            "✅ 已卸载真实引擎；DLC 文件仍保留在磁盘上。"
        )
        self.runtime_status_label.show()
        self._restyle_runtime_status()
        self._update_capability_labels()
        self.status_message.emit(
            "实验室：真实引擎已卸载（DLC 文件未删除）"
        )

    def _restyle_runtime_status(self) -> None:
        style = self.runtime_status_label.style()
        style.unpolish(self.runtime_status_label)
        style.polish(self.runtime_status_label)

    def show_entry(self) -> None:
        self.page_stack.setCurrentWidget(self.entry_page)
        self.status_message.emit("就绪 · 实验室（实验性）")

    def show_quantizer(self) -> None:
        self.page_stack.setCurrentWidget(self.quantizer_page)
        self.status_message.emit("就绪 · 实验室 / 模型量化器（Mock/Real）")

    def show_distiller(self) -> None:
        self.page_stack.setCurrentWidget(self.distiller_page)
        self.scan_distill_models()
        self.status_message.emit("就绪 · 实验室 / 模型蒸馏（Mock/Real）")

    def show_pruner(self) -> None:
        self.page_stack.setCurrentWidget(self.pruner_page)
        self.scan_prune_models()
        self.status_message.emit("就绪 · 实验室 / 模型剪枝（Mock/Real）")

    def show_full_finetuner(self) -> None:
        self.page_stack.setCurrentWidget(self.full_page)
        self.scan_full_models()
        self.status_message.emit(
            "就绪 · 实验室 / 全量微调（Mock/Real）"
        )

    def show_embedding_finetuner(self) -> None:
        self.page_stack.setCurrentWidget(self.embedding_page)
        self.scan_embedding_models()
        self.status_message.emit(
            "就绪 · 实验室 / 向量微调（Mock/Real）"
        )

    def show_instruction_finetuner(self) -> None:
        self.page_stack.setCurrentWidget(self.instruction_page)
        self.scan_instruction_models()
        self.status_message.emit(
            "就绪 · 实验室 / 指令微调（Mock/Real）"
        )

    def on_shown(self) -> None:
        """进入实验室时刷新真实引擎 DLC 状态，不自动扫描模型。"""
        if self._config_manager is not None:
            try:
                force_real = bool(
                    self._config_manager.load().lab_force_real
                )
                if force_real != self._lab_force_real:
                    self.set_force_real(force_real)
            except Exception:  # noqa: BLE001 - 配置读取失败保持当前状态
                pass
        self._update_capability_labels()
        self.status_message.emit("就绪 · 实验室（实验性）")

    # ------------------------------------------------------------------
    # 扫描
    # ------------------------------------------------------------------

    def model_roots(self) -> list[Path]:
        """默认模型根目录 + 手动导入目录 + 配置中的模型路径。"""
        roots: list[Path] = []
        if self._library_manager is not None:
            try:
                roots.append(Path(self._library_manager.library_root()))
            except Exception:  # noqa: BLE001
                pass
            try:
                roots.extend(
                    Path(item) for item in self._library_manager.manual_dirs
                )
            except Exception:  # noqa: BLE001
                pass
        if self._config_manager is not None:
            try:
                config = self._config_manager.load()
                if config.model_save_path.strip():
                    roots.append(Path(config.model_save_path))
                roots.extend(Path(item) for item in config.manual_scan_dirs)
            except Exception:  # noqa: BLE001
                pass

        unique: dict[str, Path] = {}
        for root in roots:
            try:
                resolved = root.expanduser().resolve()
            except OSError:
                continue
            unique.setdefault(str(resolved).lower(), resolved)
        return list(unique.values())

    # ------------------------------------------------------------------
    # 蒸馏：模型扫描 / 浏览 / 防呆
    # ------------------------------------------------------------------

    def scan_distill_models(self) -> None:
        """后台扫描本地模型；完成后统一填充六个模块的下拉框。"""
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        self.scan_progress.show()
        self.scan_loading_label.show()
        self.scan_progress.setRange(0, 0)
        self.status_message.emit("实验室：正在扫描本地模型…")
        worker = _LabScanWorker(
            self._library_manager,
            self._engine,
            self.model_roots(),
            self,
        )
        worker.completed.connect(self._on_scan_completed)
        worker.failed.connect(self._on_scan_failed)
        worker.finished.connect(self._on_scan_worker_finished)
        self._scan_worker = worker
        worker.start()

    def _on_scan_completed(self, rows: object) -> None:
        discovered: dict[str, DistillModelInfo] = {}
        for path_value, name in list(rows or []):
            try:
                info = self._distill_info_from_path(
                    Path(path_value), str(name)
                )
            except (TypeError, ValueError, OSError):
                continue
            discovered.setdefault(str(info.path).lower(), info)
        models = sorted(
            discovered.values(),
            key=lambda item: (-item.params_b, item.name.lower()),
        )
        self._distill_models = models
        self._populate_distill_combo(
            self.teacher_combo, models, "请选择教师模型"
        )
        self._populate_distill_combo(
            self.student_combo, models, "请选择学生模型"
        )
        self._validate_distill_selection()
        self.scan_prune_models(models)
        self.scan_full_models(models)
        self.scan_embedding_models(models)
        self.scan_instruction_models(models)
        self.status_message.emit(
            f"实验室：模型扫描完成（{len(models)} 个）"
        )

    def _on_scan_failed(self, message: str) -> None:
        self.scan_progress.hide()
        self.scan_loading_label.hide()
        self.status_message.emit(f"实验室：模型扫描失败：{message}")

    def _on_scan_worker_finished(self) -> None:
        worker = self._scan_worker
        if worker is not None:
            worker.wait(1000)
            worker.deleteLater()
        self._scan_worker = None
        self.scan_progress.hide()
        self.scan_loading_label.hide()

    @staticmethod
    def _distill_info_from_path(
        path: Path, name: str | None = None
    ) -> DistillModelInfo:
        model_path = Path(path).expanduser()
        display = name or (
            model_path.stem if model_path.suffix else model_path.name
        )
        try:
            size = model_path.stat().st_size if model_path.is_file() else 0
        except OSError:
            size = 0
        return DistillModelInfo(
            name=display,
            path=model_path,
            params_b=model_parameter_billions(display or model_path.name),
            size_bytes=size,
        )

    @staticmethod
    def _populate_distill_combo(
        combo: QComboBox,
        models: list[DistillModelInfo],
        placeholder: str,
    ) -> None:
        current = str(combo.currentData() or "")
        combo.blockSignals(True)
        combo.clear()
        combo.addItem(placeholder, "")
        for model in models:
            combo.addItem(model.label, str(model.path))
        index = combo.findData(current) if current else -1
        combo.setCurrentIndex(index if index >= 0 else 0)
        combo.blockSignals(False)

    def _browse_distill_model(self, role: str) -> None:
        combo = (
            self.teacher_combo if role == "teacher" else self.student_combo
        )
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择教师模型" if role == "teacher" else "选择学生模型",
            "",
            "模型文件 (*.gguf *.safetensors *.bin *.pth *.pt *.ckpt);;"
            "所有文件 (*.*)",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if combo.findData(str(info.path)) < 0:
            combo.addItem(info.label, str(info.path))
        combo.setCurrentIndex(combo.findData(str(info.path)))
        self._validate_distill_selection()

    def _browse_distill_model_dir(self, role: str) -> None:
        combo = (
            self.teacher_combo if role == "teacher" else self.student_combo
        )
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择 HuggingFace 教师模型目录"
            if role == "teacher"
            else "选择 HuggingFace 学生模型目录",
            "",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if combo.findData(str(info.path)) < 0:
            combo.addItem(info.label, str(info.path))
        combo.setCurrentIndex(combo.findData(str(info.path)))
        self._validate_distill_selection()

    def _browse_distill_dataset(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self, "选择训练数据集目录", self.dataset_edit.text().strip()
        )
        if chosen:
            self.dataset_edit.setText(str(Path(chosen)))

    def _browse_distill_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择蒸馏输出目录",
            self.distill_output_edit.text().strip(),
        )
        if chosen:
            self.distill_output_edit.setText(str(Path(chosen)))

    def _selected_distill_info(self, combo: QComboBox) -> DistillModelInfo | None:
        value = str(combo.currentData() or "").strip()
        if not value:
            return None
        return self._distill_info_from_path(Path(value))

    def _on_distill_model_changed(self, *_args) -> None:
        self._validate_distill_selection()

    def _validate_distill_selection(self, *_args) -> bool:
        teacher = self._selected_distill_info(self.teacher_combo)
        student = self._selected_distill_info(self.student_combo)
        self._distill_teacher = teacher
        self._distill_student = student
        message = ""
        if teacher is not None and student is not None:
            _, message = validate_teacher_student(teacher, student)
        dataset = self.dataset_edit.text().strip()
        output = self.distill_output_edit.text().strip()
        if not message and dataset and not dataset_files(dataset):
            message = "⚠️ 数据集目录中未找到 .jsonl 或 .txt 文件。"
        if not message and (not dataset or not output):
            message = ""
        valid = bool(
            teacher is not None
            and student is not None
            and dataset
            and output
            and dataset_files(dataset)
            and not message
        )
        self.distill_error_label.setText(message)
        self.distill_error_label.setVisible(bool(message))
        self.distill_start_button.setEnabled(valid)
        return valid

    # ------------------------------------------------------------------
    # 剪枝：模型扫描 / 滑块 / 防呆
    # ------------------------------------------------------------------

    def scan_prune_models(
        self, models: list[DistillModelInfo] | None = None
    ) -> None:
        if self._prune_worker is not None and self._prune_worker.isRunning():
            return
        if models is None:
            self.scan_distill_models()
            return
        models = list(models)
        self._prune_models = models
        current = str(self.prune_model_combo.currentData() or "")
        self.prune_model_combo.blockSignals(True)
        self.prune_model_combo.clear()
        self.prune_model_combo.addItem("请选择待剪枝模型", "")
        for model in models:
            self.prune_model_combo.addItem(model.label, str(model.path))
        index = self.prune_model_combo.findData(current) if current else -1
        self.prune_model_combo.setCurrentIndex(index if index >= 0 else 0)
        self.prune_model_combo.blockSignals(False)
        self._on_prune_sparsity_changed(
            self.prune_sparsity_slider.value()
        )

    def _selected_prune_info(self) -> DistillModelInfo | None:
        value = str(self.prune_model_combo.currentData() or "").strip()
        if not value:
            return None
        return self._distill_info_from_path(Path(value))

    def _browse_prune_model(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择待剪枝模型",
            "",
            "模型文件 (*.gguf *.safetensors *.bin *.pth *.pt *.ckpt);;"
            "所有文件 (*.*)",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.prune_model_combo.findData(str(info.path)) < 0:
            self.prune_model_combo.addItem(
                info.label, str(info.path)
            )
        self.prune_model_combo.setCurrentIndex(
            self.prune_model_combo.findData(str(info.path))
        )
        self._on_prune_selection_changed()

    def _browse_prune_model_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择 HuggingFace 待剪枝模型目录",
            "",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.prune_model_combo.findData(str(info.path)) < 0:
            self.prune_model_combo.addItem(info.label, str(info.path))
        self.prune_model_combo.setCurrentIndex(
            self.prune_model_combo.findData(str(info.path))
        )
        self._on_prune_selection_changed()

    def _browse_prune_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择剪枝输出目录",
            self.prune_output_edit.text().strip(),
        )
        if chosen:
            self.prune_output_edit.setText(str(Path(chosen)))

    def _on_prune_selection_changed(self, *_args) -> None:
        model = self._selected_prune_info()
        self._prune_selected = model
        if model is not None and not self.prune_output_edit.text().strip():
            self.prune_output_edit.blockSignals(True)
            self.prune_output_edit.setText(
                str(model.path.parent / "pruned")
            )
            self.prune_output_edit.blockSignals(False)
        self._validate_prune_selection()

    def _on_prune_sparsity_changed(self, value: int) -> None:
        percent = int(value)
        self.prune_sparsity_label.setText(f"{percent}%")
        self.prune_warning_label.setVisible(
            percent > int(HIGH_SPARSITY_THRESHOLD * 100)
        )
        self._validate_prune_selection()

    def _validate_prune_selection(self) -> bool:
        valid = bool(
            self._selected_prune_info() is not None
            and self.prune_output_edit.text().strip()
        )
        self.prune_start_button.setEnabled(valid)
        return valid

    # ------------------------------------------------------------------
    # 全量微调：模型扫描 / 浏览 / 防呆 / 启动
    # ------------------------------------------------------------------

    def scan_full_models(
        self, models: list[DistillModelInfo] | None = None
    ) -> None:
        if self._full_worker is not None and self._full_worker.isRunning():
            return
        if models is None:
            self.scan_distill_models()
            return
        models = list(models)
        self._full_models = models
        current = str(self.full_model_combo.currentData() or "")
        self.full_model_combo.blockSignals(True)
        self.full_model_combo.clear()
        self.full_model_combo.addItem("请选择基础模型", "")
        for model in models:
            self.full_model_combo.addItem(model.label, str(model.path))
        index = self.full_model_combo.findData(current) if current else -1
        self.full_model_combo.setCurrentIndex(index if index >= 0 else 0)
        self.full_model_combo.blockSignals(False)
        self._on_full_selection_changed()

    def _selected_full_model(self) -> DistillModelInfo | None:
        value = str(self.full_model_combo.currentData() or "").strip()
        if not value:
            return None
        return self._distill_info_from_path(Path(value))

    def _browse_full_model(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择基础模型",
            "",
            "模型文件 (*.gguf *.safetensors *.bin *.pth *.pt *.ckpt);;"
            "所有文件 (*.*)",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.full_model_combo.findData(str(info.path)) < 0:
            self.full_model_combo.addItem(info.label, str(info.path))
        self.full_model_combo.setCurrentIndex(
            self.full_model_combo.findData(str(info.path))
        )
        self._on_full_selection_changed()

    def _browse_full_model_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择 HuggingFace 基础模型目录",
            "",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.full_model_combo.findData(str(info.path)) < 0:
            self.full_model_combo.addItem(info.label, str(info.path))
        self.full_model_combo.setCurrentIndex(
            self.full_model_combo.findData(str(info.path))
        )
        self._on_full_selection_changed()

    def _browse_full_dataset(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择训练数据集目录",
            self.full_dataset_edit.text().strip(),
        )
        if chosen:
            self.full_dataset_edit.setText(str(Path(chosen)))

    def _browse_full_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择全量微调输出目录",
            self.full_output_edit.text().strip(),
        )
        if chosen:
            self.full_output_edit.setText(str(Path(chosen)))

    def _on_full_selection_changed(self, *_args) -> None:
        model = self._selected_full_model()
        self._full_selected = model
        if model is not None and not self.full_output_edit.text().strip():
            self.full_output_edit.blockSignals(True)
            self.full_output_edit.setText(
                str(model.path.parent / "full-ft")
            )
            self.full_output_edit.blockSignals(False)
        self._validate_full_selection()

    def _validate_full_selection(self) -> bool:
        model = self._selected_full_model()
        dataset = self.full_dataset_edit.text().strip()
        output = self.full_output_edit.text().strip()
        message = ""
        if dataset:
            if not dataset_files(dataset):
                message = "⚠️ 数据集目录中未找到 .jsonl 或 .txt 文件。"
        valid = bool(model is not None and dataset and output and not message)
        self.full_error_label.setText(message)
        self.full_error_label.setVisible(bool(message))
        self.full_start_button.setEnabled(valid)
        return valid

    def start_full_finetune(self) -> None:
        if self._full_worker is not None and self._full_worker.isRunning():
            return
        if not self._validate_full_selection():
            return
        model = self._selected_full_model()
        if model is None:
            return
        dataset = self.full_dataset_edit.text().strip()
        output = self.full_output_edit.text().strip()
        learning_rate = float(
            self.full_lr_combo.currentData() or FULL_DEFAULT_LR
        )
        epochs = int(self.full_epochs_spin.value())
        runtime = self._runtime_manager.detect()
        selected_mode = self._select_worker_mode(
            feature_name=FEATURE_FULL_FINETUNE,
            feature_label="全量微调",
            runtime=runtime,
        )
        if selected_mode is None:
            return
        mode = (
            FULL_MODE_REAL
            if selected_mode == MODE_REAL
            else FULL_MODE_MOCK
        )
        if mode == FULL_MODE_REAL and not model.path.is_dir():
            self._show_lab_error(
                "无法执行真实全量微调",
                "真实全量微调需要 HuggingFace 模型目录（包含 config.json 与"
                "权重文件）。请使用“选择目录…”选择基础模型目录。",
            )
            return
        self._full_mode = mode
        self._full_started_at = time.monotonic()
        self.full_log_edit.clear()
        self.full_log_hint.setText(
            "REAL: 完整模型目录"
            if mode == FULL_MODE_REAL
            else "MOCK: 64 KB 占位 GGUF"
        )
        # 需求要求首行必须是“正在检测硬件能力...”，因此这一行不加时间戳。
        self.full_log_edit.setPlainText("正在检测硬件能力...")
        self._append_full_log(self._hardware_summary())
        if mode == FULL_MODE_MOCK:
            self._append_full_log(
                "[WARN] VRAM insufficient, entering MOCK mode."
            )
        else:
            self._append_full_log(
                "[WARN] High-tier GPU detected; attempting real full "
                "fine-tuning pipeline..."
            )
        self._append_full_log(
            f"[INFO] Base model: {model.label} | dataset={dataset} | "
            f"epochs={epochs} | lr={learning_rate:g}"
        )
        self.full_progress.setValue(0)
        self.full_percent.setText("0%")
        self.full_success_label.hide()
        self._set_full_running(True)
        self.status_message.emit(
            "实验室：全量微调已启动（真实执行）"
            if mode == FULL_MODE_REAL
            else "实验室：全量微调已启动（演示模拟）"
        )

        job = FullFineTuningJob(
            base_model_path=str(model.path),
            dataset_dir=dataset,
            output_dir=output,
            learning_rate=learning_rate,
            epochs=epochs,
            mode=mode,
            duration_seconds=self._full_duration_seconds,
            force_real=self._lab_force_real,
            emergency_brake=self._lab_emergency_brake,
            dlc_path=str(runtime.engine_dir or ""),
            python_executable=self._worker_python_executable,
            runtime_manager=self._runtime_manager,
        )
        worker = _FullFTWorker(job, self)
        worker.progress.connect(self._on_full_progress)
        worker.log.connect(self._append_full_log)
        worker.completed.connect(self._on_full_completed)
        worker.cancelled.connect(self._on_full_cancelled)
        worker.failed.connect(self._on_full_failed)
        worker.finished.connect(self._on_full_worker_finished)
        self._full_worker = worker
        worker.start()

    def _hardware_summary(self) -> str:
        hardware = self._capability.hardware
        if hardware is None:
            return (
                "[INFO] Hardware scan unavailable; using safe demo mode "
                f"({self._capability.tier_label})."
            )
        gpu = str(getattr(hardware, "gpu_name", "") or "未检测到独立显卡")
        vram = float(getattr(hardware, "vram_total_gb", 0.0) or 0.0)
        ram = float(getattr(hardware, "ram_total_gb", 0.0) or 0.0)
        return (
            f"[INFO] GPU: {gpu} | VRAM: {vram:.1f} GB | RAM: {ram:.1f} GB"
        )

    def cancel_full_finetune(self) -> None:
        worker = self._full_worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        self.full_stop_button.setEnabled(False)
        self._append_full_log("[WARN] Cancellation requested...")
        self.status_message.emit("实验室：正在中止全量微调…")

    def _on_full_progress(self, percent: int) -> None:
        self.full_progress.setValue(int(percent))
        self.full_percent.setText(f"{int(percent)}%")

    def _append_full_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.full_log_edit.appendPlainText(f"[{stamp}] {message}")
        bar = self.full_log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_full_completed(self, output_path: str) -> None:
        self._full_last_output = Path(output_path)
        elapsed = max(0.0, time.monotonic() - self._full_started_at)
        self.full_progress.setValue(100)
        self.full_percent.setText("100%")
        self.full_success_label.setProperty("state", "success")
        mode_text = (
            "真实" if self._full_mode == FULL_MODE_REAL else "模拟"
        )
        self.full_success_label.setText(
            f"✅ 全量微调完成！已保存至：{self._full_last_output}"
            f"（{mode_text}，{elapsed:.1f} 秒）"
        )
        self.full_success_label.show()
        # 引擎最后一行已经是成功提示，这里不再追加日志，保证它留在末尾。
        self.status_message.emit("实验室：全量微调完成")
        self._restyle_full_success()

    def _on_full_failed(self, message: str) -> None:
        self.full_success_label.setProperty("state", "error")
        self.full_success_label.setText(f"❌ 全量微调失败：{message}")
        self.full_success_label.show()
        self._append_full_log(f"[ERROR] {message}")
        self.status_message.emit("实验室：全量微调失败")
        self._restyle_full_success()

    def _on_full_cancelled(self) -> None:
        self._append_full_log("[WARN] Full fine-tuning cancelled by user.")
        self.status_message.emit("实验室：全量微调已中止")

    def _on_full_worker_finished(self) -> None:
        worker = self._full_worker
        if worker is not None:
            worker.deleteLater()
        self._full_worker = None
        self._set_full_running(False)

    def _set_full_running(self, running: bool) -> None:
        for widget in (
            self.full_model_combo,
            self.full_model_browse,
            self.full_model_dir_browse,
            self.full_refresh_button,
            self.full_dataset_edit,
            self.full_output_edit,
            self.full_lr_combo,
            self.full_epochs_spin,
        ):
            widget.setEnabled(not running)
        self.full_start_button.setEnabled(
            not running and self._validate_full_selection()
        )
        self.full_stop_button.setVisible(running)
        self.full_stop_button.setEnabled(running)
        self.full_start_button.setText(
            "⏳ 全量微调中…" if running else "🔥 开始全量微调"
        )

    def _restyle_full_success(self) -> None:
        style = self.full_success_label.style()
        style.unpolish(self.full_success_label)
        style.polish(self.full_success_label)

    # ------------------------------------------------------------------
    # 向量微调：模型扫描 / 浏览 / 防呆 / 启动
    # ------------------------------------------------------------------

    def scan_embedding_models(
        self, models: list[DistillModelInfo] | None = None
    ) -> None:
        if (
            self._embedding_worker is not None
            and self._embedding_worker.isRunning()
        ):
            return
        if models is None:
            self.scan_distill_models()
            return
        models = list(models)
        self._embedding_models = models
        current = str(self.embedding_model_combo.currentData() or "")
        self.embedding_model_combo.blockSignals(True)
        self.embedding_model_combo.clear()
        self.embedding_model_combo.addItem(
            "请选择基础 Embedding 模型", ""
        )
        for model in models:
            self.embedding_model_combo.addItem(
                model.label, str(model.path)
            )
        index = (
            self.embedding_model_combo.findData(current) if current else -1
        )
        self.embedding_model_combo.setCurrentIndex(
            index if index >= 0 else 0
        )
        self.embedding_model_combo.blockSignals(False)
        self._on_embedding_selection_changed()

    def _selected_embedding_model(self) -> DistillModelInfo | None:
        value = str(
            self.embedding_model_combo.currentData() or ""
        ).strip()
        if not value:
            return None
        return self._distill_info_from_path(Path(value))

    def _browse_embedding_model(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择基础 Embedding 模型",
            "",
            "模型文件 (*.gguf *.safetensors *.bin *.pth *.pt *.ckpt);;"
            "所有文件 (*.*)",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.embedding_model_combo.findData(str(info.path)) < 0:
            self.embedding_model_combo.addItem(
                info.label, str(info.path)
            )
        self.embedding_model_combo.setCurrentIndex(
            self.embedding_model_combo.findData(str(info.path))
        )
        self._on_embedding_selection_changed()

    def _browse_embedding_model_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择 SentenceTransformer / HuggingFace 模型目录",
            "",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.embedding_model_combo.findData(str(info.path)) < 0:
            self.embedding_model_combo.addItem(info.label, str(info.path))
        self.embedding_model_combo.setCurrentIndex(
            self.embedding_model_combo.findData(str(info.path))
        )
        self._on_embedding_selection_changed()

    def _browse_embedding_dataset(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择语料库文件夹",
            self.embedding_dataset_edit.text().strip(),
        )
        if chosen:
            self.embedding_dataset_edit.setText(str(Path(chosen)))

    def _browse_embedding_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择向量模型输出目录",
            self.embedding_output_edit.text().strip(),
        )
        if chosen:
            self.embedding_output_edit.setText(str(Path(chosen)))

    def _on_embedding_selection_changed(self, *_args) -> None:
        model = self._selected_embedding_model()
        self._embedding_selected = model
        if model is not None and not self.embedding_output_edit.text().strip():
            self.embedding_output_edit.blockSignals(True)
            self.embedding_output_edit.setText(
                str(model.path.parent / "embeddings")
            )
            self.embedding_output_edit.blockSignals(False)
        self._validate_embedding_selection()

    def _validate_embedding_selection(self) -> bool:
        model = self._selected_embedding_model()
        dataset = self.embedding_dataset_edit.text().strip()
        output = self.embedding_output_edit.text().strip()
        message = ""
        if dataset and not dataset_files(dataset):
            message = "⚠️ 语料库目录中未找到 .jsonl 或 .txt 文件。"
        valid = bool(
            model is not None and dataset and output and not message
        )
        self.embedding_error_label.setText(message)
        self.embedding_error_label.setVisible(bool(message))
        self.embedding_start_button.setEnabled(valid)
        return valid

    def start_embedding_finetune(self) -> None:
        if (
            self._embedding_worker is not None
            and self._embedding_worker.isRunning()
        ):
            return
        if not self._validate_embedding_selection():
            return
        model = self._selected_embedding_model()
        if model is None:
            return
        dataset = self.embedding_dataset_edit.text().strip()
        output = self.embedding_output_edit.text().strip()
        batch_size = int(
            self.embedding_batch_combo.currentData()
            or EMBEDDING_DEFAULT_BATCH_SIZE
        )
        epochs = int(self.embedding_epochs_spin.value())
        runtime = self._runtime_manager.detect()
        selected_mode = self._select_worker_mode(
            feature_name=FEATURE_VECTOR_FINETUNE,
            feature_label="向量微调",
            runtime=runtime,
        )
        if selected_mode is None:
            return
        mode = (
            EMBEDDING_MODE_REAL
            if selected_mode == MODE_REAL
            else EMBEDDING_MODE_MOCK
        )
        if mode == EMBEDDING_MODE_REAL and not model.path.is_dir():
            self._show_lab_error(
                "无法执行真实向量微调",
                "真实向量微调需要 SentenceTransformer / HuggingFace 模型目录"
                "（包含 config.json 与权重文件）。请使用“选择目录…”选择基础"
                "Embedding 模型目录。",
            )
            return
        self._embedding_mode = mode
        self._embedding_started_at = time.monotonic()
        self.embedding_log_edit.clear()
        self.embedding_progress.setValue(0)
        self.embedding_percent.setText("0%")
        self.embedding_success_label.hide()
        self._set_embedding_running(True)
        self.embedding_log_hint.setText(
            "REAL: Embedding 模型目录"
            if mode == EMBEDDING_MODE_REAL
            else "MOCK: 64 KB 占位 BIN"
        )
        mode_text = (
            "真实执行" if mode == EMBEDDING_MODE_REAL else "演示模拟"
        )
        self.embedding_log_edit.setPlainText(
            f"[INFO] Vector fine-tuning mode: {mode_text} | "
            f"batch_size={batch_size} | epochs={epochs}"
        )
        if mode == EMBEDDING_MODE_MOCK:
            self._append_embedding_log(
                "[WARN] Hardware below real vector fine-tuning threshold; "
                "using cosine-loss simulation."
            )
        self.status_message.emit(
            f"实验室：{mode_text}向量微调已启动"
        )

        job = EmbeddingFineTuningJob(
            base_embedding_model=str(model.path),
            dataset_dir=dataset,
            output_dir=output,
            batch_size=batch_size,
            epochs=epochs,
            mode=mode,
            duration_seconds=self._embedding_duration_seconds,
            force_real=self._lab_force_real,
            emergency_brake=self._lab_emergency_brake,
            dlc_path=str(runtime.engine_dir or ""),
            python_executable=self._worker_python_executable,
            runtime_manager=self._runtime_manager,
        )
        worker = _EmbeddingWorker(job, self)
        worker.progress.connect(self._on_embedding_progress)
        worker.log.connect(self._append_embedding_log)
        worker.completed.connect(self._on_embedding_completed)
        worker.cancelled.connect(self._on_embedding_cancelled)
        worker.failed.connect(self._on_embedding_failed)
        worker.finished.connect(self._on_embedding_worker_finished)
        self._embedding_worker = worker
        worker.start()

    def cancel_embedding_finetune(self) -> None:
        worker = self._embedding_worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        self.embedding_stop_button.setEnabled(False)
        self._append_embedding_log("[WARN] Cancellation requested...")
        self.status_message.emit("实验室：正在中止向量微调…")

    def _on_embedding_progress(self, percent: int) -> None:
        self.embedding_progress.setValue(int(percent))
        self.embedding_percent.setText(f"{int(percent)}%")

    def _append_embedding_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.embedding_log_edit.appendPlainText(f"[{stamp}] {message}")
        bar = self.embedding_log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_embedding_completed(self, output_path: str) -> None:
        self._embedding_last_output = Path(output_path)
        elapsed = max(0.0, time.monotonic() - self._embedding_started_at)
        self.embedding_progress.setValue(100)
        self.embedding_percent.setText("100%")
        self.embedding_success_label.setProperty("state", "success")
        mode_text = (
            "真实"
            if self._embedding_mode == EMBEDDING_MODE_REAL
            else "模拟"
        )
        self.embedding_success_label.setText(
            f"✅ 向量微调完成！已保存至：{self._embedding_last_output}"
            f"（{mode_text}，{elapsed:.1f} 秒）"
        )
        self.embedding_success_label.show()
        self.status_message.emit("实验室：向量微调完成")
        self._restyle_embedding_success()

    def _on_embedding_failed(self, message: str) -> None:
        self.embedding_success_label.setProperty("state", "error")
        self.embedding_success_label.setText(f"❌ 向量微调失败：{message}")
        self.embedding_success_label.show()
        self._append_embedding_log(f"[ERROR] {message}")
        self.status_message.emit("实验室：向量微调失败")
        self._restyle_embedding_success()

    def _on_embedding_cancelled(self) -> None:
        self._append_embedding_log(
            "[WARN] Embedding fine-tuning cancelled by user."
        )
        self.status_message.emit("实验室：向量微调已中止")

    def _on_embedding_worker_finished(self) -> None:
        worker = self._embedding_worker
        if worker is not None:
            worker.deleteLater()
        self._embedding_worker = None
        self._set_embedding_running(False)

    def _set_embedding_running(self, running: bool) -> None:
        for widget in (
            self.embedding_model_combo,
            self.embedding_model_browse,
            self.embedding_model_dir_browse,
            self.embedding_refresh_button,
            self.embedding_dataset_edit,
            self.embedding_output_edit,
            self.embedding_batch_combo,
            self.embedding_epochs_spin,
        ):
            widget.setEnabled(not running)
        self.embedding_start_button.setEnabled(
            not running and self._validate_embedding_selection()
        )
        self.embedding_stop_button.setVisible(running)
        self.embedding_stop_button.setEnabled(running)
        self.embedding_start_button.setText(
            "⏳ 向量微调中…" if running else "📐 开始向量微调"
        )

    def _restyle_embedding_success(self) -> None:
        style = self.embedding_success_label.style()
        style.unpolish(self.embedding_success_label)
        style.polish(self.embedding_success_label)

    # ------------------------------------------------------------------
    # 指令微调：模型扫描 / 浏览 / 防呆 / 启动
    # ------------------------------------------------------------------

    def scan_instruction_models(
        self, models: list[DistillModelInfo] | None = None
    ) -> None:
        if (
            self._instruction_worker is not None
            and self._instruction_worker.isRunning()
        ):
            return
        if models is None:
            self.scan_distill_models()
            return
        models = list(models)
        self._instruction_models = models
        current = str(self.instruction_model_combo.currentData() or "")
        self.instruction_model_combo.blockSignals(True)
        self.instruction_model_combo.clear()
        self.instruction_model_combo.addItem("请选择基础模型", "")
        for model in models:
            self.instruction_model_combo.addItem(
                model.label, str(model.path)
            )
        index = (
            self.instruction_model_combo.findData(current)
            if current
            else -1
        )
        self.instruction_model_combo.setCurrentIndex(
            index if index >= 0 else 0
        )
        self.instruction_model_combo.blockSignals(False)
        self._on_instruction_selection_changed()

    def _selected_instruction_model(self) -> DistillModelInfo | None:
        value = str(
            self.instruction_model_combo.currentData() or ""
        ).strip()
        if not value:
            return None
        return self._distill_info_from_path(Path(value))

    def _browse_instruction_model(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "选择基础模型",
            "",
            "模型文件 (*.gguf *.safetensors *.bin *.pth *.pt *.ckpt);;"
            "所有文件 (*.*)",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.instruction_model_combo.findData(str(info.path)) < 0:
            self.instruction_model_combo.addItem(
                info.label, str(info.path)
            )
        self.instruction_model_combo.setCurrentIndex(
            self.instruction_model_combo.findData(str(info.path))
        )
        self._on_instruction_selection_changed()

    def _browse_instruction_model_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择 HuggingFace 基础模型目录",
            "",
        )
        if not chosen:
            return
        info = self._distill_info_from_path(Path(chosen))
        if self.instruction_model_combo.findData(str(info.path)) < 0:
            self.instruction_model_combo.addItem(
                info.label, str(info.path)
            )
        self.instruction_model_combo.setCurrentIndex(
            self.instruction_model_combo.findData(str(info.path))
        )
        self._on_instruction_selection_changed()

    def _browse_instruction_dataset(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择指令数据集文件夹",
            self.instruction_dataset_edit.text().strip(),
        )
        if chosen:
            self.instruction_dataset_edit.setText(str(Path(chosen)))

    def _browse_instruction_output(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "选择指令微调输出目录",
            self.instruction_output_edit.text().strip(),
        )
        if chosen:
            self.instruction_output_edit.setText(str(Path(chosen)))

    def _on_instruction_selection_changed(self, *_args) -> None:
        model = self._selected_instruction_model()
        self._instruction_selected = model
        if (
            model is not None
            and not self.instruction_output_edit.text().strip()
        ):
            self.instruction_output_edit.blockSignals(True)
            self.instruction_output_edit.setText(
                str(model.path.parent / "instruction-ft")
            )
            self.instruction_output_edit.blockSignals(False)
        self._validate_instruction_selection()

    def _validate_instruction_selection(self) -> bool:
        model = self._selected_instruction_model()
        dataset = self.instruction_dataset_edit.text().strip()
        output = self.instruction_output_edit.text().strip()
        message = ""
        if dataset and not dataset_files(dataset):
            message = "⚠️ 指令数据集目录中未找到 .jsonl 或 .txt 文件。"
        valid = bool(
            model is not None and dataset and output and not message
        )
        self.instruction_error_label.setText(message)
        self.instruction_error_label.setVisible(bool(message))
        self.instruction_start_button.setEnabled(valid)
        return valid

    def start_instruction_finetune(self) -> None:
        if (
            self._instruction_worker is not None
            and self._instruction_worker.isRunning()
        ):
            return
        if not self._validate_instruction_selection():
            return
        model = self._selected_instruction_model()
        if model is None:
            return
        dataset = self.instruction_dataset_edit.text().strip()
        output = self.instruction_output_edit.text().strip()
        rank = int(
            self.instruction_rank_combo.currentData()
            or INSTRUCTION_DEFAULT_LORA_RANK
        )
        learning_rate = float(
            self.instruction_lr_combo.currentData()
            or INSTRUCTION_DEFAULT_LEARNING_RATE
        )
        epochs = int(self.instruction_epochs_spin.value())
        runtime = self._runtime_manager.detect()
        heavy_components_ready = bool(
            runtime.heavy_training
            and runtime.heavy_verified
            and runtime.engine_dir is not None
            and runtime.python_env is not None
            and runtime.trainer_worker is not None
        )
        if self._lab_force_real:
            selected_mode = self._start_real_or_mock(
                feature_name=FEATURE_LORA_FINETUNE,
                feature_label="指令微调",
                runtime=runtime,
                component="heavy",
            )
            if selected_mode is None:
                return
            mode = INSTRUCTION_MODE_REAL
        else:
            # 非强制模式：仅当硬件达标且重型 DLC 就绪时真实训练，
            # 否则保持原有 Mock 行为。
            mode = (
                INSTRUCTION_MODE_REAL
                if heavy_components_ready
                and self._capability.hardware_can_run(
                    FEATURE_LORA_FINETUNE
                )
                else INSTRUCTION_MODE_MOCK
            )
        if mode == INSTRUCTION_MODE_REAL and not model.path.is_dir():
            self._show_lab_error(
                "无法执行真实指令微调",
                "真实指令微调需要 HuggingFace 模型目录（包含 config.json "
                "与权重文件），不能直接使用单个权重文件。"
                "请点击“选择目录…”选择基础模型文件夹。",
            )
            return
        self._instruction_mode = mode
        self._instruction_started_at = time.monotonic()
        self.instruction_log_edit.clear()
        self.instruction_progress.setValue(0)
        self.instruction_percent.setText("0%")
        self.instruction_success_label.hide()
        self._set_instruction_running(True)
        mode_text = (
            "真实执行" if mode == INSTRUCTION_MODE_REAL else "演示模拟"
        )
        if mode == INSTRUCTION_MODE_REAL:
            self.instruction_log_hint.setText(
                "REAL: LoRA adapter · 逐行 loss"
            )
        else:
            self.instruction_log_hint.setText("MOCK: 64 KB 占位 GGUF")
            self.instruction_log_edit.setPlainText(
                f"[INFO] Instruction fine-tuning mode: {mode_text} | "
                f"lora_rank={rank} | lr={learning_rate:g} | epochs={epochs}"
            )
            self._append_instruction_log(
                "[WARN] Hardware or heavy DLC unavailable; "
                "using CPU-simulated adapter training."
            )
        self.status_message.emit(
            f"实验室：{mode_text}指令微调已启动"
        )

        job = InstructionFineTuningJob(
            base_model_path=str(model.path),
            dataset_dir=dataset,
            output_dir=output,
            lora_rank=rank,
            learning_rate=learning_rate,
            epochs=epochs,
            mode=mode,
            duration_seconds=self._instruction_duration_seconds,
            force_real=self._lab_force_real,
            emergency_brake=self._lab_emergency_brake,
            dlc_path=str(runtime.engine_dir or ""),
            python_executable=self._instruction_python_executable,
            runtime_manager=self._runtime_manager,
            load_in_4bit=bool(
                self.instruction_4bit_checkbox.isChecked()
            ),
        )
        worker = _InstructionWorker(job, self)
        worker.progress.connect(self._on_instruction_progress)
        worker.log.connect(self._append_instruction_log)
        worker.completed.connect(self._on_instruction_completed)
        worker.cancelled.connect(self._on_instruction_cancelled)
        worker.failed.connect(self._on_instruction_failed)
        worker.finished.connect(self._on_instruction_worker_finished)
        self._instruction_worker = worker
        worker.start()

    def cancel_instruction_finetune(self) -> None:
        worker = self._instruction_worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        self.instruction_stop_button.setEnabled(False)
        self._append_instruction_log("[WARN] Cancellation requested...")
        self.status_message.emit("实验室：正在中止指令微调…")

    def _on_instruction_progress(self, percent: int) -> None:
        self.instruction_progress.setValue(int(percent))
        self.instruction_percent.setText(f"{int(percent)}%")

    def _append_instruction_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.instruction_log_edit.appendPlainText(
            f"[{stamp}] {message}"
        )
        bar = self.instruction_log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_instruction_completed(self, output_path: str) -> None:
        self._instruction_last_output = Path(output_path)
        elapsed = max(
            0.0, time.monotonic() - self._instruction_started_at
        )
        self.instruction_progress.setValue(100)
        self.instruction_percent.setText("100%")
        self.instruction_success_label.setProperty("state", "success")
        mode_text = (
            "真实"
            if self._instruction_mode == INSTRUCTION_MODE_REAL
            else "模拟"
        )
        self.instruction_success_label.setText(
            f"✅ 指令微调完成！已保存至：{self._instruction_last_output}"
            f"（{mode_text}，{elapsed:.1f} 秒）"
        )
        self.instruction_success_label.show()
        self.status_message.emit("实验室：指令微调完成")
        self._restyle_instruction_success()

    def _on_instruction_failed(self, message: str) -> None:
        self.instruction_success_label.setProperty("state", "error")
        self.instruction_success_label.setText(
            f"❌ 指令微调失败：{message}"
        )
        self.instruction_success_label.show()
        self._append_instruction_log(f"[ERROR] {message}")
        self.status_message.emit("实验室：指令微调失败")
        self._restyle_instruction_success()

    def _on_instruction_cancelled(self) -> None:
        self._append_instruction_log(
            "[WARN] Instruction fine-tuning cancelled by user."
        )
        self.status_message.emit("实验室：指令微调已中止")

    def _on_instruction_worker_finished(self) -> None:
        worker = self._instruction_worker
        if worker is not None:
            worker.deleteLater()
        self._instruction_worker = None
        self._set_instruction_running(False)

    def _set_instruction_running(self, running: bool) -> None:
        for widget in (
            self.instruction_model_combo,
            self.instruction_model_browse,
            self.instruction_model_dir_browse,
            self.instruction_refresh_button,
            self.instruction_dataset_edit,
            self.instruction_output_edit,
            self.instruction_rank_combo,
            self.instruction_lr_combo,
            self.instruction_epochs_spin,
            self.instruction_4bit_checkbox,
        ):
            widget.setEnabled(not running)
        self.instruction_start_button.setEnabled(
            not running and self._validate_instruction_selection()
        )
        self.instruction_stop_button.setVisible(running)
        self.instruction_stop_button.setEnabled(running)
        self.instruction_start_button.setText(
            "⏳ 指令微调中…" if running else "📝 开始指令微调"
        )

    def _restyle_instruction_success(self) -> None:
        style = self.instruction_success_label.style()
        style.unpolish(self.instruction_success_label)
        style.polish(self.instruction_success_label)

    def _default_quantizer_input_dir(self) -> str:
        """从配置/模型库取一个合理的初始目录，不默认扫描整个磁盘。"""
        if self._config_manager is not None:
            try:
                config = self._config_manager.load()
                for value in (
                    config.quantizer_input_dir,
                    config.model_save_path,
                ):
                    if value and Path(value).expanduser().is_dir():
                        return str(Path(value).expanduser())
            except Exception:  # noqa: BLE001
                pass
        if self._library_manager is not None:
            try:
                root = Path(self._library_manager.library_root())
                if root.is_dir():
                    return str(root)
            except Exception:  # noqa: BLE001
                pass
        return ""

    def _remember_quantizer_input_dir(self, value: str) -> None:
        if self._config_manager is None:
            return
        try:
            path = Path(value).expanduser().resolve()
            if not path.is_dir() or path.parent == path:
                return
            config = self._config_manager.load()
            if config.quantizer_input_dir == str(path):
                return
            config.quantizer_input_dir = str(path)
            self._config_manager.save(config)
        except Exception:  # noqa: BLE001 - 记忆目录失败不影响本次扫描
            pass

    def choose_input_dir(self) -> None:
        start = (
            self.input_dir_edit.text().strip()
            or self._default_quantizer_input_dir()
        )
        chosen = QFileDialog.getExistingDirectory(
            self, "选择量化输入目录", start
        )
        if not chosen:
            return
        self.input_dir_edit.setText(str(Path(chosen)))
        self.scan_models()

    def scan_models(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self.scan_status_label.setText("量化进行中，请等待任务结束再扫描")
            return
        input_value = self.input_dir_edit.text().strip()
        if not input_value:
            self.scan_status_label.setText("请先选择输入目录")
            return
        try:
            input_dir = Path(input_value).expanduser().resolve()
        except OSError as exc:
            self.scan_status_label.setText(f"输入目录无法访问：{exc}")
            return
        if not input_dir.is_dir():
            self.scan_status_label.setText(
                f"输入目录不存在：{input_dir}"
            )
            return
        if input_dir.parent == input_dir:
            self.scan_status_label.setText(
                "输入目录不能是磁盘根目录。请选择具体的模型文件夹，"
                "例如 D:\\Models\\Qwen2.5-7B。"
            )
            return
        text = str(input_dir)
        if self.input_dir_edit.text().strip() != text:
            self.input_dir_edit.setText(text)
        self._remember_quantizer_input_dir(text)

        runtime = self._runtime_manager.detect()
        include_gguf = bool(
            runtime.ready and runtime.llama_quantize is not None
        )
        self.scan_status_label.setText(f"正在扫描：{input_dir}…")
        self.status_message.emit("实验室：正在扫描输入目录…")
        self._clear_models()
        try:
            models = self._engine.scan_models(
                input_dir, include_gguf=include_gguf
            )
        except Exception as exc:  # noqa: BLE001 - 扫描失败只影响实验室
            self.scan_status_label.setText(f"扫描失败：{exc}")
            self.status_message.emit("实验室：扫描失败")
            return
        self._models = models
        self._populate_models_combo(models, input_dir)
        source_text = (
            "有效 GGUF 与其它权重"
            if include_gguf
            else "有效权重（.safetensors / PyTorch / GGUF 需真实引擎）"
        )
        if not models:
            self.scan_status_label.setText(
                f"未发现{source_text}。已按文件头过滤非模型文件，"
                "请确认目录中确实是模型权重。"
            )
            self.status_message.emit("实验室：未发现有效模型")
            return
        self.scan_status_label.setText(
            f"扫描完成：发现 {len(models)} 个有效模型（{source_text}）。"
            "非模型文件已过滤；真实量化请选择 GGUF。"
        )
        self.status_message.emit(
            f"实验室：发现 {len(models)} 个有效模型"
        )

    def _populate_models_combo(
        self, models: list[QuantizableModel], root: Path
    ) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("请选择模型…", "")
        for model in models:
            try:
                displayed = str(model.path.relative_to(root))
            except ValueError:
                displayed = model.path.name
            label = (
                f"{displayed}  ·  {model.format_label}  ·  "
                f"{model.size_text}"
            )
            self.model_combo.addItem(label, str(model.path))
            index = self.model_combo.count() - 1
            self.model_combo.setItemData(
                index, str(model.path), Qt.ItemDataRole.ToolTipRole
            )
        self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)

    def _clear_models(self) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("请选择模型…", "")
        self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)
        self.model_detail_label.setText("选择一个模型文件夹后点击“扫描目录”。")
        self._models = []
        self._selected_model = None
        self.options_frame.hide()
        self.success_label.hide()

    def _on_model_selected(self, *_args: object) -> None:
        path_value = str(self.model_combo.currentData() or "")
        if not path_value:
            self._selected_model = None
            self.options_frame.hide()
            self.model_detail_label.setText(
                "选择一个模型文件夹后点击“扫描目录”。"
            )
            return
        model = next(
            (
                item
                for item in self._models
                if str(item.path) == path_value
            ),
            None,
        )
        if model is None:
            self._selected_model = None
            self.options_frame.hide()
            return
        self._selected_model = model
        self.options_frame.show()
        self.model_detail_label.setText(
            f"{model.format_label} · {model.size_text}\n{model.path}"
        )
        self.model_detail_label.setToolTip(str(model.path))
        default_output = model.path.parent / "quantized"
        self.output_edit.setText(str(default_output))
        self.success_label.hide()
        self.start_button.setEnabled(True)
        self.status_message.emit(
            f"实验室：已选择 {model.name}（{model.format_label}）"
        )

    # ------------------------------------------------------------------
    # 量化
    # ------------------------------------------------------------------

    def choose_output_dir(self) -> None:
        start = self.output_edit.text().strip()
        if not start and self._selected_model is not None:
            start = str(self._selected_model.path.parent / "quantized")
        chosen = QFileDialog.getExistingDirectory(
            self, "选择量化输出目录", start
        )
        if chosen:
            self.output_edit.setText(str(Path(chosen)))

    def start_quantization(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        model = self._selected_model
        if model is None:
            self.scan_status_label.setText("请先从下拉菜单中选择一个模型")
            return
        output_dir = self.output_edit.text().strip()
        if not output_dir:
            self.scan_status_label.setText("请先选择输出目录")
            return
        target_format = str(
            self.format_combo.currentData()
            or self.format_combo.currentText()
            or DEFAULT_FORMAT
        )
        if target_format not in QUANT_FORMATS:
            self.scan_status_label.setText("请选择合法的量化格式")
            return

        runtime = self._runtime_manager.detect()
        real_capable = bool(
            self._capability.can_run(FEATURE_REAL_QUANTIZE)
            and runtime.ready
        )
        if self._lab_force_real:
            if not self._require_real_component(runtime, "quantize"):
                return
            if not self._force_real_can_confirm(
                FEATURE_REAL_QUANTIZE, "模型量化器"
            ):
                self.status_message.emit("实验室：已取消强制真实量化")
                return
            mode = MODE_REAL
        else:
            mode = (
                MODE_REAL
                if real_capable and runtime.llama_quantize is not None
                else MODE_MOCK
            )
        self._active_mode = mode
        self._set_running(True)
        self.log_edit.clear()
        mode_text = "真实执行" if mode == MODE_REAL else "演示模拟"
        self._append_log(
            f"初始化 {target_format} {mode_text}量化：{model.name}"
        )
        self._append_log(
            f"硬件能力：{self._capability.tier_label} · "
            f"{self._capability.reason}"
        )
        if real_capable and runtime.llama_quantize is None:
            message = (
                "当前 DLC 缺少 llama-quantize.exe，无法执行真实量化。"
                "请导入包含量化引擎的 DLC；本次不会伪造成功。"
            )
            self._append_log(f"❌ {message}")
            self._on_failed(message)
            self._set_running(False)
            return
        if mode == MODE_REAL:
            executable = self._runtime_manager.llama_quantize_path()
            if executable is None:
                self._on_failed("真实引擎 DLC 缺少 llama-quantize.exe")
                self._set_running(False)
                return
            self._engine.set_llama_quantize_path(executable)
            self._append_log(f"真实引擎 DLC 工具链：{executable}")
        else:
            if (
                runtime.ready
                and runtime.llama_quantize is None
            ):
                self._append_log(
                    "当前 DLC 是训练引擎，不包含 llama-quantize.exe；"
                    "量化将使用安全模拟模式。"
                )
            elif self._capability.can_run(FEATURE_REAL_QUANTIZE):
                self._append_log(
                    "检测到硬件可运行真实量化，但真实引擎 DLC "
                    "未导入；请先点击顶部“📂 导入真实引擎 (DLC)”。"
                )
            self._append_log(
                "已使用安全模拟模式；Mock 输出带标记，不是真实 GGUF。"
            )
        self._append_log(f"输出目录：{output_dir}")
        self.progress_bar.setValue(0)
        self.percent_label.setText("0%")
        self.success_label.hide()
        self.scan_status_label.setText(
            "量化进行中（真实工具链）…"
            if mode == MODE_REAL
            else "量化进行中（演示模拟）…"
        )
        self.status_message.emit(f"实验室：{mode_text}量化已启动")
        self._started_at = time.monotonic()

        worker = _QuantizeWorker(
            self._engine,
            model,
            output_dir,
            target_format,
            mode,
            dlc_path=str(runtime.engine_dir or ""),
            parent=self,
        )
        worker.progress.connect(self._on_progress)
        worker.log.connect(self._append_log)
        worker.completed.connect(self._on_completed)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()

    def cancel_quantization(self) -> None:
        worker = self._worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        self.stop_button.setEnabled(False)
        self.scan_status_label.setText("正在中止量化…")
        self._append_log("收到中止请求，正在清理量化任务…")

    def _on_progress(self, percent: int) -> None:
        self.progress_bar.setValue(int(percent))
        self.percent_label.setText(f"{int(percent)}%")

    def _append_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.log_edit.appendPlainText(f"[{stamp}] {message}")
        bar = self.log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_completed(self, output_path: str) -> None:
        self._last_output = Path(output_path)
        elapsed = max(0.0, time.monotonic() - self._started_at)
        self.progress_bar.setValue(100)
        self.percent_label.setText("100%")
        self.success_label.setProperty("state", "success")
        mode_text = "真实" if self._active_mode == MODE_REAL else "模拟"
        self.success_label.setText(
            f"✅ 量化成功！已保存至：{self._last_output}"
            f"（{mode_text}，{elapsed:.1f} 秒）"
        )
        self.success_label.show()
        self._append_log(f"任务完成，{mode_text}耗时 {elapsed:.1f} 秒")
        self.scan_status_label.setText(f"量化成功（{mode_text}模式）")
        self.status_message.emit(
            f"实验室：量化成功，已保存至 {self._last_output}"
        )
        self.quantization_finished.emit(str(self._last_output))
        self._restyle_success()

    def _on_failed(self, message: str) -> None:
        self.success_label.setProperty("state", "error")
        self.success_label.setText(f"❌ 量化失败：{message}")
        self.success_label.show()
        self._append_log(f"❌ 失败：{message}")
        self.scan_status_label.setText("量化失败，请检查输出目录与模型文件")
        self.status_message.emit("实验室：量化失败")
        self._restyle_success()

    def _on_cancelled(self) -> None:
        self.scan_status_label.setText("已中止量化，未生成输出文件")
        self._append_log("⚠️ 任务已中止")
        self.status_message.emit("实验室：量化已中止")

    def _on_worker_finished(self) -> None:
        worker = self._worker
        if worker is not None:
            worker.deleteLater()
        self._worker = None
        self._set_running(False)

    def _set_running(self, running: bool) -> None:
        self.scan_button.setEnabled(not running)
        self.input_dir_edit.setEnabled(not running)
        self.choose_input_button.setEnabled(not running)
        self.model_combo.setEnabled(not running)
        self.options_frame.setEnabled(not running)
        self.start_button.setEnabled(
            not running and self._selected_model is not None
        )
        self.back_button.setEnabled(True)
        self.stop_button.setVisible(running)
        self.stop_button.setEnabled(running)
        if running:
            self.start_button.setText(
                "⏳ 真实量化中…"
                if self._active_mode == MODE_REAL
                else "⏳ 模拟量化中…"
            )
        else:
            self.start_button.setText("🚀 开始量化")

    def _restyle_success(self) -> None:
        style = self.success_label.style()
        style.unpolish(self.success_label)
        style.polish(self.success_label)

    def start_distillation(self) -> None:
        if self._distill_worker is not None and self._distill_worker.isRunning():
            return
        if not self._validate_distill_selection():
            return
        teacher = self._selected_distill_info(self.teacher_combo)
        student = self._selected_distill_info(self.student_combo)
        if teacher is None or student is None:
            return
        dataset = self.dataset_edit.text().strip()
        output = self.distill_output_edit.text().strip()
        strategy = str(
            self.strategy_combo.currentData() or STRATEGY_STANDARD
        )
        runtime = self._runtime_manager.detect()
        selected_mode = self._select_worker_mode(
            feature_name=FEATURE_DISTILL,
            feature_label="模型蒸馏",
            runtime=runtime,
        )
        if selected_mode is None:
            return
        mode = (
            DISTILL_MODE_REAL
            if selected_mode == MODE_REAL
            else DISTILL_MODE_MOCK
        )
        if mode == DISTILL_MODE_REAL and (
            not teacher.path.is_dir() or not student.path.is_dir()
        ):
            self._show_lab_error(
                "无法执行真实模型蒸馏",
                "真实蒸馏需要教师模型和学生模型都是 HuggingFace 模型目录"
                "（包含 config.json 与权重文件）。请使用“选择目录…”分别选择"
                "教师/学生模型目录。",
            )
            return
        self._distill_mode = mode
        self._distill_started_at = time.monotonic()
        self.distill_log_edit.clear()
        self.distill_progress.setValue(0)
        self.distill_percent.setText("0%")
        self.distill_success_label.hide()
        self._set_distill_running(True)
        self.distill_log_hint.setText(
            "REAL: 学生模型目录"
            if mode == DISTILL_MODE_REAL
            else "MOCK: 48 KB 占位 GGUF"
        )
        mode_text = "真实执行" if mode == DISTILL_MODE_REAL else "演示模拟"
        self._append_distill_log(
            f"[INFO] Distillation mode: {mode_text} | "
            f"strategy={STRATEGY_LABELS.get(strategy, strategy)}"
        )
        if mode == DISTILL_MODE_MOCK:
            self._append_distill_log(
                "[WARN] Hardware capability below real distillation threshold; "
                "using CPU-simulated pipeline."
            )
        self.status_message.emit(f"实验室：{mode_text}蒸馏已启动")

        job = DistillationJob(
            teacher_model_path=str(teacher.path),
            student_model_path=str(student.path),
            dataset_dir=dataset,
            output_dir=output,
            strategy=strategy,
            mode=mode,
            duration_seconds=self._distill_duration_seconds,
            force_real=self._lab_force_real,
            emergency_brake=self._lab_emergency_brake,
            dlc_path=str(runtime.engine_dir or ""),
            python_executable=self._worker_python_executable,
            runtime_manager=self._runtime_manager,
        )
        worker = _DistillWorker(job, self)
        worker.progress.connect(self._on_distill_progress)
        worker.log.connect(self._append_distill_log)
        worker.completed.connect(self._on_distill_completed)
        worker.cancelled.connect(self._on_distill_cancelled)
        worker.failed.connect(self._on_distill_failed)
        worker.finished.connect(self._on_distill_worker_finished)
        self._distill_worker = worker
        worker.start()

    def cancel_distillation(self) -> None:
        worker = self._distill_worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        self.distill_stop_button.setEnabled(False)
        self._append_distill_log("[WARN] Cancellation requested...")
        self.status_message.emit("实验室：正在中止蒸馏…")

    def _on_distill_progress(self, percent: int) -> None:
        self.distill_progress.setValue(int(percent))
        self.distill_percent.setText(f"{int(percent)}%")

    def _append_distill_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.distill_log_edit.appendPlainText(f"[{stamp}] {message}")
        bar = self.distill_log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_distill_completed(self, output_path: str) -> None:
        self._distill_last_output = Path(output_path)
        elapsed = max(0.0, time.monotonic() - self._distill_started_at)
        self.distill_progress.setValue(100)
        self.distill_percent.setText("100%")
        self.distill_success_label.setProperty("state", "success")
        mode_text = (
            "真实" if self._distill_mode == DISTILL_MODE_REAL else "模拟"
        )
        self.distill_success_label.setText(
            f"✅ 蒸馏成功！已保存至：{self._distill_last_output}"
            f"（{mode_text}，{elapsed:.1f} 秒）"
        )
        self.distill_success_label.show()
        self._append_distill_log(
            f"[INFO] Task finished in {elapsed:.1f}s | "
            f"output={self._distill_last_output.name}"
        )
        self.status_message.emit("实验室：模型蒸馏成功")
        self._restyle_distill_success()

    def _on_distill_failed(self, message: str) -> None:
        self.distill_success_label.setProperty("state", "error")
        self.distill_success_label.setText(f"❌ 蒸馏失败：{message}")
        self.distill_success_label.show()
        self._append_distill_log(f"[ERROR] {message}")
        self.status_message.emit("实验室：模型蒸馏失败")
        self._restyle_distill_success()

    def _on_distill_cancelled(self) -> None:
        self._append_distill_log("[WARN] Distillation cancelled by user.")
        self.status_message.emit("实验室：模型蒸馏已中止")

    def _on_distill_worker_finished(self) -> None:
        worker = self._distill_worker
        if worker is not None:
            worker.deleteLater()
        self._distill_worker = None
        self._set_distill_running(False)

    def _set_distill_running(self, running: bool) -> None:
        for widget in (
            self.teacher_combo,
            self.student_combo,
            self.teacher_browse,
            self.student_browse,
            self.teacher_dir_browse,
            self.student_dir_browse,
            self.dataset_edit,
            self.distill_output_edit,
            self.strategy_combo,
            self.distill_refresh,
        ):
            widget.setEnabled(not running)
        self.distill_start_button.setEnabled(not running)
        self.distill_stop_button.setVisible(running)
        self.distill_stop_button.setEnabled(running)
        self.distill_start_button.setText(
            "⏳ 蒸馏中…" if running else "⚗️ 开始蒸馏"
        )

    def _restyle_distill_success(self) -> None:
        style = self.distill_success_label.style()
        style.unpolish(self.distill_success_label)
        style.polish(self.distill_success_label)

    def start_pruning(self) -> None:
        if self._prune_worker is not None and self._prune_worker.isRunning():
            return
        model = self._selected_prune_info()
        if model is None:
            return
        output = self.prune_output_edit.text().strip()
        if not output:
            return
        sparsity = self.prune_sparsity_slider.value() / 100.0
        method = str(
            self.prune_method_combo.currentData() or "l1_norm"
        )
        runtime = self._runtime_manager.detect()
        selected_mode = self._select_worker_mode(
            feature_name=FEATURE_PRUNE,
            feature_label="模型剪枝",
            runtime=runtime,
        )
        if selected_mode is None:
            return
        mode = (
            PRUNE_MODE_REAL
            if selected_mode == MODE_REAL
            else PRUNE_MODE_MOCK
        )
        if mode == PRUNE_MODE_REAL and not model.path.is_dir():
            self._show_lab_error(
                "无法执行真实模型剪枝",
                "真实剪枝需要 HuggingFace 模型目录（包含 config.json 与"
                "权重文件）。请使用“选择目录…”选择待剪枝模型目录。",
            )
            return
        self._prune_mode = mode
        self._prune_started_at = time.monotonic()
        self.prune_log_edit.clear()
        self.prune_progress.setValue(0)
        self.prune_percent.setText("0%")
        self.prune_success_label.hide()
        self._set_prune_running(True)
        self.prune_log_hint.setText(
            "REAL: 剪枝后模型目录"
            if mode == PRUNE_MODE_REAL
            else "MOCK: 48 KB 占位 GGUF"
        )
        mode_text = "真实执行" if mode == PRUNE_MODE_REAL else "演示模拟"
        self._append_prune_log(
            f"[INFO] Pruning mode: {mode_text} | "
            f"method={PRUNE_METHOD_LABELS.get(method, method)} | "
            f"sparsity={self.prune_sparsity_slider.value()}%"
        )
        if mode == PRUNE_MODE_MOCK:
            self._append_prune_log(
                "[WARN] Hardware capability below real pruning threshold; "
                "using CPU-simulated pipeline."
            )
        self.status_message.emit(f"实验室：{mode_text}剪枝已启动")

        job = PruningJob(
            input_model_path=str(model.path),
            output_dir=output,
            pruning_method=method,
            target_sparsity=sparsity,
            mode=mode,
            duration_seconds=self._prune_duration_seconds,
            force_real=self._lab_force_real,
            emergency_brake=self._lab_emergency_brake,
            dlc_path=str(runtime.engine_dir or ""),
            python_executable=self._worker_python_executable,
            runtime_manager=self._runtime_manager,
        )
        worker = _PruneWorker(job, self)
        worker.progress.connect(self._on_prune_progress)
        worker.log.connect(self._append_prune_log)
        worker.completed.connect(self._on_prune_completed)
        worker.cancelled.connect(self._on_prune_cancelled)
        worker.failed.connect(self._on_prune_failed)
        worker.finished.connect(self._on_prune_worker_finished)
        self._prune_worker = worker
        worker.start()

    def cancel_pruning(self) -> None:
        worker = self._prune_worker
        if worker is None or not worker.isRunning():
            return
        worker.cancel()
        self.prune_stop_button.setEnabled(False)
        self._append_prune_log("[WARN] Cancellation requested...")
        self.status_message.emit("实验室：正在中止剪枝…")

    def _on_prune_progress(self, percent: int) -> None:
        self.prune_progress.setValue(int(percent))
        self.prune_percent.setText(f"{int(percent)}%")

    def _append_prune_log(self, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.prune_log_edit.appendPlainText(f"[{stamp}] {message}")
        bar = self.prune_log_edit.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_prune_completed(self, output_path: str) -> None:
        self._prune_last_output = Path(output_path)
        elapsed = max(0.0, time.monotonic() - self._prune_started_at)
        self.prune_progress.setValue(100)
        self.prune_percent.setText("100%")
        self.prune_success_label.setProperty("state", "success")
        mode_text = (
            "真实" if self._prune_mode == PRUNE_MODE_REAL else "模拟"
        )
        self.prune_success_label.setText(
            f"✅ 剪枝成功！已保存至：{self._prune_last_output}"
            f"（{mode_text}，{elapsed:.1f} 秒）"
        )
        self.prune_success_label.show()
        self._append_prune_log(
            f"[INFO] Task finished in {elapsed:.1f}s | "
            f"output={self._prune_last_output.name}"
        )
        self.status_message.emit("实验室：模型剪枝成功")
        self._restyle_prune_success()

    def _on_prune_failed(self, message: str) -> None:
        self.prune_success_label.setProperty("state", "error")
        self.prune_success_label.setText(f"❌ 剪枝失败：{message}")
        self.prune_success_label.show()
        self._append_prune_log(f"[ERROR] {message}")
        self.status_message.emit("实验室：模型剪枝失败")
        self._restyle_prune_success()

    def _on_prune_cancelled(self) -> None:
        self._append_prune_log("[WARN] Pruning cancelled by user.")
        self.status_message.emit("实验室：模型剪枝已中止")

    def _on_prune_worker_finished(self) -> None:
        worker = self._prune_worker
        if worker is not None:
            worker.deleteLater()
        self._prune_worker = None
        self._set_prune_running(False)

    def _set_prune_running(self, running: bool) -> None:
        for widget in (
            self.prune_model_combo,
            self.prune_browse_button,
            self.prune_browse_dir_button,
            self.prune_method_combo,
            self.prune_sparsity_slider,
            self.prune_output_edit,
            self.prune_output_browse,
            self.prune_refresh_button,
        ):
            widget.setEnabled(not running)
        self.prune_start_button.setEnabled(
            not running and self._selected_prune_info() is not None
        )
        self.prune_stop_button.setVisible(running)
        self.prune_stop_button.setEnabled(running)
        self.prune_start_button.setText(
            "⏳ 剪枝中…" if running else "✂️ 开始剪枝"
        )

    def _restyle_prune_success(self) -> None:
        style = self.prune_success_label.style()
        style.unpolish(self.prune_success_label)
        style.polish(self.prune_success_label)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt 事件名
        self.shutdown(2000)
        super().closeEvent(event)

    def shutdown(self, timeout_ms: int = 5000) -> bool:
        """关闭窗口时中止所有实验室后台任务，避免线程残留。"""
        workers = (
            self._worker,
            self._distill_worker,
            self._prune_worker,
            self._full_worker,
            self._embedding_worker,
            self._instruction_worker,
        )
        for worker in workers:
            if worker is not None and worker.isRunning():
                worker.cancel()
                if not worker.wait(timeout_ms):
                    return False
        scan_worker = self._scan_worker
        if scan_worker is not None and scan_worker.isRunning():
            scan_worker.requestInterruption()
            if not scan_worker.wait(timeout_ms):
                return False
        return True

    # ------------------------------------------------------------------
    # 测试/外部访问
    # ------------------------------------------------------------------

    @property
    def selected_model(self) -> QuantizableModel | None:
        return self._selected_model

    @property
    def last_output(self) -> Path | None:
        return self._last_output

    @property
    def models(self) -> tuple[QuantizableModel, ...]:
        return tuple(self._models)

    @property
    def distill_teacher(self) -> DistillModelInfo | None:
        return self._distill_teacher

    @property
    def distill_student(self) -> DistillModelInfo | None:
        return self._distill_student

    @property
    def distill_last_output(self) -> Path | None:
        return self._distill_last_output

    @property
    def prune_selected(self) -> DistillModelInfo | None:
        return self._prune_selected

    @property
    def prune_last_output(self) -> Path | None:
        return self._prune_last_output

    @property
    def full_selected(self) -> DistillModelInfo | None:
        return self._full_selected

    @property
    def full_last_output(self) -> Path | None:
        return self._full_last_output

    @property
    def embedding_selected(self) -> DistillModelInfo | None:
        return self._embedding_selected

    @property
    def embedding_last_output(self) -> Path | None:
        return self._embedding_last_output

    @property
    def instruction_selected(self) -> DistillModelInfo | None:
        return self._instruction_selected

    @property
    def instruction_last_output(self) -> Path | None:
        return self._instruction_last_output

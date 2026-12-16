r"""四个实验室训练任务的重型 DLC 子进程调用公共层。

蒸馏、剪枝、全量微调、向量微调 Job 各自负责参数校验和 Mock 行为；
本模块负责真实模式下的公共流程：

1. 解析重型 DLC，校验 ``python_env\python.exe`` 与 ``heavy_worker.py``；
2. 通过 :class:`HeavyTrainingRunner` 用 ``subprocess.Popen`` 流式读取日志；
3. 合并输出目录快照，校验任务产物存在、非空且为本次新写入；
4. 把任务错误转换为各 Job 约定的中文异常。
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any, Callable

from .heavy_runner import (
    HeavyTrainingCancelled,
    HeavyTrainingConfig,
    HeavyTrainingEmergencyBrake,
    HeavyTrainingError,
    HeavyTrainingRunner,
)
from .runtime_manager import (
    PYTHON_ENV_DIR,
    TRAINER_WORKER_NAME,
    RuntimeManager,
)

OutputCallback = Callable[[int, str], None]
OutputValidator = Callable[[Path], list[Path]]


def _find_worker(root: Path) -> Path | None:
    for candidate in (
        root / TRAINER_WORKER_NAME,
        root / "heavy_worker.py",
        root / PYTHON_ENV_DIR / TRAINER_WORKER_NAME,
        root / PYTHON_ENV_DIR / "heavy_worker.py",
    ):
        if candidate.is_file():
            return candidate
    return None


def _resolve_dlc_root(
    dlc_path: str | None,
    runtime_manager: Any | None,
    *,
    error_cls: type[Exception],
    label: str,
) -> Path:
    if str(dlc_path or "").strip():
        root = Path(str(dlc_path)).expanduser()
        if not root.is_dir():
            raise error_cls(f"重型训练 DLC 目录不存在：{root}")
        return root
    runtime = runtime_manager or RuntimeManager()
    try:
        status = runtime.detect()
    except Exception as exc:  # noqa: BLE001
        raise error_cls(f"检测重型训练 DLC 失败：{exc}") from exc
    if status.engine_dir is not None and status.heavy_training:
        return Path(status.engine_dir)
    if status.installed:
        raise error_cls(
            f"真实{label}需要重型训练 DLC，但当前安装的 DLC 不包含 "
            "python_env / heavy_worker.py。请导入包含重型训练引擎的 DLC。"
        )
    raise error_cls(
        f"未找到重型训练 DLC。请先导入包含 python_env\\python.exe 与 "
        f"heavy_worker.py 的重型训练 DLC，再执行真实{label}。"
    )


def _check_worker_environment(
    dlc_root: Path,
    python_executable: str | None,
    *,
    error_cls: type[Exception],
    label: str,
) -> Path:
    override = str(python_executable or "").strip()
    if override:
        python_path = Path(override).expanduser()
        if not python_path.is_file():
            raise error_cls(f"指定的 DLC Python 不存在：{python_path}")
    else:
        python_path = dlc_root / PYTHON_ENV_DIR / "python.exe"
        if not python_path.is_file():
            raise error_cls(
                f"真实{label}缺少重型训练 Python 环境"
                "（python_env\\python.exe），请导入包含 python_env 的完整"
                "重型训练 DLC 后再试。"
            )
    if _find_worker(dlc_root) is None:
        raise error_cls(
            f"真实{label}缺少训练脚本 heavy_worker.py，请导入包含该文件的"
            "重型训练 DLC 后再试。"
        )
    return python_path


def _snapshot_files(root: Path) -> dict[str, tuple[int, int]]:
    snapshot: dict[str, tuple[int, int]] = {}
    if not root.is_dir():
        return snapshot
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        snapshot[path.relative_to(root).as_posix()] = (
            int(stat.st_mtime_ns),
            int(stat.st_size),
        )
    return snapshot


def _emit(
    callback: OutputCallback | None, percent: int, message: str
) -> None:
    if callback is not None:
        callback(max(0, min(100, int(percent))), message)


def _progress_from_line(
    line: str, current: int
) -> int:
    step_match = re.search(r"step=(\d+)/(\d+)", line)
    epoch_match = re.search(r"epoch=(\d+)/(\d+)", line)
    if step_match:
        step = int(step_match.group(1))
        total = max(1, int(step_match.group(2)))
        if epoch_match:
            epoch = int(epoch_match.group(1))
            epochs = max(1, int(epoch_match.group(2)))
            done = (epoch - 1) * total + step
            overall = epochs * total
            return min(95, max(current, 5 + int(done * 90 / overall)))
        return min(95, max(current, 5 + int(step * 90 / total)))
    return current


def execute_heavy_task(
    config: HeavyTrainingConfig,
    *,
    dlc_path: str | None,
    python_executable: str | None,
    runtime_manager: Any | None,
    on_progress: OutputCallback | None,
    cancel_event: threading.Event | None,
    label: str,
    start_message: str,
    info_message: str,
    validate_output: OutputValidator,
    error_cls: type[Exception],
    cancel_cls: type[Exception],
    output_dir: Path,
    emergency_brake: bool = True,
    stall_timeout_seconds: float | None = None,
) -> Path:
    """运行一个真实重型任务并校验输出；不负责 Mock。"""
    dlc_root = _resolve_dlc_root(
        dlc_path,
        runtime_manager,
        error_cls=error_cls,
        label=label,
    )
    python_path = _check_worker_environment(
        dlc_root,
        python_executable,
        error_cls=error_cls,
        label=label,
    )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise error_cls(f"无法创建输出目录：{output_dir}（{exc}）") from exc
    before = _snapshot_files(output_dir)
    _emit(on_progress, 2, start_message)
    _emit(on_progress, 3, info_message)

    last_error = ""
    percent = 5

    def handle_line(line: str) -> None:
        nonlocal last_error, percent
        stripped = line.strip()
        if not stripped:
            return
        if (
            "[heavy][ERROR]" in stripped
            or "out of memory" in stripped.lower()
        ):
            last_error = stripped
        percent = _progress_from_line(stripped, percent)
        _emit(on_progress, percent, stripped)

    runner = HeavyTrainingRunner(
        runtime_manager,
        python_executable=python_path,
        emergency_brake=emergency_brake,
        stall_timeout_seconds=stall_timeout_seconds,
    )
    try:
        runner.run(
            dlc_root,
            config,
            on_output=handle_line,
            cancel_event=cancel_event,
        )
    except HeavyTrainingCancelled as exc:
        raise cancel_cls(f"{label}已中止") from exc
    except HeavyTrainingEmergencyBrake as exc:
        raise error_cls(str(exc)) from exc
    except HeavyTrainingError as exc:
        detail = last_error or str(exc)
        if last_error and str(exc) not in last_error:
            detail = f"{last_error}（{exc}）"
        raise error_cls(f"真实{label}失败：{detail}") from exc

    required = list(validate_output(output_dir))
    if not required:
        raise error_cls(f"真实{label}结束，但输出校验器未返回任何产物路径")
    after = _snapshot_files(output_dir)
    changed = False
    for path in required:
        try:
            stat = path.stat()
        except OSError as exc:
            raise error_cls(
                f"真实{label}结束，但缺少输出文件：{path}（{exc}）"
            ) from exc
        if stat.st_size <= 0:
            raise error_cls(
                f"真实{label}结束，但输出文件为空：{path}"
            )
        relative = path.relative_to(output_dir).as_posix()
        if before.get(relative) != (
            int(stat.st_mtime_ns),
            int(stat.st_size),
        ):
            changed = True
    if before and not changed:
        raise error_cls(
            f"真实{label}进程已结束，但输出目录中的产物没有被更新，"
            "可能是上一次任务留下的旧文件。请检查训练日志。"
        )
    _emit(on_progress, 100, f"[INFO] 真实{label}产物已保存：{output_dir}")
    return output_dir


def validate_embedding_output(
    output_dir: Path,
    *,
    label: str,
    error_cls: type[Exception],
) -> list[Path]:
    modules = output_dir / "modules.json"
    config = output_dir / "config_sentence_transformers.json"
    if not modules.is_file():
        raise error_cls(
            f"真实{label}结束，但输出目录缺少 SentenceTransformer 的 "
            f"modules.json：{output_dir}"
        )
    weights: list[Path] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        lower = path.name.lower()
        if path.suffix.lower() == ".safetensors":
            weights.append(path)
        elif lower == "pytorch_model.bin" or lower.startswith(
            "pytorch_model-"
        ):
            weights.append(path)
    if not weights:
        raise error_cls(
            f"真实{label}结束，但输出目录缺少 Embedding 模型权重"
            f"（*.safetensors / pytorch_model*.bin）：{output_dir}"
        )
    required = [modules, *weights]
    if config.is_file():
        required.append(config)
    return required


def validate_causal_model_output(
    output_dir: Path,
    *,
    label: str,
    error_cls: type[Exception],
) -> list[Path]:
    config = output_dir / "config.json"
    weights: list[Path] = []
    for path in sorted(output_dir.glob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".safetensors":
            weights.append(path)
        elif path.name == "pytorch_model.bin" or (
            path.name.startswith("pytorch_model-") and path.suffix == ".bin"
        ):
            weights.append(path)
    if not config.is_file():
        raise error_cls(
            f"真实{label}结束，但输出目录缺少 config.json：{output_dir}"
        )
    if not weights:
        raise error_cls(
            f"真实{label}结束，但输出目录缺少模型权重文件"
            f"（*.safetensors / *.bin）：{output_dir}"
        )
    return [config, *weights]

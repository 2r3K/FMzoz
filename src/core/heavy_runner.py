r"""主进程侧的重型训练调度器。

FMzoz 主进程不直接 import torch，而是用 ``subprocess.Popen`` 调用 DLC
自带 Python 环境里的 ``trainer_worker.py`` / ``heavy_worker.py``，逐行抓取
stdout/stderr 并交给实验室终端。

输出读取放在独立线程，主线程只负责等待和响应取消事件；即使子进程暂时
没有输出，点击“中止”也能及时终止训练进程。
"""

from __future__ import annotations

import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .runtime_manager import (
    PYTHON_ENV_DIR,
    TRAINER_WORKER_NAME,
    HeavyEnvStatus,
    RuntimeManager,
)
from .stall_watchdog import (
    DEFAULT_STALL_TIMEOUT_SECONDS,
    EMERGENCY_BRAKE_DISABLED_MESSAGE,
    StallWatchdog,
    emergency_brake_interrupted_message,
)

__all__ = [
    "HeavyTrainingCancelled",
    "HeavyTrainingConfig",
    "HeavyTrainingEmergencyBrake",
    "HeavyTrainingError",
    "HeavyTrainingRunner",
]

OutputCallback = Callable[[str], None]


class HeavyTrainingError(RuntimeError):
    """重型训练启动或执行失败。"""


class HeavyTrainingCancelled(RuntimeError):
    """用户中止了重型训练。"""


class HeavyTrainingEmergencyBrake(HeavyTrainingError):
    """子进程长时间无输出，被实验室紧急制动中断。"""


@dataclass(frozen=True)
class HeavyTrainingConfig:
    task: str = "instruction"
    model_path: str = ""
    dataset_dir: str = ""
    output_dir: str = ""
    lora_rank: int = 16
    epochs: int = 3
    learning_rate: float = 1e-4
    batch_size: int = 1
    max_length: int = 2048
    load_in_4bit: bool = False
    teacher_model_path: str = ""
    student_model_path: str = ""
    strategy: str = "standard_kd"
    temperature: float = 2.0
    alpha: float = 0.5
    pruning_method: str = "l1_unstructured"
    target_sparsity: float = 0.5
    precision: str = "auto"
    base_embedding_model: str = ""


class HeavyTrainingRunner:
    """在 DLC 的独立 Python 环境中运行训练 worker。"""

    def __init__(
        self,
        runtime_manager: RuntimeManager | None = None,
        *,
        python_executable: str | os.PathLike[str] | None = None,
        emergency_brake: bool = True,
        stall_timeout_seconds: float | None = None,
    ) -> None:
        self._runtime = runtime_manager or RuntimeManager()
        self._python_override = (
            Path(python_executable).expanduser()
            if python_executable is not None
            else None
        )
        self._emergency_brake = bool(emergency_brake)
        self._stall_timeout_seconds = max(
            0.001,
            float(
                DEFAULT_STALL_TIMEOUT_SECONDS
                if stall_timeout_seconds is None
                else stall_timeout_seconds
            ),
        )

    @property
    def runtime(self) -> RuntimeManager:
        return self._runtime

    @property
    def emergency_brake_enabled(self) -> bool:
        return self._emergency_brake

    @property
    def stall_timeout_seconds(self) -> float:
        return self._stall_timeout_seconds

    def verify_environment(self, dlc_path: str | os.PathLike[str]) -> HeavyEnvStatus:
        return self._runtime.check_heavy_env(dlc_path)

    def _worker_path(
        self, root: Path, override: str | os.PathLike[str] | None
    ) -> Path | None:
        if override is not None and str(override).strip():
            path = Path(override).expanduser()
            return path if path.is_file() else None
        for candidate in (
            root / TRAINER_WORKER_NAME,
            root / "heavy_worker.py",
            root / PYTHON_ENV_DIR / TRAINER_WORKER_NAME,
            root / PYTHON_ENV_DIR / "heavy_worker.py",
        ):
            if candidate.is_file():
                return candidate
        return None

    def build_command(
        self,
        dlc_path: str | os.PathLike[str],
        config: HeavyTrainingConfig,
        *,
        worker_script: str | os.PathLike[str] | None = None,
    ) -> list[str]:
        root = Path(dlc_path).expanduser()
        python = self._python_override or (
            root / PYTHON_ENV_DIR / "python.exe"
        )
        worker = self._worker_path(root, worker_script)
        if not python.is_file():
            raise HeavyTrainingError(f"缺少 DLC Python：{python}")
        if worker is None:
            raise HeavyTrainingError(
                "缺少训练工作单元：trainer_worker.py / heavy_worker.py"
            )
        task = str(config.task or "instruction").lower()
        command = [
            str(python),
            str(worker),
            "--task",
            task,
            "--output_dir",
            str(config.output_dir),
        ]

        def _require_model(value: str, label: str) -> None:
            path = Path(value).expanduser()
            if not path.exists():
                raise HeavyTrainingError(f"{label}路径不存在：{value}")
            if not path.is_dir():
                raise HeavyTrainingError(
                    f"{label}必须是 HuggingFace 模型目录：{value}"
                )

        def _require_dataset(value: str) -> None:
            if not Path(value).expanduser().is_dir():
                raise HeavyTrainingError(f"数据集目录不存在：{value}")

        if task in ("instruction", "lora"):
            _require_model(config.model_path, "模型")
            _require_dataset(config.dataset_dir)
            command.extend(
                [
                    "--model_path",
                    str(config.model_path),
                    "--dataset_dir",
                    str(config.dataset_dir),
                    "--lora_rank",
                    str(config.lora_rank),
                    "--epochs",
                    str(config.epochs),
                    "--learning_rate",
                    str(config.learning_rate),
                    "--batch_size",
                    str(config.batch_size),
                    "--max_length",
                    str(config.max_length),
                ]
            )
            if config.load_in_4bit:
                command.append("--load_in_4bit")
        elif task == "distill":
            _require_model(config.teacher_model_path, "教师模型")
            _require_model(config.student_model_path, "学生模型")
            _require_dataset(config.dataset_dir)
            command.extend(
                [
                    "--teacher_model_path",
                    str(config.teacher_model_path),
                    "--student_model_path",
                    str(config.student_model_path),
                    "--dataset_dir",
                    str(config.dataset_dir),
                    "--strategy",
                    str(config.strategy),
                    "--temperature",
                    str(config.temperature),
                    "--alpha",
                    str(config.alpha),
                    "--epochs",
                    str(config.epochs),
                    "--learning_rate",
                    str(config.learning_rate),
                    "--batch_size",
                    str(config.batch_size),
                    "--max_length",
                    str(config.max_length),
                ]
            )
        elif task == "prune":
            _require_model(config.model_path, "待剪枝模型")
            command.extend(
                [
                    "--model_path",
                    str(config.model_path),
                    "--pruning_method",
                    str(config.pruning_method),
                    "--target_sparsity",
                    str(config.target_sparsity),
                    "--precision",
                    str(config.precision),
                ]
            )
        elif task == "full_finetune":
            _require_model(config.model_path, "基础模型")
            _require_dataset(config.dataset_dir)
            command.extend(
                [
                    "--model_path",
                    str(config.model_path),
                    "--dataset_dir",
                    str(config.dataset_dir),
                    "--epochs",
                    str(config.epochs),
                    "--learning_rate",
                    str(config.learning_rate),
                    "--batch_size",
                    str(config.batch_size),
                    "--max_length",
                    str(config.max_length),
                    "--precision",
                    str(config.precision),
                ]
            )
        elif task == "embedding":
            _require_model(
                config.base_embedding_model, "基础 Embedding 模型"
            )
            _require_dataset(config.dataset_dir)
            command.extend(
                [
                    "--base_embedding_model",
                    str(config.base_embedding_model),
                    "--dataset_dir",
                    str(config.dataset_dir),
                    "--batch_size",
                    str(config.batch_size),
                    "--epochs",
                    str(config.epochs),
                    "--learning_rate",
                    str(config.learning_rate),
                ]
            )
        else:
            raise HeavyTrainingError(f"未知重型训练任务：{config.task}")
        return command

    @staticmethod
    def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
        """中止子进程；Windows 上同时结束其派生进程树。"""
        if process.poll() is not None:
            return
        if os.name == "nt":
            try:
                creationflags = int(
                    getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
                subprocess.run(
                    [
                        "taskkill",
                        "/PID",
                        str(process.pid),
                        "/T",
                        "/F",
                    ],
                    capture_output=True,
                    timeout=5,
                    creationflags=creationflags,
                    check=False,
                )
            except Exception:  # noqa: BLE001 - 回退到 terminate
                pass
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    @classmethod
    def _terminate_process_gracefully(
        cls,
        process: subprocess.Popen[str],
        grace_seconds: float = 5.0,
    ) -> None:
        """紧急制动：先 terminate，等待数秒，仍存活再杀进程树。"""
        if process.poll() is not None:
            return
        try:
            process.terminate()
        except OSError:
            pass
        try:
            process.wait(timeout=grace_seconds)
            return
        except subprocess.TimeoutExpired:
            pass
        cls._terminate_process_tree(process)

    def run(
        self,
        dlc_path: str | os.PathLike[str],
        config: HeavyTrainingConfig,
        *,
        on_output: OutputCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
        if cancel_event is not None and cancel_event.is_set():
            raise HeavyTrainingCancelled("重型训练已中止")
        command = self.build_command(dlc_path, config)
        creationflags = (
            int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if os.name == "nt"
            else 0
        )
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=creationflags,
                env=env,
            )
        except OSError as exc:
            raise HeavyTrainingError(
                f"无法启动 DLC 训练进程：{exc}"
            ) from exc

        reader_errors: list[BaseException] = []
        output_lock = threading.Lock()

        def emit_output(line: str) -> None:
            if on_output is None:
                return
            with output_lock:
                on_output(line)

        watchdog: StallWatchdog | None = None
        if self._emergency_brake:
            watchdog = StallWatchdog(
                process,
                timeout_seconds=self._stall_timeout_seconds,
                on_warning=emit_output,
                terminate=self._terminate_process_gracefully,
            )

        def pump_output() -> None:
            try:
                assert process.stdout is not None
                for raw in iter(process.stdout.readline, ""):
                    if watchdog is not None:
                        watchdog.touch()
                    line = raw.rstrip("\r\n")
                    if line:
                        emit_output(line)
            except BaseException as exc:  # noqa: BLE001 - 读取线程异常回传主线程
                reader_errors.append(exc)
            finally:
                if process.stdout is not None:
                    try:
                        process.stdout.close()
                    except OSError:
                        pass

        reader = threading.Thread(
            target=pump_output,
            name=f"fmzoz-heavy-output-{process.pid}",
            daemon=True,
        )
        reader.start()
        if watchdog is not None:
            watchdog.start()
        else:
            emit_output(EMERGENCY_BRAKE_DISABLED_MESSAGE)

        cancelled = False
        stalled = False
        returncode: int | None = None
        try:
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    self._terminate_process_tree(process)
                    break
                if watchdog is not None and watchdog.triggered:
                    stalled = True
                    break
                try:
                    process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    continue
            if (
                watchdog is not None
                and watchdog.triggered
                and not cancelled
            ):
                stalled = True
            if stalled:
                if watchdog is not None:
                    watchdog.stop()
                self._terminate_process_gracefully(process)
            if cancelled:
                self._terminate_process_tree(process)
            returncode = process.poll()
            reader.join(timeout=5)
            if reader.is_alive():
                # 通常不会发生；防御性处理，避免主线程永久等待。
                self._terminate_process_tree(process)
                reader.join(timeout=2)
        finally:
            if watchdog is not None:
                watchdog.stop()
            if process.poll() is None:
                self._terminate_process_tree(process)
            if process.stdout is not None:
                try:
                    process.stdout.close()
                except OSError:
                    pass
            if reader.is_alive():
                reader.join(timeout=2)

        if (
            watchdog is not None
            and watchdog.triggered
            and not cancelled
        ):
            stalled = True
        if stalled:
            raise HeavyTrainingEmergencyBrake(
                emergency_brake_interrupted_message(
                    self._stall_timeout_seconds
                )
            )
        if reader_errors:
            raise HeavyTrainingError(
                f"读取训练进程输出失败：{reader_errors[0]}"
            )
        if cancelled or (cancel_event is not None and cancel_event.is_set()):
            raise HeavyTrainingCancelled("重型训练已中止")
        if returncode is None:
            returncode = process.poll()
        if returncode != 0:
            raise HeavyTrainingError(
                f"训练工作单元退出码：{returncode}"
            )
        return int(returncode)

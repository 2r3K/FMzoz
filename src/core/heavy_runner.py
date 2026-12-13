r"""主进程侧的重型训练调度器。

FMzoz 主进程不直接 import torch，而是用 ``subprocess.Popen`` 调用 DLC
自带 Python 环境里的 ``trainer_worker.py``，逐行抓取 stdout/stderr 并
交给实验室终端。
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

__all__ = [
    "HeavyTrainingCancelled",
    "HeavyTrainingConfig",
    "HeavyTrainingError",
    "HeavyTrainingRunner",
]

OutputCallback = Callable[[str], None]


class HeavyTrainingError(RuntimeError):
    """重型训练启动或执行失败。"""


class HeavyTrainingCancelled(RuntimeError):
    """用户中止了重型训练。"""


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


class HeavyTrainingRunner:
    """在 DLC 的独立 Python 环境中运行 trainer_worker.py。"""

    def __init__(
        self,
        runtime_manager: RuntimeManager | None = None,
        *,
        python_executable: str | os.PathLike[str] | None = None,
    ) -> None:
        self._runtime = runtime_manager or RuntimeManager()
        self._python_override = (
            Path(python_executable).expanduser()
            if python_executable is not None
            else None
        )

    @property
    def runtime(self) -> RuntimeManager:
        return self._runtime

    def verify_environment(self, dlc_path: str | os.PathLike[str]) -> HeavyEnvStatus:
        return self._runtime.check_heavy_env(dlc_path)

    def build_command(
        self,
        dlc_path: str | os.PathLike[str],
        config: HeavyTrainingConfig,
    ) -> list[str]:
        root = Path(dlc_path).expanduser()
        python = self._python_override or (
            root / PYTHON_ENV_DIR / "python.exe"
        )
        worker = None
        for candidate in (
            root / TRAINER_WORKER_NAME,
            root / "heavy_worker.py",
            root / PYTHON_ENV_DIR / TRAINER_WORKER_NAME,
            root / PYTHON_ENV_DIR / "heavy_worker.py",
        ):
            if candidate.is_file():
                worker = candidate
                break
        if not python.is_file():
            raise HeavyTrainingError(f"缺少 DLC Python：{python}")
        if worker is None:
            raise HeavyTrainingError(
                "缺少训练工作单元：trainer_worker.py / heavy_worker.py"
            )
        if not Path(config.model_path).expanduser().exists():
            raise HeavyTrainingError(
                f"模型路径不存在：{config.model_path}"
            )
        if not Path(config.dataset_dir).expanduser().is_dir():
            raise HeavyTrainingError(
                f"数据集目录不存在：{config.dataset_dir}"
            )
        return [
            str(python),
            str(worker),
            "--task",
            str(config.task),
            "--model_path",
            str(config.model_path),
            "--dataset_dir",
            str(config.dataset_dir),
            "--output_dir",
            str(config.output_dir),
            "--lora_rank",
            str(config.lora_rank),
            "--epochs",
            str(config.epochs),
            "--learning_rate",
            str(config.learning_rate),
            "--batch_size",
            str(config.batch_size),
        ]

    def run(
        self,
        dlc_path: str | os.PathLike[str],
        config: HeavyTrainingConfig,
        *,
        on_output: OutputCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> int:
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

        try:
            assert process.stdout is not None
            for raw in iter(process.stdout.readline, ""):
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise HeavyTrainingCancelled("重型训练已中止")
                line = raw.rstrip("\r\n")
                if line and on_output is not None:
                    on_output(line)
            returncode = process.wait()
        finally:
            if process.stdout is not None:
                process.stdout.close()
        if returncode != 0:
            raise HeavyTrainingError(
                f"训练工作单元退出码：{returncode}"
            )
        return int(returncode)

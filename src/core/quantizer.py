r"""实验室量化引擎（Mock 演示 + 真实 llama-quantize 调用）。

Mock 模式：
1. 扫描模型目录中的 safetensors / pth / pt / bin / ckpt 文件；
2. 用 ``threading.Event`` 按 10 秒时间轴模拟量化进度；
3. 输出一段带 GGUF 魔数的 64 KB 假数据，便于验证 UI、目录写入与文件命名。

真实模式：
1. 从 DLC 目录解析 ``llama-quantize.exe``；
2. 以 ``llama-quantize.exe input.gguf output.gguf Q4_K_M`` 调用；
3. 通过 ``subprocess.Popen`` 实时读取 stdout/stderr；
4. 支持取消，校验返回码、输出文件大小与 GGUF 文件头；
5. 工具链缺失时明确报错，不伪造成功。

该模块不依赖 PySide6；UI 层用 QThread 调用 :meth:`QuantizerEngine.start_quantization`，
把进度/日志回调转成 Qt 信号。
"""

from __future__ import annotations

import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

from .model_files import (
    is_auxiliary_gguf,
    is_scan_root_allowed,
    is_supported_weight_file,
)
from .stall_watchdog import (
    DEFAULT_STALL_TIMEOUT_SECONDS,
    EMERGENCY_BRAKE_DISABLED_MESSAGE,
    StallWatchdog,
    emergency_brake_interrupted_message,
)

__all__ = [
    "DEFAULT_FORMAT",
    "DEFAULT_DURATION_SECONDS",
    "MODE_AUTO",
    "MODE_MOCK",
    "MODE_REAL",
    "MIN_REAL_OUTPUT_BYTES",
    "QUANT_FORMATS",
    "SIMULATION_NOTICE",
    "SUPPORTED_EXTENSIONS",
    "QuantizableModel",
    "QuantizationCancelled",
    "QuantizationEmergencyBrake",
    "QuantizerEngine",
    "QuantizerError",
    "QuantizerToolchainError",
]

SUPPORTED_EXTENSIONS = (".safetensors", ".pth", ".pt", ".bin", ".ckpt")
QUANT_FORMATS = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
DEFAULT_FORMAT = "Q4_K_M"
DEFAULT_DURATION_SECONDS = 10.0
SIMULATED_FILE_BYTES = 64 * 1024
MIN_REAL_OUTPUT_BYTES = 1024
MAX_SCAN_MODELS = 300

MODE_MOCK = "mock"
MODE_REAL = "real"
MODE_AUTO = "auto"

SIMULATION_NOTICE = (
    "量化当前使用 Mock 演示。真实 GGUF 量化需要导入提供 "
    "llama-quantize.exe 的 DLC；Mock 输出不会伪装成真实量化结果。"
)

_ILLEGAL_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_GENERIC_DIRS = {
    ".cache",
    "models",
    "downloads",
    "quantized",
    "quantized_output",
    "output",
}
_SIMULATED_MAGIC = b"GGUF"
_SIMULATED_PAYLOAD = (
    b"FMZOZ-LAB-SIMULATED-QUANTIZATION\x00"
    b"NOT-A-REAL-GGUF-MODEL\x00"
)


class QuantizerError(RuntimeError):
    """量化参数错误或输出写入失败。"""


class QuantizationCancelled(RuntimeError):
    """用户中止了模拟量化任务。"""


class QuantizationEmergencyBrake(QuantizerError):
    """量化子进程长时间无输出，被紧急制动中断。"""


class QuantizerToolchainError(QuantizerError):
    """真实量化所需的 llama.cpp 工具链或 GGUF 输入不可用。"""


@dataclass(frozen=True)
class QuantizableModel:
    """扫描到的、可交给模拟量化器的非 GGUF 模型文件。"""

    name: str
    path: Path
    size_bytes: int
    file_format: str
    modified_at: datetime

    @property
    def size_text(self) -> str:
        size = self.size_bytes
        if size >= 1024 ** 3:
            return f"{size / (1024 ** 3):.2f} GB"
        if size >= 1024 ** 2:
            return f"{size / (1024 ** 2):.1f} MB"
        return f"{size / 1024:.1f} KB"

    @property
    def format_label(self) -> str:
        return self.file_format.lstrip(".").upper()

    @property
    def display_name(self) -> str:
        return f"{self.name}  ·  {self.format_label}"


class QuantizerEngine:
    """扫描非 GGUF 模型并模拟量化过程。"""

    def __init__(
        self,
        *,
        duration_seconds: float = DEFAULT_DURATION_SECONDS,
        simulated_file_bytes: int = SIMULATED_FILE_BYTES,
        min_real_output_bytes: int = MIN_REAL_OUTPUT_BYTES,
        llama_quantize_path: str | os.PathLike[str] | None = None,
        subprocess_runner: Callable[..., Any] | None = None,
        emergency_brake: bool = True,
        stall_timeout_seconds: float | None = None,
    ) -> None:
        self._duration_seconds = max(0.0, float(duration_seconds))
        self._simulated_file_bytes = max(1024, int(simulated_file_bytes))
        self._min_real_output_bytes = max(
            4, int(min_real_output_bytes)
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
        self._llama_quantize_path = (
            Path(llama_quantize_path).expanduser()
            if llama_quantize_path is not None
            else None
        )
        self._runner = subprocess_runner or subprocess.run
        self._custom_runner = subprocess_runner is not None

    @property
    def duration_seconds(self) -> float:
        return self._duration_seconds

    @property
    def simulated_file_bytes(self) -> int:
        return self._simulated_file_bytes

    @property
    def emergency_brake_enabled(self) -> bool:
        return self._emergency_brake

    @property
    def stall_timeout_seconds(self) -> float:
        return self._stall_timeout_seconds

    def set_emergency_brake(self, enabled: bool) -> None:
        """设置页保存后调用，使后续量化任务立即使用新的制动开关。"""
        self._emergency_brake = bool(enabled)

    @property
    def real_toolchain_available(self) -> bool:
        return self.resolve_llama_quantize() is not None

    def set_llama_quantize_path(
        self, path: str | os.PathLike[str] | None
    ) -> None:
        """由真实引擎 DLC 导入完成后注入真实量化工具路径。"""
        self._llama_quantize_path = (
            Path(path).expanduser() if path is not None else None
        )

    # ------------------------------------------------------------------
    # 扫描
    # ------------------------------------------------------------------

    def scan_models(
        self,
        roots: Iterable[str | os.PathLike[str]] | str | os.PathLike[str],
        *,
        include_gguf: bool = False,
    ) -> list[QuantizableModel]:
        """扫描所有模型目录中的权重文件。

        参数可以是单个目录，也可以是目录列表。默认只扫描非 GGUF 权重；
        真实量化需要 F16 GGUF，因此真实引擎 DLC 就绪时 UI 会传
        ``include_gguf=True``。目录不存在、无权限或单个文件无法
        ``stat`` 时跳过，不阻断其它目录。结果按修改时间倒序。
        """
        if isinstance(roots, (str, os.PathLike)):
            roots = [roots]
        suffixes = set(SUPPORTED_EXTENSIONS)
        if include_gguf:
            suffixes.add(".gguf")

        unique: dict[str, QuantizableModel] = {}
        for root in roots:
            root_path = Path(root).expanduser()
            try:
                if not root_path.is_dir():
                    continue
                root_path = root_path.resolve()
            except OSError:
                continue
            if not is_scan_root_allowed(root_path):
                continue

            for dirpath, dirnames, filenames in os.walk(root_path):
                dirnames[:] = [
                    name
                    for name in dirnames
                    if name != ".cache"
                    and name != "__pycache__"
                    and not name.startswith(".")
                ]
                current = Path(dirpath)
                for filename in filenames:
                    suffix = Path(filename).suffix.lower()
                    if suffix not in suffixes:
                        continue
                    if suffix == ".gguf" and is_auxiliary_gguf(filename):
                        continue
                    path = current / filename
                    try:
                        if not path.is_file():
                            continue
                        stat = path.stat()
                        resolved = path.resolve()
                    except OSError:
                        continue
                    if stat.st_size <= 0:
                        continue
                    if not is_supported_weight_file(
                        path, suffix, int(stat.st_size)
                    ):
                        continue
                    key = os.path.normcase(str(resolved))
                    if key in unique:
                        continue
                    try:
                        modified = datetime.fromtimestamp(stat.st_mtime)
                    except (OverflowError, OSError, ValueError):
                        modified = datetime.fromtimestamp(0)
                    unique[key] = QuantizableModel(
                        name=self._display_name(resolved, root_path),
                        path=resolved,
                        size_bytes=int(stat.st_size),
                        file_format=suffix,
                        modified_at=modified,
                    )
                    if len(unique) >= MAX_SCAN_MODELS:
                        return self._sorted(unique.values())

        return self._sorted(unique.values())

    @staticmethod
    def _sorted(models: Iterable[QuantizableModel]) -> list[QuantizableModel]:
        return sorted(
            models,
            key=lambda model: (
                -model.modified_at.timestamp(),
                model.name.lower(),
                str(model.path).lower(),
            ),
        )

    @classmethod
    def _display_name(cls, path: Path, root: Path) -> str:
        folder = path.parent
        if folder != root:
            use_folder = (
                folder.name.lower() not in _GENERIC_DIRS
                and not folder.name.startswith(".")
            )
            raw = folder.name if use_folder else path.stem
        elif root.name.lower() not in _GENERIC_DIRS:
            # 用户把单个模型文件夹直接作为根目录时，用文件夹名作为模型名。
            raw = root.name
        else:
            raw = path.stem
        return raw or "未命名模型"

    # ------------------------------------------------------------------
    # 模拟量化
    # ------------------------------------------------------------------

    def start_quantization(
        self,
        input_model: QuantizableModel | str | os.PathLike[str],
        output_dir: str | os.PathLike[str],
        target_format: str,
        *,
        mode: str = MODE_MOCK,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        dlc_path: str | os.PathLike[str] | None = None,
    ) -> Path:
        """执行量化入口，支持 Mock 与 Real 两种模式。

        - ``MODE_MOCK``：10 秒模拟进度，并写出 64 KB 占位 GGUF；
        - ``MODE_REAL``：调用 :meth:`real_quantize` 的外部 llama-quantize 框架；
        - ``MODE_AUTO``：工具链可用时走真实模式，否则回退 Mock（仅内部/测试用）。

        ``on_progress(percent, message)`` 会收到 0~100 的整数进度；
        ``message`` 非空时代表一条应追加到滚动日志的文案。
        任务可被 ``cancel_event`` 立即中止，此时抛
        :class:`QuantizationCancelled` 且不写出输出文件。
        """
        input_path = self._coerce_input(input_model)
        if not input_path.is_file():
            raise QuantizerError(f"模型文件不存在：{input_path}")
        if (
            input_path.suffix.lower() not in SUPPORTED_EXTENSIONS
            and input_path.suffix.lower() != ".gguf"
        ):
            raise QuantizerError(
                f"不支持的文件格式：{input_path.suffix or '无后缀'}"
            )

        fmt = str(target_format or "").strip().upper()
        if fmt not in QUANT_FORMATS:
            raise QuantizerError(f"不支持的量化格式：{target_format}")

        output_path_dir = Path(output_dir).expanduser()
        if output_path_dir.exists() and not output_path_dir.is_dir():
            raise QuantizerError(f"输出路径不是文件夹：{output_path_dir}")
        try:
            output_path_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise QuantizerError(
                f"无法创建输出目录：{output_path_dir}（{exc}）"
            ) from exc

        raw_name = (
            input_model.name
            if isinstance(input_model, QuantizableModel)
            else input_path.name.rsplit(".", 1)[0]
        )
        display_name = self._safe_name(raw_name)
        output_path = output_path_dir / f"{display_name}-{fmt}.gguf"

        selected_mode = str(mode or MODE_MOCK).strip().lower()
        if selected_mode == MODE_AUTO:
            selected_mode = (
                MODE_REAL if self.real_toolchain_available else MODE_MOCK
            )
        if selected_mode == MODE_REAL:
            return self.real_quantize(
                input_path,
                output_path,
                fmt,
                on_progress=on_progress,
                cancel_event=cancel_event,
                dlc_path=dlc_path,
            )
        if selected_mode != MODE_MOCK:
            raise QuantizerError(f"未知量化模式：{mode}")

        return self._mock_quantize(
            input_path,
            output_path,
            fmt,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    def _mock_quantize(
        self,
        input_path: Path,
        output_path: Path,
        fmt: str,
        *,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        self._emit(
            on_progress,
            0,
            "🧪 实验室 Mock 量化管线已启动（不调用真实 llama-quantize）",
        )
        self._emit(on_progress, 0, SIMULATION_NOTICE)
        self._emit(
            on_progress,
            0,
            f"输入：{input_path}  ·  目标格式：{fmt}",
        )

        schedule = self._log_schedule(fmt)
        total_steps = 50
        interval = self._duration_seconds / total_steps
        next_log = 0
        for step in range(1, total_steps + 1):
            self._check_cancel(cancel_event)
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
                        raise QuantizationCancelled("量化已中止")
                else:
                    threading.Event().wait(interval)

        self._check_cancel(cancel_event)
        self._write_simulated_file(output_path, fmt, input_path)
        self._emit(
            on_progress,
            100,
            f"量化成功：{output_path.name}（模拟文件 {self._simulated_file_bytes // 1024} KB）",
        )
        return output_path

    # ------------------------------------------------------------------
    # 真实量化（预留外部 llama-quantize 调用；不伪装成功）
    # ------------------------------------------------------------------

    def resolve_llama_quantize(
        self, dlc_path: str | os.PathLike[str] | None = None
    ) -> Path | None:
        """查找 llama-quantize 可执行文件。

        查找顺序：
        1. 构造参数 / :meth:`set_llama_quantize_path`；
        2. 环境变量 ``FMZOZ_LLAMA_QUANTIZE``；
        3. 指定 DLC 目录下的常见位置；
        4. 打包目录 / 项目 ``tools`` 下的常见位置；
        5. PATH 中的 ``llama-quantize``。
        """
        if self._llama_quantize_path is not None:
            path = self._llama_quantize_path
            if path.is_file():
                return path
        candidates: list[Path] = []
        env_path = os.environ.get("FMZOZ_LLAMA_QUANTIZE", "").strip()
        if env_path:
            candidates.append(Path(env_path).expanduser())
        if dlc_path is not None:
            root = Path(dlc_path).expanduser()
            for relative in (
                "",
                "bin",
                "llama.cpp",
                "tools",
                "runtime",
                "runtime/bin",
                "llama.cpp/build/bin",
                "build/bin",
            ):
                folder = root / relative if relative else root
                candidates.append(folder / "llama-quantize.exe")
                candidates.append(folder / "llama-quantize")
                candidates.append(folder / "llama-quantize.bat")
                candidates.append(folder / "llama-quantize.cmd")
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend(
            (
                exe_dir / "llama-quantize.exe",
                exe_dir / "llama-quantize",
                exe_dir / "_internal" / "llama-quantize.exe",
                exe_dir / "_internal" / "llama.cpp" / "llama-quantize.exe",
                Path(__file__).resolve().parents[2]
                / "tools"
                / "llama-quantize.exe",
            )
        )
        for path in candidates:
            try:
                if path.is_file():
                    return path
            except OSError:
                continue

        found = shutil.which("llama-quantize.exe") or shutil.which(
            "llama-quantize"
        )
        return Path(found) if found else None

    def real_quantize(
        self,
        input_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str],
        target_format: str,
        *,
        on_progress: Callable[[int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
        dlc_path: str | os.PathLike[str] | None = None,
    ) -> Path:
        """真实量化：llama-quantize.exe input.gguf output.gguf Q4_K_M。

        需要 F16/BF16 GGUF 输入。工具链缺失、返回码非 0、输出文件不存在、
        过小或不是 GGUF 时都会明确报错，绝不伪造成功。
        """
        source = Path(input_path).expanduser()
        destination = Path(output_path).expanduser()
        fmt = str(target_format or "").strip().upper()
        if fmt not in QUANT_FORMATS:
            raise QuantizerError(f"不支持的量化格式：{target_format}")
        if not source.is_file():
            raise QuantizerToolchainError(f"量化输入不存在：{source}")
        if source.suffix.lower() != ".gguf":
            raise QuantizerToolchainError(
                "真实量化需要 GGUF 输入：请先接入 HF→GGUF 转换"
                "（convert_hf_to_gguf.py），再进行 llama-quantize。"
            )
        executable = self.resolve_llama_quantize(dlc_path=dlc_path)
        if executable is None:
            raise QuantizerToolchainError(
                "未找到 llama-quantize.exe，请导入包含该组件的量化 DLC 后再试。"
            )
        if cancel_event is not None and cancel_event.is_set():
            raise QuantizationCancelled("量化已中止")

        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise QuantizerError(
                f"无法创建输出目录：{destination.parent}（{exc}）"
            ) from exc

        command = self._build_command(
            executable, source, destination, fmt
        )
        self._emit(
            on_progress,
            5,
            "真实模式：调用 llama-quantize.exe（外部工具链）",
        )
        self._emit(on_progress, 10, "命令：" + " ".join(command))
        if self._custom_runner:
            creationflags = (
                int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if os.name == "nt"
                else 0
            )
            try:
                completed = self._runner(
                    command,
                    capture_output=True,
                    text=True,
                    creationflags=creationflags,
                )
            except OSError as exc:
                raise QuantizerToolchainError(
                    f"无法启动 llama-quantize.exe：{exc}"
                ) from exc

            stdout = getattr(completed, "stdout", "") or ""
            stderr = getattr(completed, "stderr", "") or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode("utf-8", errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode("utf-8", errors="replace")
            for line in (stdout + "\n" + stderr).splitlines():
                if line.strip():
                    self._emit(on_progress, 50, line.strip()[:500])
            returncode = int(getattr(completed, "returncode", 1))
            failure_tail = (stderr or stdout or "").strip().splitlines()
        else:
            returncode, failure_tail = self._run_streaming(
                command,
                on_progress=on_progress,
                cancel_event=cancel_event,
            )

        if returncode != 0:
            tail = (
                failure_tail[-1]
                if failure_tail
                else f"exit code {returncode}"
            )
            raise QuantizerToolchainError(
                f"llama-quantize 执行失败：{tail[:500]}"
            )
        if not destination.is_file():
            raise QuantizerToolchainError(
                "llama-quantize 返回成功但未生成输出文件"
            )
        self._validate_real_output(destination)
        self._emit(
            on_progress,
            100,
            f"真实量化完成：{destination.name}"
            f"（{destination.stat().st_size / (1024 ** 2):.2f} MB）",
        )
        return destination

    @staticmethod
    def _build_command(
        executable: Path,
        source: Path,
        destination: Path,
        fmt: str,
    ) -> list[str]:
        """llama-quantize.exe input.gguf output.gguf Q4_K_M。"""
        prefix: list[str] = []
        if os.name == "nt" and executable.suffix.lower() in {
            ".bat",
            ".cmd",
        }:
            prefix = [
                os.environ.get("COMSPEC", "cmd.exe"),
                "/d",
                "/c",
            ]
        return [
            *prefix,
            str(executable),
            str(source),
            str(destination),
            fmt,
        ]

    def _validate_real_output(self, output_path: Path) -> None:
        try:
            size = output_path.stat().st_size
        except OSError as exc:
            raise QuantizerToolchainError(
                f"无法读取量化输出：{output_path}（{exc}）"
            ) from exc
        if size < self._min_real_output_bytes:
            raise QuantizerToolchainError(
                f"量化输出文件过小（{size} 字节），疑似未真实完成："
                f"{output_path.name}"
            )
        try:
            with output_path.open("rb") as handle:
                magic = handle.read(4)
        except OSError as exc:
            raise QuantizerToolchainError(
                f"无法读取量化输出：{output_path}（{exc}）"
            ) from exc
        if magic != b"GGUF":
            raise QuantizerToolchainError(
                f"量化输出不是 GGUF 文件：{output_path.name}"
            )

    def _run_streaming(
        self,
        command: list[str],
        *,
        on_progress: Callable[[int, str], None] | None,
        cancel_event: threading.Event | None,
    ) -> tuple[int, list[str]]:
        """用 Popen 逐行读取 llama-quantize 输出，实时写入终端。"""
        creationflags = (
            int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if os.name == "nt"
            else 0
        )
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
            )
        except OSError as exc:
            raise QuantizerToolchainError(
                f"无法启动 llama-quantize.exe：{exc}"
            ) from exc

        lines: list[str] = []
        output_queue: queue.Queue[str | None] = queue.Queue()
        last_percent = 10
        emit_lock = threading.Lock()

        def emit(percent: int, message: str) -> None:
            with emit_lock:
                self._emit(on_progress, percent, message)

        watchdog: StallWatchdog | None = None
        if self._emergency_brake:
            def on_warning(text: str) -> None:
                emit(last_percent, text)

            watchdog = StallWatchdog(
                process,
                timeout_seconds=self._stall_timeout_seconds,
                on_warning=on_warning,
                terminate=self._terminate_process,
            )

        def reader() -> None:
            try:
                assert process.stdout is not None
                for raw in iter(process.stdout.readline, ""):
                    if watchdog is not None:
                        watchdog.touch()
                    output_queue.put(raw)
            finally:
                output_queue.put(None)

        reader_thread = threading.Thread(
            target=reader,
            name="llama-quantize-reader",
            daemon=True,
        )
        reader_thread.start()
        if watchdog is not None:
            watchdog.start()
        else:
            emit(10, EMERGENCY_BRAKE_DISABLED_MESSAGE)

        interrupted = False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self._terminate_process(process)
                    raise QuantizationCancelled("量化已中止")
                if watchdog is not None and watchdog.triggered:
                    interrupted = True
                    break
                try:
                    line = output_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if line is None:
                    break
                text = line.strip()
                if not text:
                    continue
                lines.append(text)
                percent = min(95, 10 + len(lines) * 2)
                last_percent = percent
                emit(percent, text[:500])
        except BaseException:
            poll = getattr(process, "poll", None)
            if callable(poll):
                try:
                    if poll() is None:
                        self._terminate_process(process)
                except Exception:  # noqa: BLE001 - 清理路径不掩盖原异常
                    pass
            raise
        finally:
            if watchdog is not None:
                watchdog.stop()
            reader_thread.join(timeout=2)
            if process.stdout is not None:
                try:
                    process.stdout.close()
                except OSError:
                    pass
        if watchdog is not None and watchdog.triggered:
            interrupted = True
        if interrupted:
            self._terminate_process(process)
            raise QuantizationEmergencyBrake(
                emergency_brake_interrupted_message(
                    self._stall_timeout_seconds
                )
            )
        returncode = process.wait()
        return int(returncode), lines

    @staticmethod
    def _terminate_process(process: Any) -> None:
        process.terminate()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass

    def _coerce_input(
        self, input_model: QuantizableModel | str | os.PathLike[str]
    ) -> Path:
        if isinstance(input_model, QuantizableModel):
            return Path(input_model.path)
        return Path(input_model).expanduser()

    def _write_simulated_file(
        self, output_path: Path, fmt: str, input_path: Path
    ) -> None:
        """写出带 GGUF 魔数的占位文件，明确标注“模拟”。"""
        metadata = (
            f"FMZOZ_SIMULATED_QUANTIZATION\n"
            f"source={input_path.name}\n"
            f"target={fmt}\n"
            f"notice={SIMULATION_NOTICE}\n"
        ).encode("utf-8")
        body = (
            _SIMULATED_MAGIC
            + b"\x03\x00\x00\x00"
            + metadata
            + _SIMULATED_PAYLOAD
        )
        remaining = max(0, self._simulated_file_bytes - len(body))
        payload = body + b"\x00" * remaining
        try:
            output_path.write_bytes(payload)
        except OSError as exc:
            raise QuantizerError(
                f"写入输出文件失败：{output_path}（{exc}）"
            ) from exc

    @staticmethod
    def _log_schedule(fmt: str) -> list[tuple[int, str]]:
        return [
            (6, "正在加载模型权重..."),
            (14, "正在校验张量布局与数据类型..."),
            (24, "正在计算张量缩放因子..."),
            (38, "正在重排注意力层与 FFN 权重..."),
            (52, f"正在执行 {fmt} 矩阵压缩..."),
            (66, "正在生成 GGUF 元数据..."),
            (80, "正在写入 GGUF 文件头..."),
            (92, "正在写入模拟张量数据..."),
            (99, "正在校验输出文件完整性..."),
        ]

    @staticmethod
    def _check_cancel(cancel_event: threading.Event | None) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise QuantizationCancelled("量化已中止")

    @staticmethod
    def _emit(
        callback: Callable[[int, str], None] | None,
        percent: int,
        message: str,
    ) -> None:
        if callback is None:
            return
        callback(max(0, min(100, int(percent))), message)

    @staticmethod
    def _safe_name(value: str) -> str:
        name = _ILLEGAL_FILENAME.sub("_", value).strip().strip(".")
        name = re.sub(r"\s+", "-", name)
        return name[:100] or "model"

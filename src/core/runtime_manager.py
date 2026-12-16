r"""真实引擎 DLC 的导入、检测与状态管理。

设计目标
--------
主程序保持轻量、绿色、可复制；PyTorch / CUDA / transformers / peft /
bitsandbytes / llama.cpp 工具链等重型依赖以 **DLC 扩展包** 形式独立分发，
不随主程序打包，也不在应用内联网下载。

DLC 命名规范
------------
::

    FMzoz_vX.X.X_win64_engine_DLC.zip

用户手动解压后，在实验室选择解压后的文件夹即可导入。

引擎目录要求
------------
文件夹内至少包含以下核心组件之一：

- ``llama-quantize.exe``
- ``python_runtime/`` 目录
- ``python_env/`` + ``heavy_worker.py``（训练）

``runtime_manifest.json`` 用于记录版本、组件列表等元数据。
V2.3.1 起支持 ``type: "all_in_one"``（或 ``capabilities`` 同时包含
``quantize`` 和 ``train``）的全能 DLC：它需要同时具备量化工具、训练 Python、
worker 与 ``heavy_task.py``，缺任一项会在导入时明确报错。
状态文件记录用户选择的绝对路径::

    %LOCALAPPDATA%\fmzoz\configs\real_runtime.json

如果记录的路径后来被删除，``detect()`` 会自动清空状态并回到“未安装”。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import DEFAULT_CONFIG_DIR

__all__ = [
    "DEFAULT_STATE_PATH",
    "DLC_TYPE_ALL_IN_ONE",
    "HeavyEnvStatus",
    "MANIFEST_NAME",
    "MARKER_NAME",
    "PYTHON_ENV_DIR",
    "QUANTIZE_NAME",
    "RuntimeManager",
    "RuntimeManagerError",
    "RuntimeStatus",
    "TRAINER_WORKER_NAME",
    "validate_engine_dir",
]

DEFAULT_STATE_PATH = DEFAULT_CONFIG_DIR / "real_runtime.json"
MANIFEST_NAME = "runtime_manifest.json"
MARKER_NAME = ".fmzoz_runtime_ok"
QUANTIZE_NAME = "llama-quantize.exe"
PYTHON_RUNTIME_DIR = "python_runtime"
PYTHON_ENV_DIR = "python_env"
TRAINER_WORKER_NAME = "trainer_worker.py"
DLC_TYPE_ALL_IN_ONE = "all_in_one"
HEAVY_ENV_TIMEOUT_SECONDS = 120.0
STATUS_INSTALLED = "installed"
STATUS_NOT_INSTALLED = "not_installed"
STATUS_PATH_MISSING = "path_missing"


class RuntimeManagerError(RuntimeError):
    """真实引擎 DLC 管理错误。"""


@dataclass(frozen=True)
class HeavyEnvStatus:
    """重型训练 DLC 的 Python 环境探针结果。"""

    available: bool
    cuda_available: bool
    message: str
    command: tuple[str, ...] = ()
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True)
class RuntimeStatus:
    """一次真实引擎检测结果。"""

    installed: bool
    ready: bool
    state_path: Path
    engine_dir: Path | None = None
    version: str = ""
    reason: str = ""
    llama_quantize: Path | None = None
    python_runtime: Path | None = None
    components: tuple[str, ...] = field(default_factory=tuple)
    heavy_training: bool = False
    heavy_verified: bool = False
    cuda_available: bool = False
    python_env: Path | None = None
    trainer_worker: Path | None = None
    heavy_message: str = ""
    dlc_type: str = ""
    capabilities: tuple[str, ...] = field(default_factory=tuple)
    all_in_one: bool = False

    @property
    def missing_reason(self) -> str:
        return "" if self.ready else self.reason


@dataclass(frozen=True)
class _EngineValidation:
    valid: bool
    error: str
    engine_dir: Path
    version: str = ""
    components: tuple[str, ...] = ()
    llama_quantize: Path | None = None
    python_runtime: Path | None = None
    python_env: Path | None = None
    trainer_worker: Path | None = None
    heavy_training: bool = False
    dlc_type: str = ""
    capabilities: tuple[str, ...] = ()
    all_in_one: bool = False


def _parse_capabilities(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items = value.replace(",", " ").split()
    elif isinstance(value, (list, tuple)):
        items = [str(item) for item in value]
    else:
        return ()
    normalized: list[str] = []
    for item in items:
        text = item.strip().lower()
        if text and text not in normalized:
            normalized.append(text)
    return tuple(normalized)


def _is_all_in_one_type(value: str) -> bool:
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    return normalized in {
        "all_in_one",
        "allinone",
        "all_in_one_heavy",
        "heavy_all_in_one",
        "heavy_and_quantize",
    }


def _is_drive_root(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    if resolved.parent == resolved:
        return True
    text = str(resolved).rstrip("\\/")
    return len(text) <= 2 and text.endswith(":")


def _worker_candidates(engine_dir: Path) -> list[Path]:
    roots = [engine_dir]
    nested = engine_dir / "runtime"
    if nested.is_dir():
        roots.append(nested)
    candidates: list[Path] = []
    for root in roots:
        candidates.extend(
            (
                root / TRAINER_WORKER_NAME,
                root / "heavy_worker.py",
                root / PYTHON_ENV_DIR / TRAINER_WORKER_NAME,
                root / PYTHON_ENV_DIR / "heavy_worker.py",
                root / PYTHON_RUNTIME_DIR / TRAINER_WORKER_NAME,
                root / PYTHON_RUNTIME_DIR / "heavy_worker.py",
            )
        )
    return candidates


def _quantize_candidates(engine_dir: Path) -> list[Path]:
    roots = [engine_dir]
    nested = engine_dir / "runtime"
    if nested.is_dir():
        roots.append(nested)
    candidates: list[Path] = []
    for root in roots:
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
            candidates.append(folder / QUANTIZE_NAME)
    return candidates


def _find_core(
    engine_dir: Path,
) -> tuple[
    Path | None,
    Path | None,
    Path | None,
    Path | None,
    bool,
]:
    """返回 (llama_quantize, python_runtime, python_env, worker, heavy)。"""
    roots = [engine_dir]
    nested = engine_dir / "runtime"
    if nested.is_dir():
        roots.append(nested)
    exe = None
    python_runtime = None
    python_env = None
    worker = None
    for candidate in _quantize_candidates(engine_dir):
        if candidate.is_file():
            exe = candidate
            break
    for root in roots:
        candidate = root / PYTHON_RUNTIME_DIR
        if python_runtime is None and candidate.is_dir():
            python_runtime = candidate
        candidate = root / PYTHON_ENV_DIR
        if python_env is None and (candidate / "python.exe").is_file():
            python_env = candidate
    for candidate in _worker_candidates(engine_dir):
        if candidate.is_file():
            worker = candidate
            break
    # 核心能力由 python_env 提供；worker 可以自动补齐。
    heavy = python_env is not None
    return exe, python_runtime, python_env, worker, heavy


def validate_engine_dir(
    dir_path: str | os.PathLike[str],
) -> _EngineValidation:
    """校验一个 DLC 目录是否包含可用的真实引擎组件。"""
    try:
        path = Path(dir_path).expanduser()
    except (TypeError, ValueError):
        path = Path("")
    if not str(dir_path).strip():
        return _EngineValidation(
            False, "请选择解压后的引擎包文件夹", path
        )
    if _is_drive_root(path):
        return _EngineValidation(
            False, "请选择解压后的引擎包文件夹", path
        )
    try:
        if not path.is_dir():
            return _EngineValidation(
                False, "引擎目录不存在或不是文件夹", path
            )
        resolved = path.resolve()
    except OSError as exc:
        return _EngineValidation(
            False, f"无法读取引擎目录：{exc}", path
        )
    if _is_drive_root(resolved):
        return _EngineValidation(
            False, "请选择解压后的引擎包文件夹", resolved
        )

    exe, python_runtime, python_env, trainer_worker, heavy = _find_core(
        resolved
    )
    if exe is None and python_runtime is None and not heavy:
        return _EngineValidation(
            False,
            "缺少核心组件：llama-quantize.exe、python_runtime/ "
            "或 python_env/（含 python.exe）",
            resolved,
        )

    manifest = resolved / MANIFEST_NAME
    if not manifest.is_file() and (
        resolved / "runtime" / MANIFEST_NAME
    ).is_file():
        manifest = resolved / "runtime" / MANIFEST_NAME
    if not manifest.is_file():
        return _EngineValidation(
            False,
            "缺少 runtime_manifest.json",
            resolved,
        )
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return _EngineValidation(
            False,
            "runtime_manifest.json 不是合法 JSON",
            resolved,
        )
    if not isinstance(data, dict):
        return _EngineValidation(
            False,
            "runtime_manifest.json 必须是 JSON 对象",
            resolved,
        )
    version = str(data.get("version", "")).strip()
    if not version:
        return _EngineValidation(
            False,
            "runtime_manifest.json 缺少 version",
            resolved,
        )
    raw_components = data.get("components")
    if not isinstance(raw_components, list):
        return _EngineValidation(
            False,
            "runtime_manifest.json 缺少 components 列表",
            resolved,
        )
    components = tuple(
        str(item).strip()
        for item in raw_components
        if str(item).strip()
    )
    if not components:
        return _EngineValidation(
            False,
            "runtime_manifest.json 的 components 不能为空",
            resolved,
        )

    dlc_type = str(
        data.get("type") or data.get("dlc_type") or ""
    ).strip()
    capabilities = _parse_capabilities(
        data.get("capabilities", data.get("capability", []))
    )
    all_in_one = _is_all_in_one_type(dlc_type) or (
        "quantize" in capabilities and "train" in capabilities
    )
    if all_in_one:
        missing: list[str] = []
        if exe is None:
            missing.append("llama-quantize.exe")
        if not heavy:
            missing.append("python_env/python.exe")
        if trainer_worker is None:
            missing.append("heavy_worker.py")
        heavy_task_candidates = (
            resolved / "heavy_task.py",
            resolved / PYTHON_ENV_DIR / "heavy_task.py",
        )
        if not any(
            candidate.is_file() for candidate in heavy_task_candidates
        ):
            missing.append("heavy_task.py")
        if missing:
            return _EngineValidation(
                False,
                "全能 DLC 缺少核心组件："
                + "、".join(missing),
                resolved,
                version=version,
                components=components,
                dlc_type=dlc_type,
                capabilities=capabilities,
                all_in_one=True,
            )

    return _EngineValidation(
        True,
        "",
        resolved,
        version=version,
        components=components,
        llama_quantize=exe,
        python_runtime=python_runtime,
        python_env=python_env,
        trainer_worker=trainer_worker,
        heavy_training=heavy,
        dlc_type=dlc_type,
        capabilities=capabilities,
        all_in_one=all_in_one,
    )


class RuntimeManager:
    """管理用户导入的真实引擎 DLC。"""

    def __init__(
        self,
        state_path: str | os.PathLike[str] | None = None,
        *,
        subprocess_runner: Callable[..., Any] | None = None,
    ) -> None:
        env_state = os.environ.get("FMZOZ_RUNTIME_STATE", "").strip()
        self._state_path = Path(
            state_path or env_state or DEFAULT_STATE_PATH
        ).expanduser()
        self._last_error = ""
        self._last_heavy_status: HeavyEnvStatus | None = None
        self._last_debug: list[str] = []
        self._runner = subprocess_runner or subprocess.run

    @property
    def last_heavy_status(self) -> HeavyEnvStatus | None:
        return self._last_heavy_status

    @property
    def last_debug(self) -> tuple[str, ...]:
        return tuple(self._last_debug)

    @property
    def last_debug_text(self) -> str:
        return "\n".join(self._last_debug)

    # ------------------------------------------------------------------
    # 对外属性
    # ------------------------------------------------------------------

    @property
    def state_path(self) -> Path:
        return self._state_path

    @property
    def last_error(self) -> str:
        return self._last_error

    def llama_quantize_path(self) -> Path | None:
        return self.detect().llama_quantize

    def is_installed(self) -> bool:
        return self.detect().installed

    def is_ready(self) -> bool:
        return self.detect().ready

    # ------------------------------------------------------------------
    # 导入 / 检测
    # ------------------------------------------------------------------

    def import_engine_dir(
        self, dir_path: str | os.PathLike[str]
    ) -> bool:
        """导入用户选择的已解压 DLC 目录。

        Returns:
            True 表示校验通过并已写入状态；False 时可通过
            :attr:`last_error` 获取具体原因。
        """
        selected = Path(dir_path).expanduser()
        self._last_debug = self._debug_lines(selected)
        validation = validate_engine_dir(dir_path)
        if not validation.valid:
            self._last_error = validation.error
            self._last_debug.append(f"[DEBUG] 校验失败：{validation.error}")
            return False

        # 兼容用户把 worker 放在 python_env/ 或直接未放 worker 的情况。
        if validation.heavy_training and validation.trainer_worker is None:
            copied = self._ensure_worker_template(
                validation.engine_dir, validation.python_env
            )
            if copied is not None:
                self._last_debug.append(
                    f"[DEBUG] 已自动补齐训练 worker：{copied}"
                )
                validation = validate_engine_dir(
                    validation.engine_dir
                )
            else:
                self._last_debug.append(
                    "[DEBUG] 未找到可复制的 trainer_worker.py，"
                    "仅凭 python_env 放行"
                )

        heavy_status = None
        if validation.heavy_training:
            heavy_status = self.check_heavy_env(validation.engine_dir)
            self._last_heavy_status = heavy_status
            self._last_debug.append(
                f"[DEBUG] heavy env: {heavy_status.message}"
            )
        self._write_state(
            engine_dir=validation.engine_dir,
            version=validation.version,
            components=validation.components,
            heavy_status=heavy_status,
            dlc_type=validation.dlc_type,
            capabilities=validation.capabilities,
            all_in_one=validation.all_in_one,
        )
        self._last_error = ""
        return True

    def _debug_lines(self, selected: Path) -> list[str]:
        engine = selected
        python_env = engine / PYTHON_ENV_DIR
        python_exe = python_env / "python.exe"
        lines = [
            f"[DEBUG] DLC path: {engine}",
            f"[DEBUG] python_env: {python_env} "
            f"({'exists' if python_env.is_dir() else 'missing'})",
            f"[DEBUG] python.exe: {python_exe} "
            f"({'exists' if python_exe.is_file() else 'missing'})",
        ]
        exe = next(
            (
                path
                for path in _quantize_candidates(engine)
                if path.is_file()
            ),
            None,
        )
        lines.append(
            "[DEBUG] llama-quantize: "
            + (str(exe) if exe else "missing")
        )
        worker_candidates = _worker_candidates(engine)
        found = next(
            (path for path in worker_candidates if path.is_file()), None
        )
        lines.append(
            "[DEBUG] worker: "
            + (str(found) if found else "missing; searched: "
               + ", ".join(str(path) for path in worker_candidates))
        )
        manifest = engine / MANIFEST_NAME
        lines.append(
            f"[DEBUG] manifest: {manifest} "
            f"({'exists' if manifest.is_file() else 'missing'})"
        )
        return lines

    def _ensure_worker_template(
        self,
        engine_dir: Path,
        python_env: Path | None,
    ) -> Path | None:
        existing = next(
            (
                path
                for path in _worker_candidates(engine_dir)
                if path.is_file()
            ),
            None,
        )
        if existing is not None:
            return existing
        template = self._worker_template_path()
        if template is None:
            return None
        destinations = [engine_dir / TRAINER_WORKER_NAME]
        if python_env is not None:
            destinations.append(python_env / TRAINER_WORKER_NAME)
        for destination in destinations:
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(template, destination)
                return destination
            except OSError as exc:
                self._last_debug.append(
                    f"[DEBUG] 复制 worker 失败 {destination}：{exc}"
                )
        return None

    @staticmethod
    def _worker_template_path() -> Path | None:
        candidates = [
            Path(__file__).with_name("heavy_worker.py"),
        ]
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            candidates.append(
                Path(meipass) / "src" / "core" / "heavy_worker.py"
            )
        exe_dir = Path(sys.executable).resolve().parent
        candidates.extend(
            (
                exe_dir / "_internal" / "src" / "core" / "heavy_worker.py",
                exe_dir / "_internal" / "heavy_worker.py",
                exe_dir / "src" / "core" / "heavy_worker.py",
            )
        )
        for path in candidates:
            try:
                if path.is_file() and path.stat().st_size > 0:
                    return path
            except OSError:
                continue
        return None

    def check_heavy_env(
        self, dlc_path: str | os.PathLike[str]
    ) -> HeavyEnvStatus:
        """用 DLC 自带 Python 验证 torch/transformers 与 CUDA。"""
        engine_dir = Path(dlc_path).expanduser()
        python_exe = engine_dir / PYTHON_ENV_DIR / "python.exe"
        worker = next(
            (
                path
                for path in _worker_candidates(engine_dir)
                if path.is_file()
            ),
            None,
        )
        if not python_exe.is_file():
            return HeavyEnvStatus(
                False,
                False,
                f"缺少 {PYTHON_ENV_DIR}/python.exe",
            )
        if worker is None:
            return HeavyEnvStatus(
                False,
                False,
                "缺少 trainer_worker.py / heavy_worker.py",
            )
        command = [
            str(python_exe),
            "-c",
            "import torch; import transformers; "
            "print(torch.cuda.is_available())",
        ]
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
                timeout=HEAVY_ENV_TIMEOUT_SECONDS,
                creationflags=creationflags,
            )
        except subprocess.TimeoutExpired:
            return HeavyEnvStatus(
                False,
                False,
                "重型训练环境检查超时",
                tuple(command),
            )
        except OSError as exc:
            return HeavyEnvStatus(
                False,
                False,
                f"无法启动 DLC Python：{exc}",
                tuple(command),
            )
        stdout = getattr(completed, "stdout", "") or ""
        stderr = getattr(completed, "stderr", "") or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        returncode = int(getattr(completed, "returncode", 1))
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        marker = lines[-1].lower() if lines else ""
        if returncode == 0 and marker in ("true", "false"):
            cuda = marker == "true"
            return HeavyEnvStatus(
                True,
                cuda,
                "重型训练环境可用"
                + ("（CUDA=True）" if cuda else "（CUDA=False）"),
                tuple(command),
                stdout,
                stderr,
            )
        detail = (stderr or stdout).strip().splitlines()
        tail = detail[-1] if detail else f"exit code {returncode}"
        return HeavyEnvStatus(
            False,
            False,
            f"重型训练环境不可用：{tail[:300]}",
            tuple(command),
            stdout,
            stderr,
        )

    def detect(self) -> RuntimeStatus:
        """读取状态文件并重新校验 DLC 路径。"""
        if not self._state_path.is_file():
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                reason="尚未导入真实引擎 DLC",
            )
        try:
            data = json.loads(
                self._state_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                reason=f"状态文件不可读：{exc}",
            )
        if not isinstance(data, dict):
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                reason="状态文件格式无效",
            )
        status = str(data.get("status", ""))
        if status == STATUS_NOT_INSTALLED:
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                reason="真实引擎已卸载（DLC 文件保留）",
            )
        raw_dir = data.get("engine_dir") or data.get("runtime_dir")
        if status == STATUS_PATH_MISSING:
            missing_dir = (
                Path(raw_dir).expanduser()
                if isinstance(raw_dir, str) and raw_dir.strip()
                else None
            )
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                engine_dir=missing_dir,
                reason="原引擎路径已被删除，状态已重置为未安装",
            )
        if status != STATUS_INSTALLED:
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                reason="状态文件未标记为 installed",
            )
        if not isinstance(raw_dir, str) or not raw_dir.strip():
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                reason="状态文件缺少 engine_dir",
            )
        engine_dir = Path(raw_dir).expanduser()
        if not engine_dir.is_dir():
            self._mark_path_missing(engine_dir)
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                engine_dir=engine_dir,
                reason="原引擎路径已被删除，状态已重置为未安装",
            )
        validation = validate_engine_dir(engine_dir)
        if not validation.valid:
            return RuntimeStatus(
                installed=False,
                ready=False,
                state_path=self._state_path,
                engine_dir=engine_dir,
                reason=validation.error,
            )
        heavy_verified = bool(data.get("heavy_verified", False))
        cuda_available = bool(data.get("cuda_available", False))
        heavy_message = str(data.get("heavy_message", ""))
        reason = "真实引擎 DLC 已导入，核心组件可用"
        if validation.all_in_one:
            if heavy_verified:
                reason = (
                    "全能 DLC 已导入，量化与 PyTorch/transformers 训练环境可用"
                )
            else:
                reason = (
                    "全能 DLC 已导入，但训练环境校验失败"
                    + (f"：{heavy_message}" if heavy_message else "")
                )
        elif validation.heavy_training:
            if heavy_verified:
                reason = (
                    "重型训练引擎 DLC 已导入，PyTorch/transformers 可用"
                )
            else:
                reason = (
                    "重型训练引擎 DLC 已导入，但环境校验失败"
                    + (f"：{heavy_message}" if heavy_message else "")
                )
        return RuntimeStatus(
            installed=True,
            ready=True,
            state_path=self._state_path,
            engine_dir=validation.engine_dir,
            version=str(data.get("version") or validation.version),
            reason=reason,
            llama_quantize=validation.llama_quantize,
            python_runtime=validation.python_runtime,
            components=validation.components,
            heavy_training=validation.heavy_training,
            heavy_verified=heavy_verified,
            cuda_available=cuda_available,
            python_env=validation.python_env,
            trainer_worker=validation.trainer_worker,
            heavy_message=heavy_message,
            dlc_type=validation.dlc_type,
            capabilities=validation.capabilities,
            all_in_one=validation.all_in_one,
        )

    def unload_engine(self) -> bool:
        """卸载当前挂载的真实引擎；不删除硬盘上的 DLC 文件。"""
        self._last_heavy_status = None
        self._last_debug = []
        try:
            self._write_state_dict(
                {
                    "status": STATUS_NOT_INSTALLED,
                    "unloaded_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        except RuntimeManagerError as exc:
            self._last_error = str(exc)
            return False
        self._last_error = ""
        return True

    def clear_import(self) -> None:
        """清除导入状态；不会删除用户解压好的 DLC 目录。"""
        self._state_path.unlink(missing_ok=True)
        self._last_error = ""
        self._last_heavy_status = None

    # 兼容旧调用名：只清状态，不删用户文件。
    def uninstall(self) -> bool:
        return self.unload_engine()

    # ------------------------------------------------------------------
    # 状态写入
    # ------------------------------------------------------------------

    def _write_state(
        self,
        *,
        engine_dir: Path,
        version: str,
        components: tuple[str, ...],
        heavy_status: HeavyEnvStatus | None = None,
        dlc_type: str = "",
        capabilities: tuple[str, ...] = (),
        all_in_one: bool = False,
    ) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "status": "installed",
            "engine_dir": str(engine_dir),
            "version": version or "DLC",
            "name": "FMzoz Real Engine DLC",
            "type": dlc_type,
            "capabilities": list(capabilities),
            "all_in_one": bool(all_in_one),
            "imported_at": datetime.now(timezone.utc).isoformat(),
            "components": list(components),
            "heavy_training": bool(heavy_status is not None),
            "heavy_verified": bool(
                heavy_status is not None and heavy_status.available
            ),
            "cuda_available": bool(
                heavy_status is not None
                and heavy_status.cuda_available
            ),
            "heavy_message": (
                heavy_status.message if heavy_status is not None else ""
            ),
        }
        temp = self._state_path.with_suffix(
            self._state_path.suffix + f".{uuid.uuid4().hex}.tmp"
        )
        try:
            temp.write_text(
                json.dumps(state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp.replace(self._state_path)
        except OSError as exc:
            raise RuntimeManagerError(
                f"写入真实引擎状态失败：{exc}"
            ) from exc
        finally:
            temp.unlink(missing_ok=True)

    def _write_state_dict(self, state: dict[str, object]) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._state_path.with_suffix(
            self._state_path.suffix + f".{uuid.uuid4().hex}.tmp"
        )
        try:
            temp.write_text(
                json.dumps(state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp.replace(self._state_path)
        except OSError as exc:
            raise RuntimeManagerError(
                f"写入真实引擎状态失败：{exc}"
            ) from exc
        finally:
            temp.unlink(missing_ok=True)

    def _mark_path_missing(self, engine_dir: Path) -> None:
        try:
            self._write_state_dict(
                {
                    "status": STATUS_PATH_MISSING,
                    "engine_dir": str(engine_dir),
                    "detected_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        except RuntimeManagerError:
            pass

    def _reset_state(self) -> None:
        try:
            self._state_path.unlink(missing_ok=True)
        except OSError:
            pass

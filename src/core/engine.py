r"""本地 GGUF 推理引擎（纯逻辑层，不 import 任何 GUI 代码）。

为什么选 ``llama-cpp-python``
=============================
Windows 下能直接吃 GGUF 的 Python 方案里，``llama-cpp-python`` 是
llama.cpp 最完整的 Python 绑定：MIT 许可、支持 CPU / CUDA / Vulkan /
Metal，且官方提供**预编译 Windows wheel**。PyPI 上只有源码包，直接
``pip install llama-cpp-python`` 会尝试用 CMake + Visual Studio 编译，
这正是小白最容易失败的地方；因此本项目安装的是官方预编译 wheel，
不要求本机安装 C++ 编译器。

本模块只负责“加载 / 卸载 / 生成”三件事，所有 Qt 代码都在 UI 层，
测试可以注入假的 ``llama_cpp`` 模块，不需要真实模型。

自动性能参数
============
- ``n_gpu_layers``：读取 ``HardwareInfo`` 的显存（以及 GGUF 元数据里的
  block_count），按显存预留 30% 后计算能放进显卡的层数；显存足够时
  返回 ``-1``（全部层）。4 GB 显存 + 4.4 GB 的 7B Q4 模型约 20 层，
  16 GB 显存直接全量 offload。
- ``n_ctx``：默认 4096，按可用内存和模型声明的上下文长度收缩。
- ``n_threads``：物理核心数（回退到逻辑核心的一半），上限 16。

CPU-only 的 wheel 也能运行，此时 ``llama_supports_gpu_offload()`` 为
False，本模块会把 ``n_gpu_layers`` 归零并在状态里明确显示 CPU 模式，
避免用户误以为已经用上显卡。
"""

from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from .hardware import GB, HardwareInfo
from .personas import format_system_prompt

__all__ = [
    "EngineError",
    "EngineGenerationError",
    "EngineInfo",
    "EngineLoadError",
    "EngineNotLoadedError",
    "EngineUnavailableError",
    "GGUFError",
    "InferencePlan",
    "LocalEngine",
    "detect_gpu_offload_supported",
    "plan_inference",
    "read_gguf_metadata",
]

# GGUF 元数据里常见的键
_ARCH_KEY = "general.architecture"
_BLOCK_KEYS = ("block_count", "n_layer", "num_hidden_layers")
_CTX_KEYS = ("context_length", "max_position_embeddings")

# 未知模型时的保守层数估计（仅用于显存分层，不参与模型加载）
_ESTIMATED_LAYERS = 32

# GGUF 值类型 -> 固定字节数；字符串和数组单独处理
_GGUF_FIXED_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9


class EngineError(RuntimeError):
    """推理引擎的基类异常。"""


class EngineUnavailableError(EngineError):
    """llama-cpp-python 未安装 / 原生 DLL 无法加载。"""


class EngineLoadError(EngineError):
    """模型加载失败（文件损坏、显存不足、DLL 缺失等）。"""


class EngineNotLoadedError(EngineError):
    """尚未加载模型就调用生成。"""


class EngineGenerationError(EngineError):
    """生成过程中出现异常。"""


class GGUFError(EngineError):
    """GGUF 文件头 / 元数据损坏。"""


# ---------------------------------------------------------------------------
# GGUF 元数据读取（只读文件头，不加载权重）
# ---------------------------------------------------------------------------


def _read_exact(handle, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise GGUFError("GGUF 文件不完整（意外到达文件末尾）")
    return data


def _read_string(handle, *, limit: int = 64 * 1024 * 1024) -> str:
    (length,) = struct.unpack("<Q", _read_exact(handle, 8))
    if length > limit:
        raise GGUFError(f"GGUF 字符串长度异常：{length}")
    return _read_exact(handle, int(length)).decode("utf-8", errors="replace")


def _skip_bytes(handle, size: int) -> None:
    if size <= 0:
        return
    try:
        handle.seek(size, 1)
    except (OSError, ValueError) as exc:  # pragma: no cover - 极端 IO 异常
        raise GGUFError("无法跳转 GGUF 数据") from exc


def _skip_value(handle, value_type: int) -> None:
    """跳过一个 GGUF 值；数组按元素逐个跳过（兼容变长字符串）。"""
    if value_type in _GGUF_FIXED_SIZES:
        _skip_bytes(handle, _GGUF_FIXED_SIZES[value_type])
        return
    if value_type == _GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(handle, 8))
        if length > 64 * 1024 * 1024:
            raise GGUFError(f"GGUF 字符串长度异常：{length}")
        _skip_bytes(handle, int(length))
        return
    if value_type == _GGUF_TYPE_ARRAY:
        (element_type,) = struct.unpack("<I", _read_exact(handle, 4))
        (count,) = struct.unpack("<Q", _read_exact(handle, 8))
        if count > 20_000_000:
            raise GGUFError(f"GGUF 数组长度异常：{count}")
        if element_type in _GGUF_FIXED_SIZES:
            _skip_bytes(handle, _GGUF_FIXED_SIZES[element_type] * int(count))
            return
        for _ in range(int(count)):
            _skip_value(handle, element_type)
        return
    raise GGUFError(f"未知的 GGUF 值类型：{value_type}")


def _read_value(handle, value_type: int) -> Any:
    if value_type == 0:
        return struct.unpack("<B", _read_exact(handle, 1))[0]
    if value_type == 1:
        return struct.unpack("<b", _read_exact(handle, 1))[0]
    if value_type == 2:
        return struct.unpack("<H", _read_exact(handle, 2))[0]
    if value_type == 3:
        return struct.unpack("<h", _read_exact(handle, 2))[0]
    if value_type == 4:
        return struct.unpack("<I", _read_exact(handle, 4))[0]
    if value_type == 5:
        return struct.unpack("<i", _read_exact(handle, 4))[0]
    if value_type == 6:
        return struct.unpack("<f", _read_exact(handle, 4))[0]
    if value_type == 7:
        return bool(struct.unpack("<B", _read_exact(handle, 1))[0])
    if value_type == 8:
        return _read_string(handle)
    if value_type == 9:
        (element_type,) = struct.unpack("<I", _read_exact(handle, 4))
        (count,) = struct.unpack("<Q", _read_exact(handle, 8))
        if count > 1_000_000:
            raise GGUFError(f"GGUF 数组过大：{count}")
        return [_read_value(handle, element_type) for _ in range(int(count))]
    if value_type == 10:
        return struct.unpack("<Q", _read_exact(handle, 8))[0]
    if value_type == 11:
        return struct.unpack("<q", _read_exact(handle, 8))[0]
    if value_type == 12:
        return struct.unpack("<d", _read_exact(handle, 8))[0]
    raise GGUFError(f"未知的 GGUF 值类型：{value_type}")


def _metadata_key_wanted(key: str) -> bool:
    """只收集推理参数，避免把几万条 tokenizer 词表读进内存。"""
    if key == _ARCH_KEY:
        return True
    tail = key.rsplit(".", 1)[-1].lower()
    return tail in {*_BLOCK_KEYS, *_CTX_KEYS, "embedding_length"}


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """读取 GGUF 文件头中的架构 / 层数 / 上下文长度。

    只解析元数据，不读取张量权重；遇到损坏文件抛 :class:`GGUFError`。
    正常模型上耗时通常是毫秒级，可安全在后台线程调用。
    """
    target = Path(path)
    result: dict[str, Any] = {}
    try:
        with target.open("rb") as handle:
            magic = _read_exact(handle, 4)
            if magic != b"GGUF":
                raise GGUFError("不是有效的 GGUF 文件（magic 不匹配）")
            (version,) = struct.unpack("<I", _read_exact(handle, 4))
            if version == 1:
                _tensor_count = struct.unpack("<I", _read_exact(handle, 4))[0]
                (kv_count,) = struct.unpack("<I", _read_exact(handle, 4))
            elif 2 <= version <= 3:
                _tensor_count = struct.unpack("<Q", _read_exact(handle, 8))[0]
                (kv_count,) = struct.unpack("<Q", _read_exact(handle, 8))
            else:
                raise GGUFError(f"不支持的 GGUF 版本：{version}")
            if kv_count > 1_000_000:
                raise GGUFError(f"GGUF 元数据条目异常：{kv_count}")

            for _ in range(int(kv_count)):
                key = _read_string(handle, limit=1024 * 1024)
                (value_type,) = struct.unpack("<I", _read_exact(handle, 4))
                if _metadata_key_wanted(key):
                    result[key] = _read_value(handle, value_type)
                else:
                    _skip_value(handle, value_type)
                # 常见模型里 block_count / context_length 在 tokenizer 之前，
                # 收齐后立即停止，避免无谓读取大词表。
                has_arch = _ARCH_KEY in result
                has_block = any(
                    key_.rsplit(".", 1)[-1].lower() in _BLOCK_KEYS
                    for key_ in result
                )
                has_ctx = any(
                    key_.rsplit(".", 1)[-1].lower() in _CTX_KEYS
                    for key_ in result
                )
                if has_arch and has_block and has_ctx:
                    break
    except OSError as exc:
        raise GGUFError(f"无法读取 GGUF 文件：{target}（{exc}）") from exc
    return result


# ---------------------------------------------------------------------------
# 硬件 -> 推理参数
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InferencePlan:
    """一次加载的参数快照（UI 可以原样展示，便于排查性能问题）。"""

    n_gpu_layers: int
    n_ctx: int
    n_threads: int
    n_batch: int
    backend: str
    gpu_offload: bool
    block_count: int
    model_size_gb: float
    vram_gb: float
    reason: str

    def describe(self) -> str:
        parts = [self.backend]
        if self.backend == "GPU":
            if self.n_gpu_layers < 0:
                parts.append(f"全部 {self.block_count} 层")
            else:
                parts.append(f"{self.n_gpu_layers}/{self.block_count} 层")
        parts.append(f"上下文 {self.n_ctx}")
        parts.append(f"{self.n_threads} 线程")
        return " · ".join(parts)


@dataclass(frozen=True)
class EngineInfo:
    """模型加载完成后的只读信息。"""

    model_path: Path
    model_name: str
    plan: InferencePlan
    load_seconds: float
    backend_supported: bool

    def describe(self) -> str:
        return self.plan.describe()


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _block_count_from_metadata(metadata: Mapping[str, Any]) -> int:
    arch = str(metadata.get(_ARCH_KEY) or "").strip()
    candidates: list[str] = []
    if arch:
        candidates.extend(f"{arch}.{name}" for name in _BLOCK_KEYS)
    candidates.extend(f"llama.{name}" for name in _BLOCK_KEYS)
    for key in candidates:
        value = _as_int(metadata.get(key), 0)
        if value > 0:
            return value
    # 有些转换器只写通用键；兜底扫描
    for key, value in metadata.items():
        if key.rsplit(".", 1)[-1].lower() in _BLOCK_KEYS:
            parsed = _as_int(value, 0)
            if parsed > 0:
                return parsed
    return 0


def _context_limit_from_metadata(metadata: Mapping[str, Any]) -> int:
    arch = str(metadata.get(_ARCH_KEY) or "").strip()
    candidates: list[str] = []
    if arch:
        candidates.extend(f"{arch}.{name}" for name in _CTX_KEYS)
    candidates.extend(f"llama.{name}" for name in _CTX_KEYS)
    for key in candidates:
        value = _as_int(metadata.get(key), 0)
        if value > 0:
            return value
    for key, value in metadata.items():
        if key.rsplit(".", 1)[-1].lower() in _CTX_KEYS:
            parsed = _as_int(value, 0)
            if parsed > 0:
                return parsed
    return 0


def plan_inference(
    hardware: HardwareInfo | None,
    model_size_bytes: int,
    metadata: Mapping[str, Any] | None = None,
    *,
    gpu_offload_supported: bool | None = None,
    n_gpu_layers: int | None = None,
    n_ctx: int | None = None,
    n_threads: int | None = None,
    n_batch: int = 512,
) -> InferencePlan:
    """根据硬件 + GGUF 元数据计算省心默认值。

    ``gpu_offload_supported`` 由实际安装的 llama.cpp 后端决定：CPU-only
    wheel 必须传 False（或让它从 ``has_cuda`` 推断后由调用方覆盖），否则
    ``n_gpu_layers`` 会被 C++ 层静默忽略，UI 会误报 GPU 加速。
    """
    metadata = dict(metadata or {})
    block_count = _block_count_from_metadata(metadata) or _ESTIMATED_LAYERS
    model_size_gb = max(0.0, float(model_size_bytes) / GB)

    hardware = hardware
    vram_gb = float(getattr(hardware, "vram_total_gb", 0.0) or 0.0)
    has_cuda = bool(getattr(hardware, "has_cuda", False))
    if gpu_offload_supported is None:
        gpu_supported = has_cuda
    else:
        gpu_supported = bool(gpu_offload_supported and has_cuda and vram_gb > 0)

    if n_threads is not None:
        threads = max(1, int(n_threads))
    else:
        physical = int(getattr(hardware, "cpu_physical_cores", 0) or 0)
        logical = int(getattr(hardware, "cpu_logical_cores", 0) or 0)
        threads = physical or max(1, logical // 2) or 4
    threads = min(32, max(1, threads))

    ram = float(getattr(hardware, "ram_available_gb", 0.0) or 0.0)
    if ram <= 0:
        ram = float(getattr(hardware, "ram_total_gb", 0.0) or 0.0)
    default_ctx = 4096
    if ram and ram < 6:
        default_ctx = 2048
    if model_size_gb > 8 and ram and ram < 12:
        default_ctx = 2048
    ctx_limit = _context_limit_from_metadata(metadata)
    ctx = int(n_ctx) if n_ctx is not None else default_ctx
    if ctx_limit:
        ctx = min(ctx, ctx_limit)
    ctx = max(512, ctx)

    if n_gpu_layers is not None:
        layers = int(n_gpu_layers)
        if layers < -1:
            layers = -1
        layers = min(layers, block_count) if layers >= 0 else layers
        backend = "GPU" if layers != 0 and gpu_supported else "CPU"
        if not gpu_supported:
            layers = 0
            backend = "CPU"
        reason = (
            "使用显式指定的 GPU 层数"
            if gpu_supported
            else "当前 llama.cpp 后端不支持 GPU offload，使用 CPU 推理"
        )
    elif gpu_supported:
        # 预留 30% 显存给 KV cache、计算缓冲和桌面合成，避免一加载就爆显存。
        budget = max(0.0, vram_gb * 0.70)
        if model_size_gb > 0 and model_size_gb <= budget:
            layers = -1
            reason = (
                f"显存 {vram_gb:.1f} GB 足够容纳模型，"
                f"全部 {block_count} 层交给 GPU"
            )
        elif model_size_gb > 0:
            per_layer = model_size_gb / max(1, block_count)
            layers = int(budget / per_layer)
            layers = max(0, min(block_count, layers))
            reason = (
                f"按 {vram_gb:.1f} GB 显存预留 30% 后，"
                f"约 {layers}/{block_count} 层放入显卡"
            )
        else:
            layers = 0
            reason = "模型文件为空，回退 CPU"
        backend = "GPU" if layers != 0 else "CPU"
    else:
        layers = 0
        backend = "CPU"
        if has_cuda:
            reason = "检测到 NVIDIA 显卡，但当前 llama.cpp 是 CPU-only 构建"
        else:
            reason = "未检测到可用 CUDA 显卡，使用 CPU 推理"

    if backend == "CPU":
        layers = 0

    return InferencePlan(
        n_gpu_layers=layers,
        n_ctx=ctx,
        n_threads=threads,
        n_batch=max(1, int(n_batch)),
        backend=backend,
        gpu_offload=layers != 0,
        block_count=block_count,
        model_size_gb=round(model_size_gb, 2),
        vram_gb=round(vram_gb, 2),
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 引擎
# ---------------------------------------------------------------------------


_INSTALL_HINT = (
    "未安装本地推理引擎 llama-cpp-python。请用预编译 wheel 安装（无需 CMake/VS）：\n"
    r".venv\Scripts\python.exe -m pip install "
    "https://github.com/abetlen/llama-cpp-python/releases/download/"
    "v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl"
)


def _import_llama() -> Any:
    try:
        import llama_cpp  # type: ignore
    except Exception as exc:  # noqa: BLE001 - DLL 缺失会抛 OSError 而不是 ImportError
        raise EngineUnavailableError(f"{_INSTALL_HINT}\n\n底层错误：{exc}") from exc
    return llama_cpp


def detect_gpu_offload_supported() -> bool:
    """探测当前安装的 llama.cpp 是否支持 GPU offload。

    硬件有 CUDA 不代表 wheel 带 CUDA：官方默认的 Windows wheel 是
    CPU-only 构建。加载前检查必须先问后端，否则会把 CPU 推理误判成
    显存充足。导入失败（DLL 缺失等）按不支持处理，让预检保持保守。
    """
    try:
        llama_cpp = _import_llama()
    except Exception:  # noqa: BLE001 - 预检不应因 DLL 缺失直接崩
        return False
    checker = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    if not callable(checker):
        return False
    try:
        return bool(checker())
    except Exception:  # noqa: BLE001 - 原生查询失败按 CPU 处理
        return False


def _friendly_load_error(exc: BaseException) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    low = message.lower()
    if "out of memory" in low or "failed to allocate" in low or "oom" in low:
        return (
            "显存/内存不足，模型无法加载。请关闭占用显存的其他程序，"
            f"或换更小的量化（如 Q4_K_M / Q3_K_M）。底层错误：{message}"
        )
    if "dll load failed" in low or "winerror 126" in low:
        return (
            "llama.cpp 原生 DLL 加载失败。请安装 Microsoft Visual C++ "
            f"2015-2022 x64 运行库，并检查杀毒软件是否隔离了 llama.dll。底层错误：{message}"
        )
    if "invalid magic" in low or "unsupported gguf" in low or "bad magic" in low:
        return f"模型文件不是有效的 GGUF，或下载不完整：{message}"
    if "no such file" in low or "找不到" in message:
        return f"模型文件不存在或无法访问：{message}"
    return f"模型加载失败：{message}"


def _friendly_generate_error(exc: BaseException) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    low = message.lower()
    if "out of memory" in low:
        return f"生成时显存不足，请降低上下文长度或换更小模型。底层错误：{message}"
    if "context" in low and ("too" in low or "exceed" in low):
        return f"对话超出模型上下文长度，请清空对话后重试。底层错误：{message}"
    return f"生成失败：{message}"


def _chunk_text(chunk: Mapping[str, Any], *, chat: bool) -> str:
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    if chat:
        delta = choice.get("delta") or {}
        content = delta.get("content")
    else:
        content = choice.get("text")
    return content if isinstance(content, str) else ""


class LocalEngine:
    """加载一个 GGUF 模型，并提供流式文本生成。

    典型用法::

        engine = LocalEngine(hardware=hardware)
        info = engine.load("D:/models/qwen.gguf")
        for piece in engine.generate("你好", stream=True):
            print(piece, end="")
        engine.unload()

    线程安全：内部串行化 load / unload / generate。UI 必须把 load 和
    generate 放到 QThread，绝不能在主线程直接调用（会卡死界面）。
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        hardware: HardwareInfo | None = None,
        n_ctx: int | None = None,
        n_gpu_layers: int | None = None,
        n_threads: int | None = None,
        n_batch: int = 512,
        max_tokens: int = 512,
        llm_factory: Callable[..., Any] | None = None,
        metadata_reader: Callable[[str | Path], Mapping[str, Any]] | None = None,
    ) -> None:
        self._model_path = Path(model_path).expanduser() if model_path else None
        self._hardware = hardware
        self._n_ctx = n_ctx
        self._n_gpu_layers = n_gpu_layers
        self._n_threads = n_threads
        self._n_batch = n_batch
        self._max_tokens = max(1, int(max_tokens))
        self._llm_factory = llm_factory
        self._metadata_reader = metadata_reader or read_gguf_metadata

        self._llm: Any | None = None
        self._info: EngineInfo | None = None
        self._lock = threading.RLock()
        self._generation_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False

    # ---------- 属性 ----------

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._llm is not None

    @property
    def info(self) -> EngineInfo | None:
        with self._lock:
            return self._info

    @property
    def model_path(self) -> Path | None:
        with self._lock:
            return self._model_path

    @model_path.setter
    def model_path(self, value: str | Path | None) -> None:
        self._model_path = Path(value).expanduser() if value else None

    def set_hardware(self, hardware: HardwareInfo | None) -> None:
        """扫描完成后回填硬件；只影响下一次加载。"""
        self._hardware = hardware

    def _backend_supports_gpu(self, llama_cpp: Any) -> bool:
        if not bool(getattr(self._hardware, "has_cuda", False)):
            return False
        checker = getattr(llama_cpp, "llama_supports_gpu_offload", None)
        if not callable(checker):
            return False
        try:
            return bool(checker())
        except Exception:  # noqa: BLE001 - 查询失败按 CPU 处理
            return False

    # ---------- 加载 / 卸载 ----------

    def load(self, model_path: str | Path | None = None) -> EngineInfo:
        """加载模型；重复加载同一路径会直接复用。"""
        target = Path(model_path).expanduser() if model_path else self._model_path
        if target is None:
            raise EngineLoadError("未指定 GGUF 模型路径")
        if not target.is_file():
            raise EngineLoadError(f"模型文件不存在：{target}")
        if target.suffix.lower() != ".gguf":
            raise EngineLoadError(f"只支持 .gguf 模型文件：{target}")

        with self._lock:
            if self._closed:
                raise EngineLoadError("推理引擎已关闭")
            if (
                self._llm is not None
                and self._info is not None
                and self._info.model_path == target.resolve()
            ):
                return self._info

        # 先卸载旧模型，避免两个模型同时占显存。
        self.unload()

        try:
            metadata = dict(self._metadata_reader(target))
        except Exception:
            metadata = {}

        llama_cpp = _import_llama()
        backend_supported = self._backend_supports_gpu(llama_cpp)
        plan = plan_inference(
            self._hardware,
            target.stat().st_size,
            metadata,
            gpu_offload_supported=backend_supported,
            n_gpu_layers=self._n_gpu_layers,
            n_ctx=self._n_ctx,
            n_threads=self._n_threads,
            n_batch=self._n_batch,
        )

        factory = self._llm_factory or getattr(llama_cpp, "Llama", None)
        if not callable(factory):
            raise EngineUnavailableError(f"{_INSTALL_HINT}\n\nllama_cpp.Llama 不可用")

        kwargs: dict[str, Any] = {
            "model_path": str(target),
            "n_gpu_layers": plan.n_gpu_layers,
            "n_ctx": plan.n_ctx,
            "n_threads": plan.n_threads,
            "n_batch": plan.n_batch,
            "verbose": False,
            "use_mmap": True,
            "use_mlock": False,
        }

        started = time.perf_counter()
        try:
            llm = factory(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 原生层异常类型不固定
            raise EngineLoadError(_friendly_load_error(exc)) from exc
        elapsed = time.perf_counter() - started

        resolved = target.resolve()
        info = EngineInfo(
            model_path=resolved,
            model_name=resolved.stem,
            plan=plan,
            load_seconds=elapsed,
            backend_supported=backend_supported,
        )
        with self._lock:
            self._llm = llm
            self._info = info
            self._model_path = resolved
            self._closed = False
        return info

    def unload(self) -> None:
        """卸载模型并释放显存；生成过程中调用会等待生成结束。"""
        with self._generation_lock:
            with self._lock:
                llm = self._llm
                self._llm = None
                self._info = None
            if llm is not None:
                close = getattr(llm, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001 - 卸载失败不应阻止退出
                        pass

    def close(self) -> None:
        self._closed = True
        self.stop()
        self.unload()

    # ---------- 生成 ----------

    def stop(self) -> None:
        """请求停止当前生成；下一个 token 到达时结束。"""
        self._stop_event.set()

    def _snapshot(self) -> tuple[Any, EngineInfo]:
        with self._lock:
            if self._llm is None or self._info is None:
                raise EngineNotLoadedError("尚未加载模型，请先选择并加载 GGUF 模型")
            return self._llm, self._info

    def generate(
        self,
        prompt: str,
        stream: bool = True,
        *,
        messages: Sequence[Mapping[str, str]] | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        system_prompt: str | None = None,
    ) -> Iterator[str] | str:
        """生成文本。

        - ``stream=True`` 返回逐块迭代器；``stream=False`` 返回完整字符串。
        - ``messages`` 非空时走模型的 chat template（推荐，多轮对话要用它）；
          为空时按原始 completion 处理 ``prompt``。
        - ``system_prompt`` 非空时，会以 ``[系统指令]...[/系统指令]`` 包裹后
          放到对话最前面（优先于普通 system message）。
        """
        llm, _info = self._snapshot()
        limit = self._max_tokens if max_tokens is None else max(1, int(max_tokens))

        if not stream:
            return "".join(
                self._stream_impl(
                    llm,
                    prompt,
                    messages=messages,
                    max_tokens=limit,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    system_prompt=system_prompt,
                )
            )
        return self._stream_impl(
            llm,
            prompt,
            messages=messages,
            max_tokens=limit,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            system_prompt=system_prompt,
        )

    def _stream_impl(
        self,
        llm: Any,
        prompt: str,
        *,
        messages: Sequence[Mapping[str, str]] | None,
        max_tokens: int,
        temperature: float,
        top_p: float,
        stop: Sequence[str] | None,
        system_prompt: str | None = None,
    ) -> Iterator[str]:
        with self._generation_lock:
            self._stop_event.clear()
            options: dict[str, Any] = {
                "max_tokens": max_tokens,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "stream": True,
            }
            if stop:
                options["stop"] = list(stop)

            persona_block = format_system_prompt(system_prompt)
            effective_messages = list(messages or ())
            if persona_block:
                if effective_messages:
                    first = dict(effective_messages[0])
                    if first.get("role") == "system":
                        first["content"] = (
                            f"{persona_block}\n\n{first.get('content', '')}"
                        )
                        effective_messages[0] = first
                    else:
                        effective_messages.insert(
                            0,
                            {"role": "system", "content": persona_block},
                        )
                else:
                    prompt = (
                        f"{persona_block}\n\n{prompt}"
                        if prompt
                        else persona_block
                    )

            use_chat = bool(effective_messages)
            chat_template = ""
            metadata = getattr(llm, "metadata", None)
            if isinstance(metadata, Mapping):
                chat_template = str(metadata.get("tokenizer.chat_template") or "")
            try:
                if use_chat and chat_template:
                    output = llm.create_chat_completion(
                        messages=effective_messages, **options
                    )
                elif use_chat:
                    # 没有 chat template 的 base 模型：退化为朴素对话格式。
                    rendered = "\n".join(
                        f"{item.get('role', 'user')}: {item.get('content', '')}"
                        for item in effective_messages
                    )
                    output = llm.create_completion(
                        prompt=f"{rendered}\nassistant:", **options
                    )
                else:
                    output = llm.create_completion(prompt=prompt, **options)

                for chunk in output:
                    if self._stop_event.is_set():
                        break
                    text = _chunk_text(chunk, chat=use_chat and bool(chat_template))
                    if text:
                        yield text
            except Exception as exc:  # noqa: BLE001 - 原生层异常类型不固定
                raise EngineGenerationError(_friendly_generate_error(exc)) from exc

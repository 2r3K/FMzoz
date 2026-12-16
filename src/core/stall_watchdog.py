r"""实验室真实子进程的静默超时监测（紧急卡死制动）。

设计目标
--------
- 只监测“是否长时间没有任何 stdout/stderr 输出”，不按任务总时长判断；
  持续打印日志的长任务不会被误杀；
- 监测在后台 daemon 线程中运行，不阻塞 UI / 主流程；
- 触发后先在终端给出警告，再尝试安全终止子进程；由调用方负责清理线程并
  返回明确的“紧急制动中断”错误；
- 关闭制动时不创建监测线程，只由调用方输出一条说明。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

__all__ = [
    "DEFAULT_STALL_TIMEOUT_SECONDS",
    "EMERGENCY_BRAKE_DISABLED_MESSAGE",
    "EMERGENCY_BRAKE_INTERRUPTED_MESSAGE",
    "StallWatchdog",
    "emergency_brake_interrupted_message",
    "emergency_brake_warning",
    "format_timeout_seconds",
]

DEFAULT_STALL_TIMEOUT_SECONDS = 120.0
EMERGENCY_BRAKE_DISABLED_MESSAGE = (
    "紧急制动已关闭，任务将等待至自行结束或手动中止"
)
EMERGENCY_BRAKE_INTERRUPTED_MESSAGE = (
    "任务因疑似卡死已被紧急制动中断"
)


def format_timeout_seconds(value: float) -> str:
    """把阈值格式化为终端文案，整数秒不带小数点。"""
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:g}"


def emergency_brake_warning(timeout_seconds: float) -> str:
    return (
        f"检测到任务超过 {format_timeout_seconds(timeout_seconds)} "
        "秒无输出，正在尝试安全中断…"
    )


def emergency_brake_interrupted_message(timeout_seconds: float) -> str:
    return (
        f"{EMERGENCY_BRAKE_INTERRUPTED_MESSAGE}：检测到任务超过 "
        f"{format_timeout_seconds(timeout_seconds)} 秒无输出"
    )


class StallWatchdog:
    """在后台线程中检测子进程是否静默超时。"""

    def __init__(
        self,
        process: Any,
        *,
        timeout_seconds: float = DEFAULT_STALL_TIMEOUT_SECONDS,
        on_warning: Callable[[str], None] | None = None,
        on_timeout: Callable[[], None] | None = None,
        terminate: Callable[[Any], None] | None = None,
        check_interval: float = 0.05,
    ) -> None:
        self._process = process
        self._timeout = max(0.001, float(timeout_seconds))
        self._on_warning = on_warning
        self._on_timeout = on_timeout
        self._terminate = terminate or self._default_terminate
        self._check_interval = max(0.01, float(check_interval))
        self._lock = threading.Lock()
        self._last_activity = time.monotonic()
        self._stop = threading.Event()
        self._triggered = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def triggered(self) -> bool:
        return self._triggered.is_set()

    @property
    def timeout_seconds(self) -> float:
        return self._timeout

    def touch(self) -> None:
        """任一行 stdout/stderr 到达时刷新“最后活动”时间。"""
        with self._lock:
            self._last_activity = time.monotonic()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run,
            name="fmzoz-stall-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, float(timeout)))

    def _run(self) -> None:
        while not self._stop.wait(self._check_interval):
            if self._triggered.is_set():
                return
            try:
                if self._process.poll() is not None:
                    return
            except Exception:  # noqa: BLE001 - 假进程可能没有 poll
                pass
            with self._lock:
                last = self._last_activity
            if time.monotonic() - last < self._timeout:
                continue
            if self._triggered.is_set():
                return
            self._triggered.set()
            warning = emergency_brake_warning(self._timeout)
            try:
                if self._on_warning is not None:
                    self._on_warning(warning)
            except Exception:  # noqa: BLE001 - 回调异常不能阻止清理
                pass
            try:
                self._terminate(self._process)
            except Exception:  # noqa: BLE001 - 终止失败也交给主流程清理
                pass
            try:
                if self._on_timeout is not None:
                    self._on_timeout()
            except Exception:  # noqa: BLE001
                pass
            return

    @staticmethod
    def _default_terminate(process: Any) -> None:
        try:
            process.terminate()
        except Exception:  # noqa: BLE001
            pass
        try:
            process.wait(timeout=5)
            return
        except Exception:  # noqa: BLE001
            pass
        try:
            process.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            process.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass

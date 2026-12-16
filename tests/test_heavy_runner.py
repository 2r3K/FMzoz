"""V2.1.0 重型训练 Popen 调度与实时日志测试。"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from src.core.heavy_runner import (
    HeavyTrainingCancelled,
    HeavyTrainingConfig,
    HeavyTrainingEmergencyBrake,
    HeavyTrainingError,
    HeavyTrainingRunner,
)
from src.core.runtime_manager import RuntimeManager
from src.core.stall_watchdog import (
    EMERGENCY_BRAKE_DISABLED_MESSAGE,
    emergency_brake_interrupted_message,
    emergency_brake_warning,
)


def _fake_dlc(tmp_path: Path, body: str) -> Path:
    engine = tmp_path / "HeavyDLC"
    (engine / "python_env").mkdir(parents=True)
    (engine / "python_env" / "python.exe").write_bytes(b"MZ")
    (engine / "trainer_worker.py").write_text(body, encoding="utf-8")
    (engine / "runtime_manifest.json").write_text(
        '{"version":"2.1.0-test","components":["torch","peft"]}',
        encoding="utf-8",
    )
    return engine


def _config(tmp_path: Path) -> HeavyTrainingConfig:
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    dataset = tmp_path / "dataset"
    dataset.mkdir(exist_ok=True)
    return HeavyTrainingConfig(
        task="instruction",
        model_path=str(model),
        dataset_dir=str(dataset),
        output_dir=str(tmp_path / "out"),
        lora_rank=16,
    )


def test_popen_streams_fake_worker_output(tmp_path: Path) -> None:
    body = (
        "import sys, time\n"
        "print('正在初始化 PyTorch...', flush=True)\n"
        "time.sleep(0.05)\n"
        "print('torch=2.5.0 cuda=True', flush=True)\n"
        "time.sleep(0.05)\n"
        "print('训练完成', flush=True)\n"
    )
    engine = _fake_dlc(tmp_path, body)
    runner = HeavyTrainingRunner(python_executable=sys.executable)
    lines: list[str] = []

    code = runner.run(
        engine,
        _config(tmp_path),
        on_output=lines.append,
    )

    assert code == 0
    assert lines == [
        "正在初始化 PyTorch...",
        "torch=2.5.0 cuda=True",
        "训练完成",
    ]
    command = runner.build_command(engine, _config(tmp_path))
    assert command[1].endswith("trainer_worker.py")
    assert command[2] == "--task"
    assert "instruction" in command


def test_nonzero_worker_exit_is_reported(tmp_path: Path) -> None:
    body = (
        "import sys\n"
        "print('正在初始化 PyTorch...', flush=True)\n"
        "print('ImportError: no torch', file=sys.stderr, flush=True)\n"
        "raise SystemExit(3)\n"
    )
    engine = _fake_dlc(tmp_path, body)
    runner = HeavyTrainingRunner(python_executable=sys.executable)
    lines: list[str] = []

    with pytest.raises(HeavyTrainingError, match="退出码：3"):
        runner.run(
            engine,
            _config(tmp_path),
            on_output=lines.append,
        )
    assert "正在初始化 PyTorch..." in lines
    assert any("ImportError" in line for line in lines)


def test_cancel_terminates_silent_child_without_waiting_for_output(
    tmp_path: Path,
) -> None:
    body = (
        "import time\n"
        "print('训练已启动', flush=True)\n"
        "time.sleep(30)\n"
    )
    engine = _fake_dlc(tmp_path, body)
    runner = HeavyTrainingRunner(python_executable=sys.executable)
    cancel = threading.Event()
    lines: list[str] = []
    started = time.monotonic()

    def request_cancel() -> None:
        time.sleep(0.3)
        cancel.set()

    pthread = threading.Thread(target=request_cancel, daemon=True)
    pthread.start()
    with pytest.raises(HeavyTrainingCancelled):
        runner.run(
            engine,
            _config(tmp_path),
            on_output=lines.append,
            cancel_event=cancel,
        )
    elapsed = time.monotonic() - started

    assert "训练已启动" in lines
    assert elapsed < 10.0


def test_emergency_brake_does_not_interrupt_continuous_output(
    tmp_path: Path,
) -> None:
    body = (
        "import time\n"
        "for i in range(8):\n"
        "    print(f'tick {i}', flush=True)\n"
        "    time.sleep(0.2)\n"
    )
    engine = _fake_dlc(tmp_path, body)
    runner = HeavyTrainingRunner(
        python_executable=sys.executable,
        emergency_brake=True,
        stall_timeout_seconds=1.0,
    )
    lines: list[str] = []

    code = runner.run(engine, _config(tmp_path), on_output=lines.append)

    assert code == 0
    assert any(line.startswith("tick ") for line in lines)
    assert not any("正在尝试安全中断" in line for line in lines)


def test_emergency_brake_interrupts_silent_worker(
    tmp_path: Path,
) -> None:
    body = (
        "import time\n"
        "print('训练已启动', flush=True)\n"
        "time.sleep(30)\n"
    )
    engine = _fake_dlc(tmp_path, body)
    runner = HeavyTrainingRunner(
        python_executable=sys.executable,
        emergency_brake=True,
        stall_timeout_seconds=0.4,
    )
    lines: list[str] = []

    with pytest.raises(HeavyTrainingEmergencyBrake) as caught:
        runner.run(engine, _config(tmp_path), on_output=lines.append)

    text = str(caught.value)
    assert "任务因疑似卡死已被紧急制动中断" in text
    assert text == emergency_brake_interrupted_message(0.4)
    assert emergency_brake_warning(0.4) in lines
    assert not any(
        thread.name == "fmzoz-stall-watchdog" and thread.is_alive()
        for thread in threading.enumerate()
    )


def test_emergency_brake_disabled_waits_for_worker_and_prints_notice(
    tmp_path: Path,
) -> None:
    body = (
        "import time\n"
        "print('训练已启动', flush=True)\n"
        "time.sleep(0.8)\n"
        "print('训练自行结束', flush=True)\n"
    )
    engine = _fake_dlc(tmp_path, body)
    runner = HeavyTrainingRunner(
        python_executable=sys.executable,
        emergency_brake=False,
        stall_timeout_seconds=0.2,
    )
    lines: list[str] = []

    code = runner.run(engine, _config(tmp_path), on_output=lines.append)

    assert code == 0
    assert EMERGENCY_BRAKE_DISABLED_MESSAGE in lines
    assert "训练自行结束" in lines
    assert not any("正在尝试安全中断" in line for line in lines)

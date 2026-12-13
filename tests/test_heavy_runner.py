"""V2.0.0 重型训练 Popen 调度与实时日志测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.core.heavy_runner import (
    HeavyTrainingConfig,
    HeavyTrainingError,
    HeavyTrainingRunner,
)
from src.core.runtime_manager import RuntimeManager


def _fake_dlc(tmp_path: Path, body: str) -> Path:
    engine = tmp_path / "HeavyDLC"
    (engine / "python_env").mkdir(parents=True)
    (engine / "python_env" / "python.exe").write_bytes(b"MZ")
    (engine / "trainer_worker.py").write_text(body, encoding="utf-8")
    (engine / "runtime_manifest.json").write_text(
        '{"version":"2.0.0-test","components":["torch","peft"]}',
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

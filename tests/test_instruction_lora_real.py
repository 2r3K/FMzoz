"""V2.2.0 指令微调真实 LoRA 子进程链路测试。

覆盖：Popen 流式日志、参数传递、成功 adapter 校验、中止子进程、
训练失败中文提示、缺少 python_env/heavy_worker.py/DLC 的明确错误。
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.fine_tuner import (
    InstructionFineTuneCancelled,
    InstructionFineTuneError,
    InstructionFineTuningJob,
    MODE_MOCK,
)
from src.core.runtime_manager import RuntimeManager


def _model_dir(tmp_path: Path) -> Path:
    model = tmp_path / "Qwen2-1.5B"
    model.mkdir(parents=True, exist_ok=True)
    (model / "config.json").write_text(
        '{"model_type": "qwen2"}', encoding="utf-8"
    )
    return model


def _dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "instructions"
    dataset.mkdir(parents=True, exist_ok=True)
    (dataset / "train.jsonl").write_text(
        '{"instruction": "hello", "response": "hi"}\n'
        '{"prompt": "1+1", "completion": "2"}\n',
        encoding="utf-8",
    )
    return dataset


def _worker_body() -> str:
    return r'''
import argparse
import json
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
for name in (
    "--task", "--model_path", "--dataset_dir", "--output_dir",
    "--lora_rank", "--epochs", "--learning_rate", "--batch_size",
    "--max_length",
):
    parser.add_argument(name)
parser.add_argument("--load_in_4bit", action="store_true")
args, _unknown = parser.parse_known_args()
out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "args.json").write_text(
    json.dumps(vars(args), ensure_ascii=False), encoding="utf-8"
)
print("[heavy] 正在初始化 PyTorch...", flush=True)
print("[heavy][train] step=1/2 epoch=0.50 loss=1.234567 lr=0.0001", flush=True)
time.sleep(0.05)
print("[heavy][train] step=2/2 epoch=1.00 loss=0.987654 lr=0.0001", flush=True)
time.sleep(0.05)
print("[heavy] 保存 LoRA adapter...", flush=True)
(out / "adapter_config.json").write_text(
    '{"r": 16, "peft_type": "LORA"}', encoding="utf-8"
)
(out / "adapter_model.safetensors").write_bytes(b"fake-adapter")
print("[heavy] 训练完成", flush=True)
'''


def _dlc(
    tmp_path: Path,
    body: str | None,
    *,
    python_env: bool = True,
    python_exe: bool = False,
) -> Path:
    root = tmp_path / "HeavyDLC"
    root.mkdir(parents=True, exist_ok=True)
    if python_env:
        (root / "python_env").mkdir(exist_ok=True)
    if python_exe:
        (root / "python_env" / "python.exe").write_bytes(b"MZ")
    if body is not None:
        (root / "heavy_worker.py").write_text(body, encoding="utf-8")
    return root


def _job(
    tmp_path: Path,
    *,
    model: Path | None = None,
    dataset: Path | None = None,
    dlc: Path | None = None,
    output: Path | None = None,
    **overrides,
) -> InstructionFineTuningJob:
    values = dict(
        base_model_path=str(model or _model_dir(tmp_path)),
        dataset_dir=str(dataset or _dataset(tmp_path)),
        output_dir=str(output or (tmp_path / "output")),
        lora_rank=16,
        learning_rate=1e-4,
        epochs=2,
        mode=MODE_MOCK,
        force_real=True,
        dlc_path=str(dlc or ""),
        python_executable=sys.executable,
        duration_seconds=0.0,
        batch_size=1,
        max_length=64,
    )
    values.update(overrides)
    return InstructionFineTuningJob(**values)


def test_real_lora_streams_logs_and_writes_adapter(tmp_path: Path) -> None:
    dlc = _dlc(tmp_path, _worker_body())
    output = tmp_path / "adapter-output"
    logs: list[str] = []
    progress: list[int] = []

    def on_progress(percent: int, message: str) -> None:
        progress.append(percent)
        if message:
            logs.append(message)

    result = _job(
        tmp_path,
        dlc=dlc,
        output=output,
        load_in_4bit=True,
    ).run(on_progress=on_progress)

    assert result == output
    assert (output / "adapter_config.json").is_file()
    assert (output / "adapter_model.safetensors").read_bytes() == (
        b"fake-adapter"
    )
    assert logs[0] == "正在启动真实指令微调（LoRA）…"
    assert any("loss=1.234567" in line for line in logs)
    assert any("loss=0.987654" in line for line in logs)
    assert any("step=2/2" in line for line in logs)
    assert progress[0] == 2
    assert progress[-1] == 100

    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == "instruction"
    assert received["lora_rank"] == "16"
    assert received["epochs"] == "2"
    assert received["learning_rate"] == "0.0001"
    assert received["load_in_4bit"] is True
    assert received["model_path"] == str(_model_dir(tmp_path))
    assert received["dataset_dir"] == str(_dataset(tmp_path))


def test_real_lora_cancel_terminates_child_process(tmp_path: Path) -> None:
    body = r'''
import argparse
from pathlib import Path
import time

parser = argparse.ArgumentParser()
for name in (
    "--task", "--model_path", "--dataset_dir", "--output_dir",
    "--lora_rank", "--epochs", "--learning_rate", "--batch_size",
    "--max_length",
):
    parser.add_argument(name)
args, _unknown = parser.parse_known_args()
print("[heavy][train] step=1/2 epoch=0.50 loss=0.500000", flush=True)
time.sleep(30)
out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "adapter_config.json").write_text("{}", encoding="utf-8")
(out / "adapter_model.safetensors").write_bytes(b"too-late")
'''
    dlc = _dlc(tmp_path, body)
    cancel = threading.Event()
    output = tmp_path / "cancelled"

    def on_progress(percent: int, message: str) -> None:
        del percent
        if "step=1/2" in message:
            cancel.set()

    started = time.monotonic()
    with pytest.raises(InstructionFineTuneCancelled):
        _job(tmp_path, dlc=dlc, output=output).run(
            on_progress=on_progress, cancel_event=cancel
        )
    elapsed = time.monotonic() - started

    assert elapsed < 10.0
    assert not (output / "adapter_config.json").exists()
    assert not (output / "adapter_model.safetensors").exists()


def test_real_lora_failure_reports_chinese_error(tmp_path: Path) -> None:
    body = r'''
import sys
print("[heavy] 正在初始化 PyTorch...", flush=True)
print("[heavy][ERROR] 显存不足（CUDA out of memory）", file=sys.stderr, flush=True)
raise SystemExit(3)
'''
    dlc = _dlc(tmp_path, body)
    logs: list[str] = []

    with pytest.raises(InstructionFineTuneError) as caught:
        _job(tmp_path, dlc=dlc, output=tmp_path / "failed").run(
            on_progress=lambda percent, message: (
                logs.append(message) if message else None
            )
        )

    message = str(caught.value)
    assert "真实指令微调失败" in message
    assert "显存不足" in message
    assert "退出码：3" in message
    assert any("显存不足" in line for line in logs)


def test_real_lora_success_without_adapter_is_rejected(
    tmp_path: Path,
) -> None:
    body = r'''
print("[heavy] 训练完成", flush=True)
'''
    dlc = _dlc(tmp_path, body)
    output = tmp_path / "missing-adapter"

    with pytest.raises(InstructionFineTuneError) as caught:
        _job(tmp_path, dlc=dlc, output=output).run()

    message = str(caught.value)
    assert "缺少 LoRA adapter 文件" in message
    assert "adapter_config.json" in message


def test_real_lora_missing_python_env_has_explicit_error(
    tmp_path: Path,
) -> None:
    dlc = _dlc(tmp_path, _worker_body(), python_env=False)
    with pytest.raises(InstructionFineTuneError) as caught:
        _job(
            tmp_path,
            dlc=dlc,
            python_executable="",
        ).run()
    assert "缺少重型训练 Python 环境" in str(caught.value)
    assert "python_env\\python.exe" in str(caught.value)


def test_real_lora_missing_worker_has_explicit_error(
    tmp_path: Path,
) -> None:
    dlc = _dlc(
        tmp_path,
        None,
        python_env=True,
        python_exe=True,
    )
    with pytest.raises(InstructionFineTuneError) as caught:
        _job(tmp_path, dlc=dlc, python_executable="").run()
    assert "缺少训练脚本 heavy_worker.py" in str(caught.value)


def test_real_lora_without_dlc_has_explicit_error(tmp_path: Path) -> None:
    runtime = RuntimeManager(state_path=tmp_path / "runtime.json")
    with pytest.raises(InstructionFineTuneError) as caught:
        _job(
            tmp_path,
            dlc=None,
            python_executable="",
            runtime_manager=runtime,
        ).run()
    assert "未找到重型训练 DLC" in str(caught.value)


def test_imported_all_in_one_dlc_runs_real_instruction_lora(
    tmp_path: Path,
) -> None:
    dlc = _dlc(tmp_path, _worker_body(), python_exe=True)
    (dlc / "llama-quantize.exe").write_bytes(b"MZfake")
    (dlc / "heavy_task.py").write_text(
        "print('tasks')\n", encoding="utf-8"
    )
    (dlc / "runtime_manifest.json").write_text(
        json.dumps(
            {
                "name": "FMzoz All-in-One Test DLC",
                "version": "2.3.1-test",
                "type": "all_in_one",
                "capabilities": ["quantize", "train"],
                "components": [
                    "llama-quantize.exe",
                    "python_env",
                    "heavy_worker.py",
                    "heavy_task.py",
                ],
            }
        ),
        encoding="utf-8",
    )

    def fake_runner(command, **kwargs):
        return SimpleNamespace(
            returncode=0, stdout="True\n", stderr=""
        )

    manager = RuntimeManager(
        state_path=tmp_path / "runtime.json",
        subprocess_runner=fake_runner,
    )
    assert manager.import_engine_dir(dlc) is True
    status = manager.detect()
    assert status.all_in_one is True
    assert status.llama_quantize == dlc / "llama-quantize.exe"
    assert status.heavy_training is True
    assert status.heavy_verified is True

    output = tmp_path / "allinone-lora"
    result = _job(
        tmp_path,
        dlc=None,
        output=output,
        runtime_manager=manager,
    ).run()

    assert result == output
    assert (output / "adapter_config.json").is_file()
    assert (output / "adapter_model.safetensors").is_file()
    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == "instruction"
    assert received["output_dir"] == str(output)


def test_emergency_brake_interrupts_instruction_job(
    tmp_path: Path,
) -> None:
    body = (
        "import time\n"
        "print('指令微调已启动', flush=True)\n"
        "time.sleep(30)\n"
    )
    dlc = _dlc(tmp_path, body, python_exe=True)
    job = _job(tmp_path, dlc=dlc)
    job.stall_timeout_seconds = 0.4
    logs: list[str] = []

    with pytest.raises(InstructionFineTuneError) as caught:
        job.run(
            on_progress=lambda percent, message: (
                logs.append(message) if message else None
            )
        )

    assert "任务因疑似卡死已被紧急制动中断" in str(caught.value)
    assert any("检测到任务超过" in line for line in logs)
    assert not (tmp_path / "output" / "adapter_config.json").exists()

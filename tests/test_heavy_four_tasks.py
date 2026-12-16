"""V2.3.0 蒸馏/剪枝/全量微调/向量微调真实子进程链路测试。

使用只用标准库的假 ``heavy_worker.py`` 覆盖：
- Popen 流式输出与 Job 成功路径；
- 任务参数透传到子进程；
- 取消时终止子进程；
- 非零退出码与中文错误；
- 缺少 DLC / python_env / heavy_worker.py 时绝不回退 Mock。
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

from src.core.distiller import (
    DistillationCancelled,
    DistillationError,
    DistillationJob,
)
from src.core.fine_tuner import (
    EmbeddingFineTuneCancelled,
    EmbeddingFineTuneError,
    EmbeddingFineTuningJob,
    FullFineTuneCancelled,
    FullFineTuneError,
    FullFineTuningJob,
)
from src.core.pruner import (
    PruningCancelled,
    PruningError,
    PruningJob,
)
from src.core.runtime_manager import RuntimeManager

CASES = ("distill", "prune", "full_finetune", "embedding")
LABELS = {
    "distill": "蒸馏",
    "prune": "剪枝",
    "full_finetune": "全量微调",
    "embedding": "向量微调",
}
ERROR_CLASSES = {
    "distill": DistillationError,
    "prune": PruningError,
    "full_finetune": FullFineTuneError,
    "embedding": EmbeddingFineTuneError,
}
CANCEL_CLASSES = {
    "distill": DistillationCancelled,
    "prune": PruningCancelled,
    "full_finetune": FullFineTuneCancelled,
    "embedding": EmbeddingFineTuneCancelled,
}
START_MESSAGES = {
    "distill": "正在启动真实模型蒸馏…",
    "prune": "正在启动真实模型剪枝…",
    "full_finetune": "正在启动真实全量微调…",
    "embedding": "正在启动真实向量微调…",
}


def _worker_body() -> str:
    return r'''
import argparse
import json
import os
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
for name in (
    "--task", "--model_path", "--dataset_dir", "--output_dir",
    "--teacher_model_path", "--student_model_path", "--strategy",
    "--temperature", "--alpha", "--pruning_method", "--target_sparsity",
    "--precision", "--base_embedding_model", "--epochs",
    "--learning_rate", "--batch_size", "--max_length",
):
    parser.add_argument(name)
args, _unknown = parser.parse_known_args()
out = Path(args.output_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "args.json").write_text(
    json.dumps(vars(args), ensure_ascii=False), encoding="utf-8"
)
behavior = os.environ.get("FMZOZ_FAKE_BEHAVIOR", "success")
print("[heavy] 模拟子进程已启动", flush=True)
if behavior == "fail":
    print("[heavy][ERROR] 模拟训练失败", file=sys.stderr, flush=True)
    raise SystemExit(3)
if behavior == "cancel":
    print(
        f"[heavy][{args.task}] step=1/10 epoch=0.10 loss=0.500000 "
        "lr=0.0001",
        flush=True,
    )
    time.sleep(30)
    raise SystemExit(0)
if behavior == "silent":
    print("[heavy] 模拟卡死：长时间无输出", flush=True)
    time.sleep(30)
    raise SystemExit(0)
print(
    f"[heavy][{args.task}] step=1/2 epoch=0.50 loss=1.234567 lr=0.00005",
    flush=True,
)
time.sleep(0.03)
print(
    f"[heavy][{args.task}] step=2/2 epoch=1.00 loss=0.987654 lr=0.00005",
    flush=True,
)
if args.task == "embedding":
    (out / "modules.json").write_text("[]", encoding="utf-8")
    (out / "config_sentence_transformers.json").write_text(
        "{}", encoding="utf-8"
    )
    module_dir = out / "0_Transformer"
    module_dir.mkdir(exist_ok=True)
    (module_dir / "model.safetensors").write_bytes(b"fake-st-weights")
else:
    (out / "config.json").write_text(
        '{"model_type": "qwen2"}', encoding="utf-8"
    )
    (out / "pytorch_model.bin").write_bytes(b"fake-weights")
print("[heavy] 保存模型...", flush=True)
print("[heavy] 训练完成", flush=True)
'''


def _write_model_dir(root: Path, name: str) -> Path:
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        '{"model_type": "qwen2"}', encoding="utf-8"
    )
    (path / "pytorch_model.bin").write_bytes(b"base-weights")
    return path


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    root.mkdir(exist_ok=True)
    (root / "train.jsonl").write_text(
        '{"text": "hello"}\n{"text": "world"}\n', encoding="utf-8"
    )
    return root


@pytest.mark.parametrize("case", CASES)
def test_emergency_brake_interrupts_real_job(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FMZOZ_FAKE_BEHAVIOR", "silent")
    assets = _assets(tmp_path)
    dlc = _dlc(tmp_path)
    output = _output(case, tmp_path)
    job = _job(case, assets, tmp_path, dlc=dlc, output=output)
    job.stall_timeout_seconds = 0.4
    logs: list[str] = []

    with pytest.raises(ERROR_CLASSES[case]) as caught:
        job.run(
            on_progress=lambda percent, message: (
                logs.append(message) if message else None
            )
        )

    assert "任务因疑似卡死已被紧急制动中断" in str(caught.value)
    assert any("检测到任务超过" in line for line in logs)


def _assets(tmp_path: Path) -> dict[str, Path]:
    models = tmp_path / "models"
    teacher = _write_model_dir(models, "teacher-7B")
    student = _write_model_dir(models, "student-1B")
    base = _write_model_dir(models, "base-1B")
    embedding = _write_model_dir(models, "bge-small")
    (embedding / "modules.json").write_text("[]", encoding="utf-8")
    return {
        "teacher": teacher,
        "student": student,
        "base": base,
        "embedding": embedding,
        "dataset": _dataset(tmp_path),
    }


def _dlc(
    tmp_path: Path,
    *,
    body: str | None = None,
    python_env: bool = True,
    python_exe: bool = False,
    worker: bool = True,
) -> Path:
    root = tmp_path / "HeavyDLC"
    root.mkdir(parents=True, exist_ok=True)
    if python_env:
        (root / "python_env").mkdir(exist_ok=True)
    if python_exe:
        (root / "python_env" / "python.exe").write_bytes(b"MZ")
    if worker:
        (root / "heavy_worker.py").write_text(
            body if body is not None else _worker_body(), encoding="utf-8"
        )
    return root


def _job(
    case: str,
    assets: dict[str, Path],
    tmp_path: Path,
    *,
    dlc: Path | None,
    output: Path | None = None,
    python_executable: str = sys.executable,
):
    output = output or (tmp_path / f"{case}-output")
    common = {
        "output_dir": str(output),
        "mode": "real",
        "force_real": True,
        "dlc_path": str(dlc or ""),
        "python_executable": python_executable,
        "duration_seconds": 0.0,
    }
    if case == "distill":
        return DistillationJob(
            teacher_model_path=str(assets["teacher"]),
            student_model_path=str(assets["student"]),
            dataset_dir=str(assets["dataset"]),
            strategy="feature_alignment",
            temperature=2.5,
            alpha=0.7,
            learning_rate=5e-5,
            epochs=2,
            batch_size=1,
            max_length=64,
            **common,
        )
    if case == "prune":
        return PruningJob(
            input_model_path=str(assets["base"]),
            pruning_method="magnitude",
            target_sparsity=0.3,
            precision="auto",
            **common,
        )
    if case == "full_finetune":
        return FullFineTuningJob(
            base_model_path=str(assets["base"]),
            dataset_dir=str(assets["dataset"]),
            learning_rate=2e-5,
            epochs=2,
            batch_size=1,
            max_length=64,
            precision="auto",
            **common,
        )
    return EmbeddingFineTuningJob(
        base_embedding_model=str(assets["embedding"]),
        dataset_dir=str(assets["dataset"]),
        batch_size=8,
        epochs=2,
        learning_rate=2e-5,
        **common,
    )


def _output(case: str, tmp_path: Path) -> Path:
    return tmp_path / f"{case}-output"


def _assert_artifacts(case: str, output: Path) -> None:
    if case == "embedding":
        assert (output / "modules.json").is_file()
        assert (
            output / "0_Transformer" / "model.safetensors"
        ).read_bytes() == b"fake-st-weights"
    else:
        assert (output / "config.json").is_file()
        assert (output / "pytorch_model.bin").read_bytes() == b"fake-weights"


@pytest.mark.parametrize("case", CASES)
def test_real_task_streams_and_passes_arguments(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FMZOZ_FAKE_BEHAVIOR", "success")
    assets = _assets(tmp_path)
    dlc = _dlc(tmp_path)
    output = _output(case, tmp_path)
    logs: list[str] = []
    progress: list[int] = []

    def on_progress(percent: int, message: str) -> None:
        progress.append(percent)
        if message:
            logs.append(message)

    result = _job(case, assets, tmp_path, dlc=dlc, output=output).run(
        on_progress=on_progress
    )

    assert result == output
    _assert_artifacts(case, output)
    assert any(START_MESSAGES[case] in line for line in logs)
    assert any("step=1/2" in line and "1.234567" in line for line in logs)
    assert any("step=2/2" in line and "0.987654" in line for line in logs)
    assert progress[-1] == 100

    received = json.loads(
        (output / "args.json").read_text(encoding="utf-8")
    )
    assert received["task"] == case
    assert received["output_dir"] == str(output)
    if case == "distill":
        assert received["teacher_model_path"] == str(assets["teacher"])
        assert received["student_model_path"] == str(assets["student"])
        assert received["strategy"] == "feature_alignment"
        assert received["temperature"] == "2.5"
        assert received["alpha"] == "0.7"
        assert received["epochs"] == "2"
        assert received["learning_rate"] == "5e-05"
        assert received["batch_size"] == "1"
        assert received["max_length"] == "64"
    elif case == "prune":
        assert received["model_path"] == str(assets["base"])
        assert received["pruning_method"] == "magnitude"
        assert received["target_sparsity"] == "0.3"
        assert received["precision"] == "auto"
    elif case == "full_finetune":
        assert received["model_path"] == str(assets["base"])
        assert received["dataset_dir"] == str(assets["dataset"])
        assert received["epochs"] == "2"
        assert received["learning_rate"] == "2e-05"
        assert received["batch_size"] == "1"
        assert received["max_length"] == "64"
        assert received["precision"] == "auto"
    else:
        assert received["base_embedding_model"] == str(assets["embedding"])
        assert received["dataset_dir"] == str(assets["dataset"])
        assert received["batch_size"] == "8"
        assert received["epochs"] == "2"
        assert received["learning_rate"] == "2e-05"


@pytest.mark.parametrize("case", CASES)
def test_real_task_cancel_terminates_child_process(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FMZOZ_FAKE_BEHAVIOR", "cancel")
    assets = _assets(tmp_path)
    dlc = _dlc(tmp_path)
    output = _output(case, tmp_path)
    cancel = threading.Event()
    logs: list[str] = []

    def on_progress(percent: int, message: str) -> None:
        del percent
        if message:
            logs.append(message)
        if message and "step=1/10" in message:
            cancel.set()

    started = time.monotonic()
    with pytest.raises(CANCEL_CLASSES[case]):
        _job(case, assets, tmp_path, dlc=dlc, output=output).run(
            on_progress=on_progress, cancel_event=cancel
        )
    elapsed = time.monotonic() - started

    assert elapsed < 10.0
    assert cancel.is_set()
    assert any("step=1/10" in line for line in logs)
    assert not (output / "config.json").exists()
    assert not (output / "modules.json").exists()


@pytest.mark.parametrize("case", CASES)
def test_real_task_failure_reports_chinese_error(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FMZOZ_FAKE_BEHAVIOR", "fail")
    assets = _assets(tmp_path)
    dlc = _dlc(tmp_path)
    output = _output(case, tmp_path)
    logs: list[str] = []

    with pytest.raises(ERROR_CLASSES[case]) as caught:
        _job(case, assets, tmp_path, dlc=dlc, output=output).run(
            on_progress=lambda percent, message: (
                logs.append(message) if message else None
            )
        )

    message = str(caught.value)
    assert f"真实{LABELS[case]}失败" in message
    assert "模拟训练失败" in message
    assert "退出码：3" in message
    assert any("模拟训练失败" in line for line in logs)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("missing", ["dlc", "python_env", "worker"])
def test_missing_heavy_component_never_falls_back_to_mock(
    case: str,
    missing: str,
    tmp_path: Path,
) -> None:
    assets = _assets(tmp_path)
    if missing == "dlc":
        dlc = None
        python_executable = ""
        runtime_manager = RuntimeManager(
            state_path=tmp_path / "missing-runtime.json"
        )
    elif missing == "python_env":
        dlc = _dlc(tmp_path, python_env=False)
        python_executable = ""
        runtime_manager = None
    else:
        dlc = _dlc(
            tmp_path, python_env=True, python_exe=True, worker=False
        )
        python_executable = ""
        runtime_manager = None
    output = _output(case, tmp_path)
    job = _job(
        case,
        assets,
        tmp_path,
        dlc=dlc,
        output=output,
        python_executable=python_executable,
    )
    if runtime_manager is not None:
        job.runtime_manager = runtime_manager

    with pytest.raises(ERROR_CLASSES[case]) as caught:
        job.run()

    message = str(caught.value)
    if missing == "dlc":
        assert "未找到重型训练 DLC" in message
    elif missing == "python_env":
        assert "缺少重型训练 Python 环境" in message
        assert "python_env\\python.exe" in message
    else:
        assert "缺少训练脚本 heavy_worker.py" in message
    assert not (output / "config.json").exists()
    assert not (output / "modules.json").exists()

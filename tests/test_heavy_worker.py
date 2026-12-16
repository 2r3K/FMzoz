"""V2.2.0 heavy_worker.py 真实 LoRA 脚本的解析与启动测试。"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from src.core.heavy_worker import (
    WorkerError,
    _build_embedding_dataset,
    _read_dataset_records,
    format_record,
)


class _FakeTokenizer:
    chat_template = "fake"

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=False
    ):
        del tokenize, add_generation_prompt
        return "CHAT\n" + "\n".join(
            f"{item['role']}:{item['content']}" for item in messages
        )


def _write_records(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    root.mkdir()
    (root / "train.jsonl").write_text(
        "\n".join(
            [
                '{"instruction": "解释量子纠缠", "input": "一句话", '
                '"output": "量子纠缠是..."}',
                '{"prompt": "1+1", "completion": "2"}',
                "not-json",
                '{"messages": [{"role": "user", "content": "你好"}, '
                '{"role": "assistant", "content": "你好！"}]}',
            ]
        ),
        encoding="utf-8",
    )
    (root / "extra.txt").write_text(
        "第一行文本\n\n第二行文本\n", encoding="utf-8"
    )
    return root


def test_format_record_supports_common_instruction_fields(tmp_path: Path) -> None:
    text = format_record(
        {
            "instruction": "解释量子纠缠",
            "input": "一句话",
            "output": "量子纠缠是...",
        }
    )
    assert "### Instruction:\n解释量子纠缠" in text
    assert "### Input:\n一句话" in text
    assert "### Response:\n量子纠缠是..." in text

    prompt = format_record({"prompt": "1+1", "completion": "2"})
    assert "### Instruction:\n1+1" in prompt
    assert "### Response:\n2" in prompt

    chat = format_record(
        {
            "messages": [
                {"role": "user", "content": "你好"},
                {"role": "assistant", "content": "你好！"},
            ]
        },
        _FakeTokenizer(),
    )
    assert chat == "CHAT\nuser:你好\nassistant:你好！"

    assert format_record({"text": "纯文本样本"}) == "纯文本样本"
    assert format_record({"instruction": "只有提问"}) == ""
    assert format_record({}) == ""


def test_dataset_reader_handles_jsonl_txt_and_bad_lines(
    tmp_path: Path,
) -> None:
    root = _write_records(tmp_path)
    from src.core.heavy_worker import _dataset_files

    records, warnings = _read_dataset_records(_dataset_files(root))
    texts = [format_record(record, _FakeTokenizer()) for record in records]

    assert len(records) == 5
    assert any("解释量子纠缠" in text for text in texts)
    assert any("CHAT" in text for text in texts)
    assert "第一行文本" in texts
    assert "第二行文本" in texts
    assert any("不是合法 JSON" in warning for warning in warnings)


def test_heavy_worker_help_exits_zero() -> None:
    worker = Path(__file__).resolve().parents[1] / "src" / "core" / "heavy_worker.py"
    completed = subprocess.run(
        [sys.executable, str(worker), "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert completed.returncode == 0
    assert "--task" in completed.stdout
    for task in ("instruction", "distill", "prune", "full_finetune", "embedding"):
        assert task in completed.stdout
    for argument in (
        "load_in_4bit",
        "teacher_model_path",
        "student_model_path",
        "strategy",
        "pruning_method",
        "target_sparsity",
        "precision",
        "base_embedding_model",
    ):
        assert argument in completed.stdout


def test_heavy_worker_missing_dependency_has_clear_error(
    tmp_path: Path,
) -> None:
    worker = Path(__file__).resolve().parents[1] / "src" / "core" / "heavy_worker.py"
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "torch.py").write_text(
        'raise ImportError("模拟缺少 torch")\n', encoding="utf-8"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        [
            sys.executable,
            str(worker),
            "--task",
            "instruction",
            "--model_path",
            str(tmp_path / "model"),
            "--dataset_dir",
            str(tmp_path / "dataset"),
            "--output_dir",
            str(tmp_path / "output"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        env=env,
    )
    assert completed.returncode == 2
    assert "缺少依赖 torch" in completed.stderr
    assert "python_env" in completed.stderr
    assert "Traceback" not in completed.stderr


def _model_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        '{"model_type": "qwen2"}', encoding="utf-8"
    )
    (path / "pytorch_model.bin").write_bytes(b"weights")
    return path


def _dataset_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "train.jsonl").write_text(
        '{"text": "hello"}\n{"text": "world"}\n', encoding="utf-8"
    )
    return path


def _task_args(case: str, tmp_path: Path) -> tuple[list[str], str]:
    model = _model_dir(tmp_path / "model")
    dataset = _dataset_dir(tmp_path / "dataset")
    output = tmp_path / "output"
    if case == "distill":
        teacher = _model_dir(tmp_path / "teacher")
        student = _model_dir(tmp_path / "student")
        return (
            [
                "--task",
                "distill",
                "--teacher_model_path",
                str(teacher),
                "--student_model_path",
                str(student),
                "--dataset_dir",
                str(dataset),
                "--output_dir",
                str(output),
            ],
            "缺少依赖 torch",
        )
    if case == "prune":
        return (
            [
                "--task",
                "prune",
                "--model_path",
                str(model),
                "--output_dir",
                str(output),
                "--pruning_method",
                "l1_unstructured",
                "--target_sparsity",
                "0.3",
            ],
            "缺少依赖 torch",
        )
    if case == "full_finetune":
        return (
            [
                "--task",
                "full_finetune",
                "--model_path",
                str(model),
                "--dataset_dir",
                str(dataset),
                "--output_dir",
                str(output),
            ],
            "缺少依赖 torch",
        )
    embedding = _model_dir(tmp_path / "embedding")
    (embedding / "modules.json").write_text("[]", encoding="utf-8")
    return (
        [
            "--task",
            "embedding",
            "--base_embedding_model",
            str(embedding),
            "--dataset_dir",
            str(dataset),
            "--output_dir",
            str(output),
        ],
        "请安装 sentence-transformers",
    )


@pytest.mark.parametrize(
    "case", ["distill", "prune", "full_finetune", "embedding"]
)
def test_heavy_worker_missing_dependency_errors_for_all_tasks(
    case: str, tmp_path: Path
) -> None:
    worker = (
        Path(__file__).resolve().parents[1] / "src" / "core" / "heavy_worker.py"
    )
    args, expected = _task_args(case, tmp_path)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if case != "embedding":
        stub = tmp_path / "stub-torch"
        stub.mkdir()
        (stub / "torch.py").write_text(
            'raise ImportError("模拟缺少 torch")\n', encoding="utf-8"
        )
        env["PYTHONPATH"] = (
            str(stub) + os.pathsep + env.get("PYTHONPATH", "")
        )
    completed = subprocess.run(
        [sys.executable, str(worker), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        env=env,
    )

    assert completed.returncode == 2
    assert expected in completed.stderr
    if case == "embedding":
        assert "请安装 sentence-transformers" in completed.stderr
    else:
        assert "缺少依赖 torch" in completed.stderr
        assert "python_env" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_embedding_dataset_builder_pairs_triples_scores_and_text() -> None:
    pairs_dataset, loss, summary, _warnings = _build_embedding_dataset(
        [
            {"anchor": "cat", "positive": "kitten", "negative": "car"},
            {"anchor": "dog", "positive": "puppy", "negative": "bus"},
        ]
    )
    assert loss == "mnrl"
    assert set(pairs_dataset) == {"anchor", "positive", "negative"}
    assert len(pairs_dataset["anchor"]) == 2
    assert "三元组" in summary

    scored_dataset, loss, _summary, _warnings = _build_embedding_dataset(
        [
            {"sentence1": "cat", "sentence2": "kitten", "score": 0.9},
            {"sentence1": "dog", "sentence2": "puppy", "score": 0.8},
        ]
    )
    assert loss == "cosine"
    assert set(scored_dataset) == {"sentence1", "sentence2", "score"}
    assert scored_dataset["score"] == [0.9, 0.8]

    text_dataset, loss, _summary, _warnings = _build_embedding_dataset(
        [
            {"text": "alpha beta"},
            {"text": "gamma delta"},
            {"text": "epsilon zeta"},
        ]
    )
    assert loss == "mnrl"
    assert set(text_dataset) == {"anchor", "positive", "negative"}
    assert len(text_dataset["anchor"]) >= 1

    with pytest.raises(WorkerError, match="不足两条"):
        _build_embedding_dataset([{"text": "only one"}])

r"""重型训练 DLC 内的真实训练工作单元。

这个文件由主程序复制/打包到 DLC 的 ``python_env`` 或根目录，命名为
``trainer_worker.py`` / ``heavy_worker.py``，并由 ``python_env\python.exe``
独立执行，绝不占用 FMzoz 主进程的 Python 环境。

V2.3.0 已接通五类真实任务：

- ``--task instruction`` / ``--task lora``：``transformers`` + ``peft``
  LoRA（可选 4-bit QLoRA），逐行打印 step / epoch / loss；
- ``--task distill``：教师/学生 Transformers 模型，``torch.no_grad()``
  生成软标签，用 KL 散度 + 交叉熵训练学生；支持 standard_kd /
  feature_alignment / attention_transfer；
- ``--task prune``：用 ``torch.nn.utils.prune`` 对全部线性层做
  l1_unstructured / magnitude / random 剪枝，输出实际稀疏度并保存模型；
- ``--task full_finetune``：全部参数参与 ``Trainer`` 训练，CUDA 自动选择
  fp16/bf16；
- ``--task embedding``：``sentence-transformers`` 训练正样本对/三元组，
  使用 MultipleNegativesRankingLoss 或 CosineSimilarityLoss。

所有任务都从目录读取 ``.jsonl`` / ``.json`` / ``.txt`` 数据，训练产物保存到
``--output_dir``。缺少 torch / transformers / peft / datasets 或
sentence-transformers 时，脚本以非零退出码结束并把中文原因打印到 stderr，
绝不伪造成功。

用法示例::

    python heavy_worker.py \
      --task distill \
      --teacher_model_path D:\models\Qwen2.5-7B-Instruct \
      --student_model_path D:\models\Qwen2.5-1.5B-Instruct \
      --dataset_dir D:\datasets\distill \
      --output_dir D:\output\qwen-student \
      --strategy standard_kd --epochs 3 --batch_size 1
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import traceback
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

DATASET_SUFFIXES = (".jsonl", ".json", ".txt")

INSTRUCTION_KEYS = ("instruction", "prompt", "question", "query", "user")
RESPONSE_KEYS = (
    "output",
    "response",
    "answer",
    "completion",
    "target",
    "label",
    "assistant",
)
INPUT_KEYS = ("input", "context", "additional_input")
TEXT_KEYS = ("text", "content", "document", "sentence", "utterance")


class WorkerError(RuntimeError):
    """训练脚本内可预期的中文错误。"""

    def __init__(self, message: str, *, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = int(exit_code)


def log(message: str) -> None:
    print(f"[heavy] {message}", flush=True)


def error(message: str) -> None:
    print(f"[heavy][ERROR] {message}", file=sys.stderr, flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "FMzoz Heavy Training Worker "
            "(instruction/distill/prune/full_finetune/embedding)"
        )
    )
    parser.add_argument(
        "--task",
        choices=(
            "instruction",
            "lora",
            "distill",
            "prune",
            "full_finetune",
            "embedding",
        ),
        default="instruction",
        help="训练任务类型",
    )
    parser.add_argument("--model_path", default="", help="基础/待剪枝模型目录")
    parser.add_argument("--dataset_dir", default="", help="训练数据目录")
    parser.add_argument("--output_dir", default="", help="输出目录")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument(
        "--load_in_4bit",
        action="store_true",
        help="启用 4-bit QLoRA（仅 instruction/lora，需要 CUDA 与 bitsandbytes）",
    )
    parser.add_argument(
        "--teacher_model_path",
        default="",
        help="蒸馏教师模型目录",
    )
    parser.add_argument(
        "--student_model_path",
        default="",
        help="蒸馏学生模型目录",
    )
    parser.add_argument(
        "--strategy",
        choices=(
            "standard_kd",
            "feature_alignment",
            "attention_transfer",
        ),
        default="standard_kd",
        help="蒸馏策略",
    )
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument(
        "--pruning_method",
        default="l1_unstructured",
        help=(
            "剪枝方法：l1_unstructured / l1_norm / magnitude / "
            "random_unstructured / random"
        ),
    )
    parser.add_argument(
        "--target_sparsity",
        type=float,
        default=0.5,
        help="线性层目标稀疏度（0-1）",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "fp16", "bf16"),
        default="auto",
        help="全量微调混合精度（CUDA 可用时）",
    )
    parser.add_argument(
        "--base_embedding_model",
        default="",
        help="向量微调基础 Embedding 模型目录",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if int(args.lora_rank) <= 0:
        raise WorkerError("lora_rank 必须大于 0")
    if int(args.epochs) <= 0:
        raise WorkerError("epochs 必须大于 0")
    if float(args.learning_rate) <= 0:
        raise WorkerError("learning_rate 必须大于 0")
    if int(args.batch_size) <= 0:
        raise WorkerError("batch_size 必须大于 0")
    if int(args.max_length) <= 0:
        raise WorkerError("max_length 必须大于 0")


def _dataset_files(dataset_dir: Path) -> list[Path]:
    if not dataset_dir.is_dir():
        raise WorkerError(f"数据集目录不存在：{dataset_dir}")
    found: list[Path] = []
    for path in sorted(dataset_dir.rglob("*")):
        try:
            if path.is_file() and path.suffix.lower() in DATASET_SUFFIXES:
                found.append(path)
        except OSError:
            continue
    if not found:
        raise WorkerError(
            f"数据集目录中没有 .jsonl/.json/.txt 文件：{dataset_dir}"
        )
    return found


def _records_from_payload(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return list(payload)
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, str):
        return [{"text": payload}]
    return []


def _read_dataset_records(
    files: list[Path],
) -> tuple[list[dict[str, Any]], list[str]]:
    """读取并容错解析数据；返回样本列表和跳过样本的警告。"""
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    for path in files:
        try:
            raw = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            warnings.append(f"无法读取 {path.name}：{exc}")
            continue
        suffix = path.suffix.lower()
        if suffix == ".txt":
            for index, line in enumerate(raw.splitlines(), start=1):
                text = line.strip()
                if text:
                    records.append({"text": text})
                else:
                    warnings.append(
                        f"{path.name} 第 {index} 行为空，已跳过"
                    )
            continue

        if suffix == ".json":
            try:
                entries = _records_from_payload(json.loads(raw))
            except json.JSONDecodeError as exc:
                warnings.append(f"{path.name} 不是合法 JSON：{exc}")
                continue
            for entry in entries:
                if isinstance(entry, dict):
                    records.append(entry)
                elif isinstance(entry, str) and entry.strip():
                    records.append({"text": entry.strip()})
                else:
                    warnings.append(f"{path.name} 包含无法解析的样本")
            continue

        for index, line in enumerate(raw.splitlines(), start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                warnings.append(
                    f"{path.name} 第 {index} 行不是合法 JSON，已跳过：{exc}"
                )
                continue
            entries = _records_from_payload(payload)
            if not entries:
                warnings.append(
                    f"{path.name} 第 {index} 行不是 JSON 对象/数组，已跳过"
                )
            for entry in entries:
                if isinstance(entry, dict):
                    records.append(entry)
                elif isinstance(entry, str) and entry.strip():
                    records.append({"text": entry.strip()})
                else:
                    warnings.append(
                        f"{path.name} 第 {index} 行包含无法解析的样本"
                    )
    return records, warnings


def _first_text(record: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            if value.strip():
                return value.strip()
            continue
        if isinstance(value, (dict, list)):
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _messages_from_record(record: dict[str, Any]) -> list[dict[str, str]]:
    raw = record.get("messages") or record.get("conversations")
    if not isinstance(raw, list):
        return []
    messages: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = item.get("role") or item.get("from") or "user"
        content = item.get("content")
        if content is None:
            content = item.get("value")
        if content is None:
            continue
        content_text = str(content).strip()
        if not content_text:
            continue
        messages.append({"role": str(role), "content": content_text})
    return messages


def _format_messages(
    messages: list[dict[str, str]], tokenizer: Any | None
) -> str:
    if tokenizer is not None:
        try:
            if getattr(tokenizer, "chat_template", None):
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                if isinstance(rendered, str) and rendered.strip():
                    return rendered.strip()
        except Exception:  # noqa: BLE001 - 自定义模板失败时退回纯文本
            pass
    lines: list[str] = []
    for message in messages:
        lines.append(f"### {message['role']}:")
        lines.append(message["content"])
        lines.append("")
    return "\n".join(lines).strip()


def format_record(
    record: dict[str, Any], tokenizer: Any | None = None
) -> str:
    """把一条数据记录转换为统一训练文本；无法解析时返回空串。"""
    if not isinstance(record, dict):
        return ""
    messages = _messages_from_record(record)
    if messages:
        rendered = _format_messages(messages, tokenizer)
        if rendered:
            return rendered

    instruction = _first_text(record, INSTRUCTION_KEYS)
    response = _first_text(record, RESPONSE_KEYS)
    extra_input = _first_text(record, INPUT_KEYS)
    if not instruction and not response and extra_input:
        instruction = extra_input
    if instruction and response:
        sections = [f"### Instruction:\n{instruction}"]
        if extra_input and extra_input != instruction:
            sections.append(f"### Input:\n{extra_input}")
        sections.append(f"### Response:\n{response}")
        return "\n\n".join(sections)
    if instruction and not response:
        text = _first_text(record, TEXT_KEYS)
        if text:
            return text
        return ""
    text = _first_text(record, TEXT_KEYS)
    if text:
        return text
    if response:
        return f"### Response:\n{response}"
    return ""


def _format_dataset(
    records: list[dict[str, Any]], tokenizer: Any
) -> tuple[list[str], int]:
    texts: list[str] = []
    skipped = 0
    for record in records:
        text = format_record(record, tokenizer)
        if text:
            texts.append(text)
        else:
            skipped += 1
    return texts, skipped


def _load_training_stack(
    *, require_peft: bool = True, require_datasets: bool = True
) -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(
            "缺少依赖 torch，无法进行真实训练。"
            "请在重型训练 DLC 的 python_env 中安装 torch。"
            f"（{exc}）",
            exit_code=2,
        ) from exc

    try:
        import transformers
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainerCallback,
            TrainingArguments,
        )
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(
            "无法导入真实训练依赖 transformers。"
            "请确认 DLC 的 python_env 已安装完整，并且 torch 与 "
            "transformers 版本兼容。"
            f"（{exc}）",
            exit_code=2,
        ) from exc

    datasets = None
    Dataset = None
    if require_datasets:
        try:
            import datasets
            from datasets import Dataset
        except Exception as exc:  # noqa: BLE001
            raise WorkerError(
                "无法导入真实训练依赖 datasets。请在 DLC 的 python_env 中"
                f"安装 datasets。（{exc}）",
                exit_code=2,
            ) from exc

    peft = None
    LoraConfig = None
    TaskType = None
    get_peft_model = None
    prepare_model_for_kbit_training = None
    if require_peft:
        try:
            import peft
            from peft import (
                LoraConfig,
                TaskType,
                get_peft_model,
                prepare_model_for_kbit_training,
            )
        except Exception as exc:  # noqa: BLE001
            raise WorkerError(
                "无法导入真实训练依赖 peft。请在 DLC 的 python_env 中"
                f"安装 peft。（{exc}）",
                exit_code=2,
            ) from exc

    try:
        torch_available = bool(transformers.utils.is_torch_available())
    except Exception:  # noqa: BLE001
        torch_available = True
    if not torch_available:
        raise WorkerError(
            "transformers 无法使用当前 PyTorch：当前 torch="
            f"{getattr(torch, '__version__', 'unknown')}，"
            f"transformers={getattr(transformers, '__version__', 'unknown')}。"
            "transformers 5.x 需要 torch>=2.6；使用 torch 2.5.x 时请安装"
            " transformers 4.x（本产品验证组合：torch 2.5.1 + "
            "transformers 4.57.6 + peft 0.22.0 + datasets 4.0.0 + "
            "accelerate 1.10.1）。",
            exit_code=2,
        )

    try:
        transformers.logging.set_verbosity_error()
        if datasets is not None:
            datasets.disable_progress_bars()
    except Exception:  # noqa: BLE001
        pass

    return {
        "torch": torch,
        "transformers": transformers,
        "peft": peft,
        "datasets": datasets,
        "Dataset": Dataset,
        "LoraConfig": LoraConfig,
        "TaskType": TaskType,
        "get_peft_model": get_peft_model,
        "prepare_model_for_kbit_training": prepare_model_for_kbit_training,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "DataCollatorForLanguageModeling": DataCollatorForLanguageModeling,
        "Trainer": Trainer,
        "TrainerCallback": TrainerCallback,
        "TrainingArguments": TrainingArguments,
    }


def _resolve_lora_targets(model: Any, torch: Any) -> list[str] | str:
    """优先使用常见注意力/MLP 投影层；找不到时交给 PEFT 自动选择。"""
    linear_names: set[str] = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            linear_names.add(name.rsplit(".", 1)[-1])
    preferred = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    selected = [name for name in preferred if name in linear_names]
    if selected:
        return selected
    if linear_names:
        return sorted(linear_names)
    return "all-linear"


def _friendly_error(exc: BaseException) -> str:
    text = str(exc)
    lower = text.lower()
    if "out of memory" in lower or "cuda oom" in lower:
        return (
            "显存不足（CUDA out of memory）。请降低 batch_size / "
            "max_length、启用 4-bit QLoRA、改用 LoRA/QLoRA 或更换更小的"
            f"模型。原始错误：{text}"
        )
    if "no module named" in lower:
        return f"缺少 Python 依赖：{text}"
    if "does not appear to have a file named" in lower or (
        "config.json" in lower and "not" in lower
    ):
        return (
            "模型目录不是有效的 HuggingFace 模型（缺少 config.json 或"
            f"权重文件），请选择包含 config.json 的模型目录。原始错误：{text}"
        )
    if "bitsandbytes" in lower:
        return (
            "4-bit QLoRA 依赖 bitsandbytes 当前不可用，请取消 4-bit 选项"
            f"或修复 DLC 中的 bitsandbytes。原始错误：{text}"
        )
    return f"训练失败：{text}"


def _require_arg(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise WorkerError(f"缺少必要参数 {name}")
    return text


def _ensure_model_dir(path: Path, label: str) -> Path:
    if not path.exists():
        raise WorkerError(f"{label}不存在：{path}")
    if not path.is_dir():
        raise WorkerError(
            f"{label}必须是 HuggingFace 模型目录（包含 config.json 与"
            f"权重文件），不能使用单个权重文件：{path}"
        )
    return path


def _log_cuda_vram(torch: Any, prefix: str = "") -> None:
    if not bool(torch.cuda.is_available()):
        return
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
    except Exception as exc:  # noqa: BLE001
        log(f"{prefix}显存信息读取失败：{exc}")
        return
    free_gb = float(free_bytes) / (1024 ** 3)
    total_gb = float(total_bytes) / (1024 ** 3)
    log(
        f"{prefix}显存：可用 {free_gb:.2f} GB / 总计 {total_gb:.2f} GB"
    )


def _log_torch_runtime(
    deps: dict[str, Any],
) -> bool:
    torch = deps["torch"]
    transformers = deps["transformers"]
    log("正在初始化 PyTorch...")
    log(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
    log(
        f"transformers={getattr(transformers, '__version__', 'unknown')} "
        f"peft={getattr(deps.get('peft'), '__version__', '未加载')} "
        f"datasets={getattr(deps.get('datasets'), '__version__', '未加载')}"
    )
    use_cuda = bool(torch.cuda.is_available())
    if use_cuda:
        try:
            log(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:  # noqa: BLE001
            log("GPU: 已检测到 CUDA 设备")
        _log_cuda_vram(torch, "GPU ")
    else:
        log("未检测到可用 CUDA GPU，将使用 CPU（速度较慢）")
    return use_cuda


def _resolve_precision(
    torch: Any, use_cuda: bool, requested: str
) -> tuple[str, Any]:
    requested = str(requested or "auto").lower()
    if not use_cuda:
        if requested in ("fp16", "bf16"):
            log(f"警告：未检测到 CUDA，--precision {requested} 已忽略，使用 fp32/CPU")
        return "fp32", torch.float32
    if requested == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise WorkerError(
                "当前 GPU 不支持 bf16，请改用 --precision fp16 或 auto"
            )
        return "bf16", torch.bfloat16
    if requested == "fp16":
        return "fp16", torch.float16
    if torch.cuda.is_bf16_supported():
        return "bf16", torch.bfloat16
    return "fp16", torch.float16


def _load_raw_dataset_texts(
    args: argparse.Namespace,
    tokenizer: Any,
    label: str,
) -> list[str]:
    dataset_dir = Path(
        _require_arg(args.dataset_dir, f"{label} --dataset_dir")
    ).expanduser()
    files = _dataset_files(dataset_dir)
    records, warnings = _read_dataset_records(files)
    for warning in warnings:
        log(f"数据警告：{warning}")
    if not records:
        raise WorkerError(
            f"{label}数据集中没有可解析的样本。支持 .jsonl / .json / .txt。"
        )
    texts, skipped = _format_dataset(records, tokenizer)
    if not texts:
        raise WorkerError(
            f"{label}数据集中没有可用文本。请检查 instruction/prompt + "
            "response/output/completion 或 text 字段。"
        )
    log(f"加载{label}数据集：{len(files)} 个文件，有效样本 {len(texts)} 条")
    if skipped:
        log(f"已跳过 {skipped} 条空样本/无法解析的样本")
    return texts


def _tokenize_texts(
    deps: dict[str, Any],
    tokenizer: Any,
    texts: list[str],
    max_length: int,
) -> Any:
    dataset = deps["Dataset"].from_dict({"text": texts})

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=int(max_length),
            padding=False,
        )
        encoded["labels"] = [
            list(input_ids) for input_ids in encoded["input_ids"]
        ]
        return encoded

    dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc="tokenizing",
    )
    dataset = dataset.filter(lambda item: len(item["input_ids"]) > 0)
    if len(dataset) == 0:
        raise WorkerError("数据集 tokenization 后为空，请检查数据与 max_length")
    return dataset


def _make_loss_callback(deps: dict[str, Any], prefix: str) -> Any:
    class LossCallback(deps["TrainerCallback"]):
        def on_log(
            self,
            training_args,
            state,
            control,
            logs=None,
            **kwargs,
        ) -> None:
            del training_args, control, kwargs
            if not logs or logs.get("loss") is None:
                return
            epoch = float(state.epoch or 0.0)
            line = (
                f"[heavy][{prefix}] step={state.global_step}/"
                f"{state.max_steps} epoch={epoch:.2f} "
                f"loss={float(logs['loss']):.6f}"
            )
            if logs.get("learning_rate") is not None:
                line += f" lr={float(logs['learning_rate']):.6g}"
            print(line, flush=True)

    return LossCallback()


def _create_trainer(
    deps: dict[str, Any],
    *,
    model: Any,
    training_args: Any,
    dataset: Any,
    tokenizer: Any,
    callbacks: list[Any],
) -> Any:
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset,
        "data_collator": deps["DataCollatorForLanguageModeling"](
            tokenizer=tokenizer, mlm=False
        ),
        "callbacks": callbacks,
    }
    try:
        trainer = deps["Trainer"](
            processing_class=tokenizer, **trainer_kwargs
        )
    except TypeError:
        trainer = deps["Trainer"](tokenizer=tokenizer, **trainer_kwargs)
    try:
        for callback in list(trainer.callback_handler.callbacks):
            if callback.__class__.__name__ == "PrinterCallback":
                trainer.remove_callback(callback)
    except Exception:  # noqa: BLE001
        pass
    return trainer


def _has_model_weights(root: Path) -> bool:
    for path in root.glob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in (".safetensors", ".pt"):
            return True
        if path.name == "pytorch_model.bin" or (
            path.name.startswith("pytorch_model-") and path.suffix == ".bin"
        ):
            return True
    return False


def _save_causal_model(
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    label: str,
) -> None:
    try:
        model.save_pretrained(str(output_dir), safe_serialization=True)
    except TypeError:
        model.save_pretrained(str(output_dir))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(output_dir))
    if not (output_dir / "config.json").is_file() or not _has_model_weights(
        output_dir
    ):
        raise WorkerError(
            f"{label}已结束，但输出目录未找到 config.json 与模型权重：{output_dir}"
        )


def _layer_pairs(
    student_layers: int, teacher_layers: int, count: int = 2
) -> list[tuple[int, int]]:
    student_layers = max(1, int(student_layers))
    teacher_layers = max(1, int(teacher_layers))
    count = max(1, min(int(count), student_layers, teacher_layers))
    pairs: list[tuple[int, int]] = []
    for index in range(1, count + 1):
        student_index = max(
            1,
            min(
                student_layers,
                round(index * student_layers / (count + 1)),
            ),
        )
        teacher_index = max(
            1,
            min(
                teacher_layers,
                round(index * teacher_layers / (count + 1)),
            ),
        )
        pair = (student_index, teacher_index)
        if pair not in pairs:
            pairs.append(pair)
    return pairs


def _load_text_dataset_for_task(
    deps: dict[str, Any], args: argparse.Namespace, tokenizer: Any, label: str
) -> Any:
    texts = _load_raw_dataset_texts(args, tokenizer, label)
    return _tokenize_texts(deps, tokenizer, texts, int(args.max_length))


def _prepare_tokenizer(tokenizer: Any) -> Any:
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
    return tokenizer


def run_instruction_training(args: argparse.Namespace) -> int:
    _validate_args(args)
    log("正在初始化 PyTorch...")
    deps = _load_training_stack()
    torch = deps["torch"]
    transformers = deps["transformers"]
    log(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
    log(
        f"transformers={getattr(transformers, '__version__', 'unknown')} "
        f"peft={getattr(deps['peft'], '__version__', 'unknown')} "
        f"datasets={getattr(deps['datasets'], '__version__', 'unknown')}"
    )
    use_cuda = bool(torch.cuda.is_available())
    if use_cuda:
        try:
            log(f"GPU: {torch.cuda.get_device_name(0)}")
        except Exception:  # noqa: BLE001
            log("GPU: 已检测到 CUDA 设备")
    else:
        log("未检测到可用 CUDA GPU，将使用 CPU 训练（速度较慢）")

    model_path = Path(
        _require_arg(args.model_path, "--model_path")
    ).expanduser()
    dataset_dir = Path(
        _require_arg(args.dataset_dir, "--dataset_dir")
    ).expanduser()
    output_dir = Path(
        _require_arg(args.output_dir, "--output_dir")
    ).expanduser()
    if not model_path.exists():
        raise WorkerError(f"模型路径不存在：{model_path}")
    if model_path.is_file():
        raise WorkerError(
            "真实 LoRA 训练需要 HuggingFace 模型目录（包含 config.json "
            f"与权重文件），不能直接使用单个权重文件：{model_path}"
        )
    files = _dataset_files(dataset_dir)
    records, warnings = _read_dataset_records(files)
    for warning in warnings:
        log(f"数据警告：{warning}")
    if not records:
        raise WorkerError(
            "数据集中没有可解析的样本。支持 .jsonl（instruction/prompt + "
            "output/response/completion 等字段）与 .txt（每行一条）。"
        )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkerError(f"无法创建输出目录：{output_dir}（{exc}）") from exc

    log(f"加载 tokenizer：{model_path}")
    tokenizer = deps["AutoTokenizer"].from_pretrained(
        str(model_path), trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    texts, skipped = _format_dataset(records, tokenizer)
    if not texts:
        raise WorkerError(
            "数据集中没有可用的指令文本。请检查字段是否包含 "
            "instruction/prompt 与 response/output/completion，"
            "或 text 字段。"
        )
    log(f"加载数据集：{len(files)} 个文件，有效样本 {len(texts)} 条")
    if skipped:
        log(f"已跳过 {skipped} 条空样本/无法解析的样本")

    dataset = deps["Dataset"].from_dict({"text": texts})

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=int(args.max_length),
            padding=False,
        )
        encoded["labels"] = [
            list(input_ids) for input_ids in encoded["input_ids"]
        ]
        return encoded

    dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc="tokenizing",
    )
    dataset = dataset.filter(lambda item: len(item["input_ids"]) > 0)
    if len(dataset) == 0:
        raise WorkerError("数据集 tokenization 后为空，请检查数据与 max_length")

    use_4bit = bool(getattr(args, "load_in_4bit", False))
    if use_4bit and not use_cuda:
        log("警告：未检测到 CUDA，--load_in_4bit 已忽略，将使用 CPU 普通 LoRA")
        use_4bit = False
    if use_4bit:
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise WorkerError(
                "无法启用 4-bit QLoRA：bitsandbytes 导入失败。"
                "请取消 4-bit 选项，或在 DLC 中安装与 torch 兼容的 "
                f"bitsandbytes。（{exc}）",
                exit_code=2,
            ) from exc

    log(
        "加载基础模型："
        + ("4-bit QLoRA" if use_4bit else ("fp16" if use_cuda else "fp32/CPU"))
    )
    dtype = torch.float16 if use_cuda else torch.float32
    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if use_cuda:
        model_kwargs["device_map"] = "auto"
    if use_4bit:
        model_kwargs["quantization_config"] = deps["BitsAndBytesConfig"](
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = deps["AutoModelForCausalLM"].from_pretrained(
        str(model_path), **model_kwargs
    )
    if not use_cuda and not use_4bit:
        model = model.to("cpu")
    if use_4bit:
        model = deps["prepare_model_for_kbit_training"](
            model, use_gradient_checkpointing=True
        )

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    target_modules = _resolve_lora_targets(model, torch)
    log(
        "配置 LoRA："
        f"rank={int(args.lora_rank)} alpha={int(args.lora_rank) * 2} "
        f"target_modules={target_modules}"
    )
    lora_config = deps["LoraConfig"](
        task_type=deps["TaskType"].CAUSAL_LM,
        r=int(args.lora_rank),
        lora_alpha=int(args.lora_rank) * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    model = deps["get_peft_model"](model, lora_config)
    try:
        model.print_trainable_parameters()
    except Exception:  # noqa: BLE001
        try:
            trainable = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )
            total = sum(p.numel() for p in model.parameters())
            log(f"可训练参数：{trainable} / {total}")
        except Exception:  # noqa: BLE001
            pass
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    training_args = deps["TrainingArguments"](
        output_dir=str(output_dir),
        num_train_epochs=float(args.epochs),
        per_device_train_batch_size=int(args.batch_size),
        gradient_accumulation_steps=1,
        learning_rate=float(args.learning_rate),
        logging_strategy="steps",
        logging_steps=1,
        logging_first_step=True,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        fp16=use_cuda,
        bf16=False,
        gradient_checkpointing=True,
        use_cpu=not use_cuda,
        dataloader_num_workers=0,
        disable_tqdm=True,
        seed=42,
        data_seed=42,
        save_safetensors=True,
        optim="adamw_torch",
    )

    class LossLoggingCallback(deps["TrainerCallback"]):
        def on_log(
            self,
            training_args,
            state,
            control,
            logs=None,
            **kwargs,
        ) -> None:
            del training_args, control, kwargs
            if not logs or "loss" not in logs:
                return
            loss = logs.get("loss")
            if loss is None:
                return
            epoch = float(state.epoch or 0.0)
            lr = logs.get("learning_rate")
            line = (
                f"[heavy][train] step={state.global_step}/"
                f"{state.max_steps} epoch={epoch:.2f} "
                f"loss={float(loss):.6f}"
            )
            if lr is not None:
                line += f" lr={float(lr):.6g}"
            print(line, flush=True)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": dataset,
        "data_collator": deps["DataCollatorForLanguageModeling"](
            tokenizer=tokenizer, mlm=False
        ),
        "callbacks": [LossLoggingCallback()],
    }
    try:
        trainer = deps["Trainer"](processing_class=tokenizer, **trainer_kwargs)
    except TypeError:
        trainer = deps["Trainer"](tokenizer=tokenizer, **trainer_kwargs)
    # Trainer 在 disable_tqdm=True 时会附加 PrinterCallback 并额外打印
    # 一行 Python dict。我们已经用 LossLoggingCallback 输出统一 loss 行，
    # 这里移除 PrinterCallback，避免终端出现重复日志。
    try:
        for callback in list(trainer.callback_handler.callbacks):
            if callback.__class__.__name__ == "PrinterCallback":
                trainer.remove_callback(callback)
    except Exception:  # noqa: BLE001
        pass

    log("开始 Trainer.train()...")
    train_result = trainer.train()
    training_loss = getattr(train_result, "training_loss", None)
    if training_loss is not None:
        log(f"训练结束：training_loss={float(training_loss):.6f}")

    log("保存 LoRA adapter...")
    try:
        model.save_pretrained(str(output_dir), safe_serialization=True)
    except TypeError:
        model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    adapter_config = output_dir / "adapter_config.json"
    adapter_model = next(
        (
            output_dir / name
            for name in ("adapter_model.safetensors", "adapter_model.bin")
            if (output_dir / name).is_file()
        ),
        None,
    )
    if not adapter_config.is_file() or adapter_model is None:
        raise WorkerError(
            "训练已结束，但输出目录未找到 LoRA adapter 文件"
            f"（adapter_config.json / adapter_model.safetensors）。"
            f"输出目录：{output_dir}"
        )
    log(f"LoRA adapter 已保存：{adapter_config.name}, {adapter_model.name}")
    log(f"训练完成，输出：{output_dir}")
    return 0


def _validate_training_numbers(
    args: argparse.Namespace, *, require_learning_rate: bool = True
) -> None:
    if int(args.epochs) <= 0:
        raise WorkerError("epochs 必须大于 0")
    if int(args.batch_size) <= 0:
        raise WorkerError("batch_size 必须大于 0")
    if int(args.max_length) <= 0:
        raise WorkerError("max_length 必须大于 0")
    if require_learning_rate and float(args.learning_rate) <= 0:
        raise WorkerError("learning_rate 必须大于 0")


def _load_causal_model(
    deps: dict[str, Any],
    path: Path,
    use_cuda: bool,
    *,
    label: str,
    dtype: Any | None = None,
    attn_implementation: str | None = None,
) -> Any:
    torch = deps["torch"]
    if dtype is None:
        dtype = torch.float16 if use_cuda else torch.float32
    log(f"加载{label}：{path}")
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if use_cuda:
        kwargs["device_map"] = "auto"
    model = deps["AutoModelForCausalLM"].from_pretrained(str(path), **kwargs)
    if not use_cuda:
        model = model.to("cpu")
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    return model


def run_distill_training(args: argparse.Namespace) -> int:
    _validate_training_numbers(args)
    if float(args.temperature) <= 0:
        raise WorkerError("temperature 必须大于 0")
    if not 0.0 <= float(args.alpha) <= 1.0:
        raise WorkerError("alpha 必须在 0 和 1 之间")
    teacher_path = _ensure_model_dir(
        Path(_require_arg(args.teacher_model_path, "--teacher_model_path")),
        "教师模型",
    )
    student_path = _ensure_model_dir(
        Path(_require_arg(args.student_model_path, "--student_model_path")),
        "学生模型",
    )
    output_dir = Path(_require_arg(args.output_dir, "--output_dir")).expanduser()
    deps = _load_training_stack(
        require_peft=False, require_datasets=True
    )
    torch = deps["torch"]
    use_cuda = _log_torch_runtime(deps)
    log(f"蒸馏策略：{args.strategy} | temperature={args.temperature} | "
        f"alpha={args.alpha}")

    log(f"加载 tokenizer：{student_path}")
    tokenizer = deps["AutoTokenizer"].from_pretrained(
        str(student_path), trust_remote_code=True
    )
    _prepare_tokenizer(tokenizer)
    dataset = _load_text_dataset_for_task(
        deps, args, tokenizer, "蒸馏"
    )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkerError(f"无法创建输出目录：{output_dir}（{exc}）") from exc

    strategy = str(args.strategy or "standard_kd")
    if use_cuda:
        try:
            bf16_supported = bool(torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001
            bf16_supported = False
        if bf16_supported:
            dtype = torch.bfloat16
            distill_precision = "bf16"
        else:
            dtype = torch.float16
            distill_precision = "fp16"
    else:
        dtype = torch.float32
        distill_precision = "fp32"
    log(f"蒸馏精度：{distill_precision}")
    attention_impl = (
        "eager" if strategy == "attention_transfer" else None
    )
    teacher = _load_causal_model(
        deps,
        teacher_path,
        use_cuda,
        label="教师模型",
        dtype=dtype,
        attn_implementation=attention_impl,
    )
    student = _load_causal_model(
        deps,
        student_path,
        use_cuda,
        label="学生模型",
        dtype=dtype,
        attn_implementation=attention_impl,
    )
    if use_cuda:
        _log_cuda_vram(torch, "蒸馏加载模型后 ")
    teacher_params = sum(p.numel() for p in teacher.parameters())
    student_params = sum(p.numel() for p in student.parameters())
    log(f"教师参数量：{teacher_params:,} | 学生参数量：{student_params:,}")
    if teacher_params <= student_params:
        raise WorkerError(
            "教师模型参数量必须大于学生模型："
            f"teacher={teacher_params:,} student={student_params:,}"
        )
    teacher_vocab = int(getattr(teacher.config, "vocab_size", 0) or 0)
    student_vocab = int(getattr(student.config, "vocab_size", 0) or 0)
    if teacher_vocab and student_vocab and teacher_vocab != student_vocab:
        raise WorkerError(
            "教师/学生模型词表大小不一致，无法对齐 logits："
            f"teacher={teacher_vocab} student={student_vocab}。"
            "请使用共享同一 tokenizer 的教师与学生模型。"
        )
    if hasattr(teacher, "eval"):
        teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    if hasattr(student, "gradient_checkpointing_enable"):
        try:
            student.gradient_checkpointing_enable()
        except Exception:  # noqa: BLE001
            pass
    if hasattr(student, "enable_input_require_grads"):
        student.enable_input_require_grads()

    output_hidden = strategy == "feature_alignment"
    output_attentions = strategy == "attention_transfer"
    device = next(student.parameters()).device
    teacher_device = next(teacher.parameters()).device
    student_last = getattr(student.config, "num_hidden_layers", 0)
    teacher_last = getattr(teacher.config, "num_hidden_layers", 0)
    pairs = (
        _layer_pairs(student_last, teacher_last, 2)
        if output_hidden or output_attentions
        else []
    )
    log(
        "蒸馏层映射："
        + (", ".join(f"student[{s}]->teacher[{t}]" for s, t in pairs)
           if pairs else "仅 logits")
    )

    projections: dict[tuple[int, int], Any] = {}
    if output_hidden:
        student_hidden = int(
            getattr(student.config, "hidden_size", 0) or 0
        )
        teacher_hidden = int(
            getattr(teacher.config, "hidden_size", 0) or 0
        )
        if student_hidden <= 0 or teacher_hidden <= 0:
            raise WorkerError("无法读取教师/学生 hidden_size，不能做特征对齐")
        for pair in pairs:
            projection = torch.nn.Linear(
                student_hidden, teacher_hidden, bias=False
            ).to(device=device, dtype=torch.float32)
            projections[pair] = projection
        log(
            f"特征对齐投影：student_hidden={student_hidden} -> "
            f"teacher_hidden={teacher_hidden}，共 {len(projections)} 层"
        )

    flat_trainable = list(student.parameters())
    for projection in projections.values():
        flat_trainable.extend(list(projection.parameters()))
    optimizer = torch.optim.AdamW(
        flat_trainable, lr=float(args.learning_rate)
    )
    collator = deps["DataCollatorForLanguageModeling"](
        tokenizer=tokenizer, mlm=False
    )
    try:
        from torch.utils.data import DataLoader

        loader = DataLoader(
            dataset,
            batch_size=int(args.batch_size),
            shuffle=True,
            collate_fn=collator,
        )
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"无法构建训练 DataLoader：{exc}") from exc
    total_steps = max(1, int(args.epochs) * len(loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps
    )
    grad_scaler = None
    if use_cuda and distill_precision == "fp16":
        try:
            grad_scaler = torch.amp.GradScaler("cuda")
        except Exception:  # noqa: BLE001
            grad_scaler = torch.cuda.amp.GradScaler(enabled=True)
    log(
        f"开始真实蒸馏：epochs={args.epochs} batch_size={args.batch_size} "
        f"steps_per_epoch={len(loader)} strategy={strategy}"
    )
    transform_kl = torch.nn.KLDivLoss(reduction="batchmean")
    for epoch in range(1, int(args.epochs) + 1):
        student.train()
        epoch_loss = 0.0
        epoch_steps = 0
        for step, batch in enumerate(loader, start=1):
            batch = {
                key: value.to(device) if hasattr(value, "to") else value
                for key, value in batch.items()
            }
            labels = batch.get("labels")
            teacher_batch = {
                key: value.to(teacher_device) if hasattr(value, "to") else value
                for key, value in batch.items()
            }
            with torch.no_grad():
                teacher_outputs = teacher(
                    input_ids=teacher_batch.get("input_ids"),
                    attention_mask=teacher_batch.get("attention_mask"),
                    output_hidden_states=output_hidden,
                    output_attentions=output_attentions,
                )
            student_outputs = student(
                input_ids=batch.get("input_ids"),
                attention_mask=batch.get("attention_mask"),
                labels=labels,
                output_hidden_states=output_hidden,
                output_attentions=output_attentions,
            )
            if output_attentions and (
                not student_outputs.attentions
                or not teacher_outputs.attentions
            ):
                raise WorkerError(
                    "模型未返回注意力图，无法执行 attention_transfer。"
                    "请确认教师与学生模型使用支持 output_attentions 的"
                    " eager 注意力实现。"
                )
            teacher_logits = teacher_outputs.logits.float().detach()
            student_logits = student_outputs.logits.float()
            temperature = float(args.temperature)
            kd_loss = transform_kl(
                torch.nn.functional.log_softmax(
                    student_logits / temperature, dim=-1
                ),
                torch.nn.functional.softmax(
                    teacher_logits / temperature, dim=-1
                ),
            ) * (temperature * temperature)
            if labels is not None:
                ce_loss = torch.nn.functional.cross_entropy(
                    student_logits.view(-1, student_logits.size(-1)),
                    labels.view(-1),
                    ignore_index=-100,
                )
            else:
                ce_loss = torch.zeros_like(kd_loss)
            aux_loss = torch.zeros((), device=device)
            if output_hidden:
                for pair, projection in projections.items():
                    s_index, t_index = pair
                    student_hidden_state = student_outputs.hidden_states[
                        s_index
                    ].float()
                    teacher_hidden_state = (
                        teacher_outputs.hidden_states[t_index].float().detach()
                    )
                    aux_loss = aux_loss + torch.nn.functional.mse_loss(
                        projection(student_hidden_state),
                        teacher_hidden_state,
                    )
                if projections:
                    aux_loss = aux_loss / len(projections)
            elif output_attentions:
                for s_index, t_index in pairs:
                    s_att = student_outputs.attentions[s_index - 1].float().mean(
                        dim=1
                    )
                    t_att = (
                        teacher_outputs.attentions[t_index - 1]
                        .float()
                        .mean(dim=1)
                        .detach()
                    )
                    aux_loss = aux_loss + torch.nn.functional.mse_loss(
                        s_att, t_att
                    )
                if pairs:
                    aux_loss = aux_loss / len(pairs)
            alpha = float(args.alpha)
            loss = kd_loss * alpha + ce_loss * (1.0 - alpha)
            if output_hidden or output_attentions:
                loss = loss + 0.5 * aux_loss
            loss_value = float(loss.detach().cpu())
            if not math.isfinite(loss_value):
                raise WorkerError(
                    f"蒸馏训练在第 {epoch} 轮第 {step} 步出现非有限 loss"
                    f"（{loss_value}），已中止以避免保存损坏的学生模型。"
                    "请降低 learning_rate、改用 bf16/fp32，或检查学习率与数据。"
                )
            optimizer.zero_grad(set_to_none=True)
            if grad_scaler is not None:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(flat_trainable, 1.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flat_trainable, 1.0)
                optimizer.step()
            scheduler.step()
            epoch_loss += float(loss.detach().cpu())
            epoch_steps += 1
            log(
                f"[distill] epoch={epoch}/{args.epochs} "
                f"step={step}/{len(loader)} "
                f"loss={float(loss.detach().cpu()):.6f} "
                f"kd={float(kd_loss.detach().cpu()):.6f} "
                f"ce={float(ce_loss.detach().cpu()):.6f} "
                f"aux={float(aux_loss.detach().cpu()):.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.6g}"
            )
        log(
            f"[distill] epoch={epoch}/{args.epochs} 完成 "
            f"avg_loss={epoch_loss / max(1, epoch_steps):.6f}"
        )
    log("保存蒸馏后的学生模型...")
    _save_causal_model(student, tokenizer, output_dir, "蒸馏")
    log(f"蒸馏完成，学生模型输出：{output_dir}")
    return 0


def run_prune(args: argparse.Namespace) -> int:
    source = Path(
        _require_arg(args.model_path, "--model_path")
    ).expanduser()
    _ensure_model_dir(source, "待剪枝模型")
    output_dir = Path(_require_arg(args.output_dir, "--output_dir")).expanduser()
    method = str(args.pruning_method or "l1_unstructured").lower()
    sparsity = float(args.target_sparsity)
    if not 0.0 <= sparsity < 1.0:
        raise WorkerError("target_sparsity 必须在 0 和 1 之间")
    deps = _load_training_stack(
        require_peft=False, require_datasets=False
    )
    torch = deps["torch"]
    use_cuda = _log_torch_runtime(deps)
    try:
        import neural_compressor  # noqa: F401

        log("检测到可选依赖 neural-compressor；当前剪枝后端仍使用 torch.nn.utils.prune")
    except Exception:  # noqa: BLE001
        log(
            "未安装可选依赖 neural-compressor；当前使用 torch.nn.utils.prune 后端。"
            "如需 Neural Compressor 请安装 neural-compressor。"
        )
    method_aliases = {
        "l1_unstructured": "l1",
        "l1_norm": "l1",
        "magnitude": "l1",
        "magnitude_pruning": "l1",
        "random_unstructured": "random",
        "random": "random",
    }
    backend = method_aliases.get(method)
    if backend is None:
        raise WorkerError(
            f"未知剪枝方法：{args.pruning_method}。支持 l1_unstructured / "
            "l1_norm / magnitude / random_unstructured / random"
        )

    log(f"加载待剪枝模型：{source}")
    dtype = torch.float16 if use_cuda else torch.float32
    kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    if use_cuda:
        kwargs["device_map"] = "auto"
    model = deps["AutoModelForCausalLM"].from_pretrained(
        str(source), **kwargs
    )
    if not use_cuda:
        model = model.to("cpu")
    tokenizer = None
    try:
        tokenizer = deps["AutoTokenizer"].from_pretrained(
            str(source), trust_remote_code=True
        )
        _prepare_tokenizer(tokenizer)
    except Exception as exc:  # noqa: BLE001
        log(f"警告：未能加载 tokenizer，将只保存剪枝后的模型：{exc}")

    linear_modules = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
    ]
    if not linear_modules:
        raise WorkerError("模型中未找到可剪枝的 torch.nn.Linear 线性层")
    total_linear_params = sum(
        module.weight.numel() for _, module in linear_modules
    )
    nonzero_before = sum(
        int(torch.count_nonzero(module.weight).item())
        for _, module in linear_modules
    )
    zeros_before_total = total_linear_params - nonzero_before
    log(
        f"线性层数量：{len(linear_modules)} | 线性层总参数："
        f"{total_linear_params:,} | 剪枝前零参数：{zeros_before_total:,}"
    )
    try:
        from torch.nn.utils import prune as prune_utils
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(
            "无法导入 torch.nn.utils.prune 剪枝后端，请检查 PyTorch 安装。"
        ) from exc
    pruned_layers = 0
    if sparsity > 0:
        for _, module in linear_modules:
            try:
                if backend == "l1":
                    prune_utils.l1_unstructured(
                        module, name="weight", amount=sparsity
                    )
                else:
                    prune_utils.random_unstructured(
                        module, name="weight", amount=sparsity
                    )
                prune_utils.remove(module, name="weight")
                pruned_layers += 1
            except Exception as exc:  # noqa: BLE001
                log(f"警告：跳过无法剪枝的线性层：{exc}")
    nonzero_after = sum(
        int(torch.count_nonzero(module.weight).item())
        for _, module in linear_modules
    )
    zeros_after_total = total_linear_params - nonzero_after
    pruned_params = max(0, zeros_after_total - zeros_before_total)
    actual_sparsity = (
        zeros_after_total / total_linear_params
        if total_linear_params
        else 0.0
    )
    log(
        f"剪枝完成：layers={pruned_layers} | 剪除参数数={pruned_params:,} | "
        f"总线性层参数={total_linear_params:,} | "
        f"实际稀疏度={actual_sparsity:.2%}（目标 {sparsity:.0%}）"
    )
    log("剪枝后模型精度可能下降，建议在实验室中继续微调以恢复精度。")
    log("保存剪枝后的模型...")
    _save_causal_model(model, tokenizer, output_dir, "剪枝")
    log(f"剪枝完成，模型输出：{output_dir}")
    return 0


def run_full_finetune(args: argparse.Namespace) -> int:
    _validate_training_numbers(args)
    source = _ensure_model_dir(
        Path(_require_arg(args.model_path, "--model_path")),
        "基础模型",
    )
    output_dir = Path(_require_arg(args.output_dir, "--output_dir")).expanduser()
    deps = _load_training_stack(
        require_peft=False, require_datasets=True
    )
    torch = deps["torch"]
    use_cuda = _log_torch_runtime(deps)
    precision, dtype = _resolve_precision(
        torch, use_cuda, str(args.precision or "auto")
    )
    log(f"全量微调精度：{precision}")
    log(f"加载 tokenizer：{source}")
    tokenizer = deps["AutoTokenizer"].from_pretrained(
        str(source), trust_remote_code=True
    )
    _prepare_tokenizer(tokenizer)
    dataset = _load_text_dataset_for_task(
        deps, args, tokenizer, "全量微调"
    )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkerError(f"无法创建输出目录：{output_dir}（{exc}）") from exc
    model = _load_causal_model(
        deps, source, use_cuda, label="基础模型", dtype=dtype
    )
    model.requires_grad_(True)
    if hasattr(model, "config"):
        model.config.use_cache = False
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    log(f"可训练参数：{trainable:,} / {total:,}")
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        training_args = deps["TrainingArguments"](
            output_dir=str(output_dir),
            num_train_epochs=float(args.epochs),
            per_device_train_batch_size=int(args.batch_size),
            gradient_accumulation_steps=1,
            learning_rate=float(args.learning_rate),
            logging_strategy="steps",
            logging_steps=1,
            logging_first_step=True,
            save_strategy="no",
            report_to=[],
            remove_unused_columns=False,
            fp16=precision == "fp16",
            bf16=precision == "bf16",
            gradient_checkpointing=True,
            use_cpu=not use_cuda,
            dataloader_num_workers=0,
            disable_tqdm=True,
            seed=42,
            data_seed=42,
            save_safetensors=True,
            optim="adamw_torch",
        )
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"无法创建 TrainingArguments：{exc}") from exc
    trainer = _create_trainer(
        deps,
        model=model,
        training_args=training_args,
        dataset=dataset,
        tokenizer=tokenizer,
        callbacks=[_make_loss_callback(deps, "full")],
    )
    log("开始 Trainer.train()...")
    result = trainer.train()
    training_loss = getattr(result, "training_loss", None)
    if training_loss is not None:
        log(f"训练结束：training_loss={float(training_loss):.6f}")
    log("保存全量微调后的完整模型...")
    _save_causal_model(model, tokenizer, output_dir, "全量微调")
    log(f"全量微调完成，模型输出：{output_dir}")
    return 0


EMBEDDING_ANCHOR_KEYS = (
    "anchor",
    "query",
    "question",
    "sentence1",
    "text_a",
    "input",
    "instruction",
    "prompt",
    "user",
    "text",
    "content",
    "document",
)
EMBEDDING_POSITIVE_KEYS = (
    "positive",
    "pos",
    "passage",
    "answer",
    "sentence2",
    "text_b",
    "response",
    "completion",
    "output",
    "target",
    "assistant",
)
EMBEDDING_NEGATIVE_KEYS = (
    "negative",
    "neg",
    "hard_negative",
    "negative_text",
    "rejected",
)
EMBEDDING_SCORE_KEYS = (
    "score",
    "scores",
    "similarity",
    "sim",
    "label",
    "labels",
)


def _embedding_score(record: dict[str, Any]) -> float | None:
    for key in EMBEDDING_SCORE_KEYS:
        value = record.get(key)
        if value is None or isinstance(value, bool):
            continue
        if isinstance(value, (dict, list)):
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if 0.0 <= score <= 1.0:
            return score
    return None


def _embedding_pair_from_messages(
    record: dict[str, Any],
) -> tuple[str, str]:
    messages = _messages_from_record(record)
    if len(messages) < 2:
        return "", ""
    user_roles = {"user", "human", "prompt"}
    assistant_roles = {"assistant", "gpt", "bot", "model", "ai"}
    anchor = ""
    positive = ""
    for message in messages:
        if not anchor and message["role"].lower() in user_roles:
            anchor = message["content"]
        if not positive and message["role"].lower() in assistant_roles:
            positive = message["content"]
    if not anchor or not positive:
        anchor = messages[0]["content"]
        positive = messages[1]["content"]
    return anchor.strip(), positive.strip()


def _embedding_pair_from_record(
    record: dict[str, Any],
) -> tuple[str, str, str, float | None] | None:
    if not isinstance(record, dict):
        return None
    anchor, positive = _embedding_pair_from_messages(record)
    if not anchor or not positive:
        anchor = _first_text(record, EMBEDDING_ANCHOR_KEYS)
        positive = _first_text(record, EMBEDDING_POSITIVE_KEYS)
    if not anchor or not positive or anchor == positive:
        return None
    negative = _first_text(record, EMBEDDING_NEGATIVE_KEYS)
    if negative in (anchor, positive):
        negative = ""
    return anchor, positive, negative, _embedding_score(record)


def _collect_embedding_pairs(
    records: list[dict[str, Any]],
) -> tuple[
    list[tuple[str, str, str, float | None]], list[str], list[str]
]:
    pairs: list[tuple[str, str, str, float | None]] = []
    corpus: list[str] = []
    warnings: list[str] = []
    for record in records:
        parsed = _embedding_pair_from_record(record)
        if parsed is not None:
            pairs.append(parsed)
            continue
        text = _first_text(record, TEXT_KEYS)
        if text:
            corpus.append(text)
        else:
            warnings.append("跳过一条既没有正样本对字段、也没有可用文本的记录")
    return pairs, corpus, warnings


def _embedding_text_chunks(texts: list[str]) -> list[str]:
    chunks: list[str] = []
    seen: set[str] = set()
    for raw in texts:
        for line in re.split(r"[\r\n]+", str(raw)):
            line = line.strip()
            if not line:
                continue
            parts = re.split(
                r"(?<=[。！？!?；;])\s*|(?<=\.)\s+", line
            )
            for part in parts:
                chunk = part.strip()
                if chunk and chunk not in seen:
                    chunks.append(chunk)
                    seen.add(chunk)
    return chunks


def _pick_embedding_negative(
    pool: list[str], anchor: str, positive: str, index: int
) -> str:
    if len(pool) < 3:
        return ""
    offset = max(1, len(pool) // 3)
    for step in range(1, len(pool) + 1):
        candidate = pool[(index + offset + step - 1) % len(pool)]
        if candidate and candidate not in (anchor, positive):
            return candidate
    return ""


def _build_embedding_dataset(
    records: list[dict[str, Any]],
) -> tuple[dict[str, list[Any]], str, str, list[str]]:
    pairs, corpus, warnings = _collect_embedding_pairs(records)
    if pairs:
        scored = [score for _, _, _, score in pairs]
        if not corpus and all(score is not None for score in scored):
            return (
                {
                    "sentence1": [anchor for anchor, _, _, _ in pairs],
                    "sentence2": [positive for _, positive, _, _ in pairs],
                    "score": [float(score) for score in scored if score is not None],
                },
                "cosine",
                f"带相似度分数的正样本对 {len(pairs)} 条",
                warnings,
            )
        if corpus:
            warnings.append(
                f"检测到 {len(corpus)} 条纯文本记录；由于同时存在显式正样本对，"
                "本次优先使用显式正样本对。"
            )
        if any(score is not None for score in scored):
            warnings.append(
                "相似度分数不完整，无法统一使用 CosineSimilarityLoss，"
                "改用对比学习损失。"
            )
        pool = list(
            dict.fromkeys(
                [item for anchor, positive, _, _ in pairs for item in (anchor, positive)]
            )
        )
        triples: list[tuple[str, str, str]] = []
        for index, (anchor, positive, negative, _) in enumerate(pairs):
            chosen = negative or _pick_embedding_negative(
                pool, anchor, positive, index
            )
            if not chosen:
                triples = []
                break
            triples.append((anchor, positive, chosen))
        if triples and len(triples) == len(pairs):
            return (
                {
                    "anchor": [item[0] for item in triples],
                    "positive": [item[1] for item in triples],
                    "negative": [item[2] for item in triples],
                },
                "mnrl",
                f"正样本对 + 负样本三元组 {len(triples)} 条",
                warnings,
            )
        return (
            {
                "anchor": [item[0] for item in pairs],
                "positive": [item[1] for item in pairs],
            },
            "mnrl",
            f"正样本对 {len(pairs)} 条",
            warnings,
        )

    chunks = _embedding_text_chunks(corpus)
    if len(chunks) < 2:
        raise WorkerError(
            "语料库中不足两条可用文本，无法构建正样本对/三元组。"
            "请让 .txt 每个文件至少包含两行，或使用带 anchor/positive "
            "字段的 .jsonl。"
        )
    length_pairs: list[tuple[str, str]] = []
    for index in range(len(chunks) - 1):
        if chunks[index] != chunks[index + 1]:
            length_pairs.append((chunks[index], chunks[index + 1]))
    if not length_pairs:
        length_pairs.append((chunks[0], chunks[-1]))
    triples = []
    for index, (anchor, positive) in enumerate(length_pairs):
        negative = _pick_embedding_negative(
            chunks, anchor, positive, index
        )
        if not negative:
            triples = []
            break
        triples.append((anchor, positive, negative))
    if triples and len(triples) == len(length_pairs):
        return (
            {
                "anchor": [item[0] for item in triples],
                "positive": [item[1] for item in triples],
                "negative": [item[2] for item in triples],
            },
            "mnrl",
            f"从纯文本语料构建正样本对/三元组 {len(triples)} 条",
            warnings,
        )
    return (
        {
            "anchor": [item[0] for item in length_pairs],
            "positive": [item[1] for item in length_pairs],
        },
        "mnrl",
        f"从纯文本语料构建正样本对 {len(length_pairs)} 条",
        warnings,
    )


def _embedding_model_has_files(root: Path) -> bool:
    if (root / "modules.json").is_file():
        return True
    if not (root / "config.json").is_file():
        return False
    for path in root.glob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".safetensors":
            return True
        if path.name == "pytorch_model.bin" or (
            path.name.startswith("pytorch_model-") and path.suffix == ".bin"
        ):
            return True
    return False


def run_embedding_training(args: argparse.Namespace) -> int:
    _validate_args(args)
    base_path = _ensure_model_dir(
        Path(_require_arg(args.base_embedding_model, "--base_embedding_model")),
        "基础向量模型",
    )
    if not _embedding_model_has_files(base_path):
        raise WorkerError(
            "基础向量模型目录缺少 modules.json 或 HuggingFace 的 config.json/权重："
            f"{base_path}"
        )
    dataset_dir = Path(
        _require_arg(args.dataset_dir, "向量微调 --dataset_dir")
    ).expanduser()
    files = _dataset_files(dataset_dir)
    output_dir = Path(_require_arg(args.output_dir, "--output_dir")).expanduser()
    if output_dir.exists() and not output_dir.is_dir():
        raise WorkerError(f"输出路径不是文件夹：{output_dir}")

    if importlib.util.find_spec("sentence_transformers") is None:
        raise WorkerError("请安装 sentence-transformers", exit_code=2)
    try:
        import sentence_transformers
        from sentence_transformers import (
            SentenceTransformer,
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
        )
        from sentence_transformers.sentence_transformer import losses
        from sentence_transformers.sentence_transformer import (
            modules as st_models,
        )
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(
            f"无法导入 sentence-transformers：{exc}", exit_code=2
        ) from exc

    class _QuietSentenceTransformerTrainer(SentenceTransformerTrainer):
        """不自动生成模型卡/统计 widget 示例，避免无意义进度条。"""

        def add_model_card_callback(
            self, default_args_dict: dict[str, Any]
        ) -> None:
            del default_args_dict

    deps = _load_training_stack(
        require_peft=False, require_datasets=True
    )
    torch = deps["torch"]
    use_cuda = _log_torch_runtime(deps)
    log(f"sentence-transformers={getattr(sentence_transformers, '__version__', 'unknown')}")
    log(f"加载基础向量模型：{base_path}")
    try:
        if (base_path / "modules.json").is_file():
            model = SentenceTransformer(str(base_path))
        else:
            transformer = st_models.Transformer(str(base_path))
            dimension_getter = getattr(
                transformer, "get_embedding_dimension", None
            )
            if callable(dimension_getter):
                dimension = dimension_getter()
            else:
                dimension = transformer.get_word_embedding_dimension()
            pooling = st_models.Pooling(
                dimension,
                pooling_mode_mean_tokens=True,
            )
            model = SentenceTransformer(modules=[transformer, pooling])
        current_max_length = getattr(model, "max_seq_length", None)
        try:
            current_max_length = (
                int(current_max_length) if current_max_length else 512
            )
        except (TypeError, ValueError):
            current_max_length = 512
        model.max_seq_length = min(
            current_max_length, int(args.max_length)
        )
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"加载基础向量模型失败：{exc}") from exc
    use_cpu = not use_cuda

    records, read_warnings = _read_dataset_records(files)
    for warning in read_warnings:
        log(f"数据警告：{warning}")
    if not records:
        raise WorkerError(
            "向量微调数据集中没有可解析的样本。支持 .jsonl / .json / .txt。"
        )
    dataset_payload, loss_key, summary, build_warnings = (
        _build_embedding_dataset(records)
    )
    for warning in build_warnings:
        log(f"数据警告：{warning}")
    try:
        dataset = deps["Dataset"].from_dict(dataset_payload)
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"构建向量训练数据集失败：{exc}") from exc
    log(
        f"加载向量训练数据：{len(files)} 个文件，原始记录 {len(records)} 条，"
        f"{summary}"
    )
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WorkerError(f"无法创建输出目录：{output_dir}（{exc}）") from exc

    if loss_key == "cosine":
        loss_name = "CosineSimilarityLoss"
        loss = losses.CosineSimilarityLoss(model)
    else:
        loss_name = "MultipleNegativesRankingLoss"
        loss = losses.MultipleNegativesRankingLoss(model)
    log(
        f"损失函数：{loss_name} | batch_size={args.batch_size} | "
        f"epochs={args.epochs} | lr={args.learning_rate:g} | "
        f"device={'cuda' if use_cuda else 'cpu'}"
    )
    try:
        training_args = SentenceTransformerTrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=float(args.epochs),
            per_device_train_batch_size=int(args.batch_size),
            gradient_accumulation_steps=1,
            learning_rate=float(args.learning_rate),
            logging_strategy="steps",
            logging_steps=1,
            logging_first_step=True,
            save_strategy="no",
            report_to=[],
            remove_unused_columns=False,
            use_cpu=use_cpu,
            dataloader_num_workers=0,
            disable_tqdm=True,
            seed=42,
            data_seed=42,
            warmup_ratio=0.1,
        )
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(
            f"无法创建 SentenceTransformerTrainingArguments：{exc}"
        ) from exc
    try:
        trainer = _QuietSentenceTransformerTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            loss=loss,
            callbacks=[_make_loss_callback(deps, "embedding")],
        )
        for callback in list(trainer.callback_handler.callbacks):
            if callback.__class__.__name__ in (
                "PrinterCallback",
                "ProgressCallback",
            ):
                trainer.remove_callback(callback)
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"无法创建向量训练 Trainer：{exc}") from exc
    log("开始 SentenceTransformerTrainer.train()...")
    result = trainer.train()
    training_loss = getattr(result, "training_loss", None)
    if training_loss is not None:
        log(f"向量微调训练结束：training_loss={float(training_loss):.6f}")
    log(f"保存向量模型：{output_dir}")
    try:
        try:
            model.save(str(output_dir), create_model_card=False)
        except TypeError:
            model.save(str(output_dir))
    except Exception as exc:  # noqa: BLE001
        raise WorkerError(f"保存向量模型失败：{exc}") from exc
    modules = output_dir / "modules.json"
    weights = [
        path
        for path in output_dir.rglob("*")
        if path.is_file()
        and (
            path.suffix.lower() == ".safetensors"
            or path.name == "pytorch_model.bin"
            or (
                path.name.startswith("pytorch_model-")
                and path.suffix == ".bin"
            )
        )
    ]
    if not modules.is_file() or not weights:
        raise WorkerError(
            "向量微调已结束，但输出目录缺少 modules.json 或模型权重："
            f"{output_dir}"
        )
    log(f"向量微调完成，模型输出：{output_dir}")
    return 0


def run_training(args: argparse.Namespace) -> int:
    task = str(args.task or "instruction").lower()
    if task in ("instruction", "lora"):
        return run_instruction_training(args)
    if task == "distill":
        return run_distill_training(args)
    if task == "prune":
        return run_prune(args)
    if task == "full_finetune":
        return run_full_finetune(args)
    if task == "embedding":
        return run_embedding_training(args)
    raise WorkerError(f"未知任务：{args.task}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_training(args)
    except KeyboardInterrupt:
        error("训练被用户中止")
        return 130
    except WorkerError as exc:
        error(str(exc))
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001 - 把 traceback 留给 stderr
        error(_friendly_error(exc))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

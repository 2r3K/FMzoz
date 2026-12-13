r"""重型训练 DLC 内的训练工作单元（真实训练代码骨架）。

这个文件由主程序复制/打包到 DLC 根目录，命名为 ``trainer_worker.py``，
并由 ``python_env\python.exe`` 独立执行，绝不占用 FMzoz 主进程的
Python 环境。

用法::

    python trainer_worker.py \
      --task instruction \
      --model_path D:\models\Qwen2.5-7B-Instruct \
      --dataset_dir D:\datasets\instruct \
      --output_dir D:\output\qwen-lora \
      --lora_rank 16 \
      --epochs 3 \
      --learning_rate 1e-4 \
      --batch_size 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def log(message: str) -> None:
    print(f"[heavy] {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FMzoz Heavy Training Worker (LoRA)"
    )
    parser.add_argument(
        "--task",
        choices=("instruction", "lora"),
        default="instruction",
        help="训练任务类型",
    )
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_length", type=int, default=2048)
    return parser


def _dataset_files(dataset_dir: Path) -> list[str]:
    return [
        str(path)
        for path in sorted(dataset_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in {".jsonl", ".json"}
    ]


def _format_record(record: dict, tokenizer) -> str:
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:  # noqa: BLE001 - 模板缺失时退回纯文本
            pass
    instruction = str(
        record.get("instruction")
        or record.get("prompt")
        or record.get("question")
        or ""
    ).strip()
    extra_input = str(record.get("input") or "").strip()
    output = str(
        record.get("output")
        or record.get("response")
        or record.get("answer")
        or record.get("completion")
        or ""
    ).strip()
    if instruction:
        prompt = instruction
        if extra_input:
            prompt += "\n" + extra_input
        return (
            "### Instruction:\n"
            f"{prompt}\n\n### Response:\n{output}"
        )
    return str(record.get("text") or "").strip()


def run_training(args: argparse.Namespace) -> int:
    log("正在初始化 PyTorch...")
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        log(f"无法导入 torch：{exc}")
        return 2
    log(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    log("正在加载 transformers / peft...")
    try:
        from datasets import load_dataset
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"无法导入 transformers/peft/datasets：{exc}")
        return 2

    model_path = Path(args.model_path).expanduser()
    dataset_dir = Path(args.dataset_dir).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    if not model_path.exists():
        log(f"模型路径不存在：{model_path}")
        return 2
    files = _dataset_files(dataset_dir)
    if not files:
        log(f"数据集目录没有 .jsonl/.json：{dataset_dir}")
        return 2
    output_dir.mkdir(parents=True, exist_ok=True)

    log(f"加载 tokenizer：{model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    log("加载基础模型（bf16 优先）...")
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )

    log(f"加载数据集：{len(files)} 个文件")
    dataset = load_dataset(
        "json",
        data_files=files,
        split="train",
    )

    def tokenize_record(record):
        text = _format_record(record, tokenizer)
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        encoded["labels"] = list(encoded["input_ids"])
        return encoded

    dataset = dataset.map(
        tokenize_record,
        remove_columns=dataset.column_names,
        desc="tokenizing",
    )

    log(f"配置 LoRA：rank={args.lora_rank}")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(args.lora_rank),
        lora_alpha=max(16, int(args.lora_rank) * 2),
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    try:
        model.print_trainable_parameters()
    except Exception:  # noqa: BLE001
        pass

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=float(args.epochs),
        per_device_train_batch_size=int(args.batch_size),
        gradient_accumulation_steps=8,
        learning_rate=float(args.learning_rate),
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        fp16=False,
        gradient_checkpointing=True,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False
        ),
    )
    log("开始 Trainer.train()...")
    trainer.train()
    log("保存 LoRA adapter...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    log(f"训练完成，输出：{output_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run_training(args)
    except Exception as exc:  # noqa: BLE001 - 把 traceback 留给 stderr
        print(f"[heavy][ERROR] {exc}", file=sys.stderr, flush=True)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

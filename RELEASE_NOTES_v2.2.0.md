# FMzoz V2.2.0 — 真实指令微调（LoRA）与 DLC 训练链路

> **FMzoz - 本地AI模型部署工具**
>
> Windows 10/11 x64 · 绿色免安装 · Apache License 2.0

V2.2.0 把“指令微调（LoRA）”从 Mock 骨架推进到真实执行链路：重型训练 DLC
中的 `heavy_worker.py` 使用 transformers + peft + datasets 做真实训练，
主程序通过 `subprocess.Popen` 流式读取日志，支持中止，并校验 LoRA adapter
输出。低配强制模式仍保留“强行继续 / 取消”确认框。

## 中文更新

### 真实 LoRA 训练脚本

- `src/core/heavy_worker.py` 的 `--task instruction` 已实现真实 LoRA 训练：
  - `AutoModelForCausalLM.from_pretrained()` 加载基础模型；
  - CUDA 使用 `torch.float16` 与 `device_map="auto"`；无 GPU 自动使用
    CPU / float32；
  - 可选 `--load_in_4bit`（4-bit QLoRA，需要 CUDA 与 bitsandbytes）；
  - `peft.LoraConfig(r=lora_rank, lora_alpha=2*lora_rank,
    task_type="CAUSAL_LM")` + `get_peft_model`；
  - 常见投影层自动适配：优先 `q_proj/k_proj/v_proj/o_proj/gate_proj/
    up_proj/down_proj`，否则使用模型已发现的线性层或交给 PEFT 自动选择；
  - `transformers.Trainer` + `TrainingArguments` 训练；
  - 每个 step 输出真实日志：
    `[heavy][train] step=N/M epoch=... loss=... lr=...`；
  - 训练结束调用 `save_pretrained()` 保存
    `adapter_config.json`、`adapter_model.safetensors` 与 tokenizer 文件；
  - 数据支持目录内 `.jsonl` / `.json` / `.txt` 递归读取，容错解析
    `instruction/input/output`、`prompt/completion`、`context/response`、
    `messages` 等常见字段；坏 JSON 行跳过并输出中文警告；
  - 缺少 torch / transformers / peft / datasets 或版本不兼容时，脚本以
    非零退出码结束，并把中文原因打印到 stderr。

### 主程序调用与中止

- `InstructionFineTuningJob` 在 `force_real=True` 或显式真实模式且重型 DLC
  就绪时，调用 `python_env\python.exe heavy_worker.py`，传入
  `--task instruction`、`--model_path`、`--dataset_dir`、`--output_dir`、
  `--lora_rank`、`--epochs`、`--learning_rate`、`--batch_size`、
  `--max_length`，可选 `--load_in_4bit`；
- `HeavyTrainingRunner` 使用 `subprocess.Popen` 合并 stdout/stderr，独立读线程
  逐行回调；即使子进程暂时没有输出，点击“中止”也能及时终止；
- Windows 上中止使用 `taskkill /PID <pid> /T /F` 结束进程树，失败时回退到
  `terminate()` / `kill()`；
- 训练结束后校验退出码，并检查输出目录中的
  `adapter_config.json` 与 `adapter_model.safetensors`（或 `.bin`）存在、
  非空且不是上一次遗留的未更新文件；
- 成功提示“指令微调完成”；失败时显示明确中文原因；
- 缺少重型 DLC、`python_env\python.exe` 或 `heavy_worker.py` 时直接报错，
  不会静默回退 Mock。

### UI 联动

- 强制真实模式下，硬件不足（显存/内存低于门槛）仍会先弹出
  “强行继续 / 取消”确认框，默认“取消”；
- 真实模式终端第一行显示 **“正在启动真实指令微调（LoRA）…”**，训练中实时
  显示 step / epoch / loss / lr；
- 指令微调页新增 **选择目录…**，用于选择包含 `config.json` 的 HuggingFace
  基础模型目录；单个 `.gguf` 文件会被明确提示不能用于真实 LoRA；
- 新增 **4-bit QLoRA（低显存可选）** 复选框；
- 非强制模式下，低配或重型 DLC 未就绪时仍保持原有 Mock 行为；
- 真实模式成功提示示例：
  **“✅ 指令微调完成！已保存至：<输出目录>（真实，xx.x 秒）”**。

### 实测结果

- 环境：Windows 11，NVIDIA GeForce RTX 3050 Ti Laptop GPU（4 GB 显存），
  15.8 GB 内存，Python 3.12.10；
- 模型：`Qwen2-1.5B`（HuggingFace 目录），22 条 `.jsonl` + `.txt` 样本；
- 配置：LoRA rank 8，1 epoch，learning rate 1e-4，batch size 1，
  max length 128，4-bit QLoRA；
- 结果：真实训练约 14 秒（加载/量化模型约 1 分钟），生成
  `adapter_model.safetensors` 36,981,072 字节（35.27 MiB）；
- UI 实测：6 条样本、1 epoch、4-bit，终端真实耗时约 18.4 秒，
  成功显示 adapter 保存路径；
- `python_env\python.exe heavy_worker.py --help` 正常返回 0；
- 缺依赖 / 缺 GPU / 缺 DLC / 缺 adapter 场景均有明确中文错误与测试覆盖。

![低配真实指令微调确认框](docs/v2_instruction_force_confirm.png)

![真实 LoRA 指令微调终端日志](docs/v2_instruction_real_logs.png)

### 重型 DLC 依赖修复

本次同时把重型训练 DLC 的依赖调整到与现有 torch 兼容的组合：

```text
torch 2.5.1+cu121
transformers 4.57.6（原 5.27.1 需要 torch>=2.6，会禁用 PyTorch）
peft 0.22.0
datasets 4.0.0
accelerate 1.10.1
huggingface-hub 0.36.2
tokenizers 0.22.2
bitsandbytes 0.50.0（4-bit QLoRA，pip check 无冲突）
```

### 测试与打包

```text
509 passed, 2 warnings
FMzoz_v2.2.0_win64_green.zip
Size: 76.53 MiB (80,245,370 bytes)
SHA256: 56B57A08F108A45137D11DF6A0F0DAB97BC891C3949FCF38C600D6335018AAE2
```

Mock DLC 测试包：

```text
FMzoz_v2.2.0_win64_engine_DLC_Test.zip
SHA256: D730BEF12FD480C5DB82B01C773D1DCBF341608330E25A9233F4F3FA9D6435D7
```

- 打包目录：392 个文件，152.81 MiB；
- 绿色包内不含 `FMzoz_DLC`、`python_env`、模型权重、软著材料或 wheel；
- 打包版 `--engine-smoke` 本地推理自检通过。

### 已知边界

- 目前真正接通真实后端的训练模块只有 **指令/LoRA**；蒸馏、剪枝、全量微调、
  向量微调仍缺少真实训练适配器，强制模式下会明确报错；
- 真实训练效果取决于基础模型、数据集、DLC 内的 torch / transformers /
  peft / datasets 版本与显存；
- 4-bit QLoRA 需要 CUDA 与 bitsandbytes；CPU 模式会自动忽略 4-bit；
- DLC 内若使用 transformers 5.x，需要同时把 torch 升级到 2.6+。

## English

### Real instruction LoRA

V2.2.0 connects instruction fine-tuning to a real training path:

- `src/core/heavy_worker.py --task instruction` loads a HuggingFace model with
  `AutoModelForCausalLM.from_pretrained` (fp16 + `device_map="auto"` on CUDA,
  CPU/fp32 fallback), applies `peft.LoraConfig` + `get_peft_model`, trains with
  `transformers.Trainer`, prints `step / epoch / loss / lr` per step, and saves
  `adapter_config.json` + `adapter_model.safetensors`;
- `.jsonl` / `.json` / `.txt` datasets are parsed with tolerant field mapping
  (`instruction/input/output`, `prompt/completion`, `context/response`,
  `messages`); malformed JSON lines are skipped with warnings;
- optional `--load_in_4bit` uses `BitsAndBytesConfig` (CUDA + bitsandbytes);
- `InstructionFineTuningJob` runs DLC `python_env\python.exe heavy_worker.py`
  via `subprocess.Popen`, streams stdout/stderr line by line, maps `step=N/M`
  to progress, supports cancellation (Windows process tree termination), and
  validates fresh adapter files after a zero exit code;
- missing heavy DLC, `python_env`, `heavy_worker.py`, adapter files or
  incompatible dependencies produce explicit Chinese errors—no silent Mock
  fallback.

### UI

- Low-spec forced mode still shows the **Force continue / Cancel** confirmation
  dialog (Cancel is the default);
- first terminal line: **“正在启动真实指令微调（LoRA）…”**;
- live loss lines, success message with adapter output path;
- new **Select directory…** button for HuggingFace model folders and optional
  **4-bit QLoRA** checkbox;
- non-forced low-spec or missing-heavy-DLC setups keep the original Mock flow.

### Verified

- Windows 11, RTX 3050 Ti Laptop 4 GB, 15.8 GB RAM, Python 3.12.10;
- Qwen2-1.5B, LoRA rank 8, 1 epoch, 4-bit QLoRA, 22 samples: real training
  ~14 s, `adapter_model.safetensors` 36,981,072 bytes (35.27 MiB);
- UI run with 6 samples: 18.4 s, success message shown;
- `python_env\python.exe heavy_worker.py --help` exits 0;
- DLC dependency alignment: torch 2.5.1+cu121, transformers 4.57.6,
  peft 0.22.0, datasets 4.0.0, accelerate 1.10.1, huggingface-hub 0.36.2,
  tokenizers 0.22.2.

### Download

```text
FMzoz_v2.2.0_win64_green.zip
Size: 76.53 MiB (80,245,370 bytes)
SHA256: 56B57A08F108A45137D11DF6A0F0DAB97BC891C3949FCF38C600D6335018AAE2
Tests: 509 passed
```

### Known limits

- Only instruction/LoRA has a real training backend; distillation, pruning,
  full fine-tuning and vector fine-tuning still fail explicitly when forced.
- Real training quality depends on the base model, dataset, DLC package
  versions and GPU memory.
- transformers 5.x requires torch >= 2.6; keep transformers 4.x with torch 2.5.1.

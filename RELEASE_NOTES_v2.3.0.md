# FMzoz V2.3.0 — 蒸馏、剪枝、全量微调、向量微调接入重型 DLC

> **FMzoz - 本地AI模型部署工具**
>
> Windows 10/11 x64 · 绿色免安装 · Apache License 2.0

V2.3.0 将实验室的蒸馏、剪枝、全量微调与向量微调四个模块从 Mock/接口骨架推进到
真实执行链路：重型训练 DLC 中的 `heavy_worker.py` 提供五类任务的统一分支，
主程序通过 `subprocess.Popen` 流式读取日志，支持中止，并校验任务产物。
低配强制模式仍保留“强行继续 / 取消”确认框，缺少依赖或组件时明确中文报错，
不静默回退 Mock，也不伪造训练成功。

## 中文更新

### 五类真实训练任务

`src/core/heavy_worker.py` 现支持以下 `--task`：

| 任务 | 真实实现 | 主要参数 |
| --- | --- | --- |
| `instruction` / `lora` | transformers + peft，可选 4-bit QLoRA（V2.2.0 已有） | `--lora_rank`、`--load_in_4bit` |
| `distill` | 教师 `torch.no_grad()` 软标签；学生 KL 散度 + 交叉熵；支持 `standard_kd` / `feature_alignment` / `attention_transfer` | `--teacher_model_path`、`--student_model_path`、`--strategy`、`--temperature`、`--alpha` |
| `prune` | `torch.nn.utils.prune` 对全部 `torch.nn.Linear` 剪枝，`prune.remove` 固化掩码，输出剪除参数数与实际稀疏度 | `--pruning_method`、`--target_sparsity` |
| `full_finetune` | 全部参数 `requires_grad=True`，`transformers.Trainer`；CUDA 自动选择 fp16/bf16；OOM 中文建议 | `--precision` |
| `embedding` | `sentence-transformers`，显式 pair/triplet/score 或纯文本自动构造；MNRL / CosineSimilarityLoss；保存含 `modules.json` 的目录 | `--base_embedding_model`、`--batch_size` |

- 蒸馏三种策略：
  - `standard_kd`：KL 散度 + 交叉熵；
  - `feature_alignment`：额外添加学生→教师隐藏层投影 MSE；
  - `attention_transfer`：以 eager 注意力实现加载，额外添加注意力图 MSE；
  - 非有限 loss 会显式中止，避免保存 NaN 权重后仍报告成功；
  - 校验教师参数量大于学生、教师/学生词表大小一致、共享 tokenizer。
- 剪枝：
  - `l1_unstructured` / `l1_norm` / `magnitude` 映射到 `l1_unstructured`，
    `random_unstructured` / `random` 映射到 `random_unstructured`；
  - 缺少可选 `neural-compressor` 时明确记录“当前使用 torch.nn.utils.prune 后端”，
    不视为失败；
  - 日志打印线性层数量、总参数、剪除参数数、实际稀疏度，并提示继续微调恢复精度。
- 全量微调：
  - CUDA 可用时按 `--precision auto|fp16|bf16` 选择；
  - OOM 时输出“显存不足（CUDA out of memory）”并建议降低 batch、改用
    LoRA/QLoRA 或更小模型。
- 向量微调：
  - 支持 SentenceTransformer 目录，也支持带 `config.json`/权重的普通
    HuggingFace 目录（自动做 mean pooling）；
  - 带完整 `score` 的 pair 自动选用 `CosineSimilarityLoss`；
  - pair/triplet 或纯文本自动选用 `MultipleNegativesRankingLoss`；
  - 缺少 `sentence-transformers` 时以退出码 2 精确输出
    **“请安装 sentence-transformers”**；
  - 保存 `modules.json`、`config_sentence_transformers.json` 与权重。

### 主程序 Job 与公共执行层

新增 `src/core/heavy_task.py`，四个 Job 的 Real 分支共用以下流程：

- 解析重型 DLC，优先使用 Job 传入路径，其次 `RuntimeManager.detect()`；
- 校验 `python_env\python.exe` 与 `heavy_worker.py`（兼容 `trainer_worker.py`
  与多位置）；
- 调用 `HeavyTrainingRunner`，通过 `subprocess.Popen` 合并 stdout/stderr，
  逐行流式回显；
- 记录输出目录快照，校验要求产物存在、非空且 mtime/size 已更新，避免把上次
  旧文件当成本次成功；
- 取消时终止进程树；失败时把 worker 中文错误和退出码转换为各 Job 的异常类。

`DistillationJob`、`PruningJob`、`FullFineTuningJob`、
`EmbeddingFineTuningJob` 在 `mode=real` 或 `force_real=True` 时均走真实链路。
缺失 DLC、`python_env\python.exe`、`heavy_worker.py`、依赖或产物时明确报错，
绝不回退 Mock。

### UI

- 蒸馏：教师模型、学生模型、数据集、输出目录、策略；新增教师/学生
  “选择目录…”按钮；
- 剪枝：模型目录、剪枝方法、稀疏度滑块、输出目录；新增真实模型目录选择；
- 全量微调：模型目录、数据集、输出目录、学习率、轮数、精度与目录选择；
- 向量微调：基础 Embedding 模型、语料库、输出目录、Batch Size（4/8/16/32）、
  轮数与目录选择；
- 强制真实模式低配时统一弹出
  “检测到当前硬件配置可能不足以运行真实任务（如显存 4GB）……是否强行继续？”
  按钮为 **强行继续 / 取消**，默认取消；四个新页面复用同一确认入口；
- 非强制模式下，重型 DLC 未就绪或硬件不足时保持 Mock 行为；
- 缺少重型组件时以 `QMessageBox.warning` 显示明确中文错误，不静默失败。

### 重型 DLC 依赖

本次将重型 DLC 更新到 V2.3.0：

```text
torch 2.5.1+cu121
transformers 4.57.6
peft 0.22.0
datasets 4.0.0
accelerate 1.10.1
bitsandbytes 0.50.0
sentence-transformers 5.7.0
scipy 1.18.1
scikit-learn 1.10.0
huggingface-hub 0.36.2
tokenizers 0.22.2
```

- `pip check` 无冲突；
- `neural-compressor` 为剪枝可选依赖，未安装只记录提示；
- `transformers 5.x` 需要 `torch>=2.6`，不能与 torch 2.5.1 混用；
- 重型 DLC 的 `runtime_manifest.json` 更新为 2.3.0，组件列表新增
  `sentence-transformers`。

### 真实验证

使用 DLC 的 `python_env\python.exe` 和极小型本地模型完成四条真实链路：

```text
蒸馏（standard_kd / feature_alignment / attention_transfer）
剪枝（magnitude，50% 目标稀疏度）
全量微调（Trainer，bf16，7 步）
向量微调（MNRL；另验证 CosineSimilarityLoss 与纯文本自动构造）
```

- 蒸馏：教师 78,912 参数 / 学生 11,680 参数，生成 `config.json`、
  `model.safetensors`、tokenizer；
- 剪枝：8 个线性层、10,368 个线性层参数，50% 目标下实际稀疏度 50.00%；
- 全量微调：7 步 Trainer 日志，输出完整模型；
- 向量微调：输出 `modules.json` 与 `model.safetensors`，可被再次加载；
- 所有场景在本机 Windows 11 + RTX 3050 Ti Laptop 4GB + 15.8GB 内存上执行；
- UI 端通过临时配置和临时运行时状态，不修改用户设置或运行时状态文件。

### 测试与打包

```text
546 passed, 2 warnings
FMzoz_v2.3.0_win64_green.zip
Size: 78.16 MiB (81,956,791 bytes)
SHA256: 48184BF427A541583B06B20EFCFA29290F17A283EFB7D79A85FBB48048C5CE30
```

Mock DLC 测试包：

```text
FMzoz_v2.3.0_win64_engine_DLC_Test.zip
SHA256: CF7BBB6E431D6EAF427AFB56E9C657833D54C0C5BD84F8F55316520591BDDDA5
```

- 打包目录：401 个文件，154.30 MiB；
- `FMzoz.exe` 20.24 MB，`【点击这里启动】FMzoz_Setup.exe` 8.07 MB；
- 绿色包内不含 `FMzoz_DLC`、`python_env`、模型权重、软著材料或 wheel；
- 打包版 `--engine-smoke` 本地推理自检通过；
- 新增测试：
  - `test_heavy_four_tasks.py`：四任务流式日志、参数透传、取消、失败、
    缺少 DLC/python_env/worker；
  - `test_ui_four_real.py`：四个真实 UI 页面与低配确认复用；
  - `test_heavy_worker.py`：`--help`、四个任务的缺依赖中文错误；
  - 既有 `test_distiller.py` / `test_pruner.py` / `test_full_finetuner.py` /
    `test_embedding_finetuner.py` 继续覆盖 Mock 与防呆。

![低配确认复用](docs/v230_distill_force_confirm.png)

![真实蒸馏终端](docs/v230_distill_real_logs.png)

![真实剪枝终端](docs/v230_prune_real_logs.png)

![真实全量微调终端](docs/v230_full_real_logs.png)

![真实向量微调终端](docs/v230_embedding_real_logs.png)

缺少重型训练 DLC 时的错误提示：

![蒸馏错误提示](docs/v230_distill_error.png)

![剪枝错误提示](docs/v230_prune_error.png)

![全量微调错误提示](docs/v230_full_error.png)

![向量微调错误提示](docs/v230_embedding_error.png)

### 已知边界

- 截图与实测使用极小型本地模型（便于在 4GB 显卡上快速完成四条真实链路），
  主要验证“执行接口、参数、日志、产物、错误与取消”完整可用；真实 7B 级效果
  仍取决于模型、数据、显存与 DLC 版本；
- 全量微调在 4GB 显卡上不适合真实大模型，OOM 时会明确提示改用 LoRA/QLoRA
  或更小模型；
- 旧版 V2.1 的 `FineTuner` / `Pruner` / `Distiller` 门面类仍保留能力门控与
  占位错误，实际 UI 和真实任务使用各 Job 与 `heavy_worker.py`；
- `neural-compressor` 未安装时仍可剪枝，但属于 PyTorch 基础剪枝后端；
- 真实训练质量取决于 DLC 内 torch / transformers / peft /
  sentence-transformers 版本与硬件。

## English

### Real distillation, pruning, full fine-tuning and embedding training

V2.3.0 connects four lab modules to real training in the Heavy DLC. The unified
worker `heavy_worker.py` supports five `--task` values:

- `instruction` / `lora`: transformers + peft LoRA, optional 4-bit QLoRA;
- `distill`: teacher soft labels under `torch.no_grad()`, student trained with
  KL divergence + cross-entropy; supports `standard_kd`, `feature_alignment`
  (hidden-state projection MSE) and `attention_transfer` (eager attention map
  MSE); validates teacher/student parameter and vocabulary compatibility;
- `prune`: `torch.nn.utils.prune` over all `torch.nn.Linear` layers with
  `l1_unstructured` / `random_unstructured`, reports removed parameters and
  actual sparsity, and recommends fine-tuning afterwards;
- `full_finetune`: all parameters trainable through `transformers.Trainer`;
  fp16/bf16 selection on CUDA; OOM suggests smaller batch, LoRA/QLoRA or a
  smaller model;
- `embedding`: `sentence-transformers` training from explicit pairs, triplets,
  scored pairs or plain text, using MultipleNegativesRankingLoss or
  CosineSimilarityLoss, saving a loadable directory with `modules.json`.

### Jobs and shared executor

`src/core/heavy_task.py` resolves the heavy DLC, validates
`python_env\python.exe` and `heavy_worker.py`, streams stdout/stderr via
`subprocess.Popen`, supports cancellation, and verifies that required artifacts
exist, are non-empty and were freshly updated. Missing DLC, Python, worker,
dependencies or outputs produce explicit Chinese errors—never a silent Mock
fallback.

### UI

Four pages now expose complete real-mode parameters and directory pickers.
Non-forced low-spec or missing-heavy installations keep Mock. Forced real mode
reuses the same **Force continue / Cancel** confirmation dialog (Cancel is the
default) for low-spec hardware.

### DLC dependencies

The validated combination is torch 2.5.1+cu121, transformers 4.57.6, peft
0.22.0, datasets 4.0.0, accelerate 1.10.1, bitsandbytes 0.50.0,
sentence-transformers 5.7.0, scipy 1.18.1, scikit-learn 1.10.0,
huggingface-hub 0.36.2 and tokenizers 0.22.2. `neural-compressor` is optional.
transformers 5.x requires torch >= 2.6 and must not be mixed with torch 2.5.1.

### Verified

Real tasks were run through the DLC Python with tiny local models: distillation
(78,912-parameter teacher / 11,680-parameter student), pruning (8 linear layers,
10,368 linear parameters, 50.00% actual sparsity), full fine-tuning (7 Trainer
steps) and embedding training (triplets plus scored and plain-text variants).
All screenshots were generated with temporary configuration/runtime state; user
settings and the real runtime state file were not modified.

### Download and tests

```text
FMzoz_v2.3.0_win64_green.zip
Size: 78.16 MiB (81,956,791 bytes)
SHA256: 48184BF427A541583B06B20EFCFA29290F17A283EFB7D79A85FBB48048C5CE30
Tests: 546 passed, 2 warnings

FMzoz_v2.3.0_win64_engine_DLC_Test.zip
SHA256: CF7BBB6E431D6EAF427AFB56E9C657833D54C0C5BD84F8F55316520591BDDDA5
```

### Known limits

- Screenshots and verification use tiny local models to keep the 4GB GPU
  workflow fast; they validate execution, parameters, logs, artifacts,
  cancellation and error handling, not production-scale model quality.
- Full fine-tuning of large models is not practical on 4GB GPUs; OOM produces
  an explicit recommendation.
- Legacy V2.1 facade classes remain as capability-gating stubs; the UI uses the
  Job classes and `heavy_worker.py`.
- `neural-compressor` is optional and not required for basic pruning.

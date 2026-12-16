# FMzoz 实验室（Lab）架构说明

> 版本：V2.3.2  
> 适用模块：`src/core/capability.py`、`src/core/quantizer.py`、
> `src/ui/widgets/lab_panel.py`、`src/core/fine_tuner.py`、
> `src/core/pruner.py`、`src/core/distiller.py`

## 1. 设计目标

实验室不是“所有机器都假装能跑”的展示页，而是一个**按硬件能力分级、
明确区分真实执行与模拟演示**的扩展框架：

1. 低配机器只允许推理和 Mock 演示，避免用户误以为真的在训练/量化；
2. 中配机器开放 LoRA、向量微调等轻量训练接口；
3. 高配机器才允许真实 GGUF 量化、全量微调、剪枝与蒸馏；
4. 真实工具链尚未随安装包分发时，必须明确报错，**绝不伪造成功**；
5. 所有能力判断集中在 `CapabilityManager.can_run()`，避免 UI 与底层各写一套规则；
6. **由于真实的 AI 训练/量化引擎（PyTorch、CUDA、llama.cpp 等）体积高达数 GB，我们采用 DLC（扩展包）模式独立分发。**

## 2. 能力分级

`CapabilityManager` 读取 `HardwareInfo` 中的 `vram_total_gb` 与
`ram_total_gb`，同时满足显存和内存门槛才进入下一等级。

| 等级 | 显存 | 内存 | 定位 | 真实可用功能 |
| --- | --- | --- | --- | --- |
| `TIER_LOW` | < 8 GB | < 32 GB | 仅推理 + 演示模拟 | 无（Mock 量化） |
| `TIER_MID` | ≥ 8 GB | ≥ 32 GB | 部分真实训练 | LoRA、向量微调 |
| `TIER_HIGH` | ≥ 24 GB | ≥ 64 GB | 真实生产实验 | 全量微调、真实 GGUF 量化、剪枝、蒸馏 |

说明：

- 核显、虚拟显卡、未完成硬件扫描一律按 `TIER_LOW` 处理（fail closed）；
- 只有显存达标、内存不足，或只有内存达标、显存不足，都不会越级；
- 高配门槛是 24 GB + 64 GB，不把 24 GB + 32 GB 误判为高配；
- 本机实测为 RTX 3050 Ti Laptop 4 GB + 15.85 GB 内存，属于 `TIER_LOW`，
  UI 会显示黄色“演示模拟模式”。

### 功能矩阵

| feature_name | 最低等级 | 当前实现 |
| --- | --- | --- |
| `inference` | LOW | 本地 GGUF 推理 |
| `mock_quantize` | LOW | 64 KB 占位 GGUF + 模拟进度 |
| `lora_finetune` | MID | `InstructionFineTuningJob` Mock + 真实 LoRA（重型 DLC） |
| `vector_finetune` | MID | `EmbeddingFineTuningJob` Mock + 真实 sentence-transformers（重型 DLC） |
| `full_finetune` | HIGH | `FullFineTuningJob` Mock + 真实 transformers.Trainer（重型 DLC） |
| `real_quantize` | HIGH | llama-quantize 真实 subprocess |
| `prune` | HIGH | `PruningJob` Mock + 真实 torch.nn.utils.prune（重型 DLC） |
| `distill` | HIGH | `DistillationJob` Mock + 真实教师/学生蒸馏（重型 DLC） |

`can_run()` 支持常见别名（`lora`、`full`、`quantize`、`pruning` 等），
未知功能一律返回 `False`，避免未来新增功能时误解锁。

## 3. UI 联动

`LabPanel` 接收真实的 `HardwareInfo`，主窗口硬件扫描完成后调用
`set_hardware()` 重新评估：

- `TIER_LOW`：顶部黄色提示“实验室功能已进入【演示模拟模式】”，
  量化按钮仍可点击，但日志明确写“已静默降级为模拟模式”；
- `TIER_MID`：顶部蓝色提示“部分功能可用”，LoRA/向量微调接口允许进入；
- `TIER_HIGH`：顶部绿色提示“实验室功能已解锁【真实执行模式】”，
  量化器会走 `real_quantize()` 真实框架，而不是 Mock。

模式徽章同步显示 `DEMO MODE · TIER LOW` / `PARTIAL · TIER MID` /
`REAL MODE · TIER HIGH`，避免用户只看到按钮而不知道当前是演示还是真实。

## 4. 量化器双模式

### 4.1 Mock 模式

`QuantizerEngine.start_quantization(..., mode="mock")`：

- 10 秒时间轴，50 个进度步进；
- 进度回调 `on_progress(percent, message)`；
- 日志覆盖加载权重、缩放因子、矩阵压缩、GGUF 文件头等阶段；
- 输出 64 KB 占位文件，带 `GGUF` 魔数与
  `FMZOZ_SIMULATED_QUANTIZATION` 标记；
- 不会加载真实权重，不调用 llama.cpp。

### 4.2 Real 模式

`QuantizerEngine.real_quantize(input_path, output_path, target_format)`：

- 检查输入是否为 `.gguf`；
- 通过 `resolve_llama_quantize()` 查找 `llama-quantize.exe`：
  - 构造参数；
  - `FMZOZ_LLAMA_QUANTIZE` 环境变量；
  - 打包目录 / `_internal` / 项目 `tools`；
  - PATH；
- 使用参数列表调用 `subprocess`，不经过 shell，避免命令注入；
- 捕获 stdout/stderr 写入实验室日志；
- 非零退出码、输出文件缺失都会明确报错；
- 当前不随包分发 C++ 工具链，找不到时会提示“真实模式需要额外打包
  llama.cpp 工具链；当前机器只能使用模拟模式”。

**重要限制：** 当前 UI 扫描的是 FP16/BF16 的 safetensors/pth/bin，
而 `llama-quantize` 只能量化 GGUF。真实生产链路必须增加：

```text
HuggingFace 权重
  → convert_hf_to_gguf.py（Python 转换）
  → F16 GGUF
  → llama-quantize.exe
  → Q4_K_M/Q5_K_M/Q8_0 GGUF
```

因此 `real_quantize()` 目前对非 GGUF 输入会明确拒绝，而不是偷偷跑 Mock。

### 4.3 蒸馏器双模式（V2.3.0）

`DistillationJob` 接收教师模型、学生模型、数据集目录、输出目录、策略、
temperature、alpha、学习率、轮数、batch 与 max_length：

- `MODE_MOCK`：低/中配执行，12 秒时间轴模拟数据集加载、教师软标签、
  学生反向传播，滚动输出 `Loss / Epoch / LR / Acc`，写出 48 KB 占位
  `.gguf`；
- `MODE_REAL`（或 `force_real=True`）：通过重型 DLC 的
  `heavy_worker.py --task distill` 执行真实蒸馏；教师前向在
  `torch.no_grad()` 下生成软标签，学生使用 KL 散度 + 交叉熵训练；
  `standard_kd` / `feature_alignment` / `attention_transfer` 三种策略；
- 教师参数小于学生时，核心和 UI 双层拦截；worker 再次校验；
- 数据集必须包含 `.jsonl` / `.txt`；
- Mock 占位文件带 `FMZOZ_SIMULATED_DISTILLATION` 标记，不能加载；
- 缺少 DLC/python_env/worker/依赖时明确中文报错，不退回 Mock；
- 详见 4.17。

### 4.4 剪枝器双模式（V2.3.0）

`PruningJob` 接收模型、输出目录、剪枝方法（L1 Norm / Magnitude / Random）
与目标稀疏度：

- `MODE_MOCK`：12 秒模拟 291 层权重分析、重要性评分、参数移除、
  GGUF 重新打包；稀疏度 > 80% 时日志追加能力破坏警告；
- 输出 `<模型名>-sparsity-<百分比>.gguf`（48 KB），带
  `FMZOZ_SIMULATED_PRUNING` 标记；
- `MODE_REAL`（或 `force_real=True`）：通过
  `heavy_worker.py --task prune` 对全部 `torch.nn.Linear` 执行
  `torch.nn.utils.prune` 并保存模型；L1 Norm / Magnitude 映射到
  `l1_unstructured`，Random 映射到 `random_unstructured`；
- 输出线性层数量、总参数、剪除参数数量与实际稀疏度；结束后建议微调；
- `neural-compressor` 为可选依赖，缺少时只记录提示；
- 真实剪枝后精度可能下降，需要后续微调恢复，不能只删权重就结束；
- 详见 4.17。

### 4.5 全量微调双模式（V2.3.0）

`FullFineTuningJob` 接收基础模型、数据集目录、输出目录、学习率、训练轮数、
batch、max_length 与精度策略：

- `MODE_MOCK`：低/中配执行，约 14 秒模拟全参数更新、AdamW 优化器状态、
  bf16 混合精度、梯度检查点与 8 卡训练时间；终端输出
  `Initializing full parameter updates for 7B model...`、
  `Full fine-tuning requires ~56GB VRAM for weights + gradients +
  optimizer states.`、`Epoch n/N | Loss: ... | LR: ...` 与
  `Simulating highly intensive matrix multiplications...`；
- 输出 `<模型名>-full-ft.gguf`（64 KB），带
  `FMZOZ_SIMULATED_FULL_FINETUNE` 标记，最后一行固定为
  `Full fine-tuning simulated successfully. Real training requires
  cloud A100/H100 clusters.`；
- `MODE_REAL`（或 `force_real=True`）：通过
  `heavy_worker.py --task full_finetune` 使用 `transformers.Trainer` 全参数
  训练；CUDA 可用时按 `--precision auto|fp16|bf16` 选择精度；
- OOM 时输出“显存不足（CUDA out of memory）”并建议降低 batch、改用 LoRA/QLoRA
  或更小模型；
- UI 在开始按钮上方固定红色横幅，提示普通电脑强行运行可能内存溢出/死机；
- 训练结束保存完整模型与 tokenizer，校验 `config.json` 与权重非空；
- 详见 4.17。

### 4.6 向量微调双模式（V2.3.0）

`EmbeddingFineTuningJob` 接收基础 Embedding 模型、语料库目录、输出目录、
Batch Size、训练轮数与学习率：

- `MODE_MOCK`：低配执行，约 12 秒模拟文本抽取、三元组/正负样本构建、
  Cosine Similarity Loss 与检索评估；终端输出
  `Loading embedding model: bge-m3...`、
  `Constructing triplet dataset from .jsonl/.txt...`、
  `Epoch n/N | Cosine Loss: ...` 与
  `Computing Cosine Similarity Loss with in-batch negatives...`；
- 输出 `<模型名>-custom-embedding.bin`（64 KB），带
  `FMZOZ_SIMULATED_EMBEDDING` 标记，最后一行固定为
  `Embedding fine-tuning completed. You can use this in the Local
  Knowledge Base.`；
- `MODE_REAL`（或 `force_real=True`）：通过
  `heavy_worker.py --task embedding` 使用 `sentence-transformers` 训练；
  - 有完整 `score` 的正样本对用 `CosineSimilarityLoss`；
  - 正样本对/三元组或纯文本用 `MultipleNegativesRankingLoss`；
  - 语料支持 `.jsonl` / `.json` / `.txt`，框架支持显式字段和自动构造；
  - 保存包含 `modules.json`、配置与权重的可加载目录；
- Batch Size 只允许 4 / 8 / 16 / 32，核心与 UI 双层校验；
- 缺少 `sentence-transformers` 时精确报“请安装 sentence-transformers”；
- 详见 4.17。

### 4.7 指令微调双模式（V2.1.0）

`InstructionFineTuningJob` 接收基础模型、指令数据集、输出目录、
LoRA Rank、学习率与训练轮数：

- `MODE_MOCK`：低配执行，约 13 秒模拟指令格式化、LoRA 注入、
  可训练参数统计与 CrossEntropy Loss；终端输出
  `Formatting instruction dataset into prompt-completion pairs...`、
  `Injecting LoRA adapters with rank=16...`、
  `Trainable params: 21.5M || All params: 7.6B || Trainable%: 0.28%`、
  `Epoch n/N | CrossEntropy Loss: ... | LR: ...`；
- 输出 `<模型名>-instruct-lora-r<rank>.gguf`（64 KB），带
  `FMZOZ_SIMULATED_INSTRUCTION_FINETUNE` 标记；
- `MODE_REAL`（或 `force_real=True`）在重型训练 DLC 就绪时调用
  `python_env\python.exe heavy_worker.py`，由真实
  `transformers.Trainer` + `peft.LoraConfig` / `get_peft_model` +
  `datasets` 执行 LoRA 训练；可选 bitsandbytes 4-bit QLoRA；
- LoRA Rank 只允许 8 / 16 / 32 / 64，核心与 UI 双层校验；
- 真实模式必须选择 HuggingFace 模型目录（含 `config.json` 与权重）；
- 缺少 DLC、`python_env`、`heavy_worker.py` 或 adapter 文件时明确报错，
  绝不伪造训练成功或回退 Mock；
- 详见 4.16。

### 4.8 Real Engine DLC（V2.1.0）

**设计理念：由于真实的 AI 训练/量化引擎（PyTorch、CUDA、llama.cpp 等）体积高达数 GB，我们采用 DLC（扩展包）模式独立分发。**

- 主程序不携带 PyTorch / CUDA / transformers / peft / bitsandbytes；
- DLC 命名规范：

```text
FMzoz_vX.X.X_win64_engine_DLC.zip
```

- 用户手动解压后，在实验室点击“📂 导入真实引擎 (DLC)”选择文件夹；
- `RuntimeManager` 负责核心组件校验、绝对路径持久化与路径丢失检测；
- 状态文件：`%LOCALAPPDATA%\fmzoz\configs\real_runtime.json`；
- 核心组件至少包含 `llama-quantize.exe` 或 `python_runtime/`；
- 必须包含 `runtime_manifest.json`，其中 `version` 非空、
  `components` 为非空数组；
- 制作与打包规范见 `docs/DLC_GUIDE.md`；
- 选择盘符根目录时拒绝，并提示“请选择解压后的引擎包文件夹”；
- 记录路径被删除时，自动清除状态并降级为“未导入”；
- 支持 `FMZOZ_RUNTIME_STATE` 重定向状态文件。

状态机：

| 硬件 | DLC 状态 | UI |
| --- | --- | --- |
| `TIER_LOW` | 任意 | 黄色演示模式 |
| `TIER_MID/HIGH` | 未导入 | 黄色“请先下载安装引擎包” |
| `TIER_MID/HIGH` | 路径已失效 | 黄色“原路径已删除，状态已重置” |
| `TIER_MID/HIGH` | 已就绪 | 绿色“真实引擎已就绪” |

真实量化链路：

```text
F16 GGUF
  → DLC/llama-quantize.exe
  → subprocess.Popen(stdout=PIPE, stderr=STDOUT)
  → 逐行回显实验室终端
  → 校验输出文件
```

V2.1.0 只接通真实 GGUF 量化；V2.1.1 起支持低配强制真实模式；
V2.2.0 起，指令微调在重型训练 DLC 就绪时交给 `heavy_worker.py`
执行真实 LoRA 训练；V2.3.0 起，蒸馏、剪枝、全量微调、向量微调也通过
`heavy_worker.py` 接入真实训练。

### 4.9 重型训练引擎 DLC（V2.1.0）

DLC 根目录同时包含 `python_env/` 与 `heavy_worker.py`（旧名
`trainer_worker.py` 兼容）时，判定为**重型训练 DLC**：

- `RuntimeManager.check_heavy_env()` 调用：

```text
python_env\python.exe -c
"import torch; import transformers; print(torch.cuda.is_available())"
```

- 兼容 worker 多位置：`heavy_worker.py` / `trainer_worker.py` 可位于 DLC
  根目录、`python_env/`、`python_runtime/` 或 `runtime/`；
- worker 完全缺失时，从主程序 `_internal/src/core/heavy_worker.py`
  自动复制为 DLC 根目录的 `heavy_worker.py`；
- 导入失败时输出 `[DEBUG] DLC path / python_env / python.exe /
  worker / manifest` 详细路径；

- 结果写入 `real_runtime.json`：
  `heavy_training / heavy_verified / cuda_available / heavy_message`；
- 硬件达标且环境通过时显示：
  **“🟢 重型训练引擎就绪，硬件已达标，可执行蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”**；
- 主进程 `HeavyTrainingRunner` 用 `subprocess.Popen` 调用 DLC 的
  `python_env/python.exe + heavy_worker.py`；
- stdout/stderr 合并后逐行回显，强制 `PYTHONIOENCODING=utf-8`；
- 工作脚本按 `--task` 使用 transformers / peft / datasets /
  sentence-transformers 执行五类训练；
- 训练型 DLC 不包含 `llama-quantize.exe` 时，量化仍回退 Mock；
- 构建方法见 `docs/Heavy_DLC_Guide.md`。

当前边界：架构、环境探针、Popen 调度与五类真实训练工作单元已落地；
真实训练效果取决于 DLC 内依赖版本、模型、数据集与显存。

### 4.10 引擎卸载与路径自检（V2.1.0）

- `RuntimeManager.unload_engine() -> bool`：
  - 清除 `_last_heavy_status` 等内存状态；
  - 将 `real_runtime.json` 写为 `status="not_installed"`；
  - 不删除用户 DLC 目录；
- UI 在已挂载时显示 **“⏏️ 卸载引擎”**；
- 二次确认后刷新：
  - 绿色横幅消失；
  - 导入按钮恢复；
  - 低配硬件回到黄色演示模式；
- 启动/进入实验室自动调用 `detect()`：
  - 路径缺失时写 `status="path_missing"`；
  - 顶部显示黄色：
    **“⚠️ 检测到之前的真实引擎路径已失效，已自动为您卸载。请重新导入 DLC。”**
  - `path_missing` 状态持久化，第二次刷新不会丢失提示；
- 卸载/失效都只处理挂载状态，不触碰用户 DLC 文件。

### 4.11 模型扫描进度（V2.1.0）

进入蒸馏/剪枝/全量/向量/指令页面时：

- `_LabScanWorker(QThread)` 在后台执行
  `LocalModelManager.scan_all()` 与 `QuantizerEngine.scan_models()`；
- 页面立即切换，顶部显示“正在扫描本地模型，请稍候…”和
  `QProgressBar` 不定进度；
- 完成后统一填充教师/学生、剪枝、全量、向量、指令五组下拉框；
- 扫描线程未结束时重复切换页面会复用当前扫描，不叠加线程；
- 关闭窗口时 `shutdown()` 等待扫描线程结束；
- 测试用 `tests/lab_helpers.py::wait_for_lab_scan()` 等等待扫描完成。

### 4.12 真实量化与 DLC 组件清单（V2.1.0）

- `QuantizerEngine` 支持 `dlc_path`，从 DLC 根目录、`bin/`、
  `llama.cpp/`、`tools/`、`runtime/` 等目录解析 `llama-quantize.exe`；
- 命令固定为 `llama-quantize.exe input.gguf output.gguf Q4_K_M`；
- `_run_streaming()` 使用读线程 + `queue.Queue`，主线程轮询取消标记，
  日志逐行回调到实验室终端；
- 成功后校验输出文件存在、≥ 1 KB 且以 `GGUF` 开头；
- 缺工具或硬件允许真实但工具缺失时抛出/显示明确错误，不伪造成功；
- `LabPanel.quantization_finished` 由 `MainWindow` 接收，刷新本地模型库、
  对话与工具集模型列表；
- 导入 manifest 的 `version` / `components` 显示在
  `runtime_manifest_label`，并将组件映射为中文支持功能。

### 4.13 量化页输入目录与模型过滤（2026-12-15 修订）

- 量化页不再扫描 `model_roots()` 的全部目录，只扫描用户在 **输入目录** 中
  选择的文件夹；磁盘根目录（如 `D:\`）会被拒绝；
- 输入目录保存到 `AppConfig.quantizer_input_dir`，下次打开页面自动恢复；
- 模型选择由 `QTableWidget` 改为 `QComboBox`，显示相对输入目录的路径、
  格式与大小，完整路径放在 tooltip 和模型详情标签；
- `QuantizerEngine.scan_models()` 增加文件头识别，避免普通 `.bin` 被误报：
  - GGUF：`GGUF` 魔数；
  - Safetensors：8 字节头长 + JSON 头 + 张量偏移校验；
  - `.bin/.pth/.pt/.ckpt`：torch zip（含 `data.pkl`）或旧式 pickle；
  - `ggml-vocab-*.gguf` 等词表文件跳过；
- 文件头识别已抽到 `src/core/model_files.py`，`LibraryManager.scan_all()` 与
  `QuantizerEngine.scan_models()` 共用；其它实验室页面的 `_LabScanWorker` 同步受益；
- 该修订解释了旧页面“发现 299 个模型”的根因：当时配置的
  `manual_scan_dirs` 含 `D:\`，旧扫描器只按后缀收集，SketchUp / Steam
  等普通 `.bin` 也被计入。

### 4.14 模型库 / 对话 / 工具集统一扫描（2026-12-15 修订）

- 新增 `src/core/model_files.py`，收口 GGUF 魔数、Safetensors 头、
  PyTorch zip/pickle、词表/投影器辅助文件判断；
- `LocalModelManager`：
  - 只收录通过 `GGUF` 魔数的文件；
  - `ggml-vocab-*.gguf`、`mmproj-*.gguf` 被过滤；
  - 磁盘根目录在 `scan` / `manual_scan_dir` / `add_manual_dir` 三个入口均被拒绝；
  - 启动时移除 `manual_scan_dirs` 中旧有的根目录并写回配置，不删除磁盘文件；
- 对话体验、工具集、实验室模型下拉继续调用 `LocalModelManager.scan_all()`，
  无需各自维护扫描过滤逻辑；
- 后台 QThread、扫描中遮罩/进度条、扫描缓存与切换页面不阻塞的逻辑保持不变；
- 测试覆盖损坏 GGUF、词表/投影器、旧配置根目录清理和工具集/对话 UI 集成。

### 4.15 强制真实模式（V2.1.1）

- `AppConfig.lab_force_real` 默认 `False`，持久化到 `settings.json`；
- 设置页“实验室设置”卡片提供复选框和风险说明，保存后通过
  `MainWindow._on_settings_saved()` 调用 `LabPanel.set_force_real()`，无需重启；
- `CapabilityManager(force_real=True)`：
  - `can_run()` 跳过 TIER_LOW 等硬件门控；
  - `hardware_can_run()` 仍返回真实硬件判断，供确认框判断是否低配运行；
  - `tier` 保持原值，不虚报硬件；
- `LabPanel` 强制模式流程：
  - 顶部黄色横幅固定为强制真实文案；
  - 执行前检查组件（量化 DLC 的 `llama-quantize.exe`、重型训练 DLC 的
    `python_env` / worker）；
  - 缺少组件时 `QMessageBox.warning` 明确报错，状态栏同步；
  - 组件齐全但硬件不足时弹出“强行继续 / 取消”确认框，默认取消；
  - 确认后量化进入真实后端；指令/LoRA 由 4.16 的真实 LoRA 链路执行，
    蒸馏/剪枝/全量/向量分别由 4.17 的真实任务执行；
- `QuantizerEngine` 真实路径仍是 `subprocess.Popen` + 实时 stdout/stderr、
  可中止、退出码/输出文件/GGUF 魔数校验；
- 测试覆盖默认值、持久化、能力门控、低配确认取消/继续、缺量化组件、
  缺重型训练组件和真实量化 UI 流程。

### 4.16 真实 LoRA 指令微调（V2.2.0）

- **脚本**：`src/core/heavy_worker.py`，支持 `--task instruction/lora`；
  `--help` 不导入 torch，缺少依赖时以非零码和中文错误退出；
- **训练**：
  - `AutoTokenizer.from_pretrained()` + `AutoModelForCausalLM.from_pretrained()`；
  - CUDA 使用 fp16 与 `device_map="auto"`；无 GPU 时使用 CPU/fp32、
    不传 `device_map`；
  - `--load_in_4bit` 通过 `BitsAndBytesConfig` 启用 4-bit QLoRA；
    仅在 CUDA 且 bitsandbytes 可用时生效，CPU 下打印警告并忽略；
  - LoRA target modules 优先选
    `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj`，
    否则使用已发现的线性层，仍找不到时交给 PEFT 自动选择；
  - `LoraConfig(r=rank, lora_alpha=2*rank, task_type=CAUSAL_LM)`；
  - `TrainingArguments` 每个 step 记录日志，`TrainerCallback` 输出
    `[heavy][train] step=N/M epoch=... loss=... lr=...`；
  - 训练结束调用 `model.save_pretrained()` 和 `tokenizer.save_pretrained()`；
- **数据**：递归读取 `.jsonl` / `.json` / `.txt`；容错识别
  `instruction/input/output`、`prompt/completion`、`context/response`、
  `messages` 等字段；非法 JSON 行跳过并记录警告；
- **主程序**：`InstructionFineTuningJob._run_real()` 解析 DLC 与
  `python_env\python.exe`，构造 `HeavyTrainingConfig`，由
  `HeavyTrainingRunner` 使用 `subprocess.Popen` 合并 stdout/stderr；
- **流式与中止**：独立读取线程按行回调；主线程每 100ms 检查取消事件，
  Windows 上使用 `taskkill /T /F` 终止进程树；
- **输出校验**：退出码必须为 0；输出目录必须存在非空的
  `adapter_config.json` 与 `adapter_model.safetensors` 或 `.bin`，
  且不能只是旧文件未更新；
- **UI**：强制模式低配仍弹“强行继续 / 取消”；真实终端第一行
  “正在启动真实指令微调（LoRA）…”；支持选择 HF 模型目录与
  4-bit QLoRA 复选框；成功后提示“指令微调完成”；
- **测试**：`test_heavy_worker.py`、`test_instruction_lora_real.py`、
  `test_ui_instruction_real.py` 与 `test_heavy_runner.py` 覆盖帮助、缺依赖、
  字段解析、流式日志、参数传递、取消、失败、缺组件、adapter 缺失与 UI 确认。

### 4.17 四类真实训练任务（V2.3.0）

V2.3.0 引入公共执行层 `src/core/heavy_task.py`，四个 Job 的 Real 分支用它
统一完成“解析 DLC → 启动 worker → 流式日志 → 校验产物”：

- **公共层**：
  - 解析重型 DLC（优先 Job 传入路径，其次 `RuntimeManager.detect()`）；
  - 校验 `python_env\python.exe` 与 `heavy_worker.py`（兼容
    `trainer_worker.py` 和多位置）；
  - 调用 `HeavyTrainingRunner` 通过 `subprocess.Popen` 流式读取
    stdout/stderr，合并输出，支持取消；
  - 记录输出目录快照，校验要求产物存在、非空且 mtime/size 确有更新，
    防止把上一次的旧文件当成成功；
  - 把 worker 错误和取消转换为各 Job 的中文错误类；
- **蒸馏**：`DistillationJob._run_real()` → `heavy_worker.py --task distill`；
  `heavy_worker.py` 加载教师/学生、校验参数量与词表、执行 KL + CE，
  支持 `standard_kd` / `feature_alignment` / `attention_transfer`；教师/学生
  的注意力迁移使用 eager 实现，非有限 loss 会显式中止；
- **剪枝**：`PruningJob._run_real()` → `--task prune`；对全部线性层应用
  `torch.nn.utils.prune`，打印剪除参数数与实际稀疏度，保存模型；可选
  `neural-compressor` 缺失时给出提示；
- **全量微调**：`FullFineTuningJob._run_real()` → `--task full_finetune`；
  全部参数参与 `transformers.Trainer`，CUDA 支持时自动选择 fp16/bf16；
- **向量微调**：`EmbeddingFineTuningJob._run_real()` → `--task embedding`；
  使用 `sentence-transformers`，支持显式 pair/triplet/score 与纯文本自动
  构造，自动选择 MNRL 或 CosineSimilarityLoss；校验输出 `modules.json` 与权重；
- **UI**：
  - 四个页面分别补齐模型/数据/输出/策略/方法/稀疏度/学习率/轮数等参数，
    有专用“选择目录…”按钮；
  - 非强制模式下，只有重型 DLC 已通过校验且硬件达标才选 Real，否则保持
    Mock；低配机器在未开启强制真实时不会偷偷真实训练；
  - 强制真实但缺少重型组件时用 `QMessageBox.warning` 明确中文报错；
    硬件达标前先弹统一的“强行继续 / 取消”确认框（默认取消）；
- **依赖与错误**：
  - 缺少 torch/transformers/peft/datasets/accelerate 时以退出码 2 输出中文；
  - 向量任务缺 `sentence-transformers` 时精确输出
    “请安装 sentence-transformers”；
  - 缺 DLC/python_env/heavy_worker.py/产物时，Job 不返回成功，也不回退 Mock；
- **测试**：
  - `test_heavy_four_tasks.py`：四任务的真实子进程流式日志、参数透传、取消、
    失败、缺少 DLC/python_env/worker；
  - `test_ui_four_real.py`：四个页面真实 UI 集成与低配确认复用；
  - `test_heavy_worker.py`：`--help`、四个任务的缺依赖中文错误；
  - 既有 `test_distiller.py` / `test_pruner.py` / `test_full_finetuner.py` /
    `test_embedding_finetuner.py` 继续覆盖 Mock 行为与参数防呆。

### 4.18 全能 DLC（All-in-One，V2.3.1）

V2.3.1 将训练与量化合并为一个 DLC，解决“主程序一次只能挂载一个 DLC”导致
量化/训练二选一的问题：

- **manifest**：`type: "all_in_one"`（也兼容 `all-in-one` / `allinone`）或
  `capabilities` 同时包含 `quantize` 与 `train`；
- **完整性**：`validate_engine_dir()` 在识别为全能 DLC 后强制检查
  `llama-quantize.exe`、`python_env/python.exe`、`heavy_worker.py`、
  `heavy_task.py`；缺任一项返回
  “全能 DLC 缺少核心组件：…”，导入失败；
- **RuntimeStatus**：新增 `dlc_type`、`capabilities`、`all_in_one`；状态文件
  记录对应字段，检测时用 manifest 重新确认；
- **量化**：`llama_quantize` 仍通过根目录 / `bin/` / `llama.cpp/` 等既有搜索
  路径解析到同一 DLC 的 exe；`QuantizerEngine` 继续通过
  `set_llama_quantize_path()` 使用它；
- **训练**：`heavy_task.py` 继续从 `python_env\python.exe` + `heavy_worker.py`
  启动；`all_in_one` 不改变五类任务的参数与产物校验；
- **UI**：显示“类型：全能 DLC（All-in-One：训练 + 量化）”、完整组件清单、
  “全能 DLC 就绪”横幅与 `ALL-IN-ONE` 徽章；缺组件时弹具体缺项错误；
- **测试**：`test_runtime_manager.py` 覆盖全能识别、type/capabilities 两种
  标记、缺组件拒绝、量化器真实模式路径；`test_ui_runtime.py` 覆盖全能横幅
  与组件显示；`test_instruction_lora_real.py` 覆盖导入全能 DLC 后真实指令
  微调使用该 DLC；
- **交付**：`FMzoz_DLC_AllInOne_V2.3.1` 目录 + `FMzoz_DLC_AllInOne_win64.zip`；
  它体积较大，不随主程序绿色包分发。

### 4.19 紧急卡死制动（V2.3.2）

V2.3.2 为实验室真实子进程增加统一的“静默超时”保护：

- **配置**：`AppConfig.lab_emergency_brake = True`；设置页有
  “实验室紧急卡死制动（推荐开启）”复选框，保存后主窗口立即调用
  `LabPanel.set_emergency_brake()`，并同步到 `QuantizerEngine`；
- **公共监测**：`src/core/stall_watchdog.py` 的 `StallWatchdog` 在 daemon 线程中
  检查 `process.poll()` 与“最后输出时间”；输出线程每读到一行（含空行）调用
  `touch()`，只按静默时长判断；
- **训练路径**：`HeavyTrainingRunner` 创建 watchdog；120 秒无输出时先输出
  “检测到任务超过 120 秒无输出，正在尝试安全中断…”，再
  `_terminate_process_gracefully()`（terminate → wait 5 秒 → 仍存活则结束进程树），
  关闭制动时只输出
  “紧急制动已关闭，任务将等待至自行结束或手动中止”；
- **量化路径**：`QuantizerEngine._run_streaming()` 使用同一 `StallWatchdog`；
  终止流程为 terminate → wait 3 秒 → kill；输出回调通过锁串行化；
- **异常**：训练用 `HeavyTrainingEmergencyBrake`，量化用
  `QuantizationEmergencyBrake`；Job 最终显示
  “任务因疑似卡死已被紧急制动中断：检测到任务超过 120 秒无输出”；
- **清理**：终止后 join 监测线程与输出读取线程、关闭管道；QThread 返回后
  `failed` + `finished` 触发，按钮恢复、worker 清理；
- **手动中止**：仍使用原有 cancel_event 与终止逻辑，不受制动开关影响；
- **低配确认**：`_build_force_real_dialog()` 在制动开启时追加
  “已开启紧急制动，若任务卡死将自动中断；可在设置中关闭。”；
- **测试阈值**：生产默认 120 秒；runner/quantizer/Job 支持注入短阈值，单元测试
  用 0.2–1.0 秒覆盖持续输出、静默、关闭三种情况。

## 5. 外部依赖规划

| 能力 | 需要引入 | 用途 |
| --- | --- | --- |
| 真实 GGUF 量化 | llama.cpp（`llama-quantize.exe`、`convert_hf_to_gguf.py`） | F16→GGUF 转换与量化 |
| 量化构建 | CMake、C++ 工具链（MSVC/MinGW）、可选 CUDA | 编译 Windows 版 llama.cpp |
| LoRA/QLoRA | `peft`、`transformers`、`datasets`、`accelerate`、`bitsandbytes` | 低秩适配器训练 |
| 全量微调 | `transformers` Trainer、`torch` | 全参数训练、fp16/bf16、OOM 提示 |
| 向量微调 | `sentence-transformers`、`scipy`、`scikit-learn`、`datasets` | 嵌入模型对比学习 |
| 剪枝 | `torch`、`transformers`；可选 `neural-compressor` | `torch.nn.utils.prune` 剪枝 |
| 蒸馏 | `transformers`、`datasets`、`accelerate` | 教师-学生 KL + CE 蒸馏 |

许可证提醒：llama.cpp 为 MIT；peft/transformers 为 Apache-2.0；
bitsandbytes 为 MIT；DeepSpeed 为 Apache-2.0。打包前需更新
`THIRD_PARTY_NOTICES.md`，不要把 GPL 组件混入 Apache-2.0 分发。

## 6. 代码扩展路径

1. **先补能力门控**：任何新功能先加 `feature_name` 到
   `_FEATURE_REQUIREMENTS`，再由 UI 调用 `can_run()`；
2. **再补 Job 接口**：在 `fine_tuner.py` / `pruner.py` / `distiller.py`
   增加配置 dataclass、Mock 与 Real 分支；Real 分支交给 `heavy_task.py`
   和 `heavy_worker.py`，缺少组件/依赖时明确中文报错；
3. **最后接真实工具链**：
   - 量化：先实现 HF→GGUF 转换器，再接 `real_quantize()`；
   - 训练：新增 `--task` 分支或复用已有任务，并保持流式日志、取消与产物校验；
   - 所有真实任务必须写入独立输出目录，不覆盖原始模型；
4. **打包策略**：
   - 工具链放 `tools/` 或 `_internal/llama.cpp/`；
   - 启动时校验 exe 版本与 SHA256；
   - 缺失时降级为明确提示，不静默 Mock；
5. **资源保护**：
   - 预检磁盘空间、显存、内存；
   - 任务队列串行执行；
   - 支持中止与临时文件清理；
   - 真实训练/量化任务默认不随主程序自动启动。

## 7. 当前诚实声明

> V2.1.0 起真实 GGUF 量化已接通；V2.2.0 起真实 LoRA 指令微调已接通；
> V2.3.0 起蒸馏、剪枝、全量微调、向量微调也已接通真实训练；
> V2.3.1 起推荐一个全能 DLC 同时提供量化与五类训练，原有两个独立 DLC 可由其取代。
> V2.3.2 起真实量化/训练子进程有静默监测与紧急制动，防止长时间无输出把界面拖死。

五类训练都通过 `heavy_worker.py` 与 `subprocess.Popen` 执行真实任务；
Mock 只用于硬件未达标或未开启强制真实的情况，且 Mock 输出带模拟标记。
实验室里的所有“成功”输出都必须区分 Mock 与 Real；缺少依赖/组件时明确报错，
绝不把 Mock 结果伪装成真实训练成功。

## 8. 文件索引

| 文件 | 作用 |
| --- | --- |
| `src/core/capability.py` | 硬件分级、`can_run()`、功能矩阵 |
| `src/core/quantizer.py` | 非 GGUF 扫描、Mock/Real 双模式、占位文件 |
| `src/core/fine_tuner.py` | 全量/向量/指令微调的 Mock + Real 子进程调度 |
| `src/core/runtime_manager.py` | 真实引擎 DLC 导入/校验/重型环境探针 |
| `src/core/heavy_runner.py` | Popen 重型训练调度/实时日志 |
| `src/core/heavy_task.py` | 四个训练任务公共的 DLC 解析、流式执行、产物校验与错误转换 |
| `src/core/heavy_worker.py` | 放入 DLC 的真实训练脚本（五类任务） |
| `src/core/pruner.py` | 剪枝配置、Mock 与真实 prune 调度、教师学生防呆 |
| `src/core/distiller.py` | `DistillationJob` Mock/Real、教师学生防呆、占位 GGUF |
| `src/ui/widgets/lab_panel.py` | 入口、六个模块 UI、QThread、能力提示 |
| `tests/test_capability.py` | 三档能力与 `can_run()` 测试 |
| `tests/test_quantizer.py` | Mock/Real 量化、subprocess、工具链缺失测试 |
| `tests/test_lab_skeletons.py` | 微调/剪枝/蒸馏骨架与门控测试 |
| `tests/test_distiller.py` | 蒸馏 Mock 日志/占位文件/缺 DLC/防呆测试 |
| `tests/test_ui_lab.py` | 实验室 UI 与模式联动测试 |
| `tests/test_ui_distill.py` | 蒸馏四槽位、防呆、日志流与 48 KB 文件测试 |
| `tests/test_pruner.py` | 剪枝 Mock 日志/占位文件/缺 DLC/稀疏度测试 |
| `tests/test_ui_prune.py` | 剪枝滑块、80% 警告、日志流与 48 KB 文件测试 |
| `tests/test_full_finetuner.py` | 全量微调 Mock 日志/64 KB 文件/缺 DLC 测试 |
| `tests/test_ui_full_finetune.py` | 红色警告、硬件探测首行、Mock 日志流测试 |
| `tests/test_embedding_finetuner.py` | 向量微调 Cosine Loss/64 KB BIN/缺 DLC |
| `tests/test_ui_embedding.py` | 绿色引导、Batch Size、Mock 日志流测试 |
| `tests/test_instruction_finetuner.py` | 指令微调 LoRA/CrossEntropy/64 KB GGUF |
| `tests/test_ui_instruction.py` | 六按钮首页、LoRA 参数、终端日志流测试 |
| `tests/test_instruction_lora_real.py` | 真实 LoRA Popen 流式日志/中止/失败/缺组件测试 |
| `tests/test_ui_instruction_real.py` | 低配强制确认、真实终端日志与 adapter 成功 UI 测试 |
| `tests/test_heavy_worker.py` | 真实脚本数据容错、`--help`、五类任务缺依赖中文错误 |
| `tests/test_heavy_four_tasks.py` | 四任务真实子进程流式/取消/失败/参数透传/缺组件 |
| `tests/test_ui_four_real.py` | 四页真实模式 UI 集成与低配确认复用测试 |
| `tests/test_runtime_manager.py` | DLC 导入/校验/路径持久化测试 |
| `tests/test_ui_runtime.py` | 导入按钮、失败弹窗、真实量化联动测试 |
| `tests/test_heavy_runner.py` | Popen 抓取假 worker 实时日志与中止测试 |

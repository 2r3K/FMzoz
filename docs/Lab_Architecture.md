# FMzoz 实验室（Lab）架构说明

> 版本：V2.0.0  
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
| `lora_finetune` | MID | `InstructionFineTuningJob` Mock + Real 骨架 |
| `vector_finetune` | MID | `EmbeddingFineTuningJob` Mock + Real 骨架 |
| `full_finetune` | HIGH | `FullFineTuningJob` Mock + Real 接口骨架 |
| `real_quantize` | HIGH | llama-quantize subprocess 预留 |
| `prune` | HIGH | Mock 任务 + Real 接口骨架 |
| `distill` | HIGH | Mock 任务 + Real 接口骨架 |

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

### 4.3 蒸馏器双模式（V2.0.0）

`DistillationJob` 接收教师模型、学生模型、数据集目录、输出目录与策略：

- `MODE_MOCK`：低/中配执行，12 秒时间轴模拟数据集加载、教师软标签、
  学生反向传播，滚动输出 `Loss / Epoch / LR / Acc`，写出 48 KB 占位
  `.gguf`；
- `MODE_REAL`：高配进入 `_run_real()` 接口，预留 transformers + Trainer /
  DeepSpeed / peft；当前明确抛 `NotImplementedError`；
- 教师参数小于学生时，核心和 UI 双层拦截；
- 数据集必须包含 `.jsonl` / `.txt`；
- 真实实现前，占位文件带 `FMZOZ_SIMULATED_DISTILLATION` 标记，不能加载。

### 4.4 剪枝器双模式（V2.0.0）

`PruningJob` 接收模型、输出目录、剪枝方法（L1 Norm / Magnitude / Random）
与目标稀疏度：

- `MODE_MOCK`：12 秒模拟 291 层权重分析、重要性评分、参数移除、
  GGUF 重新打包；稀疏度 > 80% 时日志追加能力破坏警告；
- 输出 `<模型名>-sparsity-<百分比>.gguf`（48 KB），带
  `FMZOZ_SIMULATED_PRUNING` 标记；
- `MODE_REAL`：高配进入 `_run_real()`，预留 Neural Compressor /
  `torch.nn.utils.prune`；当前明确抛 `NotImplementedError`；
- 真实剪枝需要校准数据与后续微调，不能只删权重就结束。

### 4.5 全量微调双模式（V2.0.0）

`FullFineTuningJob` 接收基础模型、数据集目录、输出目录、学习率与训练轮数：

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
- `MODE_REAL`：高配进入 `_run_real()`，预留
  `transformers.Trainer` + DeepSpeed/FSDP，并明确要求处理
  fp16/bf16 混合精度、梯度累积与 80GB 级训练卡；
- UI 在开始按钮上方固定红色横幅，提示普通电脑强行运行可能内存溢出/死机；
- 当前 Real 模式明确抛 `NotImplementedError`，绝不伪造训练成功。

### 4.6 向量微调双模式（V2.0.0）

`EmbeddingFineTuningJob` 接收基础 Embedding 模型、语料库目录、输出目录、
Batch Size 与训练轮数：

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
- `MODE_REAL`：中/高配进入 `_run_real()`，预留
  `sentence-transformers` 的 `SentenceTransformer` +
  `MultipleNegativesRankingLoss` / `CosineSimilarityLoss`；
- Batch Size 只允许 4 / 8 / 16 / 32，核心与 UI 双层校验；
- 当前 Real 模式明确抛 `NotImplementedError`，绝不伪造训练成功。

### 4.7 指令微调双模式（V2.0.0）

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
- `MODE_REAL`：中/高配进入 `_run_real()`，预留
  `transformers.Trainer` + `peft` 的 `LoraConfig` / `get_peft_model`，
  可选 bitsandbytes 4-bit QLoRA；
- LoRA Rank 只允许 8 / 16 / 32 / 64，核心与 UI 双层校验；
- 当前 Real 模式明确抛 `NotImplementedError`，绝不伪造训练成功。

### 4.8 Real Engine DLC（V2.0.0）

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

V2.0.0 只接通真实 GGUF 量化；V2.0.0 起，指令微调可在重型
训练 DLC 就绪时交给 `trainer_worker.py`。其余训练模块仍为
Mock/接口骨架。

### 4.9 重型训练引擎 DLC（V2.0.0）

DLC 根目录同时包含 `python_env/` 与 `trainer_worker.py` 时，判定为
**重型训练 DLC**：

- `RuntimeManager.check_heavy_env()` 调用：

```text
python_env\python.exe -c
"import torch; import transformers; print(torch.cuda.is_available())"
```

- V2.0.0 兼容 worker 多位置：
  `trainer_worker.py` / `heavy_worker.py` 可位于 DLC 根目录、
  `python_env/`、`python_runtime/` 或 `runtime/`；
- worker 完全缺失时，从主程序 `_internal/src/core/heavy_worker.py`
  自动复制为 DLC 根目录的 `trainer_worker.py`；
- 导入失败时输出 `[DEBUG] DLC path / python_env / python.exe /
  worker / manifest` 详细路径；

- 结果写入 `real_runtime.json`：
  `heavy_training / heavy_verified / cuda_available / heavy_message`；
- 硬件达标且环境通过时显示：
  **“🟢 重型训练引擎就绪，硬件已达标，可以开始 LoRA 微调”**；
- 主进程 `HeavyTrainingRunner` 用 `subprocess.Popen` 调用 DLC 的
  `python_env/python.exe + trainer_worker.py`；
- stdout/stderr 合并后逐行回显，强制 `PYTHONIOENCODING=utf-8`；
- `trainer_worker.py` 骨架使用 `transformers.Trainer` +
  `peft.LoraConfig/get_peft_model`；
- 训练型 DLC 不包含 `llama-quantize.exe` 时，量化仍回退 Mock；
- 构建方法见 `docs/Heavy_DLC_Guide.md`。

当前边界：架构、环境探针、Popen 调度与 LoRA 工作单元骨架已落地；
真实训练效果取决于 DLC 内依赖版本、模型、数据集与显存；其余训练
模块的独立真实适配器仍需逐项实现。

### 4.10 引擎卸载与路径自检（V2.0.0）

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

### 4.11 模型扫描进度（V2.0.0）

进入蒸馏/剪枝/全量/向量/指令页面时：

- `_LabScanWorker(QThread)` 在后台执行
  `LibraryManager.scan_all()` 与 `QuantizerEngine.scan_models()`；
- 页面立即切换，顶部显示“正在扫描本地模型，请稍候…”和
  `QProgressBar` 不定进度；
- 完成后统一填充教师/学生、剪枝、全量、向量、指令五组下拉框；
- 扫描线程未结束时重复切换页面会复用当前扫描，不叠加线程；
- 关闭窗口时 `shutdown()` 等待扫描线程结束；
- 测试用 `tests/lab_helpers.py::wait_for_lab_scan()` 等等待扫描完成。

## 5. 外部依赖规划

| 能力 | 需要引入 | 用途 |
| --- | --- | --- |
| 真实 GGUF 量化 | llama.cpp（`llama-quantize.exe`、`convert_hf_to_gguf.py`） | F16→GGUF 转换与量化 |
| 量化构建 | CMake、C++ 工具链（MSVC/MinGW）、可选 CUDA | 编译 Windows 版 llama.cpp |
| LoRA/QLoRA | `peft`、`transformers`、`datasets`、`accelerate`、`bitsandbytes` | 低秩适配器训练 |
| 全量微调 | `transformers` Trainer、DeepSpeed/FSDP、`torch` | 高配多卡/大显存训练 |
| 向量微调 | `sentence-transformers`、`datasets` | 嵌入模型对比学习 |
| 剪枝 | `torch`、`transformers`、`datasets` | 幅度/结构化剪枝 |
| 蒸馏 | `transformers`、`datasets`、`accelerate` | 教师-学生 logits 蒸馏 |

许可证提醒：llama.cpp 为 MIT；peft/transformers 为 Apache-2.0；
bitsandbytes 为 MIT；DeepSpeed 为 Apache-2.0。打包前需更新
`THIRD_PARTY_NOTICES.md`，不要把 GPL 组件混入 Apache-2.0 分发。

## 6. 代码扩展路径

1. **先补能力门控**：任何新功能先加 `feature_name` 到
   `_FEATURE_REQUIREMENTS`，再由 UI 调用 `can_run()`；
2. **再补接口骨架**：在 `fine_tuner.py` / `pruner.py` / `distiller.py`
   增加配置 dataclass 和显式 `NotImplementedError`；
3. **最后接真实工具链**：
   - 量化：先实现 HF→GGUF 转换器，再接 `real_quantize()`；
   - 微调：先实现单卡 LoRA smoke test，再扩展 QLoRA/全量；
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

> 量化功能目前为架构验证与 UI 模拟。底层真实 C++ llama-quantize
> 集成将在未来的版本中通过打包二进制文件实现。

微调、剪枝、蒸馏当前只有接口与架构，没有真实训练实现；全量微调、
向量微调与指令微调已有 Mock 时间轴与占位输出。V2.0.0 新增的
Real Engine DLC 已接通真实 GGUF 量化，但训练适配器仍待后续 DLC 提供。
实验室里的所有“成功”输出都必须区分 Mock 与 Real；低配机器不会被
伪装成真实执行。

## 8. 文件索引

| 文件 | 作用 |
| --- | --- |
| `src/core/capability.py` | 硬件分级、`can_run()`、功能矩阵 |
| `src/core/quantizer.py` | 非 GGUF 扫描、Mock/Real 双模式、占位文件 |
| `src/core/fine_tuner.py` | 全量/向量/指令微调 Mock/Real、LoRA 接口骨架 |
| `src/core/runtime_manager.py` | 真实引擎 DLC 导入/校验/重型环境探针 |
| `src/core/heavy_runner.py` | Popen 重型训练调度/实时日志 |
| `src/core/heavy_worker.py` | 放入 DLC 的 Trainer+peft 训练骨架 |
| `src/core/pruner.py` | 剪枝配置与接口骨架 |
| `src/core/distiller.py` | `DistillationJob` Mock/Real、教师学生防呆、占位 GGUF |
| `src/ui/widgets/lab_panel.py` | 入口、四个模块 UI、QThread、能力提示 |
| `tests/test_capability.py` | 三档能力与 `can_run()` 测试 |
| `tests/test_quantizer.py` | Mock/Real 量化、subprocess、工具链缺失测试 |
| `tests/test_lab_skeletons.py` | 微调/剪枝/蒸馏骨架与门控测试 |
| `tests/test_distiller.py` | 蒸馏 Mock 日志/占位文件/Real 未实现/防呆测试 |
| `tests/test_ui_lab.py` | 实验室 UI 与模式联动测试 |
| `tests/test_ui_distill.py` | 蒸馏四槽位、防呆、日志流与 48 KB 文件测试 |
| `tests/test_pruner.py` | 剪枝 Mock 日志/占位文件/Real 未实现/稀疏度测试 |
| `tests/test_ui_prune.py` | 剪枝滑块、80% 警告、日志流与 48 KB 文件测试 |
| `tests/test_full_finetuner.py` | 全量微调 Mock 日志/64 KB 文件/Real 未实现测试 |
| `tests/test_ui_full_finetune.py` | 红色警告、硬件探测首行、Mock 日志流测试 |
| `tests/test_embedding_finetuner.py` | 向量微调 Cosine Loss/64 KB BIN/Real 未实现 |
| `tests/test_ui_embedding.py` | 绿色引导、Batch Size、Mock 日志流测试 |
| `tests/test_instruction_finetuner.py` | 指令微调 LoRA/CrossEntropy/64 KB GGUF |
| `tests/test_ui_instruction.py` | 六按钮首页、LoRA 参数、终端日志流测试 |
| `tests/test_runtime_manager.py` | DLC 导入/校验/路径持久化测试 |
| `tests/test_ui_runtime.py` | 导入按钮、失败弹窗、真实量化联动测试 |
| `tests/test_heavy_runner.py` | Popen 抓取假 worker 实时日志测试 |

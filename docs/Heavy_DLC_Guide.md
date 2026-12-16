# FMzoz 重型 / 全能训练引擎 DLC 构建指南

> 适用版本：FMzoz V2.3.2  
> 目标读者：FMzoz 开发者、进阶用户、私有化部署工程师  
> 相关文件：`src/core/runtime_manager.py`、`src/core/heavy_runner.py`、
> `src/core/heavy_task.py`、`src/core/heavy_worker.py`、`docs/DLC_GUIDE.md`

## 1. 这是什么

重型训练引擎 DLC 是一个**独立、可解压、可移动**的扩展包。V2.3.1 推荐直接
构建**全能 DLC（All-in-One）**，在一个目录里同时包含训练与量化：

- 一套 Windows Embeddable Python 运行时（`python_env/`）；
- PyTorch + CUDA / transformers / peft / datasets / accelerate /
  bitsandbytes / sentence-transformers（以及 scipy、scikit-learn）；
- 训练工作单元 `heavy_worker.py`（兼容旧名 `trainer_worker.py`）；
- 训练任务公共层 `heavy_task.py`；
- 量化工具 `llama-quantize.exe` 与全部 ggml/llama DLL；
- 合法的 `runtime_manifest.json`（`type: "all_in_one"`）。

原有两个独立 DLC（重型训练 DLC、量化 DLC）可由全能 DLC 取代，用户无需再
在两个 DLC 之间切换。FMzoz 主程序不 import torch，也不在主进程里训练。
导入 DLC 后，主进程用 `subprocess.Popen` 调用 DLC 里的 Python 和
`heavy_worker.py`，逐行抓取 stdout/stderr，实时显示在实验室终端；
量化模块则从同一个 DLC 根目录解析 `llama-quantize.exe`。

## 2. 硬件与系统要求

| 项目 | 建议 |
| --- | --- |
| 系统 | Windows 10 / 11 64 位 |
| GPU | NVIDIA，建议 ≥ 8 GB 显存（LoRA 小模型可更低） |
| 驱动 | 较新的 NVIDIA 驱动；CUDA 版本与 PyTorch wheel 匹配 |
| 磁盘 | DLC 解压后通常 5–15 GB，另留模型/数据集/输出空间 |
| 内存 | ≥ 32 GB 更稳 |
| Python | Embeddable Python 3.11 或 3.12，64 位 |

## 3. 目录结构

```text
FMzoz_DLC_AllInOne_V2.3.1/
├─ runtime_manifest.json       # 必须：type=all_in_one / capabilities
├─ llama-quantize.exe          # 全能量化工具
├─ ggml*.dll                   # 量化 CPU 后端
├─ llama*.dll                  # llama.cpp 公共实现
├─ libomp.dll / mtmd.dll       # 量化运行依赖
├─ heavy_worker.py             # 必须（来自 src/core/heavy_worker.py）
├─ heavy_task.py               # 必须（来自 src/core/heavy_task.py）
├─ python_env/                 # 必须
│  ├─ python.exe
│  ├─ python312.dll
│  ├─ python312._pth
│  ├─ heavy_worker.py
│  ├─ Lib/
│  │  └─ site-packages/
│  │     ├─ torch/
│  │     ├─ transformers/
│  │     ├─ peft/
│  │     ├─ datasets/
│  │     ├─ accelerate/
│  │     ├─ bitsandbytes/
│  │     ├─ sentence_transformers/
│  │     ├─ scipy/
│  │     └─ scikit-learn/
│  └─ ...
└─ README_DLC.txt              # 建议
```

> 注意：全能 DLC 不需要 `python_runtime/`；识别关键字是
> `python_env/` + `heavy_worker.py`（旧名 `trainer_worker.py` 仍兼容）+
> `heavy_task.py` + `llama-quantize.exe`。
> 工作脚本也可放在 `python_env/` 内，但根目录需存在 `heavy_task.py` 或
> `python_env/heavy_task.py`；推荐按上面的全部放根目录。
>
> **重型 DLC 体积较大（解压后数 GB），不随主程序分发。** 用户需要单独下载
> `FMzoz_DLC_AllInOne_win64.zip`，完整解压后导入
> `FMzoz_DLC_AllInOne_V2.3.1` 目录。

## 4. 构建步骤

### 4.1 创建构建目录

```powershell
New-Item -ItemType Directory -Force D:\DLC_Build\FMzoz_DLC_AllInOne_V2.3.1
Set-Location D:\DLC_Build\FMzoz_DLC_AllInOne_V2.3.1
```

### 4.2 下载 Python Embeddable Package

从 Python 官网下载 **Windows embeddable package (64-bit)**：

<https://www.python.org/downloads/windows/>

例如 Python 3.12：

```text
python-3.12.10-embed-amd64.zip
```

解压到：

```text
D:\DLC_Build\FMzoz_DLC_AllInOne_V2.3.1\python_env\
```

确认存在：

```text
python_env\python.exe
python_env\python312._pth
```

### 4.3 修改 `._pth`，启用 site-packages

打开 `python_env\python312._pth`，改成：

```text
python312.zip
.
Lib\site-packages
import site
```

说明：

- `Lib\site-packages` 让第三方库可被导入；
- `import site` 启用 site 机制；
- 文件名随 Python 版本变化，例如 `python311._pth`。

### 4.4 安装 pip

Embeddable Python 默认不带 pip。下载 get-pip.py：

<https://bootstrap.pypa.io/get-pip.py>

执行：

```powershell
.\python_env\python.exe get-pip.py --no-warn-script-location
```

验证：

```powershell
.\python_env\python.exe -m pip --version
```

### 4.5 安装核心训练库

先确认 CUDA 版本与驱动，然后选择对应 PyTorch wheel。

CUDA 12.1 示例（V2.3.1 实测组合）：

```powershell
.\python_env\python.exe -m pip install --upgrade pip
.\python_env\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.\python_env\python.exe -m pip install `
  transformers==4.57.6 `
  peft==0.22.0 `
  datasets==4.0.0 `
  accelerate==1.10.1 `
  bitsandbytes==0.50.0 `
  sentencepiece protobuf safetensors `
  sentence-transformers==5.7.0
```

`sentence-transformers==5.7.0` 会自动安装 `scipy` 与 `scikit-learn`；
本机验证版本为 `scipy 1.18.1`、`scikit-learn 1.10.0`。如果只需要
指令/LoRA、蒸馏、剪枝、全量微调，而完全不使用向量微调，也可以先不安装
sentence-transformers；此时 `--task embedding` 会明确报
“请安装 sentence-transformers”，不会影响其他任务。

可选剪枝增强：

```powershell
# 不安装也能剪枝；缺少时 heavy_worker.py 会说明当前使用 torch.nn.utils.prune
.\python_env\python.exe -m pip install neural-compressor
```

CPU 示例：

```powershell
.\python_env\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

注意：

- `transformers 5.x` 当前要求 `torch>=2.6`；如果继续使用
  `torch 2.5.1+cu121`，请固定 `transformers==4.57.6`，否则真实训练
  启动时会得到中文版本不兼容错误；
- 升级 torch 到 2.6+ 时，`transformers`、`peft`、`datasets`、
  `accelerate`、`bitsandbytes` 需要一起重新验证；
- `bitsandbytes` 的 Windows 4-bit 支持依赖具体版本/驱动；本机实测
  `bitsandbytes 0.50.0 + torch 2.5.1+cu121` 可完成 QLoRA 训练，`pip check`
  无依赖冲突；`bitsandbytes 0.51.0` 要求 `torch>=2.6`，不建议与 2.5.1
  混用；
- 如果只做 LoRA（非 QLoRA），可以先不启用 bitsandbytes；
- 不要把整个 pip cache 打进 DLC。

### 4.6 验证环境

必须通过与 FMzoz `check_heavy_env()` **完全一致**的探针：

```powershell
.\python_env\python.exe -c "import torch; import transformers; print(torch.cuda.is_available())"
```

期望最后一行：

```text
True
```

如果输出 `False`，环境可用但 CUDA 不可用；FMzoz 会显示
`CUDA=False`，仍可尝试 CPU 训练，但速度很慢。

向量微调依赖检查（仅安装 sentence-transformers 时需要）：

```powershell
.\python_env\python.exe -c "import sentence_transformers, scipy, sklearn; print(sentence_transformers.__version__)"
```

剪枝可选依赖检查：

```powershell
.\python_env\python.exe -c "import neural_compressor; print(neural_compressor.__version__)"
```

最后再跑一次：

```powershell
.\python_env\python.exe -m pip check
```

必须显示 `No broken requirements found.`。

### 4.7 放入 `heavy_worker.py` 与 `heavy_task.py`

`heavy_worker.py` 兼容以下位置（任选其一，旧名 `trainer_worker.py` 也仍被识别）：

```text
FMzoz_DLC_AllInOne_V2.3.1\heavy_worker.py
FMzoz_DLC_AllInOne_V2.3.1\trainer_worker.py
FMzoz_DLC_AllInOne_V2.3.1\python_env\heavy_worker.py
FMzoz_DLC_AllInOne_V2.3.1\python_env\trainer_worker.py
```

如果完全缺失且不是 `all_in_one`，主程序会自动从
`_internal\src\core\heavy_worker.py` 复制一份到 DLC 根目录。
`all_in_one` DLC 要求 `heavy_worker.py` 存在，缺项会在导入时明确报错。

全能 DLC 还需要把训练任务公共层复制到根目录：

```text
FMzoz_DLC_AllInOne_V2.3.1\heavy_task.py
```

从 FMzoz 源码复制：

```powershell
$FmzozSource = "D:\FMzoz"
Copy-Item `
  "$FmzozSource\src\core\heavy_worker.py" `
  D:\DLC_Build\FMzoz_DLC_AllInOne_V2.3.1\heavy_worker.py
Copy-Item `
  "$FmzozSource\src\core\heavy_worker.py" `
  D:\DLC_Build\FMzoz_DLC_AllInOne_V2.3.1\python_env\heavy_worker.py
Copy-Item `
  "$FmzozSource\src\core\heavy_task.py" `
  D:\DLC_Build\FMzoz_DLC_AllInOne_V2.3.1\heavy_task.py
```

V2.3.0 起 `heavy_worker.py` 是五类真实训练任务的统一工作脚本；V2.3.1 起
随全能 DLC 一并提供 `heavy_task.py`：

- `argparse` 接收 `--task instruction|lora|distill|prune|full_finetune|embedding`，
  以及各任务参数：
  - 通用：`--model_path / --dataset_dir / --output_dir / --epochs /
    --learning_rate / --batch_size / --max_length / --precision`；
  - 指令：`--lora_rank / --load_in_4bit`；
  - 蒸馏：`--teacher_model_path / --student_model_path /
    --strategy {standard_kd,feature_alignment,attention_transfer} /
    --temperature / --alpha`；
  - 剪枝：`--pruning_method / --target_sparsity`；
  - 向量：`--base_embedding_model`。
- 指令/LoRA：`transformers` + `peft`，可选 4-bit QLoRA；保存 adapter 与
  tokenizer。
- 蒸馏：教师/学生 `AutoModelForCausalLM`，教师前向在 `torch.no_grad()`
  下生成软标签，学生使用 KL 散度 + 交叉熵；`feature_alignment` 增加隐藏层
  投影 MSE，`attention_transfer` 使用 eager 注意力并增加注意力图 MSE。
- 剪枝：对全部 `torch.nn.Linear` 应用 `torch.nn.utils.prune` 的
  `l1_unstructured`（`l1_norm`/`magnitude` 会映射到它）或
  `random_unstructured`，调用 `prune.remove` 固化掩码，打印剪除参数数量与
  实际稀疏度；缺少可选 `neural-compressor` 时只记录提示。
- 全量微调：全部参数参与 `transformers.Trainer`，CUDA 支持时自动选择
  fp16/bf16；OOM 时输出中文建议，不伪装成功。
- 向量微调：`sentence-transformers` 从 `.jsonl`/`.json`/`.txt` 构建正样本对
  或三元组；有完整 `score` 时用 `CosineSimilarityLoss`，否则用
  `MultipleNegativesRankingLoss`；保存含 `modules.json` 的可加载目录。
- 缺少 torch/transformers/peft/datasets 或 sentence-transformers 时，退出码
  非 0 并在 stderr 打印中文原因；`--help` 不依赖训练库。
- 支持 `--task` 后的所有参数通配与进度行 `step=N/M`，主程序会据此更新
  进度条。

验证帮助和依赖：

```powershell
.\python_env\python.exe heavy_worker.py --help
.\python_env\python.exe -c "import torch, transformers, peft, datasets, accelerate; print(torch.__version__, transformers.__version__)"
.\python_env\python.exe -c "import sentence_transformers; print(sentence_transformers.__version__)"
```

### 4.8 加入量化工具（全能 DLC 必选）

全能 DLC 根目录需要：

```text
FMzoz_DLC_AllInOne_V2.3.1\llama-quantize.exe
FMzoz_DLC_AllInOne_V2.3.1\ggml*.dll
FMzoz_DLC_AllInOne_V2.3.1\llama*.dll
FMzoz_DLC_AllInOne_V2.3.1\libomp.dll
FMzoz_DLC_AllInOne_V2.3.1\mtmd.dll
```

最简单的方法是把 `FMzoz_DLC_Quantize` 中除 `runtime_manifest.json` 外的所有
exe/dll 文件复制到全能 DLC 根目录。`llama-quantize.exe` 依赖
`llama-quantize-impl.dll`、`llama-common.dll`、`ggml*.dll` 等文件，不能只复制
单个 exe，否则会出现 DLL 加载失败。

纯训练 DLC 可以省略这些文件，量化模块会回退 Mock；但全能 DLC 缺少
`llama-quantize.exe` 会在导入时明确报错。

### 4.9 编写 `runtime_manifest.json`

```json
{
  "name": "FMzoz All-in-One Heavy Engine DLC",
  "version": "2.3.1",
  "type": "all_in_one",
  "capabilities": ["quantize", "train", "instruction", "distill", "prune", "full_finetune", "embedding"],
  "components": [
    "llama-quantize.exe",
    "llama.cpp",
    "python_env",
    "heavy_worker.py",
    "heavy_task.py",
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "sentence-transformers",
    "cuda"
  ],
  "description": "FMzoz V2.3.1 All-in-One DLC: real GGUF quantization + five real training tasks"
}
```

必填：

- `version` 非空；
- `components` 非空数组。

全能 DLC 识别标记：

- `type: "all_in_one"`（也兼容 `all-in-one` / `allinone`）；
- 或 `capabilities` 同时包含 `quantize` 与 `train`；
- 识别为全能后，必须同时具备 `llama-quantize.exe`、`python_env\python.exe`、
  `heavy_worker.py`、`heavy_task.py`；缺一项都会以
  “全能 DLC 缺少核心组件：…” 拒绝导入，不会回退 Mock。

## 5. 打包

```powershell
Compress-Archive `
  -Path "D:\DLC_Build\FMzoz_DLC_AllInOne_V2.3.1" `
  -DestinationPath "D:\DLC_Build\FMzoz_DLC_AllInOne_win64.zip" `
  -CompressionLevel Optimal
```

命名建议：

```text
FMzoz_DLC_AllInOne_win64.zip
```

压缩包内保留顶层文件夹 `FMzoz_DLC_AllInOne_V2.3.1`，用户解压后选择该
文件夹导入。旧的纯训练包 `FMzoz_vX.X.X_win64_engine_DLC_Heavy.zip` 与
纯量化包可由全能包取代。

体积可能数 GB，建议：

- 分卷压缩；
- 发布 SHA256；
- 说明解压后所需空间；
- 不要放进主程序绿色包。

## 6. 在 FMzoz 中导入

1. 完整解压 `FMzoz_DLC_AllInOne_win64.zip`；
2. 打开 FMzoz → 实验室；
3. 点击 **📂 导入真实引擎 (DLC)**；
4. 选择 `FMzoz_DLC_AllInOne_V2.3.1` 文件夹；
5. FMzoz 读取 manifest，校验量化组件与训练组件，然后执行：

```text
DLC\python_env\python.exe -c
"import torch; import transformers; print(torch.cuda.is_available())"
```

6. 成功后顶部显示全能横幅，并显示全部组件：

```text
🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练
类型：全能 DLC（All-in-One：训练 + 量化）
组件：llama-quantize.exe、llama.cpp、python_env、heavy_worker.py、heavy_task.py、torch ...
```

若导入的是旧的纯训练 DLC（没有 `llama-quantize.exe`），则显示重型训练横幅；
若缺少全能 DLC 任一组件，导入会明确报“全能 DLC 缺少核心组件：…”。

状态文件记录：

```text
%LOCALAPPDATA%\fmzoz\configs\real_runtime.json
```

## 7. 训练流程

五类任务的共性：真实模式会调用

```text
DLC\python_env\python.exe DLC\heavy_worker.py --task ...
```

由 `HeavyTrainingRunner` 用 `subprocess.Popen` 流式读取 stdout/stderr，
日志实时显示在实验室终端；训练中可以点击“中止”，结束后主程序校验输出
文件存在、非空且为本次新写入。缺少 DLC、Python、worker、依赖或产物时会
显示中文错误，不会显示成功。

### 7.1 指令 / LoRA

选择 HuggingFace 基础模型目录、指令数据集、输出目录、LoRA Rank、学习率、
轮数和可选 4-bit QLoRA。命令：

```text
DLC\python_env\python.exe DLC\heavy_worker.py
  --task instruction
  --model_path ...
  --dataset_dir ...
  --output_dir ...
  --lora_rank 16
  --epochs 3
  --learning_rate 1e-4
  --batch_size 1
  --max_length 2048
  [--load_in_4bit]
```

输出目录应有 `adapter_config.json`、`adapter_model.safetensors`
（或 `.bin`）与 tokenizer 文件。

### 7.2 蒸馏

选择教师模型目录、学生模型目录、数据集、输出目录、蒸馏策略、
temperature、alpha、轮数、学习率与 batch。命令：

```text
DLC\python_env\python.exe DLC\heavy_worker.py
  --task distill
  --teacher_model_path ...
  --student_model_path ...
  --dataset_dir ...
  --output_dir ...
  --strategy standard_kd       # 或 feature_alignment / attention_transfer
  --temperature 2.0
  --alpha 0.5
  --epochs 3
  --learning_rate 5e-5
  --batch_size 1
  --max_length 2048
```

教师/学生必须使用同一 tokenizer 且词表大小一致，教师参数量需大于学生。
日志每步打印 `[distill] epoch=... step=... loss=... kd=... ce=... aux=... lr=...`；
输出目录保存学生模型、tokenizer 与 `config.json`。

### 7.3 剪枝

选择待剪枝模型目录、剪枝方法（L1 Norm / Magnitude / Random 等）、稀疏度
与输出目录。命令：

```text
DLC\python_env\python.exe DLC\heavy_worker.py
  --task prune
  --model_path ...
  --output_dir ...
  --pruning_method l1_norm    # 也支持 l1_unstructured / magnitude / random
  --target_sparsity 0.5
  --precision auto
```

日志打印线性层数量、总参数、剪除参数数量与实际稀疏度。可选
`neural-compressor` 缺失时会明确记录“当前使用 torch.nn.utils.prune 后端”，
不视为失败。剪枝后建议继续微调恢复精度。

### 7.4 全量微调

选择基础模型目录、数据集、输出目录、学习率、轮数与精度策略。命令：

```text
DLC\python_env\python.exe DLC\heavy_worker.py
  --task full_finetune
  --model_path ...
  --dataset_dir ...
  --output_dir ...
  --epochs 3
  --learning_rate 2e-5
  --batch_size 1
  --max_length 2048
  --precision auto            # auto / fp16 / bf16
```

CUDA 可用时使用 fp16/bf16；输出目录保存完整模型与 tokenizer。显存不足会
输出“显存不足（CUDA out of memory）”并建议降低 batch、改用 LoRA/QLoRA
或更小模型。

### 7.5 向量微调

选择基础 Embedding 模型目录（SentenceTransformer 目录或带 config/权重的
HuggingFace 目录）、语料库、输出目录、batch size（4/8/16/32）与轮数。命令：

```text
DLC\python_env\python.exe DLC\heavy_worker.py
  --task embedding
  --base_embedding_model ...
  --dataset_dir ...
  --output_dir ...
  --batch_size 8
  --epochs 3
  --learning_rate 2e-5
  --max_length 2048
```

语料支持：

- 显式三元组：`{"anchor": "...", "positive": "...", "negative": "..."}`；
- 显式正样本对：`{"anchor": "...", "positive": "..."}`；
- 带分数的正样本对：`{"sentence1": "...", "sentence2": "...", "score": 0.9}`，
  此时使用 `CosineSimilarityLoss`；
- 纯文本 `.txt` / `.jsonl`：按相邻句子/行自动构造正样本对与负样本，
  使用 `MultipleNegativesRankingLoss`。

输出目录包含 `modules.json`、`config_sentence_transformers.json` 与
`*.safetensors`（或 `pytorch_model*.bin`），可直接作为基础模型再次加载。
缺少 sentence-transformers 时会以退出码 2 输出
“请安装 sentence-transformers”。

## 8. 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| `python_env\python.exe` 不存在 | Embeddable Python 没解压到正确层级 |
| `No module named torch` | pip 没装进 `Lib\site-packages`，或 `._pth` 没加路径 |
| `CUDA False` | 装的是 CPU wheel，或驱动/CUDA 不匹配 |
| `bitsandbytes` 报错 | 换版本，或先关闭 4-bit |
| `transformers` 报 PyTorch 版本不兼容 | transformers 5.x 需要 torch>=2.6；torch 2.5.1 请用 transformers==4.57.6 |
| 训练时 `CUDA out of memory` | 降低 batch_size / max_length，勾选 4-bit，或换更小模型 |
| 终端没有 loss 行 | 确认使用 `src/core/heavy_worker.py` 最新版本并重新复制到 DLC |
| `No module named sentence_transformers` | 在 DLC 的 python_env 安装 `sentence-transformers==5.7.0`；缺少时会精确报“请安装 sentence-transformers” |
| 向量微调报 `scipy`/`sklearn` 缺失 | 安装 sentence-transformers 时应有 scipy/scikit-learn；可运行 `python -m pip check` 检查 |
| 剪枝提示 neural-compressor 缺失 | 这是可选依赖提示；`torch.nn.utils.prune` 后端仍可继续，不会伪造成功 |
| `attention_transfer` 报不支持注意力图 | 确认使用最新 `heavy_worker.py`；它会以 eager 实现加载模型，不支持时输出中文错误 |
| 导入失败“缺少核心组件” | 没放 `python_env/` 或 `heavy_worker.py`（旧名 `trainer_worker.py` 仍识别） |
| 全能 DLC 缺少核心组件：… | 缺少 `llama-quantize.exe`、`python_env`、`heavy_worker.py` 或 `heavy_task.py` |
| `llama-quantize.exe` 提示缺 DLL | 需把量化 DLC 中全部 `ggml*.dll` / `llama*.dll` / `libomp.dll` / `mtmd.dll` 一并复制 |
| 导入失败“manifest” | 缺 `runtime_manifest.json`、version 或 components |
| 训练进程退出码非 0 | 看终端最后 20 行；通常是模型/数据路径或显存 |
| 中文日志乱码 | FMzoz 已强制 `PYTHONIOENCODING=utf-8`；仍乱码时检查系统代码页 |

## 9. 许可与分发

- Python：PSF License；
- PyTorch：BSD-style；
- transformers / peft / datasets：Apache-2.0；
- CUDA 运行时：NVIDIA EULA；
- llama.cpp：MIT；
- 不要把 GPL/AGPL 组件混入商业 DLC；
- DLC 不应包含用户模型、数据集、聊天记录或 API Key；
- 分发前建议做 SHA256 与杀毒扫描。

## 10. 当前边界

- V2.3.1 推荐使用一个全能 DLC：量化 + 指令/LoRA、蒸馏、剪枝、全量微调、
  向量微调全部在同一目录；原有两个独立 DLC 可由全能 DLC 取代，用户无需切换；
- 五类训练均通过 `heavy_worker.py` + Popen 流式输出，可中止，并对产物做
  存在性/非空/本次更新校验；量化通过同一 DLC 的 `llama-quantize.exe` 执行；
- 真实训练效果取决于 DLC 内 torch/transformers/peft/sentence-transformers
  版本、基础模型、数据集与显存；本版验证组合见 4.5；
- 蒸馏支持 standard_kd、feature_alignment（隐藏层投影）与
  attention_transfer（注意力图 MSE）；教师/学生需同词表且教师更大；
- 剪枝使用 `torch.nn.utils.prune`，可选 `neural-compressor` 不安装也可运行；
  剪枝后精度可能下降，建议继续微调恢复；
- 全量微调显存需求高，OOM 时给出中文建议；
- 向量微调支持 SentenceTransformer 目录与普通 HuggingFace 目录自动
  mean-pooling；缺少依赖时明确报错；
- FMzoz 不会把 Mock 输出伪装成真实训练成功。

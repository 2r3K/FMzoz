# FMzoz 真实引擎 DLC 制作规范

> 适用版本：FMzoz V2.3.2  
> 相关文件：`src/core/runtime_manager.py`、`docs/Lab_Architecture.md`

## 1. 为什么使用 DLC

PyTorch、CUDA、transformers、peft、bitsandbytes 与 llama.cpp 工具链
体积高达数 GB，无法塞进 75 MiB 级绿色主程序。

因此采用 DLC（Downloadable Content / 扩展包）模式：

- 主程序保持轻量、免安装、可复制；
- 真实引擎由开发者或高阶用户单独打包、解压、导入；
- 导入只记录 DLC 的绝对路径，不复制、不移动用户的引擎文件；
- 不联网、不自动下载，完全符合绿色便携理念。

## 2. 命名规范

```text
FMzoz_vX.X.X_win64_engine_DLC.zip
```

示例：

```text
FMzoz_DLC_AllInOne_win64.zip
FMzoz_v2.3.2_win64_engine_DLC_Test.zip
```

- `FMzoz_DLC_AllInOne_win64.zip` 是推荐的一体化 DLC，内含真实量化 + 五类真实训练；
- `_Test` 后缀仅用于 UI 联调，不能用于真实生产；
- 旧的 `FMzoz_DLC_Heavy_green` 与 `FMzoz_DLC_Quantize` 两个独立目录可由
  `FMzoz_DLC_AllInOne_V2.3.1` 取代。

## 3. 文件夹结构

合法 DLC 解压后必须是一个独立文件夹，推荐结构：

```text
FMzozEngineDLC/
├─ runtime_manifest.json        # 必须
├─ llama-quantize.exe           # 真实量化需要
├─ python_runtime/              # 轻量转换/训练运行时
│  ├─ python.exe
│  └─ site-packages/
│     ├─ torch/
│     ├─ transformers/
│     ├─ peft/
│     ├─ bitsandbytes/
│     └─ ...
├─ python_env/                  # 重型训练运行时（可选）
│  ├─ python.exe
│  ├─ heavy_worker.py           # 也可放在 DLC 根目录
│  └─ site-packages/
│     ├─ torch/
│     ├─ transformers/
│     ├─ peft/
│     ├─ datasets/
│     ├─ accelerate/
│     ├─ sentence_transformers/ # 向量微调
│     ├─ scipy/                 # sentence-transformers 依赖
│     └─ scikit-learn/          # sentence-transformers 依赖
├─ heavy_worker.py              # 兼容位置；与 python_env 二选一即可
├─ trainer_worker.py            # 旧版兼容名称，仍会被发现
├─ runtime/                     # 可选：嵌套结构，也支持
│  ├─ runtime_manifest.json
│  └─ llama-quantize.exe
└─ README_DLC.txt               # 建议
```

用户导入时选择的是 **`FMzozEngineDLC` 这一层文件夹**，不是压缩包本身，
也不是盘符根目录。

### 3.1 全能 DLC 目录（V2.3.1 推荐）

从 V2.3.1 起推荐只维护一个全能 DLC，替代“重型训练 DLC + 量化 DLC”两个独立包：

```text
FMzoz_DLC_AllInOne_V2.3.1/
├─ runtime_manifest.json        # type=all_in_one，含 type/capabilities
├─ llama-quantize.exe           # 真实 GGUF 量化
├─ ggml*.dll                    # llama-quantize 所需 CPU 后端
├─ llama*.dll                   # llama.cpp 公共实现
├─ libomp.dll / mtmd.dll        # 量化工具运行依赖
├─ heavy_worker.py              # 训练工作单元（与 python_env 内副本同步）
├─ heavy_task.py                # 训练任务公共层
├─ python_env/                  # Windows 嵌入版 Python 3.12
│  ├─ python.exe
│  ├─ heavy_worker.py
│  └─ Lib/site-packages/
│     ├─ torch/                 # 2.5.1+cu121
│     ├─ transformers/          # 4.57.6
│     ├─ peft/                  # 0.22.0
│     ├─ datasets/              # 4.0.0
│     ├─ accelerate/            # 1.10.1
│     ├─ bitsandbytes/          # 0.50.0
│     ├─ sentence_transformers/ # 5.7.0
│     ├─ scipy/                 # 1.18.1
│     └─ scikit-learn/          # 1.10.0
└─ (可选) README_DLC.txt
```

- 解压后导入内层 `FMzoz_DLC_AllInOne_V2.3.1` 目录，而不是外层父目录或压缩包；
- 全能 DLC 同时提供量化与五类训练（指令/LoRA、蒸馏、剪枝、全量微调、向量微调）；
- 量化 DLC 与重型 DLC 的旧独立包不再必需，可由本目录取代；
- **重型 DLC 体积较大（解压后数 GB），不随主程序分发**；用户需要自行下载、
  完整解压后从 FMzoz 的“导入真实引擎 (DLC)”选择该目录。

## 4. 必须包含的组件

### 4.1 核心组件（至少一个）

- `llama-quantize.exe`：真实 GGUF 量化；
- `python_runtime/`：轻量转换运行时；
- `python_env/` + `heavy_worker.py`（旧名 `trainer_worker.py` 兼容）：重型训练 DLC。

如果只做量化，可以只放 `llama-quantize.exe`；如果只做训练，可以只放
`python_env/` 与 `heavy_worker.py`。两者都有时，功能最完整。

V2.3.1 推荐使用 **全能 DLC** 同时放置量化、训练、`heavy_worker.py`、
`heavy_task.py` 与 `python_env/`；`runtime_manifest.json` 使用
`type: "all_in_one"` 和 `capabilities: ["quantize", "train"]`，导入后
RuntimeManager 会识别为“全能 DLC”。全能 DLC 缺少量化、训练 Python、
worker 或 heavy_task 任一组件时，导入会明确报错，不会回退到 Mock。

重型训练 DLC 的构建（嵌入版 Python、pip、torch/CUDA、peft）见
[Heavy_DLC_Guide.md](Heavy_DLC_Guide.md)。

### 4.3 重型训练依赖说明（V2.3.1）

`heavy_worker.py` 按 `--task` 检查并按需导入依赖：

| 任务 | 必需依赖 | 可选依赖 | 说明 |
| --- | --- | --- | --- |
| `instruction` / `lora` | torch、transformers、peft、datasets、accelerate | bitsandbytes（4-bit QLoRA） | 保存 LoRA adapter |
| `distill` | torch、transformers、datasets、accelerate | — | 教师/学生同词表；支持 standard_kd / feature_alignment / attention_transfer |
| `prune` | torch、transformers | neural-compressor | 基础后端为 `torch.nn.utils.prune`，缺少 neural-compressor 只记录提示，不视为失败 |
| `full_finetune` | torch、transformers、datasets、accelerate | — | CUDA 自动选择 fp16/bf16 |
| `embedding` | torch、transformers、datasets、accelerate、**sentence-transformers** | — | 还需要 scipy 与 scikit-learn；支持 MNRL / CosineSimilarityLoss |

本产品验证过的组合：`torch 2.5.1+cu121`、`transformers 4.57.6`、
`peft 0.22.0`、`datasets 4.0.0`、`accelerate 1.10.1`、
`bitsandbytes 0.50.0`、`sentence-transformers 5.7.0`、
`huggingface-hub 0.36.2`、`tokenizers 0.22.2`、`scipy 1.18.1`、
`scikit-learn 1.10.0`。`pip check` 必须无冲突。

- `transformers` 5.x 需要 `torch>=2.6`，不能与 torch 2.5.1 混用；
- 缺少 `sentence-transformers` 时，`--task embedding` 会以退出码 2
  输出**“请安装 sentence-transformers”**，不会保存伪模型；
- 缺少 torch 时，四个训练任务都会以退出码 2 输出中文依赖错误；
- 缺少 transformer/datasets/peft 时也会给出中文错误与对应安装提示，
  不会静默回退 Mock。

### 4.2 `runtime_manifest.json`（必须）

DLC 根目录（或 `runtime/` 子目录）必须包含
`runtime_manifest.json`。

全能 DLC 示例：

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
    "cuda",
    "sentence-transformers"
  ]
}
```

字段说明：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `name` | 否 | 显示名称，默认 `FMzoz Real Engine DLC` |
| `version` | **是** | DLC 版本号，不能为空 |
| `type` | 否 | `all_in_one` 表示全能 DLC；`quantize` 表示纯量化 |
| `capabilities` | 否 | 能力数组，如 `["quantize", "train"]`；全能 DLC 建议同时列出 |
| `components` | **是** | 非空字符串数组，列出实际组件 |
| `description` | 否 | 备注 |

校验规则：

- 缺少 `runtime_manifest.json`：拒绝导入；
- JSON 损坏：拒绝导入；
- 缺少 `version`：拒绝导入；
- 缺少 `components` 或数组为空：拒绝导入；
- `type: "all_in_one"` 或 `capabilities` 同时含 `quantize` 与 `train` 时：
  必须同时存在 `llama-quantize.exe`、`python_env\python.exe`、
  `heavy_worker.py` 与 `heavy_task.py`；缺任一项会报
  “全能 DLC 缺少核心组件：…”，不静默回退；
- 选择盘符根目录（如 `C:\`）：拒绝并提示
  “请选择解压后的引擎包文件夹”。

导入成功后，实验室顶部会显示：

```text
📦 已安装 DLC  v2.3.1
类型：全能 DLC（All-in-One：训练 + 量化）
组件：llama-quantize.exe、llama.cpp、python_env、heavy_worker.py、heavy_task.py、torch、transformers、peft、bitsandbytes、cuda、sentence-transformers
支持：真实 GGUF 量化、重型训练 Python 环境、真实训练工作单元、训练任务公共调度层、PyTorch、Transformers、LoRA/微调、向量微调...
```

`components` 使用上表之外的自定义名称时，会原样显示；FMzoz 内置
`llama-quantize.exe` / `llama.cpp` / `python_runtime` / `python_env` /
`heavy_worker.py` / `heavy_task.py` / `torch` / `transformers` / `peft` /
`bitsandbytes` / `cuda` / `sentence-transformers` / `neural-compressor`
等名称的中文能力映射。

## 5. 制作 DLC

### 5.1 准备目录

```text
D:\DLC_Build\FMzozEngineDLC\
```

放入真实 `llama-quantize.exe`、`python_runtime` 与
`runtime_manifest.json`。

### 5.2 打包

PowerShell：

```powershell
Compress-Archive `
  -Path "D:\DLC_Build\FMzozEngineDLC" `
  -DestinationPath "D:\DLC_Build\FMzoz_v2.3.2_win64_engine_DLC.zip" `
  -CompressionLevel Optimal
```

注意：

- 压缩包内保留 `FMzozEngineDLC` 顶层文件夹；
- 不要额外套两层相同目录；
- 不要在压缩包里直接运行任何东西；
- 用户需要先完整解压，再在实验室选择文件夹。

### 5.3 全能 DLC 制作（V2.3.1）

以已安装依赖的重型训练 DLC 为基底（`FMzoz_DLC_Heavy_green` 内层目录），
另建 `FMzoz_DLC_AllInOne_V2.3.1`：

1. 复制 `python_env/` 与现有训练依赖；
2. 将 `FMzoz_DLC_Quantize` 中的 `llama-quantize.exe` 和全部
   `ggml*.dll` / `llama*.dll` / `libomp.dll` / `mtmd.dll` 复制到根目录；
3. 复制当前版本的 `src/core/heavy_worker.py` 到根目录与 `python_env/`；
4. 复制 `src/core/heavy_task.py` 到根目录；
5. 写入 `runtime_manifest.json`（`type: "all_in_one"`，`capabilities` 同时含
   `quantize` 与 `train`，`components` 列出量化、训练与全部运行库）；
6. 将整个 `FMzoz_DLC_AllInOne_V2.3.1` 作为顶层文件夹压缩为
   `FMzoz_DLC_AllInOne_win64.zip`。

`scripts/make_dlc_test_pack.py` 生成的 `_Test` 包仍是轻量联调包，不包含真实
量化/训练工具链；真实全能 DLC 需按上面的步骤制作。**主程序绿色包不包含
全能 DLC**，由用户单独下载、解压后导入。

### 5.4 大小与分卷

DLC 可能达到数 GB。建议：

- 使用 zip 或 7z 分卷；
- 发布 SHA256 校验值；
- 不要在主程序包中混入 DLC；
- 大文件分发时说明解压所需磁盘空间。

## 6. 测试 DLC 生成

仓库提供 Mock DLC 生成脚本：

```powershell
.\.venv\Scripts\python.exe scripts\make_dlc_test_pack.py
```

默认输出：

```text
dist\FMzoz_v2.3.2_win64_engine_DLC_Test.zip
```

测试包包含：

- 假 `llama-quantize.exe`（占位字节，不可执行）；
- 假 `python_runtime/python.exe`；
- 合法 `runtime_manifest.json`；
- `README_DLC_TEST.txt`。

它只用于验证“导入成功 / 绿字状态”，**不能执行真实量化或训练**。

## 7. 导入步骤

1. 完整解压 `FMzoz_DLC_AllInOne_win64.zip`（或旧的单功能 DLC）；
2. 打开 FMzoz → 实验室；
3. 点击 **📂 导入真实引擎 (DLC)**；
4. 选择解压后的 **`FMzoz_DLC_AllInOne_V2.3.1`** 文件夹
   （旧的单功能 DLC 则选择各自的内层目录）；
5. 等待“正在校验引擎完整性...”；
6. 全能 DLC 成功时顶部横幅变为：
   **“🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”**；
   同时清单显示
   `类型：全能 DLC（All-in-One：训练 + 量化）` 与完整组件列表。

状态文件：

```text
%LOCALAPPDATA%\fmzoz\configs\real_runtime.json
```

记录的是 DLC 的绝对路径。如果该路径被删除，下次检测会自动清空状态
并降级为“未导入”。

## 8. 常见失败原因

| 提示 | 原因 |
| --- | --- |
| 请选择解压后的引擎包文件夹 | 误选了 `C:\` 等盘符根目录 |
| 缺少核心组件：llama-quantize.exe 或 python_runtime/ | 目录层级选错或组件缺失 |
| 全能 DLC 缺少核心组件：… | 全能包缺少量化工具、`python_env`、worker 或 `heavy_task.py` |
| 缺少 runtime_manifest.json | 没有按规范放置清单 |
| runtime_manifest.json 不是合法 JSON | 文件损坏或编码错误 |
| runtime_manifest.json 缺少 version | 清单缺必填字段 |
| runtime_manifest.json 的 components 不能为空 | 组件列表为空 |
| 原引擎路径已被删除 | 导入后移动/删除了 DLC 目录 |

## 9. 安全与合规

- 不要打包来源不明的可执行文件；
- 建议为 DLC 发布 SHA256，并在下载页公示；
- llama.cpp 为 MIT；PyTorch/transformers/peft 为 BSD/Apache-2.0；
  CUDA 运行时受 NVIDIA EULA 约束；
- 不要把 GPL/AGPL 组件混入商业分发；
- DLC 不应包含用户模型权重、聊天记录或 API Key；
- 导入流程不会执行 DLC 内文件，只校验路径与清单；
  真实量化时才会调用 `llama-quantize.exe`。

## 10. 当前边界

V2.3.1 起推荐使用一个全能 DLC：它同时提供真实 GGUF 量化与五类真实训练
（指令/LoRA、蒸馏、剪枝、全量微调、向量微调），取代原有两个独立 DLC。
RuntimeManager 通过 manifest 的 `type` / `capabilities` 识别全能 DLC，
并在 UI 中显示完整组件清单与“全能 DLC 就绪”横幅。

- 真实训练统一由 `heavy_worker.py` 承担，UI/Job 只负责参数校验、调度、
  流式日志与产物校验；
- 缺少 DLC、`python_env\python.exe`、`heavy_worker.py`、任务依赖或产物
  时明确输出中文错误，绝不回退 Mock 或伪造成功；
- `neural-compressor` 只增强剪枝，不是必需依赖；缺少时仍可用
  `torch.nn.utils.prune` 完成剪枝并给出提示；
- 剪枝后模型精度可能下降，建议继续用全量微调或 LoRA 恢复；
- 全量微调显存需求很高，OOM 时会提示降低 batch、改用 LoRA/QLoRA 或
  更小模型；
- 非强制真实模式下，硬件不足或重型 DLC 未就绪时保持 Mock 演示；
  强制真实模式且缺少组件时明确报错。

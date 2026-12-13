# FMzoz 重型训练引擎 DLC 构建指南

> 适用版本：FMzoz V2.0.0  
> 目标读者：FMzoz 开发者、进阶用户、私有化部署工程师  
> 相关文件：`src/core/runtime_manager.py`、`src/core/heavy_runner.py`、
> `src/core/heavy_worker.py`、`docs/DLC_GUIDE.md`

## 1. 这是什么

重型训练引擎 DLC 是一个**独立、可解压、可移动**的扩展包，包含：

- 一套 Windows Embeddable Python 运行时（`python_env/`）；
- PyTorch + CUDA / transformers / peft / datasets / bitsandbytes；
- 训练工作单元 `trainer_worker.py`；
- 可选的 `llama-quantize.exe`；
- 合法的 `runtime_manifest.json`。

FMzoz 主程序不 import torch，也不在主进程里训练。导入 DLC 后，主进程
用 `subprocess.Popen` 调用 DLC 里的 Python 和 `trainer_worker.py`，
逐行抓取 stdout/stderr，实时显示在实验室终端。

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
FMzozHeavyEngineDLC/
├─ runtime_manifest.json       # 必须
├─ trainer_worker.py           # 必须（来自 src/core/heavy_worker.py）
├─ python_env/                 # 必须
│  ├─ python.exe
│  ├─ python312.dll
│  ├─ python312._pth
│  ├─ Lib/
│  │  └─ site-packages/
│  │     ├─ torch/
│  │     ├─ transformers/
│  │     ├─ peft/
│  │     ├─ datasets/
│  │     ├─ accelerate/
│  │     ├─ bitsandbytes/
│  │     └─ ...
│  └─ ...
├─ llama-quantize.exe          # 可选：同时支持真实量化
└─ README_DLC.txt              # 建议
```

> 注意：重型训练不需要 `python_runtime/`；识别关键字是
> `python_env/` + `trainer_worker.py`。

## 4. 构建步骤

### 4.1 创建构建目录

```powershell
New-Item -ItemType Directory -Force D:\DLC_Build\FMzozHeavyEngineDLC
Set-Location D:\DLC_Build\FMzozHeavyEngineDLC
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
D:\DLC_Build\FMzozHeavyEngineDLC\python_env\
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

CUDA 12.1 示例：

```powershell
.\python_env\python.exe -m pip install --upgrade pip
.\python_env\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
.\python_env\python.exe -m pip install transformers datasets peft accelerate bitsandbytes sentencepiece protobuf safetensors
```

CPU 示例：

```powershell
.\python_env\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

注意：

- `bitsandbytes` 在 Windows 上的 4-bit 支持依赖具体版本/驱动；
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

### 4.7 放入 `trainer_worker.py`

V2.0.0 起兼容以下位置（任选其一）：

```text
FMzozHeavyEngineDLC\trainer_worker.py
FMzozHeavyEngineDLC\heavy_worker.py
FMzozHeavyEngineDLC\python_env\trainer_worker.py
FMzozHeavyEngineDLC\python_env\heavy_worker.py
```

如果完全缺失，主程序会自动从
`_internal\src\core\heavy_worker.py` 复制一份到 DLC 根目录。

从 FMzoz 源码复制：

```powershell
$FmzozSource = "D:\FMzoz"
Copy-Item `
  "$FmzozSource\src\core\heavy_worker.py" `
  D:\DLC_Build\FMzozHeavyEngineDLC\trainer_worker.py
```

它是真实训练代码骨架：

- `argparse` 接收 `--task / --model_path / --dataset_dir /
  --output_dir / --lora_rank / --epochs / --learning_rate /
  --batch_size`；
- 加载 tokenizer / 模型；
- `peft.LoraConfig` + `get_peft_model`；
- `transformers.Trainer`；
- 保存 adapter 到输出目录。

### 4.8 加入量化工具（可选）

如果要同时支持真实 GGUF 量化：

```text
FMzozHeavyEngineDLC\llama-quantize.exe
```

没有它也能作为纯训练 DLC 使用；量化模块会自动回退 Mock。

### 4.9 编写 `runtime_manifest.json`

```json
{
  "name": "FMzoz Heavy Training Engine DLC",
  "version": "2.0.0",
  "components": [
    "python_env",
    "trainer_worker",
    "torch",
    "transformers",
    "peft",
    "datasets",
    "accelerate",
    "bitsandbytes",
    "cuda"
  ],
  "description": "LoRA / instruction tuning runtime for FMzoz Lab"
}
```

必填：

- `version` 非空；
- `components` 非空数组。

## 5. 打包

```powershell
Compress-Archive `
  -Path "D:\DLC_Build\FMzozHeavyEngineDLC" `
  -DestinationPath "D:\DLC_Build\FMzoz_v2.0.0_win64_engine_DLC_Heavy.zip" `
  -CompressionLevel Optimal
```

命名建议：

```text
FMzoz_vX.X.X_win64_engine_DLC_Heavy.zip
```

体积可能数 GB，建议：

- 分卷压缩；
- 发布 SHA256；
- 说明解压后所需空间；
- 不要放进主程序绿色包。

## 6. 在 FMzoz 中导入

1. 完整解压重型 DLC；
2. 打开 FMzoz → 实验室；
3. 点击 **📂 导入真实引擎 (DLC)**；
4. 选择 `FMzozHeavyEngineDLC` 文件夹；
5. FMzoz 读取 manifest，并执行：

```text
DLC\python_env\python.exe -c
"import torch; import transformers; print(torch.cuda.is_available())"
```

6. 成功后：

```text
🟢 重型训练引擎就绪，硬件已达标，可以开始 LoRA 微调
```

状态文件记录：

```text
%LOCALAPPDATA%\fmzoz\configs\real_runtime.json
```

## 7. 训练流程

指令微调页选择：

- 基础模型；
- 指令数据集；
- 输出目录；
- LoRA Rank；
- 学习率；
- 训练轮数。

点击开始后，主进程通过 `HeavyTrainingRunner` 执行：

```text
DLC\python_env\python.exe DLC\trainer_worker.py
  --task instruction
  --model_path ...
  --dataset_dir ...
  --output_dir ...
  --lora_rank 16
  --epochs 3
  --learning_rate 1e-4
  --batch_size 1
```

日志逐行显示在实验室终端。

## 8. 常见问题

| 现象 | 原因 / 处理 |
| --- | --- |
| `python_env\python.exe` 不存在 | Embeddable Python 没解压到正确层级 |
| `No module named torch` | pip 没装进 `Lib\site-packages`，或 `._pth` 没加路径 |
| `CUDA False` | 装的是 CPU wheel，或驱动/CUDA 不匹配 |
| `bitsandbytes` 报错 | 换版本，或先关闭 4-bit |
| 导入失败“缺少核心组件” | 没放 `python_env/` 或 `trainer_worker.py` |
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

- V2.0.0 的重型 DLC 架构、环境探针、Popen 调度与
  `trainer_worker.py` 骨架已落地；
- 真实训练效果取决于 DLC 内 torch/transformers/peft 版本、模型、
  数据集与显存；
- 全量微调、蒸馏、剪枝、向量微调的“真实训练适配器”仍需逐项实现；
- FMzoz 不会把 Mock 输出伪装成真实训练成功。

# FMzoz V2.0.0 — 本地优先的 AI 模型部署工作台

> **FMzoz - 本地AI模型部署工具**
>
> 正式版 · Windows 10/11 x64 · 绿色免安装 · Apache License 2.0

V2.0.0 是 FMzoz 的首个正式版。它把“下载模型、跑本地对话、接云端 API、
量化/蒸馏/剪枝/微调、扩展重型引擎”收进同一个桌面工作台：主程序保持轻量，
重依赖通过 DLC 热插拔，默认本地执行，数据不出机。

---

## 中文 Release Notes

### 双引擎：本地 GGUF + 云端 API

- **本地 GGUF**：llama.cpp 本地推理，支持流式输出、Markdown、停止生成、
  加载前资源预检；模型文件只记录路径，不复制、不上传。
- **云端 API**：OpenAI 兼容接口，SSE 流式对话；内置 DeepSeek、智谱 AI、
  Kimi、MiniMax、通义千问、火山引擎、百度千帆 7 家预设，另有 5 个自定义槽位。
- **Key 只存本机**：API Key 写入本地配置，不进入日志、不进入发布包；
  云端调用只在你主动选择云端模式时发生。

### 六大实验室：从量化到微调

| 模块 | 能力 |
| --- | --- |
| ⚗️ 模型量化 | F16 GGUF → Q4_K_M / Q5_K_M / Q6_K / Q8_0；真实 `llama-quantize` 流式输出 |
| ⚗️ 模型蒸馏 | 教师/学生选择、参数防呆、KD / 特征对齐 / 注意力迁移 |
| ✂️ 模型剪枝 | L1 Norm / Magnitude / Random、稀疏度滑块、80% 风险警告 |
| 🧠 全量微调 | 基础模型 / 数据集 / 输出目录、学习率与轮数、显存红线 |
| 📐 向量微调 | Embedding 模型、语料库、Batch Size、Cosine Loss 日志 |
| 📝 指令微调 | LoRA Rank、指令数据集、重型 DLC 下的真实 `trainer_worker.py` |

六个模块共享后台扫描、滚动终端、进度与输出目录；DLC 未提供对应真实
适配器时，界面会明确标记 Mock，不把模拟结果伪装成真实训练成功。

### DLC 扩展机制

- 主程序不内置 PyTorch / CUDA / transformers，绿色包保持约 75 MiB；
- 量化引擎、重型训练引擎以离线 DLC 独立分发；
- 支持 `python_env/`、`trainer_worker.py`、`heavy_worker.py` 多路径；
- 导入时执行 torch / transformers / CUDA 探针；
- 已安装引擎可一键卸载；DLC 路径被移动或删除时自动降级并提示重新导入；
- 构建方法见 `docs/Heavy_DLC_Guide.md`。

### 纯本地、绿色免安装

- 解压即用，不写注册表，不需要管理员权限；
- 首次启动创建桌面快捷方式；数据目录默认在非系统盘；
- 本地模型、对话、知识库、API Key 都保存在本机；
- 无遥测、无强制登录、无云端上传。

### 下载

| 文件 | 说明 |
| --- | --- |
| `FMzoz_v2.0.0_win64_green.zip` | 主程序绿色包，解压后双击启动器 |
| `FMzoz_v2.0.0_win64_green.zip.sha256` | SHA256 校验 |
| `FMzoz_v2.0.0_win64_engine_DLC_Test.zip` | DLC 导入联调测试包（非真实引擎） |

```text
SHA256: 2B9612BF038EEB6B5B2D2FE9CF98BB18775CB082E2A32AA1CA093C12A0B9C80B
ZIP size: 75.65 MiB (79,327,049 bytes)
Tests: 470 passed
```

### 快速开始

1. 解压 `FMzoz_v2.0.0_win64_green.zip` 到非系统盘；
2. 双击 `【点击这里启动】FMzoz_Setup.exe`；
3. 在“硬件与推荐”选择模型并下载；
4. 本地对话直接加载 GGUF；云端对话在设置中填 API Key；
5. 需要真实量化/训练时，导入对应 DLC。

### 已知边界

- 真实训练/量化需要对应 DLC 与足够硬件；4 GB 显存机器会保持演示模式；
- 云端 API 需要用户自备 Key，费用由服务商结算；
- 未接入真实适配器的训练模块会明确显示 Mock，不伪造成功；
- 重型 DLC 体积可达数 GB，不随主程序分发。

---

## English Release Notes

### FMzoz V2.0.0 — A local-first AI model deployment workbench

FMzoz V2.0.0 is the first stable release of a Windows desktop workbench for
running, downloading, and adapting local LLMs. The main app stays lightweight;
heavy runtimes are hot-pluggable DLCs; local execution is the default and user
data never leaves the machine.

### Dual engine: local GGUF + cloud API

- **Local GGUF** via llama.cpp: streaming output, Markdown, stop generation,
  pre-load memory/VRAM checks. Model files are referenced by path only.
- **Cloud API**: OpenAI-compatible SSE streaming with 7 built-in providers
  (DeepSeek, Zhipu AI, Kimi, MiniMax, Qwen, Volcano Engine, Baidu Qianfan)
  and 5 custom slots.
- **Keys stay local**: API keys are stored on-device, never packaged or logged.

### Six lab workflows

- ⚗️ Quantization: F16 GGUF → Q4_K_M / Q5_K_M / Q6_K / Q8_0, with real
  `llama-quantize` streaming when a quantization DLC is loaded.
- ⚗️ Distillation: teacher/student selection, size guard, KD / feature
  alignment / attention transfer.
- ✂️ Pruning: L1 Norm / Magnitude / Random, sparsity slider, 80% risk warning.
- 🧠 Full fine-tuning: base model, dataset, output dir, LR, epochs, VRAM guard.
- 📐 Embedding fine-tuning: embedding model, corpus, batch size, cosine loss.
- 📝 Instruction fine-tuning: LoRA rank, instruction dataset, and a real
  `trainer_worker.py` path when a heavy training DLC is ready.

All six share background model scanning, live terminals, progress, and output
directories. When a real adapter is not available, Mock mode is labeled
explicitly — no fake success.

### DLC architecture

- No PyTorch / CUDA / transformers inside the ~75 MiB main package;
- Quantization and heavy-training engines ship as offline DLCs;
- Accepts `python_env/`, `trainer_worker.py`, and `heavy_worker.py` layouts;
- Probes torch / transformers / CUDA at import time;
- One-click unload; missing DLC paths downgrade safely with a re-import prompt;
- Build guide: `docs/Heavy_DLC_Guide.md`.

### Local-first, green, no installer

- Unzip and run; no registry writes, no admin rights;
- Desktop shortcut on first launch; data directory on a non-system drive;
- Models, chats, knowledge base, and API keys stay on-device;
- No telemetry, no forced login, no upload by default.

### Download

```text
FMzoz_v2.0.0_win64_green.zip
SHA256: 2B9612BF038EEB6B5B2D2FE9CF98BB18775CB082E2A32AA1CA093C12A0B9C80B
Size: 75.65 MiB (79,327,049 bytes)
Tests: 470 passed
```

### Quick start

1. Unzip `FMzoz_v2.0.0_win64_green.zip` to a non-system drive;
2. Run `【点击这里启动】FMzoz_Setup.exe`;
3. Pick and download a model on the Hardware page;
4. Load a GGUF locally, or configure an API key for cloud chat;
5. Import a DLC when you need real quantization or training.

### Known limitations

- Real quantization/training requires the matching DLC and sufficient hardware;
- Cloud APIs require your own key and are billed by the provider;
- Modules without a real adapter explicitly run in Mock mode;
- Heavy DLCs can be several GB and are not bundled with the main app.

---

**License:** Apache License 2.0  
**Project:** FMzoz - 本地AI模型部署工具

# FMzoz - 本地AI模型部署工具

**当前版本：V2.3.2（正式版）**

**本项目源代码采用 [Apache License 2.0](LICENSE) 许可。**

一个帮助你在本地挑选并下载大语言模型的桌面工具：检测本机硬件（显卡、显存、内存），
推荐"跑得动"的模型，并给出下载与放置指引；下载完成后可直接在软件内对话。

> 第一次使用请先看 **[用户使用手册（User_Guide.md）](docs/User_Guide.md)**。
>
> 当前进度：**V2.3.2 正式版**。双引擎（本地 GGUF + 云端 API）、六大实验室模块
> （量化 / 蒸馏 / 剪枝 / 全量微调 / 向量微调 / 指令微调）、DLC 扩展机制、
> 真实引擎导入/卸载与路径自检、后台模型扫描进度均已完成。
> V2.3.2 新增 **实验室紧急卡死制动**：真实量化/训练子进程超过 120 秒没有任何
> 输出时，在终端警告并自动安全中断（先 terminate，再等待/强制 kill），
> 防止电脑假死；设置页可关闭该制动。V2.3.1 新增 **All-in-One 全能 DLC**：
> 一个 DLC 同时包含真实量化工具链与
> 五类真实训练组件（指令/LoRA、蒸馏、剪枝、全量微调、向量微调），
> RuntimeManager 通过 manifest 的 `type` / `capabilities` 识别并在 UI 显示
> 完整组件清单；原有两个独立 DLC 可由全能 DLC 取代。
> V2.3.0 已把蒸馏、剪枝、全量微调、向量微调接入重型训练 DLC 的真实子进程执行。
> 主程序保持绿色免安装，本地能力优先，数据默认不出机。

## 界面预览

![FMzoz 主界面](docs/v1_home.png)

![全网搜索技术标签](docs/v1_tech_tags_search.png)

![工具集工作台](docs/v1_tools_workbench.png)

![云端服务商预设](docs/v1_cloud_provider_preset.png)

![实验室入口](docs/v1_lab_entry.png)

![模型蒸馏配置](docs/v1_distill_config.png)

![模型剪枝配置](docs/v1_prune_config.png)

![全量微调配置与红色警告](docs/v1_full_ft_config.png)

![全量微调模拟终端](docs/v1_full_ft_running.png)

![向量微调配置](docs/v1_embedding_config.png)

![向量微调模拟终端](docs/v1_embedding_running.png)

![指令微调配置](docs/v1_instruction_config.png)

![指令微调模拟终端](docs/v1_instruction_running.png)

![实验室六按钮首页](docs/v1_lab_entry.png)

![导入真实引擎 DLC](docs/v1_runtime_import.png)

![真实引擎就绪状态](docs/v1_runtime_ready.png)

![卸载真实引擎](docs/v1_runtime_unload.png)

![卸载二次确认](docs/v1_runtime_unload_confirm.png)

![实验室模型扫描进度](docs/v1_lab_model_scan.png)

![DLC 组件清单](docs/v2_dlc_components.png)

![真实量化日志输出](docs/v2_real_quantize_logs.png)

![强制真实模式设置开关](docs/v2_settings_force_real.png)

![强制真实模式黄色横幅](docs/v2_force_real_banner.png)

![低配强制真实量化日志](docs/v2_real_quantize_force_logs.png)

![指令微调低配确认框](docs/v2_instruction_force_confirm.png)

![真实指令微调终端日志](docs/v2_instruction_real_logs.png)

![V2.3.0 蒸馏低配确认框](docs/v230_distill_force_confirm.png)

![V2.3.0 真实蒸馏终端日志](docs/v230_distill_real_logs.png)

![V2.3.0 真实剪枝终端日志](docs/v230_prune_real_logs.png)

![V2.3.0 真实全量微调终端日志](docs/v230_full_real_logs.png)

![V2.3.0 真实向量微调终端日志](docs/v230_embedding_real_logs.png)

## 核心功能

- **硬件检测与智能推荐**：读取 CPU、内存、NVIDIA 显卡/显存和存储路径，按“全显存 / 混合 / CPU / 放不下”推荐模型。
- **本地模型库**：扫描默认目录与手动导入目录，支持打开文件夹、安全删除和后台异步刷新。
- **全网模型搜索**：实时查询 HuggingFace 与 ModelScope，支持 GGUF 多版本选择、分片识别、断点续传。
- **技术标签筛选**：全网搜索/智能匹配支持“蒸馏、量化、剪枝、全量微调、LoRA微调、指令微调”多选，自动映射为 distill、GGUF、pruned、finetune、lora、instruct 等英文关键词组合查询；结果卡片会显示识别出的中文技术标签。
- **工具集工作台**：顶部导航新增“工具集”，提供精简模型加载区；首个工具“📄 文档翻译”支持点击/双击/拖拽 .txt/.md，按 1000 字符分段调用本地模型翻译，显示进度并另存为 `_translated.txt`。
- **云端算力**：设置页可选择 DeepSeek、智谱 AI、Kimi、MiniMax、通义千问、火山引擎、百度千帆等 7 家预设厂商，也可使用 5 个自定义槽位；Base URL 自动填充并锁定，自定义地址按槽位独立保存。配置 API Key 后可测试并拉取模型列表；对话页和工具集可切换“本地 GGUF / 云端 API”，云端对话走 SSE 流式输出，支持中途停止。
- **实验室（Lab）**：导航栏新增“🧪 实验室”，内含极客风“⚗️ 模型量化器”；手动扫描本地 safetensors/pth/pt/bin/ckpt 模型，选择 Q4_K_M/Q5_K_M/Q6_K/Q8_0 与输出目录。真实模式调用 DLC 内的 `llama-quantize.exe`，用 `subprocess.Popen` 流式读取日志、支持中止并校验输出文件；未导入含量化工具的 DLC 时明确报错或使用带标记的 Mock。新增 `CapabilityManager`：低配（4 GB 显存 + 16 GB 内存）强制演示模式，中配开放 LoRA/向量微调接口，高配触发真实量化/全量微调框架。
- **模型蒸馏（Model Distillation）**：实验室新增“⚗️ 模型蒸馏”，选择教师/学生模型、训练数据集（.jsonl/.txt）、输出目录与蒸馏策略（标准 KD / 特征对齐 / 注意力迁移）；教师参数小于学生时红字拦截。Mock 模式约 12 秒滚动输出 Loss/Epoch/LR/Acc 日志并生成 48 KB 占位 GGUF；高配真实模式预留 transformers + Trainer / DeepSpeed / peft 接口，当前明确报未实现。
- **模型剪枝（Model Pruning）**：实验室新增“✂️ 模型剪枝”，选择 GGUF/Safetensors 模型、剪枝策略（L1 Norm / Magnitude / Random）与 0–90% 稀疏度滑块；超过 80% 显示黄色警告。Mock 模式约 12 秒输出 291 层分析、参数移除数量、精度下降警告与重新打包日志，生成 `模型名-sparsity-50.gguf` 占位文件；高配真实模式预留 Neural Compressor / torch.nn.utils.prune 接口。
- **全量微调（Full Fine-tuning）**：实验室新增“🧠 全量微调”，选择基础模型、训练数据集、输出目录、学习率（默认 2e-5）与训练轮数（默认 3）；按钮上方固定红色警告：全量微调通常需要 80GB 以上显存，普通电脑强行运行会导致内存溢出或死机。Mock 模式约 14 秒输出全参数初始化、56GB 显存警告、Epoch/Loss/LR 与高强度矩阵乘法日志，生成 64 KB 占位 GGUF；高配真实模式预留 transformers.Trainer + DeepSpeed / fp16 / bf16 接口。
- **向量微调（Embedding Fine-tuning）**：实验室新增“📐 向量微调”，选择基础 Embedding 模型、语料库文件夹、输出目录、Batch Size（4/8/16/32，默认 8）与训练轮数（默认 3）；绿色引导说明它不会改变对话能力，而是让本地知识库检索更精准。Mock 模式约 12 秒输出文本抽取、三元组构建、Cosine Similarity Loss 与 Recall@10 日志，生成 64 KB 占位 `.bin`；中高配真实模式预留 sentence-transformers + MultipleNegativesRankingLoss 接口。
- **指令微调（Instruction Fine-tuning）**：实验室新增“📝 指令微调”，选择基础模型、指令数据集、输出目录、LoRA Rank（8/16/32/64，默认 16）、学习率（1e-4 / 2e-5）与训练轮数（默认 3）。Mock 模式约 13 秒输出指令格式化、LoRA 注入、可训练参数、CrossEntropy Loss 日志，生成 64 KB 占位 GGUF；真实模式选择包含 `config.json` 的 HuggingFace 模型目录，由重型训练 DLC 的 `heavy_worker.py` 使用 transformers + peft + datasets 执行真实 LoRA 训练，逐行输出 loss，支持 4-bit QLoRA 与中止，完成后保存并校验 `adapter_config.json` / `adapter_model.safetensors`。实验室首页最终为六个模块：绿、黄、红、紫、青、橙，并展示“大模型全生命周期管理”闭环标语。
- **真实引擎 DLC（Real Engine DLC）**：主程序保持 75 MiB 级轻量绿色包，PyTorch / transformers / peft / bitsandbytes / llama.cpp 工具链以 `FMzoz_vX.X.X_win64_engine_DLC.zip` 独立分发。用户解压后，在实验室点击“📂 导入真实引擎 (DLC)”选择文件夹；程序校验 `llama-quantize.exe` 或 `python_runtime/` 后，将绝对路径写入 `configs/real_runtime.json`。硬件达标且引擎就绪时显示绿色“🟢 真实引擎已就绪，将执行真实任务”；未导入时提示先导入 DLC。当前已把真实 GGUF 量化接到 DLC 内的 `llama-quantize.exe`，并逐行实时回显工具输出。
- **重型训练引擎 DLC**：DLC 根目录包含 `python_env/` 与 `trainer_worker.py` 时，RuntimeManager 会用子进程执行 `python_env/python.exe -c "import torch; import transformers; print(torch.cuda.is_available())"` 验证环境，并记录 `heavy_verified / cuda_available`。硬件达标且环境通过时显示“🟢 重型训练引擎就绪，硬件已达标，可以开始 LoRA 微调”。主程序通过 `subprocess.Popen` 调用 DLC 的训练工作单元，逐行实时回显 stdout/stderr；真实训练代码位于 `src/core/heavy_worker.py` 骨架。
- **实验室扫描进度**：进入蒸馏/剪枝/全量微调/向量微调/指令微调时，模型库扫描改到后台 `QThread`，顶部显示“正在扫描本地模型，请稍候…”和不定进度条；扫描完成后统一填充所有下拉框，切换页面不再假死。
- **真实引擎卸载与自检**：已安装引擎右侧新增“⏏️ 卸载引擎”，二次确认后调用 `RuntimeManager.unload_engine()`，只把状态重置为未安装并清除内存挂载，不删除用户的 DLC 文件。每次启动/进入实验室都会重新校验记录的路径；若目录被移动或删除，自动标记 `path_missing` 并显示黄色“路径已失效，已自动为您卸载。请重新导入 DLC。”
- **本地 GGUF 对话**：llama.cpp 本地推理，流式输出、Markdown、停止生成、简短回答模式。
- **加载前资源预检**：内存/显存不足时提示“继续加载 / 退出加载”，避免点下按钮后卡死。
- **一键解压启动器**：根目录双击 `【点击这里启动】FMzoz_Setup.exe`，自动创建桌面图标并启动主程序。
- **角色人设**：默认 / 医生 / 消防员 / 律师 / 自定义，角色提示词会注入每轮对话最前面。
- **本地知识库**：最多 10 个文件夹，支持 .txt/.md/.pdf；本地切片、关键字检索，回答时自动注入相关片段。
- **商业级兜底**：像素图标、桌面快捷方式、全局异常“中箭”弹窗、完整 traceback 日志。
- **绿色免安装**：Windows 10/11 64 位解压即用，不写注册表；本地模式下模型与聊天数据不出本机，云端模式仅发送到用户自行配置的服务商。

## 运行环境

| 项目 | 要求 |
| --- | --- |
| 操作系统 | **Windows 10 / 11 64 位**（不支持 32 位、ARM64 绿色版） |
| 内存 | 建议 8 GB 以上；7B 模型建议 16 GB |
| 显卡 | 可选 NVIDIA 显卡；GPU 加速需另装 CUDA/Vulkan wheel |
| 磁盘 | 至少 5–10 GB 空闲空间（取决于模型） |
| 运行库 | Microsoft Visual C++ 2015-2022 Redistributable (x64) |
| 源码环境 | Python 3.10+（推荐 3.12） |

绿色版无需安装 Python；源码版请使用 Python 3.12 + 虚拟环境。

## 开发与运行（源码）

```powershell
# 在源码根目录执行（源码包解压目录）
cd FMzoz
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# 基础依赖
python -m pip install PySide6-Essentials psutil huggingface_hub modelscope requests numpy diskcache jinja2 typing-extensions

# llama.cpp 官方预编译 Windows CPU wheel（仓库不提交 vendor/，需手动安装一次）
python -m pip install "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl"

python main.py
```

也可以双击 `run.bat` 自动创建虚拟环境并安装依赖；日常启动可双击 `FMzoz.vbs`。

> 仓库已在 `.gitignore` 中忽略 `vendor/`、`dist/`、`.venv/`、`__pycache__/` 和
> `docs/` 下生成的 PDF/DOCX 软著材料。发布包与软著文档请在本地生成，不提交到 Git。

## 鸣谢开源库

FMzoz 站在这些优秀开源项目之上：

- [PySide6 / Qt for Python](https://doc.qt.io/qtforpython/)：桌面界面与 Qt Widgets；
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) / [llama.cpp](https://github.com/ggerganov/llama.cpp)：本地 GGUF 推理；
- [Hugging Face Hub](https://github.com/huggingface/huggingface_hub)：HuggingFace 模型搜索与下载；
- [ModelScope](https://github.com/modelscope/modelscope)：魔搭社区模型搜索与下载；
- [psutil](https://github.com/giampaolo/psutil)：CPU / 内存 / 磁盘检测；
- [requests](https://github.com/psf/requests)、[NumPy](https://numpy.org/)：网络与数值依赖；
- [PyInstaller](https://pyinstaller.org/)：Windows 绿色版打包；
- [python-docx](https://github.com/python-openxml/python-docx)：软著文档生成（仅开发期）。

第三方组件的完整许可证与合规说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 许可证与合规（必读）

FMzoz 计划闭源商业销售，因此代码库执行"许可证纯洁性"策略：**任何 GPL / AGPL / SSPL 系依赖
都会让整个产品被迫开源，一律禁止引入**。审计结果与处置清单见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### 1. 本项目许可证

- 源代码：**Apache License 2.0**（全文见 [LICENSE](LICENSE)）。
- 允许闭源分发、修改与商用；保留版权声明与许可证副本、标注修改即可。
- 本仓库内所有 `.py` 文件均属该许可范围。

### 2. 第三方依赖与许可

| 包 | 许可证 | 用途 | 结论 |
| --- | --- | --- | --- |
| PySide6-Essentials | LGPLv3 | GUI（QtCore / QtGui / QtWidgets） | 可商用，需履行 LGPLv3 义务 |
| psutil | BSD-3-Clause | CPU / 内存 / 磁盘信息 | 可商用 |
| huggingface_hub 2.6.0 | Apache-2.0 | HF 官方/镜像下载 | 可商用 |
| modelscope 1.40.3 | Apache-2.0 | 魔搭仓库列表与元数据 | 可商用 |
| requests 2.34.2 | Apache-2.0 | 魔搭公开直链下载 | 可商用 |
| llama-cpp-python 0.3.38 | MIT | 本地 GGUF 推理（官方预编译 wheel） | 可商用 |
| pypdf 7.3.1 | BSD-3-Clause | 本地知识库 PDF 文本提取 | 可商用 |
| llama.cpp（wheel 内 DLL） | MIT | GGUF 加载与 token 生成 | 可商用 |
| numpy / diskcache / jinja2 / MarkupSafe | BSD / Apache-2.0 | 推理依赖 | 可商用 |
| pytest（仅开发） | MIT | 测试 | 不随产品分发 |

**Qt / PySide6 的 LGPLv3 声明**：FMzoz 通过 Python 扩展模块**动态链接** Qt，未修改
Qt / PySide6 / shiboken6 的任何源码。闭源商用分发时须履行：

1. 随包提供 LGPLv3 许可证全文与本声明，保留 Qt 版权信息；
2. 不修改 Qt 库文件，并保证最终用户可用自己构建的 Qt 版本替换（发布包中 Qt DLL 保持独立可替换）；
3. **不得打包任何 GPLv3-only 的 Qt 模块**，包括 Qt Charts、Qt Data Visualization、Qt Virtual Keyboard、
   Qt Quick 3D、Qt Graphs、Qt HTTP Server、Qt Network Authorization、Qt Canvas Painter 等；
4. 若确需上述模块，唯一合规路径是购买 **Qt 商业许可**。

本项目已从 `PySide6` 元包切换为 **`PySide6-Essentials`**，卸载了 `PySide6_Addons`（GPLv3-only 模块来源）、
`PySide6_WebEngine`、`PySide6_Pdf`。发布构建时请再次确认产物中不含这些组件
（依据：THIRD_PARTY_NOTICES.md 的 R-1，已于 2026-12-07 处置完成）。

### 3. 模型权重与用户数据（重要）

- FMzoz **不内置、不打包、不分发任何模型权重**，只提供模型元数据、推荐与下载能力。
- 模型文件由用户经 `huggingface_hub` / `modelscope` 主动下载到本地目录，**其许可证由用户自行确认与承担**
  （例如 Meta Llama Community License、Gemma Terms、Apache-2.0 等，彼此差异很大）。
- 软件不对模型生成内容的合法性、准确性、版权与合规性作任何明示或默示保证；
  因下载或使用模型产生的责任由用户承担。
- 仓库禁止提交任何权重文件（`.gguf` / `.safetensors` / `.ckpt` / `.pt` / `.onnx` 等），
  由 `tests/test_license_policy.py` 自动拦截。

### 4. 新增依赖的准入规则

- **允许**：Apache-2.0、MIT、BSD-2/3、ISC、PSF、Unlicense、Zlib、MPL-2.0（仅文件级，且不修改其源文件）。
- **需评估**：LGPL-2.1/3.0（动态链接、不修改源码、可替换）、带 GPL 例外的构建工具（如 PyInstaller bootloader）。
- **禁止**：GPL-2.0/3.0、AGPL-3.0、SSPL、CPAL、OSL、EUPL 等强传染性许可；UI 层特别禁止
  **PyQt5 / PyQt6**（GPLv3 / 商业许可，非 LGPL），文档解析禁止 **PyMuPDF**（AGPL-3.0）。
- 流程：查 PyPI 元数据 → 查 wheel 实际内容 → 更新 THIRD_PARTY_NOTICES.md → 跑
  `pytest tests/test_license_policy.py`。

## 技术栈

| 用途     | 选型                                   |
| -------- | -------------------------------------- |
| 语言     | Python 3.10+（当前验证环境 3.12.10）   |
| 界面     | PySide6-Essentials（LGPLv3）           |
| 磁盘信息 | psutil（BSD-3-Clause）                 |
| 模型下载 | huggingface_hub + modelscope（Apache-2.0） |
| 本地推理 | llama-cpp-python 0.3.38 + llama.cpp（MIT，预编译 wheel） |
| 打包     | PyInstaller 6.22.3（GPLv2 + 官方例外，仅构建期） |

## 目录结构

```text
FMzoz/
├── main.py                 # 启动入口
├── run.bat                 # 双击启动（自动使用 .venv）
├── debug.bat               # 带控制台的调试启动
├── FMzoz.vbs               # 双击启动（无黑框）
├── build.py                # PyInstaller 打包脚本（onedir + windowed）
├── build.bat               # 双击打包
├── requirements.txt        # 依赖清单（PySide6-Essentials / 下载 / 本地推理 wheel）
├── requirements-build.txt  # 打包依赖（含 PyInstaller 固定版本）
├── vendor/                 # 官方预编译 llama-cpp-python CPU wheel（免编译）
├── README.md
├── RELEASE_NOTES_v2.3.2.md # V2.3.2 中英双语 GitHub Release 文案
├── RELEASE_NOTES_v2.3.1.md # V2.3.1 中英双语 GitHub Release 文案
├── RELEASE_NOTES_v2.3.0.md # V2.3.0 中英双语 GitHub Release 文案
├── RELEASE_NOTES_v2.2.0.md # V2.2.0 中英双语 GitHub Release 文案
├── RELEASE_NOTES_v2.1.1.md # V2.1.1 中英双语 GitHub Release 文案
├── RELEASE_NOTES_v2.1.0.md # V2.1.0 中英双语 GitHub Release 文案
├── LICENSE                 # Apache License 2.0 官方全文
├── THIRD_PARTY_NOTICES.md  # 第三方组件与许可证审计
├── assets/
│   ├── icon.png            # 用户绘制的像素风图标源图（512×512）
│   └── icon.ico            # 多尺寸 Windows 图标（由 icon.png 生成）
├── scripts/
│   ├── network_doctor.py   # 全网搜索端点/代理自检与自动修复
│   ├── setup_launcher.py   # 极简解压启动器入口（PyInstaller 单文件）
│   ├── make_icon.py        # icon.png → 多尺寸 icon.ico
│   └── fix_network.bat     # Windows 双击自动修复入口
├── docs/
│   ├── User_Guide.md       # 小白用户手册（安装/选模型/下载/对话/FAQ）
│   ├── DLC_GUIDE.md        # 真实引擎 DLC 制作、清单、打包与校验规范
│   ├── Heavy_DLC_Guide.md  # 重型训练 DLC：Python 嵌入版、CUDA、trainer_worker
│   ├── Lab_Architecture.md # 实验室能力分级、真实工具链依赖与扩展路径
│   ├── v1_home.png         # V2.1.0 默认智能推荐
│   ├── v1_search.png       # V2.1.0 搜索过滤（Code）
│   ├── v1_download_progress.png # V2.1.0 卡片内大号下载进度
│   ├── v1_remote_search.png # V2.1.0 全网实时搜索（HF + ModelScope）
│   ├── v1_remote_loading.png # V2.1.0 居中“正在连接全球模型库...”加载态
│   ├── v1_remote_load_more.png # V2.1.0 滚动到底部加载更多的底栏动画
│   ├── v1_remote_loaded.png # V2.1.0 增量加载 25 条后的列表
│   ├── v1_remote_gguf_select.png # V2.1.0 多 GGUF 版本选择框
│   ├── v1_chat_scanning.png # 切到对话页时后台扫描模型 + 中央进度条
│   ├── v1_library_scanning.png # 切到模型库时后台扫描 + 中央进度条
│   ├── v1_load_fit_warning.png # 加载前资源不足警告（继续加载/退出加载）
│   ├── v1_crash_dialog.png # 未捕获异常“中箭”弹窗
│   ├── v1_icon.png         # 像素风图标预览
│   ├── v1_integrated_banner.png # V2.1.0 无独立显卡蓝色横幅
│   ├── v1_remote_risk.png  # V2.1.0 远程模型超限下载拦截
│   ├── v1_smart_match.png  # V2.1.0 全网智能匹配 30 条结果
│   ├── v1_tech_tags_search.png # V2.1.0 搜索框下方技术标签胶囊（多选）
│   ├── v1_tech_tags_result.png # V2.1.0 结果卡片中文技术标签
│   ├── v1_tools_workbench.png # V2.1.0 工具集工作台
│   ├── v1_translation_dropzone.png # V2.1.0 文档翻译拖拽区
│   ├── v1_cloud_settings.png # V2.1.0 云端算力配置
│   ├── v1_cloud_provider_preset.png # V2.1.0 服务商预设自动填充
│   ├── v1_cloud_provider_custom.png # V2.1.0 自定义槽位可编辑
│   ├── v1_cloud_chat.png   # V2.1.0 对话页云端 API 模式
│   ├── v1_lab_entry.png    # V2.1.0 实验室入口（量化器 + 蒸馏）
│   ├── v1_lab_quantizer.png # V2.1.0 量化器扫描/选择界面
│   ├── v1_lab_running.png  # V2.1.0 模拟量化滚动日志
│   ├── v1_distill_config.png # V2.1.0 蒸馏四槽位配置
│   ├── v1_distill_guard.png # V2.1.0 教师/学生参数防呆
│   ├── v1_distill_running.png # V2.1.0 蒸馏终端滚动日志
│   ├── v1_prune_config.png # V2.1.0 剪枝策略与稀疏度滑块
│   ├── v1_prune_warning.png # V2.1.0 超过 80% 稀疏度黄色警告
│   ├── v1_prune_running.png # V2.1.0 剪枝终端滚动日志
│   ├── v1_full_ft_config.png # V2.1.0 全量微调配置与红色显存警告
│   ├── v1_full_ft_running.png # V2.1.0 全量微调 Mock 训练终端
│   ├── v1_embedding_config.png # V2.1.0 向量微调配置与绿色引导
│   ├── v1_embedding_running.png # V2.1.0 向量微调 Cosine Loss 终端
│   ├── v1_instruction_config.png # V2.1.0 指令微调 LoRA 配置与橙色引导
│   ├── v1_instruction_running.png # V2.1.0 指令微调 CrossEntropy 终端
│   ├── v1_runtime_import.png # V2.1.0 真实引擎 DLC 导入按钮
│   ├── v1_runtime_ready.png # V2.1.0 真实引擎就绪状态
│   ├── v1_runtime_unload.png # V2.1.0 卸载引擎按钮
│   ├── v1_runtime_unload_confirm.png # V2.1.0 卸载二次确认
│   ├── v1_lab_model_scan.png # V2.1.0 实验室模型扫描进度
│   ├── v2_dlc_components.png # V2.1.0 DLC 版本与组件清单
│   ├── v2_real_quantize_logs.png # V2.1.0 真实 llama-quantize 日志
│   ├── v2_quantizer_input_dropdown.png # 量化页输入目录与模型下拉菜单
│   ├── v2_settings_force_real.png # V2.1.1 强制真实模式设置开关
│   ├── v2_force_real_banner.png # V2.1.1 强制真实黄色横幅
│   ├── v2_real_quantize_force_logs.png # V2.1.1 低配真实量化日志
│   ├── v2_instruction_force_confirm.png # V2.2.0 真实指令微调低配确认框
│   ├── v2_instruction_real_logs.png # V2.2.0 真实指令微调终端日志
│   ├── v230_distill_force_confirm.png # V2.3.0 蒸馏低配确认框
│   ├── v230_distill_real_logs.png # V2.3.0 真实蒸馏终端日志
│   ├── v230_prune_real_logs.png # V2.3.0 真实剪枝终端日志
│   ├── v230_full_real_logs.png # V2.3.0 真实全量微调终端日志
│   ├── v230_embedding_real_logs.png # V2.3.0 真实向量微调终端日志
│   ├── v230_distill_error.png # V2.3.0 蒸馏缺少重型 DLC 错误提示
│   ├── v230_prune_error.png # V2.3.0 剪枝缺少重型 DLC 错误提示
│   ├── v230_full_error.png # V2.3.0 全量微调缺少重型 DLC 错误提示
│   ├── v230_embedding_error.png # V2.3.0 向量微调缺少重型 DLC 错误提示
│   ├── v1_persona.png      # V2.1.0 角色人设选择区域
│   ├── v1_custom_persona.png # V2.1.0 自定义角色弹窗
│   ├── v1_knowledge_dialog.png # V2.1.0 本地知识库 10 槽位弹窗
│   ├── v1_knowledge_chat.png # V2.1.0 知识库对话注入效果
│   ├── v1_brand_window.png # V2.1.0 新窗口标题
│   ├── v1_brand_shortcut.png # V2.1.0 新桌面快捷方式
│   ├── v1_welcome.png      # 首次启动欢迎提示
│   ├── source_code.docx    # 软著源码：项目全部 .py 前30页+后30页
│   ├── source_code_app.docx # 仅应用源码前30页+后30页（提交更清爽）
│   ├── source_code_full.docx # 软著源码完整版
│   ├── Software_Manual.docx # 软著软件说明书
│   └── LOCAL_INFERENCE.md  # 推理方案评估 / 安装 / Windows 风险
├── .gitignore
├── src/                    # 核心代码
│   ├── __init__.py
│   ├── core/               # 业务逻辑：存储规划 / 硬件检测 / 模型推荐 / 下载 / 模型库 / 推理
│   │   ├── __init__.py
│   │   ├── storage.py      # 存储路径规划（纯逻辑，无 GUI 依赖）
│   │   ├── hardware.py     # 硬件检测（纯逻辑，无 GUI 依赖）
│   │   ├── recommender.py  # 模型推荐（纯逻辑，无 GUI 依赖）
│   │   ├── remote_search.py # 全网搜索 HF/ModelScope + 文件树解析（纯逻辑）
│   │   ├── downloader.py   # 模型下载 + 本地断点/完成状态（纯逻辑）
│   │   ├── library.py      # 本地 GGUF 扫描 / 安全删除（纯逻辑）
│   │   ├── fit_check.py    # 加载前内存/显存可运行性预检（纯逻辑）
│   │   ├── shortcut.py     # 打包版静默创建桌面快捷方式（PowerShell COM）
│   │   ├── setup_launcher.py # 解压启动器：校验目录、启动主程序、建桌面图标
│   │   ├── personas.py     # 角色人设与系统提示词（纯逻辑）
│   │   ├── knowledge.py    # 本地知识库：扫描/切片/关键字检索/RAG Prompt
│   │   ├── translation.py  # 文档翻译：编码识别与 1000 字符分段（纯逻辑）
│   │   ├── cloud_engine.py # 云端 OpenAI 兼容 API：SSE 流式输出/模型列表
│   │   ├── cloud_providers.py # 7 家云厂商预设 + 5 个自定义槽位（纯数据）
│   │   ├── capability.py   # 实验室硬件三档分级与 can_run 门控
│   │   ├── quantizer.py    # 实验室 Mock/Real 量化：扫描/进度/工具链
│   │   ├── fine_tuner.py   # 全量/向量/指令微调的 Mock + Real 子进程调度
│   │   ├── runtime_manager.py # 真实引擎 DLC 导入/校验/重型环境探针
│   │   ├── heavy_runner.py  # 主进程 Popen 重型训练调度/实时日志
│   │   ├── heavy_task.py    # 四任务公共 DLC 解析/流式执行/产物校验
│   │   ├── heavy_worker.py  # 放入 DLC 的五类真实训练脚本
│   │   ├── pruner.py       # 模型剪枝 Mock + 真实 torch prune 调度
│   │   ├── distiller.py    # 教师-学生蒸馏 Mock + 真实蒸馏调度
│   │   ├── engine.py       # 本地推理：加载/卸载/流式生成 + 显存自动分层
│   │   └── config.py       # JSON 设置持久化（纯逻辑，无 GUI 依赖）
│   └── ui/                 # PySide6 界面
│       ├── __init__.py
│       ├── main_window.py  # 主窗口：导航 + 异步扫描 + 推荐 + 下载 + 对话
│       ├── error_dialog.py # 未捕获异常“中箭”弹窗 + 完整 traceback 日志
│       ├── workers.py      # ScanWorker / RemoteSearchWorker / RemoteFileWorker
│       ├── style.qss       # 深色主题样式（打包时 --add-data）
│       └── widgets/
│           ├── __init__.py
│           ├── hardware_panel.py  # 左侧硬件诊断面板
│           ├── model_card.py      # 模型推荐卡片（下载/取消/继续/打开）
│           ├── gguf_dialog.py     # 远程仓库多 GGUF 版本选择框
│           ├── fit_dialog.py      # 加载前资源警告（继续加载/退出加载）
│           ├── library_panel.py   # 本地模型库列表（打开/删除/空状态）
│           ├── chat_panel.py      # 对话页（模型加载/气泡/Markdown/停止）
│           ├── persona_dialog.py  # 自定义角色提示词弹窗（全中文按钮）
│           ├── knowledge_dialog.py # 本地知识库 10 个文件夹槽位
│           ├── tools_panel.py     # 工具集：精简加载区 + 文档翻译拖拽面板
│           ├── lab_panel.py       # 实验室六模块 UI、QThread、Mock/Real 调度
│           └── settings_panel.py  # 设置页（路径/下载源/云端服务商/关于）
└── tests/                  # 测试代码
    ├── __init__.py
    ├── conftest.py               # 把 tmp_path 放到项目内，适配受限环境
    ├── test_smoke.py
    ├── test_storage.py
    ├── test_hardware.py
    ├── test_recommender.py
    ├── test_downloader.py
    ├── test_remote_search.py       # 全网 API / 文件树 / GGUF 分片分组（全 Mock）
    ├── test_ui_remote.py           # 全网模式 / 加载圈 / 卡片 / 版本选择（offscreen）
    ├── test_network_doctor.py      # 端点选择 / 代理端口 / 配置修复（全 Mock）
    ├── test_fit_check.py           # 加载前内存/显存估算（CPU/GPU/未知硬件）
    ├── test_icon.py                # icon.png → 多尺寸 ICO
    ├── test_shortcut.py            # 桌面快捷方式目标/图标/幂等/失败静默
    ├── test_setup_launcher.py      # 解压目录检测/启动/快捷方式
    ├── test_personas.py            # 人设提示词与系统指令格式
    ├── test_knowledge.py           # 知识库读取/切片/检索/RAG Prompt
    ├── test_ui_knowledge.py        # 知识库 10 槽位弹窗
    ├── test_error_dialog.py        # 中箭弹窗文案/按钮/完整 traceback
    ├── test_engine.py            # 推理参数 / GGUF 元数据 / 流式生成
    ├── test_ui_download.py
    ├── test_ui_search.py
    ├── test_library.py
    ├── test_ui_library.py
    ├── test_config.py
    ├── test_ui_settings.py
    ├── test_full_finetuner.py      # 全量微调 Mock/缺 DLC/64 KB 占位 GGUF
    ├── test_ui_full_finetune.py    # 红色警告/硬件探测首行/Mock 日志流
    ├── test_embedding_finetuner.py # 向量微调 Cosine Loss/缺 DLC/64 KB BIN
    ├── test_ui_embedding.py        # 绿色引导/Batch Size/Mock 日志流
    ├── test_instruction_finetuner.py # 指令微调 LoRA/CrossEntropy/64 KB GGUF
    ├── test_ui_instruction.py      # 六按钮首页/LoRA 参数/终端日志流
    ├── test_runtime_manager.py     # DLC 导入/校验/路径持久化
    ├── test_ui_runtime.py          # 导入按钮/失败弹窗/重型就绪横幅
    ├── test_heavy_runner.py        # Popen 实时抓取假 worker 输出
    ├── test_heavy_worker.py        # 五类任务 --help / 缺依赖中文错误
    ├── test_heavy_four_tasks.py    # 四任务真实子进程流式/取消/失败/参数透传
    ├── test_ui_four_real.py        # 四页真实模式 UI 集成与低配确认复用
    ├── test_ui_chat.py           # 对话 UI 状态流转（假引擎）
    ├── test_ui_fit_dialog.py     # 加载前警告弹窗按钮
    └── test_license_policy.py
```

## 存储路径规划（`src/core/storage.py`）

`StorageManager` 只负责「返回数据」，不包含任何弹窗代码，UI 层根据决策标志自行弹窗。

**配置优先**：构造时传入 `ConfigManager`，若 `model_save_path` 非空则直接使用该目录
（`needs_confirmation=False`），不再扫描分区；配置为空才走下面的自动扫盘逻辑。
这样设置页保存路径后无需重启，下载器与模型库都会跟着新目录走。

决策流程：

1. 用 `psutil.disk_partitions()` 枚举本地分区，排除光驱 / 只读介质，逐个取 `disk_usage`。
2. 排除系统盘（默认取 `%SystemDrive%`，即 C:），在剩余分区中筛出 **剩余 > 50 GB**，
   按剩余空间降序取最大的那个。
3. 命中 → 推荐 `D:\FMzoz_Models`，`needs_confirmation=True`（UI 弹确认框）。
4. 未命中 → 回退到 `%LOCALAPPDATA%\fmzoz`（其 `models` 子目录即 `%LOCALAPPDATA%\fmzoz\models`），
   `needs_warning=True`（UI 弹警告）。
5. 用户确认后调用 `ensure_dirs(base_path)`，自动创建 `models` / `logs` / `configs`。

```python
from src.core.storage import StorageManager

decision = StorageManager().recommend()
print(decision.base_path, decision.needs_confirmation, decision.needs_warning)

if decision.needs_confirmation:
    # UI: 弹窗询问用户是否使用 decision.base_path
    ...
    StorageManager().ensure_dirs(decision.base_path)
```

## 硬件检测（`src/core/hardware.py`）

`HardwareScanner().scan()` 返回纯数据 `HardwareInfo`，不含任何 GUI 代码。

GPU 探测顺序（Windows）：

1. `nvidia-smi --query-gpu=name,memory.total,memory.free`
   （`subprocess` 调用并设置 `CREATE_NO_WINDOW`，不弹黑框）
   → 名称 / 显存总量 / 当前可用显存都准确，`has_cuda=True`；
2. 没有 NVIDIA 显卡或 nvidia-smi 不可用时回退：`wmic` → PowerShell CIM → 注册表，
   枚举核显 / AMD 显卡，此时 `has_cuda=False`，`vram_available_gb=0`（拿不到实时可用显存）。

CPU 型号在 Windows 上直接读注册表 `ProcessorNameString`（不依赖 WMI）；
内存用 `psutil.virtual_memory()`。

```python
from src.core.hardware import HardwareScanner

info = HardwareScanner().scan()
print(info.cpu_name, info.ram_total_gb, info.gpu_name,
      info.vram_total_gb, info.vram_available_gb, info.has_cuda)
```

`HardwareInfo` 字段：`cpu_name`、`ram_total_gb`、`ram_available_gb`、`gpu_name`、
`vram_total_gb`、`vram_available_gb`、`has_cuda`，外加 `cpu_physical_cores`、
`cpu_logical_cores`、`has_nvidia_gpu`、`gpu_vendor`、`gpu_source` 等诊断字段。

## 模型推荐（`src/core/recommender.py`）

`ModelRecommender` 只做纯逻辑计算，不依赖 GUI。输入 `HardwareInfo`，输出推荐计划：

- `plan(hardware)` → `RecommendationPlan`（`primary` 首选、`fallback` 流畅退路、`alternatives` 备选、
  `summary` 总述、`warnings` 警告、`tier` 档位）
- `recommend(hardware)` → `list[ModelRecommendation]`（首选、退路、备选依次排列）

选型规则（以 **总显存** 为准，不用可用显存，避免误杀）：

| 条件 | 首选 |
| --- | --- |
| 显存 < 3 GB 或内存 < 8 GB | 1.5B Q4_K_M（红线降级） |
| 3–4 GB | 3B Q4_K_M（全显存） |
| 4–6 GB | 7B Q4_K_M（混合推理，速度适中） |
| 6–8 GB | 7B Q4_K_M（全显存） |
| 8–12 GB | 7B Q5_K_M（全显存） |
| ≥ 12 GB | 14B Q4_K_M（全显存） |

流畅退路固定为 1.5B Q4_K_M（极速但能力较弱），与首选并列展示；备选按场景补充代码、推理、英文模型。
显存需求 = 权重文件 + KV cache/运行时开销（约 `0.4 GB + 0.08 × 参数量`，按 4K 上下文估算），
tok/s 为经验范围，仅作量级参考。

```python
from src.core.hardware import HardwareScanner
from src.core.recommender import ModelRecommender

plan = ModelRecommender().plan(HardwareScanner().scan())
print(plan.summary)
for rec in plan.items:
    print(rec.role_label, rec.model_name, rec.quant, rec.tok_s_text)
```

内置 **30 个**常见开源模型的 GGUF 版本（Qwen2.5 / Qwen2.5-Coder / Llama-3.2 / Llama-3.1 /
Gemma-2 / Phi-3.5 / Mistral / Mistral-Nemo / DeepSeek-R1-Distill / CodeGemma / CodeQwen / Yi）。
每条推荐都带 `model_license`、`requires_agreement` 和 `modelscope_repo_id`（魔搭仓库 ID，
例如 `qwen/Qwen2.5-7B-Instruct-GGUF`）；选魔搭源时 UI 会把该 ID 传给下载器。
30 个魔搭仓库 ID 已逐个通过 `HubApi.get_model_files()` 验证。

### 搜索与刷新（V2.1.0）

推荐页标题下方新增搜索栏：

![搜索结果](docs/v1_search.png)

- 默认空关键字：仍展示“智能推荐”5 条（首选 / 流畅退路 / 备选）；
- 输入 `Qwen`、`Code`、`Llama`、`中文写作`、`推理` 等关键字时，实时过滤完整 30 个目录；
- 多个关键字用空格分隔，必须全部命中（如 `qwen 7b`）；
- 搜索结果按“全显存 → 混合 → CPU → 放不下”排序，越靠前越适合当前硬件；
- 右上角“刷新”按钮重新执行硬件扫描与推荐，扫描期间带转圈动画，按钮禁用；
- 搜索关键字在刷新后保留。

```python
recommender = ModelRecommender()
plan = recommender.plan(hardware)              # 默认 5 条智能推荐
hits = recommender.search("Code", hardware)    # 搜索完整 30 个目录
```

### 全网实时搜索（Hugging Face / ModelScope，V2.1.0）

内置 30 个模型只是“开箱即用”的起步目录；要搜索任何新模型，把搜索框右侧的
下拉框切到 **全网搜索**，输入关键词后按回车：

![全网搜索](docs/v1_remote_search.png)

- **后台线程**：`RemoteSearchWorker(QThread)` 查询 Hugging Face 与 ModelScope，
  搜索期间显示居中的旋转加载圈“正在连接全球模型库...”，搜索框、下拉框与刷新按钮暂时禁用；
- **Hugging Face**：`GET /api/models?search={q}&filter=gguf&sort=downloads&direction=-1`，
  首批取 **20** 个 GGUF 仓库；翻页使用响应 `Link` 头里的 **cursor**，每次再取 5 个。
  默认跟随设置里的镜像（`hf-mirror.com`），官方源可用时也可以在设置里切换；
- **ModelScope**：`GET /openapi/v1/models?search={q}&sort=downloads&page_size=50&page_number=N`，
  查询词自动追加 `GGUF` 并本地筛选，翻页使用 **page_number**；
- **合并展示**：`RemoteFeed` 把两个源合并、按下载量排序；首批只展示 20 条，
  之后每次向两个源各请求下一页 5 条，再展示合并后的下 5 条；
- **无限滚动**：监听列表 `QScrollBar.valueChanged`，触底后 180ms 防抖再发请求；
  底部显示“正在加载更多...”旋转圈，请求未返回前不会重复触发；
- **加载失败重试**：只保留已加载列表，底部显示 **“加载失败，点击重试”**；
  点击后重新请求同一页，不会丢弃或跳过已有结果；
- **只显式搜索**：全网模式输入过程中完全不联网；只有点击搜索框旁的
  **「搜索」** 按钮，或按 **回车**，才开始请求，避免输入第一个键就误触发；
- **名称截断**：模型名超长时单行省略号（`...`），鼠标悬停可看完整名称；
- **失败容错**：一个源失败时仍展示另一个源的结果；两个源都失败、断网、超时、
  返回格式异常时，统一提示 **“网络请求失败，请稍后再试”**，不会崩溃。

首次加载态：

![连接全球模型库](docs/v1_remote_loading.png)

触底加载更多（底栏旋转圈，不打断已有列表）：

![加载更多](docs/v1_remote_load_more.png)

纯数据层可直接复用：

```python
from src.core.remote_search import RemoteSearcher

searcher = RemoteSearcher()                    # 默认官方站，可传 hf_endpoint=镜像
hf = searcher.search_hf("qwen")                 # list[dict]，首批 20 条
ms = searcher.search_modelscope("qwen")
results, errors = searcher.search_all("qwen")  # (合并结果, 单源错误)
searcher.close()
```

需要自己控制分页时，可直接用 `RemoteFeed`：

```python
from src.core.remote_search import RemoteFeed, RemoteSearcher

feed = RemoteFeed(RemoteSearcher(), "qwen", initial_size=20, load_size=5)
first = feed.initial()        # 20 条
more = feed.load_more()       # 下 5 条，内部带 cursor/page 参数
print(feed.has_more, feed.total)
feed.close()
```

### 网络自检 / 自动修复（`scripts/network_doctor.py`）

其他用户遇到“HuggingFace 网络请求失败”时，通常是镜像/官方站不可达、代理端口没启动，
或 `download_source` 配置不匹配。运行：

```powershell
python scripts/network_doctor.py          # 只诊断
python scripts/network_doctor.py --fix    # 自动选择可用端点并写回 settings.json
```

Windows 也可以直接双击 `scripts/fix_network.bat`。

脚本会：

1. 实测 `hf-mirror.com`、`huggingface.co`、`modelscope.cn` 三个端点；
2. 检查 `HTTP(S)_PROXY` / `ALL_PROXY`；如果本地代理端口未监听，明确提示“端口冲突/代理未启动”；
3. 选择可用的 HuggingFace 源，写入 `download_source`；
4. 保留模型保存路径、手动导入目录等其它配置，不破坏用户数据；
5. 两个 HF 端点都不可达时**不修改配置**，只提示先用 ModelScope 结果。

UI 选择 HF 搜索端点时也以 `download_source` 为唯一事实来源：即使用户下载源选
ModelScope，全网搜索的 HF 部分仍走 `hf-mirror.com`，不会误连官方站超时。

### 点击下载时才解析文件树（动态 GGUF）

远程仓库可能同时提供 Q4、Q5、Q8、FP16 等多个 GGUF。用户点击远程卡片的
**下载** 后，软件先读取仓库文件树，再决定下载哪个文件：

1. Hugging Face：`GET /api/models/{repo_id}/tree/main?recursive=true`；
2. ModelScope：`HubApi.get_model_files(repo_id, revision="master")`；
3. 遍历所有 `.gguf`；`-00001-of-00002` 这类分片自动合并成一个版本；
4. 只有一个 GGUF：直接下载；
5. 多个 GGUF：弹出 **“检测到多个 GGUF 文件，请选择要下载的版本”** 选择框：

![多 GGUF 版本选择](docs/v1_remote_gguf_select.png)

选择后，文件名通过 `file_names=` 传给下载器，不再依赖量化名匹配，因此
`custom-model.gguf` 这种不含 `Q4_K_M` 字样的文件也能正确下载；断点续传状态
同样按这些文件名检查。

## 模型下载（`src/core/downloader.py`）

下载层是可扩展的适配器架构：`BaseDownloader` 定义统一接口，
`HFDownloader` 负责 Hugging Face 官方/hf-mirror，`ModelScopeDownloader` 负责魔搭；
`DownloaderFactory` 按设置里的 `download_source` 返回对应实例。纯逻辑、不依赖 GUI。

```python
from src.core.config import ConfigManager
from src.core.downloader import DownloaderFactory

config = ConfigManager()
dl = DownloaderFactory.create(config=config)   # 由配置决定 HF/Mirror/ModelScope
handle = dl.download_async(
    "Qwen/Qwen2.5-7B-Instruct-GGUF", "Q4_K_M",
    modelscope_repo_id="qwen/Qwen2.5-7B-Instruct-GGUF",
    on_progress=lambda p: print(f"{p.percent:.1f}% {p.speed_mb_s} MB/s"),
)
print(handle.result().primary_file)
```

要点：

- **三种下载源**：`hf-mirror`（默认，国内加速）、`hf-official`（官方）、
  `modelscope`（魔搭社区）；配置里同时保留 `use_mirror` 兼容字段。
- **HF 适配器**：默认 `HF_ENDPOINT=https://hf-mirror.com`，支持官方源与自定义 endpoint；
  在导入 huggingface_hub 前设置 `HF_HUB_DISABLE_XET=1`，并把 hub 的 URL 模板域名
  同步为镜像，避免请求回流 huggingface.co。
- **ModelScope 适配器**：用 `modelscope.hub.api.HubApi.get_model_files()` 获取仓库文件与大小，
  按量化精确匹配 GGUF；传输走魔搭公开直链
  `/api/v1/models/{id}/repo?Revision=master&FilePath=...`，因此仍然支持本项目的
  `.part` + Range 断点续传、取消和进度回调。下载开始会记录日志
  “尝试使用 ModelScope 下载 `<model-id>`”。
- **精确挑文件**：本地推荐按 `.gguf` + 量化名（如 `q4_k_m`）匹配；
  全网搜索则通过 `file_names=[...]` 下载文件树里用户选中的精确文件（可分片），
  两种情况都绝不会拉 safetensors 或其它量化。
- **真实断点续传**：自己维护稳定的 `<文件名>.part`，完成后原子改名为 `.gguf`；
  取消、断网、进程被杀都不会丢进度。
- **本地状态检测**：`inspect_local(repo_id, quant_type, file_names=...)` 不联网，
  返回 `LocalModelState`（`LOCAL_COMPLETE` / `LOCAL_PARTIAL` / `LOCAL_NONE`）；
  远程下载按文件树里的相对路径/文件名精确匹配，UI 据此切换“打开文件夹/继续下载”。
- **进度回调**：`DownloadProgress` 含百分比、已下载字节、总字节、MB/s、ETA，节流 100ms/1%。
- **许可确认**：`requires_agreement=True` 且未传 `license_accepted=True` 时抛
  `LicenseAgreementRequired`，UI 弹窗确认后重试。
- **不阻塞 GUI**：`download_async()` 返回 `DownloadHandle`（`wait/result/cancel`）；
  回调运行在下载线程，UI 转成 Qt 信号再更新控件。

### 卡片内大号下载进度（V2.1.0）

下载开始时，当前模型卡片内部会展开一个醒目的深色进度面板：

![卡片内下载进度](docs/v1_download_progress.png)

- 22px 粗进度条 + 大号百分比 + `已下载 / 总大小 · MB/s`；
- 其他卡片的“下载”按钮自动变暗禁用，搜索框和刷新按钮暂时禁用；
- 下载完成后进度条变绿、显示 `✅ 下载完成，正在刷新库…`，随后卡片切换为“打开文件夹”；
- 底部状态栏的细进度条仍保留，作为全局下载状态。

## 软件设置（`src/core/config.py` + `settings_panel.py`）

顶部导航第四项「设置」，包含模型存储路径、下载源、云端配置、实验室强制真实开关、版本与免责声明。



打包版选择「ModelScope（魔搭社区）」后真实下载 1.5B 模型的界面：

![全网搜索](docs/v1_remote_search.png)

- **配置文件**：固定保存在 `%LOCALAPPDATA%\fmzoz\configs\settings.json`
  （不受模型目录影响，避免“配置跟着模型路径跑”的循环依赖），UTF-8 JSON。
- **字段**：`model_save_path`、`use_mirror`、`download_source`、`manual_scan_dirs`、
  `quantizer_input_dir`、`lab_force_real`；
  `download_source` 规范值为 `hf-mirror` / `hf-official` / `modelscope`，
  同时兼容旧值 `mirror` / `official` 及 `hf` / `huggingface` / `ms` 等别名；
  `manual_scan_dirs` 保存用户导入的本地模型目录，与默认下载路径分离；
  `lab_force_real` 默认 `false`，只接受真正的 JSON 布尔值。
- **异常兜底**：JSON 损坏、非对象或字段类型不对时自动备份为
  `settings.json.corrupt-<时间戳>` 并重置默认值；UTF-8 BOM 也能正常读取。
- **路径联动**：保存后主窗口立即重建存储决策（优先使用 `model_save_path`），
  刷新模型库并清空下载器的路径缓存；已下载文件不会自动迁移，UI 会提示。
- **下载源联动**：保存后通过 `DownloaderFactory` 重建对应适配器（HF ↔ ModelScope），
  同步更新 `HF_ENDPOINT`、hub URL 模板和后续下载端点，无需重启。
- **关于**：FMzoz V2.3.0、Apache License 2.0，以及红线免责声明：
  “本工具默认提供本地模型下载、硬件检测与本地推理，也支持用户自行配置
  OpenAI 兼容的云端 API。模型版权归原作者所有，生成内容由模型产生，
  请自行判断其准确性。”

## 本地模型库（`src/core/library.py` + `library_panel.py`）

顶部导航新增「硬件与推荐 / 本地模型库 / 对话体验」，右侧主体在推荐页、模型库页和对话页之间切换；
切到模型库时磁盘扫描在后台线程执行，界面中央显示进度条，不再阻塞主线程；下载完成后进入模型库即可看到新文件。

![本地模型库](docs/v1_library_scanning.png)

模型库扫描中的中央进度层：

![模型库扫描进度](docs/v1_library_scanning.png)

V2.1.0 新增「导入本地模型」：选择任意文件夹后递归扫描其所有 `.gguf`，只把路径记入配置，
**不移动、不复制**用户原文件；导入目录与默认下载目录相互独立。在对话体验中也能直接选择这些模型。



没有模型时显示友好的空状态：



- **扫描**：默认目录来自 `StorageManager.recommend().base_path`；手动导入目录来自配置
  `manual_scan_dirs`。两者都会递归查找 `*.gguf`（跳过 `.cache` 和隐藏目录），并校验
  `GGUF` 魔数；词表文件 `ggml-vocab-*.gguf` 与多模态投影器 `mmproj-*.gguf` 不会进入模型列表。
  `_LibraryScanWorker(QThread)` 在后台执行，扫描期间显示中央遮罩、进度条，刷新/导入按钮禁用；
  关闭窗口时会等待扫描线程结束，避免 QThread 被销毁。
- **磁盘根目录防护**：`D:\` 这样的根目录不能作为导入/扫描目录；旧配置中已保存的根目录
  会在启动时自动从 `manual_scan_dirs` 移除（只改配置，不删除任何模型文件）。
- **统一消费链**：对话体验、工具集与实验室的模型下拉框都调用同一个
  `LocalModelManager.scan_all()` / `QuantizerEngine.scan_models()`，因此自动获得上述过滤。
- **手动导入 API**：
  - `manual_scan_dir(path)`：只扫描指定目录，返回模型列表；根目录会抛 `LibraryError`；
  - `add_manual_dir(path)`：加入导入列表并持久化到 `settings.json`；根目录会被拒绝；
  - `scan_all()`：默认目录 + 所有导入目录，按绝对路径去重。
- **名称解析**：优先用模型所在目录名（如 `Qwen2.5-7B-Instruct-Q4_K_M`），
  去掉量化后缀和 `-GGUF`；根目录文件回退到文件名；分片后缀 `-00001-of-00002` 会被去掉。
- **删除安全**：`delete_model(path)` 先 `resolve(strict=True)`，要求目标仍在默认目录
  或任一已导入目录内、是普通文件且后缀为 `.gguf`；目录穿越 / 符号链接逃逸 / 非 GGUF 一律拒绝。
  UI 还会再弹一次「删除后无法恢复」确认框，默认按钮是“否”。
- **空状态**：没有模型时显示「暂未发现本地模型，快去左侧找找适合你的模型吧~」。
- **打开文件夹**：每条卡片右侧调用 `os.startfile` 打开模型所在目录；删除后列表自动刷新。

```python
from src.core.config import ConfigManager
from src.core.library import LocalModelManager

manager = LocalModelManager(config=ConfigManager())
models = manager.manual_scan_dir(r"E:\MyModels")  # 只扫描，不移动
manager.add_manual_dir(r"E:\MyModels")            # 写入 manual_scan_dirs
for model in manager.scan_all():                  # 默认目录 + 导入目录
    print(model.name, model.size_text, model.path)
```

## 本地对话（`src/core/engine.py` + `chat_panel.py`）

顶部导航新增「对话体验」：从本地模型库选择 `.gguf`，加载后即可在软件内对话。
所有推理都在本机完成，不会上传对话内容。

![本地对话](docs/v1_persona.png)

加载中的转圈与状态文字（`正在将模型加载到显卡/内存...`）：

![模型加载状态](docs/v1_chat_scanning.png)

### 角色人设（`src/core/personas.py`）

“对话体验”的模型加载区新增“人设”下拉框：默认、医生、消防员、律师、自定义角色。
切换后顶部标题变为 `👨‍⚕️ 医生咨询中...`、`🧑‍🚒 消防员咨询中...` 或
`⚖️ 法律顾问咨询中...`；自定义提示词保存在 `settings.json` 的
`persona_key` / `custom_persona_prompt` 字段。

生成时，非默认人设会以如下格式注入到 system message 最前面（无 chat template 的
base 模型则直接拼到 prompt 最前面）：

```text
[系统指令]
你是一个全科医生。请用专业但通俗的语言回答健康问题。说话简短，直接给建议。
[/系统指令]
```

![角色人设选择](docs/v1_persona.png)

![自定义角色弹窗](docs/v1_custom_persona.png)

### 本地知识库（`src/core/knowledge.py`）

对话页的 `📁 本地知识库` 按钮打开 10 个槽位弹窗；最多保存 10 个文件夹到
`settings.json.knowledge_dirs`。选择后后台线程扫描 `.txt` / `.md` / `.pdf`，
按 500 字符切片，不阻塞界面。

```python
kb = LocalKnowledgeBase([r"D:\资料"])
result = kb.load()
context = kb.search("消防逃生要点")
prompt = build_rag_prompt("发生火灾怎么办？", context)
```

检索使用包含匹配 + 中文二元组 + 英文词频；命中时只把最相关的 4 个片段注入当前
用户消息，未命中则完全按普通对话处理。没有向量库、embedding 或额外模型。

![本地知识库弹窗](docs/v1_knowledge_dialog.png)

![知识库对话注入](docs/v1_knowledge_chat.png)

### 为什么用 llama-cpp-python（预编译 wheel）

- 直接读 GGUF，不需要 PyTorch / transformers，安装体积小；
- `vendor/` 自带官方 **Windows 预编译 CPU wheel**（约 9.3 MB），不需要 CMake / Visual Studio；
- MIT 许可，符合项目红线；需要 GPU 时可换官方 CUDA / Vulkan wheel，上层代码不变；
- PyPI 只有 sdist，直接 `pip install llama-cpp-python` 会尝试源码编译，因此项目用
  `--find-links vendor` 优先安装本地 wheel。

完整的方案对比、安装命令与 Windows 报错处理见
[`docs/LOCAL_INFERENCE.md`](docs/LOCAL_INFERENCE.md)。

### 自动性能参数

`LocalEngine` 接收 `HardwareInfo`，读取 GGUF 元数据里的 `block_count` / `context_length`，
自动计算，用户不需要懂任何 llama.cpp 参数：

| 参数 | 规则 |
| --- | --- |
| `n_gpu_layers` | 显存足够（模型 ≤ 显存 × 70%）时 `-1`（全部层）；否则按 `block_count × 显存 × 70% ÷ 模型大小` 分层 |
| `n_ctx` | 默认 4096；内存紧张时自动降到 2048；不超过模型声明上限 |
| `n_threads` | 物理核心数（上限 32） |
| `n_batch` | 512 |

- 4 GB 显存 + 4.4 GB 的 7B Q4：约 **20 层**放显卡；
- 16 GB 显存：`-1`，全部层放显卡；
- 当前安装的是 CPU-only wheel 时，`llama_supports_gpu_offload()` 为 False，
  软件会把层数归零并显示“CPU 模式”，不会谎报 GPU 加速。

### 加载前资源预检

`src/core/fit_check.py` 在真正把权重复制进内存/显存前先做一次保守估算：

- 权重按 GGUF 文件大小计算；KV cache + 运行时开销沿用推荐模块的
  `0.4 GB + 0.08 × 参数量`，CPU 再预留 0.5 GB；
- 有 GPU offload 时按 `n_gpu_layers / block_count` 拆分权重和 KV cache，
  显存再预留 0.25 GB 计算缓冲；
- 同时比较**当前可用**内存/显存，而不是只看总量；
- 资源充足直接加载；**接近极限**或**明显不足**时弹窗，提供
  **继续加载 / 退出加载** 两个按钮；
- 判定只影响提示，不会偷偷改用户的选择；预检本身失败则放行并写状态栏。

![加载前资源警告](docs/v1_load_fit_warning.png)

实测同一台 16 GB / RTX 3050 Ti 笔记本（CPU-only wheel，可用内存约 8.6 GB）：

| 模型 | 文件 | 预估内存 | 判定 |
| --- | --- | --- | --- |
| `deepseek-7b-f16.gguf` | 14.19 GB | 15.25 GB | 可能无法运行，弹窗 |
| `deepseek-7b-q4.gguf` | 4.36 GB | 5.42 GB | 可以运行，直接加载 |

### 简短回答模式

对话的系统提示要求“先给结论、通常 3 句话以内、列举最多 5 点”，
只有用户明确要求详细展开时才写长文；`max_tokens` 同时从 512 收紧到 256，
避免小模型一开口就写一大段。

### 异步与交互

- 加载：`_ChatLoadWorker(QThread)`，界面显示自绘转圈 +「正在将模型加载到显卡/内存...」；
- 扫描模型：`_ModelScanWorker(QThread)`，切到对话页时不再在主线程 `os.walk`；
  扫描/加载期间对话页中央显示半透明遮罩、转圈和不确定进度条，页面仍可切走；
- 模型列表带缓存：首次进入扫描一次，内容未变化时再次切回直接复用；下载完成、
  模型库导入/删除或设置路径变化会让缓存失效；
- 推理：`_ChatGenerateWorker(QThread)`，每个 token 通过 `chunk` 信号回主线程；
- 气泡：用户靠右、AI 靠左；AI 完成后用 `QTextBrowser.setMarkdown()` 渲染 Markdown，
  流式过程中先显示纯文本，避免每 token 重排；
- 输入：Enter 发送、Shift+Enter 换行；生成中可点「停止」，当前 token 返回后结束；
- 关闭：加载/生成线程最多等待 4 秒，未结束则阻止关闭并提示，防止 QThread 被销毁。

### 已知边界

- 只支持 `.gguf`；不是 GGUF 的文件/未下载完的 `.part` 会报错。
- 模型上下文与显存强相关；超长对话会提示清空，UI 只保留最近 12 条 / 12k 字符。
- 预编译 CPU wheel 使用 AVX2，极老的 CPU 可能无法运行；CUDA wheel 需匹配驱动。
- 详细 Windows 风险（VC++ 运行库、DLL 被隔离、显存不足、中文路径等）见
  [`docs/LOCAL_INFERENCE.md`](docs/LOCAL_INFERENCE.md#5-windows-常见报错)。

```python
from src.core.engine import LocalEngine
from src.core.hardware import HardwareScanner

engine = LocalEngine(hardware=HardwareScanner().scan())
info = engine.load(r"D:\models\qwen2.5-7b-instruct-q4_k_m.gguf")
print(info.plan.describe())          # GPU · 20/32 层 · 上下文 4096 · 6 线程

for piece in engine.generate("你好", stream=True,
                             messages=[{"role": "user", "content": "你好"}]):
    print(piece, end="", flush=True)
engine.unload()
```

## 界面（真实数据 + 异步扫描）

![界面预览](docs/v1_brand_window.png)

检测到未完成下载时的卡片状态（按钮变“继续下载”，并提示已下载字节）：

![断点续传状态](docs/v1_download_progress.png)

- 启动即显示加载态（左侧“正在扫描硬件…”，右侧提示），窗口不会因扫描卡死。
- 顶部导航：「硬件与推荐」保持原有推荐/下载流程；「本地模型库」切换到磁盘模型列表，
  切换时自动重新扫描；「对话体验」加载本地 GGUF 并流式对话；「设置」进入路径/下载源/关于页。
- `ScanWorker(QThread)` 后台执行 `HardwareScanner().scan()`、`StorageManager().recommend()`、
  `ModelRecommender().plan(hardware)`，通过 `hardware_ready` / `storage_ready` / `plan_ready`
  信号回主线程更新界面。
- 左侧 `HardwarePanel`：真实 CPU / 内存 / 显卡 / 显存，以及模型目录与状态（待确认 / 回退）。
- 右侧：按 `plan.items` 动态生成 `ModelCard`（首选蓝色高亮、退路绿色描边、备选灰色），
  每次刷新先清空旧卡片，不会重复叠加。
- 状态栏：扫描状态 + 存储路径；`needs_warning` 时顶部出现黄色告警横幅；
  `needs_confirmation` 时不在启动阶段弹窗，只在用户点“下载”时弹路径确认框（可自定义目录）。
- 下载流程：存储确认 → 模型许可确认（`requires_agreement`）→ 后台 `download_async()`；
  进度条实时显示百分比与 MB/s，按钮切换为“取消”，完成后变“打开文件夹”；失败显示红色错误横幅。
- **断点续传提示**：启动渲染卡片时就会检查本地目录。若发现未完成文件，卡片显示
  「⏸ 检测到未下载完成的文件（已下载 X MB）」，按钮变“继续下载”；点击后再弹窗确认
  「检测到未下载完成的文件，将为您继续断点续传」，确认才继续。取消 / 网络失败后也会自动刷新成续传态
  （下载器会保留 `.part`，下次带 Range 从断点继续）。
- **已完成直达**：目录里已有完整 `.gguf` 时，按钮直接显示“打开文件夹”，点击用
  `explorer /select` 打开所在目录并选中模型文件；即使误点“下载”也不会重新下载。
- 容错：扫描异常降级为“未知设备 + CPU 兜底方案”，`ScanWorker.failed` 只提示不崩溃。

## 打包发布（PyInstaller）

```powershell
# 首次会按 requirements-build.txt 安装 PyInstaller；之后直接打包
.\.venv\Scripts\python.exe build.py
# 或双击 build.bat（带 UTF-8 输出，失败会暂停）
```

产物是整个 `dist\FMzoz\` 目录，可压缩后拷贝到其它 Windows 10/11 64 位电脑，
终端用户无需安装 Python：

![打包版运行界面](docs/v1_brand_window.png)

```text
dist/FMzoz/
├── FMzoz.exe                  # 启动器（约 19 MB，含 llama.cpp 调用）
├── LICENSE                    # Apache-2.0
├── THIRD_PARTY_NOTICES.md     # 合规声明
├── README.md
└── _internal/                 # Python 运行时、PySide6、llama_cpp DLL、numpy、style.qss、icon.ico
```

打包参数与取舍：

- `--onedir`（不是 `--onefile`）：启动快，不需要每次解压到临时目录，也更不容易被杀软误报；
- `--windowed`：无黑色控制台窗口；
- `--icon assets/icon.ico`：`build.py` 在图标缺失时用 Qt 现场生成多尺寸 ICO，无需 Pillow；
- `--add-data src/ui/style.qss;src/ui` 与 `--add-data assets/icon.ico;assets`：保证深色主题和图标不丢；
- `--exclude-module PySide6.QtDesigner`（GPLv3）、`QtNetwork`、`QtSql`、`QtSvg`、`QtQml`、
  `QtWebEngine*`、`QtCharts`、`QtMultimedia` 等未使用模块；同时排除 `hf_xet`（镜像不代理 Xet）
  与 `llama_cpp.server`（不带 FastAPI 服务端）；
- `--collect-all llama_cpp`：把 `llama_cpp/lib/*.dll`、ggml 后端和 chat template 一起收进
  `_internal`，否则打包后会出现 `DLL load failed`；
- 打包结束自动把 `LICENSE` / `THIRD_PARTY_NOTICES.md` / `README.md` / `docs/` 复制进产物，
  并检查产物内没有 `QtDesigner.pyd` / `QtNetwork.pyd`；随后删除未使用的
  `opengl32sw.dll`、`Qt6Network.dll` 与 llama_cpp 的 `.lib` 静态库，再统计体积。

本机实测：目录约 **154.61 MiB / 403 个文件**（`FMzoz.exe` 20.25 MiB，
`【点击这里启动】FMzoz_Setup.exe` 约 8.08 MiB）。
与引入本地推理前的 **101.10 MiB** 相比增加约 **53.5 MiB**，主要来自：

| 新增内容 | 约占 |
| --- | --- |
| `llama_cpp` 包 + `llama.dll` / `ggml*.dll` | 8.0 MiB |
| numpy + numpy.libs（OpenBLAS） | 26.3 MiB |
| 文档/截图（User Guide、各版本界面截图） | 8.3 MiB |
| 其它 | 约 10.9 MiB |

冷启动 1 秒内出界面，无控制台黑框；硬件检测、下载目录识别与打包版本地推理均已验证。

### 绿色版 zip

```text
dist/FMzoz_v2.3.2_win64_green.zip     # 约 78.44 MiB
dist/FMzoz_v2.3.2_win64_green.zip.sha256
```

- 校验文件与 zip 放在同一目录，可用
  `Get-FileHash .\FMzoz_v2.3.2_win64_green.zip -Algorithm SHA256` 对照；
- zip 根目录直接是运行文件，`_internal` 内是纯运行环境，**不含 `vendor/` 和任何
  `.whl` / `.tar.gz` 安装包**（`build.py` 会自动检查，发现泄漏即失败）；
- 根目录双击 `【点击这里启动】FMzoz_Setup.exe`；它会自动在桌面创建
  `FMzoz - 本地AI模型部署工具.lnk` 快捷方式并启动主程序，之后从桌面启动即可；
- 如果启动器被拦截，也可以直接双击根目录的 `FMzoz.exe`；主程序首次启动同样会尝试创建快捷方式；
- 根目录附带 `【必看】第一次运行说明.txt`，写清解压、拦截、VC++ 运行库与模型配置；
- 同时附带 `README.md` 与 `docs/User_Guide.md`；
- 解压后运行，不要直接在压缩包里双击。
当前窗口默认 1180×760，屏幕较小时会自动收缩到可用区域内。

### 极简解压启动器（`【点击这里启动】FMzoz_Setup.exe`）

- 入口：`scripts/setup_launcher.py`；逻辑：`src/core/setup_launcher.py`；
- 双击后先检查同目录是否有 `FMzoz.exe` 和 `_internal/`，确认是完整解压目录；
- 先启动 `FMzoz.exe`，再静默调用 `create_desktop_shortcut()` 创建桌面图标；
- 目录不完整时只弹原生错误框，不会启动半套程序；
- `FMZOZ_DESKTOP_DIR` 可重定向桌面目录，便于自动化验收；
- `build.py` 用 PyInstaller `--onefile --windowed` 单独打包，并复制为根目录中文文件名。

## V2.1.0 商业级包装（图标 / 异常 / 快捷方式）

### 像素风应用图标

![像素风图标](docs/v1_icon.png)

- 源图：`assets/icon.png`（512×512 像素风）；
- 转换：`.venv\Scripts\python.exe scripts\make_icon.py`，生成
  `16/20/24/32/40/48/64/128/256` 共 9 个尺寸的 `assets/icon.ico`；
- `build.py` 检测到 `icon.png` 比 `icon.ico` 新时会自动重建，也可显式
  `--icon-from-png`；
- `main.py` 启动时设置 `QApplication.setWindowIcon()`，并调用
  `SetCurrentProcessExplicitAppUserModelID("FMzoz.LocalAIModelDeployTool.1.2")`，让任务栏、
  窗口左上角与 exe 文件使用同一套图标。

### “中箭”异常捕获器

`sys.excepthook` 被替换为自定义处理器：未捕获异常会把**完整 traceback**追加到
`%LOCALAPPDATA%\fmzoz\logs\fmzoz.log`，然后弹出：

![中箭异常弹窗](docs/v1_crash_dialog.png)

- 标题：**发生了一点小意外**
- 文案：**软件的右腿膝盖上突然中了一箭，请点击下方按钮查看发生了什么并提交给开发者。**
- **《按钮》**：用系统默认程序打开 `fmzoz.log`，方便复制给开发者；
- **《退出》**：调用 `QApplication.exit(1)` 优雅退出；
- 日志目录不可写时自动退到系统临时目录，仍保留完整 traceback。

调试入口：`FMzoz.exe --crash-test` 会故意抛出一个未捕获异常，用于验收弹窗链路。

### 首次启动静默创建桌面快捷方式

打包环境（`sys.frozen == True`）启动最早阶段，在后台线程调用 PowerShell
`WScript.Shell` 检查并创建：

```text
桌面\FMzoz - 本地AI模型部署工具.lnk
```

- 目标：当前 `FMzoz.exe`；
- 工作目录：exe 所在目录；
- 图标：exe 内嵌图标（`IconLocation = "<exe>,0"`）；
- 已存在则跳过，幂等；
- 权限不足 / 桌面不可写 / PowerShell 失败时直接 `pass`，绝不弹窗、不阻塞启动；
- 自动化验收可用 `FMZOZ_DESKTOP_DIR` 把桌面重定向到临时目录。

## V2.3.2 正式版

V2.3.2 增加“实验室紧急卡死制动”，防止真实量化/训练子进程长时间无输出时
把界面或电脑拖死：

- **设置项**：`AppConfig.lab_emergency_brake = True`（默认开启），持久化到
  `settings.json`；设置页“实验室设置”内新增
  **“实验室紧急卡死制动（推荐开启）”** 复选框与完整说明；
- **保存即时生效**：设置保存后由主窗口立即同步到 `LabPanel` 和量化器，
  后续真实任务使用新的开关，无需重启；
- **统一监测**：
  - 训练/微调通过 `HeavyTrainingRunner` / `heavy_task.py` 执行时，由
    `src/core/stall_watchdog.py` 后台线程监测；
  - 量化通过 `QuantizerEngine` 执行时使用同一套监测；
  - 只记录“最后一次 stdout/stderr 输出的时间”；持续打印日志的长任务
    不会被误杀，只看 120 秒静默；
- **触发处理**：
  1. 终端打印
     `检测到任务超过 120 秒无输出，正在尝试安全中断…`；
  2. 先 `terminate()`，等待数秒，仍存活则 `kill()` / 结束进程树；
  3. 清理监测线程、输出读取线程和进程句柄；
  4. UI 显示
     `任务因疑似卡死已被紧急制动中断：检测到任务超过 120 秒无输出`，
     按钮恢复、worker 清空，不残留僵尸线程；
- **关闭制动**：不创建监测线程，终端只提示
  `紧急制动已关闭，任务将等待至自行结束或手动中止`；
- **低配确认联动**：保留“强行继续 / 取消”确认框；开启制动时额外显示
  “已开启紧急制动，若任务卡死将自动中断；可在设置中关闭。”；
- **手工中止**：原有“中止任务”按钮继续有效，并可随时直接终止子进程；
- **测试**：新增 Mock 子进程持续输出不误杀、静默超时中断、关闭制动、
  四类训练 Job / 指令 Job 的紧急制动错误、量化器真实模式、设置持久化与
  即时生效、UI 状态恢复、低配确认框提示等测试；全套 **571 个测试通过**。

![设置页紧急卡死制动开关](docs/v232_settings_emergency_brake.png)

![紧急制动终端提示](docs/v232_emergency_brake_logs.png)

## V2.3.1 正式版

V2.3.1 将原来的“重型训练 DLC + 量化 DLC”合并为一个 **All-in-One 全能 DLC**，
解决主程序一次只能挂载一个 DLC 的问题：

- **全能目录**：`FMzoz_DLC_AllInOne_V2.3.1`，以 V2.3.0 重型训练 DLC 为基底，
  合并 `llama-quantize.exe`、全部 `ggml*.dll` / `llama*.dll` / `libomp.dll` /
  `mtmd.dll`，并补齐 `python_env/`、`heavy_worker.py`、`heavy_task.py`；
- **manifest 识别**：`type: "all_in_one"` + `capabilities:
  ["quantize", "train", ...]`；RuntimeManager 也能通过
  `capabilities` 同时含 `quantize` 和 `train` 识别；
- **完整性校验**：全能 DLC 缺 `llama-quantize.exe`、`python_env/python.exe`、
  `heavy_worker.py` 或 `heavy_task.py` 任一组件时，导入直接报
  “全能 DLC 缺少核心组件：…”，不回退 Mock；
- **UI**：导入后显示“类型：全能 DLC（All-in-One：训练 + 量化）”、
  `组件：llama-quantize.exe、llama.cpp、python_env、heavy_worker.py、heavy_task.py ...`，
  横幅显示“全能 DLC 就绪”，徽章显示 `ALL-IN-ONE · TIER ...`；
- **量化路径**：量化器从已导入全能 DLC 自动解析根目录的
  `llama-quantize.exe`，沿用根目录 / `bin/` / `llama.cpp/` 等既有搜索路径；
- **训练路径**：五个训练/微调任务继续通过 `python_env\python.exe heavy_worker.py`
  执行；
- **打包**：生成 `FMzoz_DLC_AllInOne_win64.zip`，解压后导入
  `FMzoz_DLC_AllInOne_V2.3.1` 目录；全能 DLC 体积较大，不随主程序分发；
- **旧包关系**：原 `FMzoz_DLC_Heavy_green` 与 `FMzoz_DLC_Quantize` 可由全能
  DLC 取代；旧的 `FMzoz_DLC_Heavy_green.zip` 不再作为 V2.3.1 交付物；
- **验证**：用全能 DLC 实际导入后，确认：
  - `llama_quantize` 解析到全能根目录的 `llama-quantize.exe`；
  - 用该 exe 真实执行 Q4_K_M 量化，输出 986,046,048 字节 GGUF；
  - 用 `python_env\python.exe heavy_worker.py` 真实执行指令/LoRA 训练，
    产出 `adapter_config.json`、`adapter_model.safetensors`；
  - 新增 RuntimeManager/UI/指令微调集成测试与缺组件测试。
- 压缩包 `FMzoz_DLC_AllInOne_win64.zip`：**2,811,178,375 字节
  （2,680.95 MiB / 2.62 GiB）**，SHA256
  `3ED0638125F740EEB642A47009850F401841E8911F46D0E334E4618CDF6E154A`；
- 解压目录 `FMzoz_DLC_AllInOne_V2.3.1` 共 **41,573 个文件**，
  **5.23 GiB（5,619,396,288 字节）**；它不随主程序绿色包分发。
- 主程序版本号：**2.3.1**。

## V2.3.0 正式版

V2.3.0 把蒸馏、剪枝、全量微调和向量微调从 Mock/接口骨架推进到真实执行链路：

- **统一真实任务分支**：`src/core/heavy_worker.py` 支持
  `--task distill|prune|full_finetune|embedding` 以及原有
  `instruction|lora`；五个任务共用 DLC 的 `python_env\python.exe` 和
  `subprocess.Popen` 流式输出，训练产物统一校验；
- **真实蒸馏**：加载教师/学生 HuggingFace 模型，教师前向使用
  `torch.no_grad()` 生成软标签，学生使用 KL 散度 + 交叉熵训练；支持
  `standard_kd`、`feature_alignment`（隐藏层投影 + MSE）与
  `attention_transfer`（eager 注意力图 + MSE）；校验教师参数量大于学生、
  词表一致，并保存 distill 后的学生模型与 tokenizer；
- **真实剪枝**：使用 `torch.nn.utils.prune` 对全部 `torch.nn.Linear` 线性层
  做 L1/magnitude/random 剪枝，调用 `prune.remove` 固化掩码，输出剪除参数数
  与实际稀疏度并保存模型；未安装可选 `neural-compressor` 时明确提示当前
  使用 PyTorch 剪枝后端，而不是报假成功；
- **真实全量微调**：全部参数 `requires_grad=True`，由
  `transformers.Trainer` 训练；CUDA 可用时按 `--precision auto|fp16|bf16`
  选择精度；OOM 时给出中文建议（降低 batch、改用 LoRA/QLoRA 或更小模型）；
- **真实向量微调**：`sentence-transformers` 从 `.jsonl`/`.json`/`.txt`
  构建正样本对/三元组，支持 `MultipleNegativesRankingLoss` 与
  `CosineSimilarityLoss`，保存包含 `modules.json`、配置和权重的可加载目录；
- **Job 层真实路由**：`DistillationJob` / `PruningJob` /
  `FullFineTuningJob` / `EmbeddingFineTuningJob` 在 `mode=real` 或
  `force_real=True` 时调用 `heavy_worker.py`；缺 DLC、python_env、
  heavy_worker.py、依赖或产物时输出中文错误，绝不回退 Mock；
- **UI 参数补齐**：
  - 蒸馏：教师模型、学生模型、数据集、输出目录、策略（标准 KD / 特征对齐 /
    注意力迁移），新增教师/学生目录选择按钮；
  - 剪枝：模型目录、剪枝方法、稀疏度滑块、输出目录，新增真实模型目录选择；
  - 全量微调：模型目录、数据集、输出目录、学习率、轮数、精度与目录选择；
  - 向量微调：基础 Embedding 模型、语料库、输出目录、Batch Size（4/8/16/32）、
    轮数与目录选择；
- **低配确认复用**：真实模式在硬件未达标时统一弹出“检测到当前硬件配置可能
  不足以运行真实任务……是否强行继续？”按钮为“强行继续 / 取消”，默认取消；
  四个新页面复用同一确认入口与文案；
- **依赖检查**：`heavy_worker.py` 对 torch、transformers、peft、datasets、
  accelerate、sentence-transformers 的缺失均给出中文错误；嵌入任务缺少
  sentence-transformers 时精确输出“请安装 sentence-transformers”；
- **真实链路验证**：使用 DLC Python 3.12 + torch 2.5.1+cu121 +
  transformers 4.57.6 + peft 0.22.0 + datasets 4.0.0 +
  sentence-transformers 5.7.0；以极小型本地模型完成蒸馏、剪枝、全量微调、
  向量微调四条真实运行（teacher 78,912 / student 11,680 参数；剪枝线性层
  10,368 参数、目标稀疏度 50%）；
- **测试**：新增四个任务的真实子进程参数透传、流式日志、取消、失败、缺少
  DLC/python_env/worker 组合测试，以及四页真实 UI 集成测试；全套
  **546 个测试通过**。

![低配确认复用](docs/v230_distill_force_confirm.png)

![真实蒸馏终端](docs/v230_distill_real_logs.png)

![真实剪枝终端](docs/v230_prune_real_logs.png)

![真实全量微调终端](docs/v230_full_real_logs.png)

![真实向量微调终端](docs/v230_embedding_real_logs.png)

缺少重型训练 DLC 时，四个页面均明确弹窗报错，不回退 Mock：

![蒸馏缺少重型 DLC](docs/v230_distill_error.png)

![剪枝缺少重型 DLC](docs/v230_prune_error.png)

![全量微调缺少重型 DLC](docs/v230_full_error.png)

![向量微调缺少重型 DLC](docs/v230_embedding_error.png)

## V2.2.0 正式版

V2.2.0 将“指令微调（LoRA）”从 Mock 骨架推进到真实执行链路：

- **真实训练脚本**：`src/core/heavy_worker.py` 支持 `--task instruction`，
  使用 `transformers.AutoModelForCausalLM`、`peft.LoraConfig` /
  `get_peft_model`、`datasets` 与 `Trainer` 执行真实 LoRA 训练；
- **模型加载**：CUDA 使用 fp16 + `device_map="auto"`，无 GPU 自动改用
  CPU/fp32；提供可选的 `--load_in_4bit`（需要 CUDA 与 bitsandbytes）；
- **数据集**：目录内 `.jsonl` / `.json` / `.txt` 递归读取，容错支持
  `instruction/input/output`、`prompt/completion`、`context/response`、
  `messages` 等常见字段，非法行跳过并给出警告；
- **LoRA 自动适配**：优先选择 `q_proj/k_proj/v_proj/o_proj/gate_proj/
  up_proj/down_proj`，找不到时使用模型内现有线性层，仍找不到则交给 PEFT
  自动选择；`lora_alpha=2*lora_rank`；
- **真实日志**：`Trainer` 每步输出
  `[heavy][train] step=N/M epoch=... loss=... lr=...`，主程序逐行送入
  实验室终端；`step=N/M` 会映射到进度条；
- **adapter 保存与校验**：训练结束调用 `save_pretrained()` 保存 LoRA，
  `InstructionFineTuningJob` 校验 `adapter_config.json` 与
  `adapter_model.safetensors`（或 `.bin`）存在且非空；
- **子进程调度**：`InstructionFineTuningJob` 调用
  `python_env\python.exe heavy_worker.py`，通过 `subprocess.Popen` 合并
  stdout/stderr 流式读取；即使训练进程暂时无输出，中止也能及时终止进程树；
- **UI 联动**：低配 + 强制真实模式仍弹出“强行继续 / 取消”确认框；真实模式
  终端第一行显示“正在启动真实指令微调（LoRA）…”，并实时显示 loss；新增
  “选择目录…”以选择 HuggingFace 模型目录和可选的“4-bit QLoRA”开关；
- **明确错误**：缺少重型训练 DLC、`python_env\python.exe`、
  `heavy_worker.py`、adapter 文件或依赖不兼容时均输出中文错误，不静默回退
  Mock；非强制模式下硬件不足或重型 DLC 未就绪时仍保持原有 Mock 行为；
- **实测环境**：Windows + RTX 3050 Ti 4GB，Qwen2-1.5B，LoRA rank 8，
  4-bit QLoRA，22 条指令样本，1 epoch，真实训练约 14 秒，生成
  `adapter_model.safetensors` 约 35.3 MiB；
- **重型 DLC 依赖修复**：`torch 2.5.1+cu121`、`transformers 4.57.6`、
  `peft 0.22.0`、`datasets 4.0.0`、`accelerate 1.10.1`、
  `bitsandbytes 0.50.0`、`huggingface-hub 0.36.2`、`tokenizers 0.22.2`；
  `pip check` 无冲突。transformers 5.x 需要 torch>=2.6，不能与 2.5.1 混用。

![低配真实指令微调确认框](docs/v2_instruction_force_confirm.png)

![真实指令微调终端日志](docs/v2_instruction_real_logs.png)

> V2.2.0 时已接通真实后端的训练模块只有指令/LoRA；V2.3.0 已补齐
> 蒸馏、剪枝、全量微调与向量微调的 `heavy_worker.py` 真实分支和 Job 链路，
> 详见上方 V2.3.0 章节。

## V2.1.1 正式版

V2.1.1 增加“关闭实验室模拟（强制真实模式）”，解决低配机器即使导入了真实
量化 DLC 也只能走 Mock 的问题：

- **设置开关**：设置页新增“实验室设置”，复选框“关闭实验室模拟（强制真实模式）”，
  默认不勾选；说明文字提示低配强制执行的失败风险；
- **配置项**：`AppConfig.lab_force_real` 持久化到 `settings.json`，保存后立即
  同步到实验室面板，无需重启；
- **能力门控**：`CapabilityManager(force_real=True)` 跳过 TIER_LOW 等硬件门控，
  但仍保留 `hardware_can_run()` 供低配确认判断；
- **黄色横幅**：
  “⚠️ 已开启强制真实模式：实验室将尝试真实执行，低配电脑可能失败，请谨慎使用。”；
- **低配确认**：硬件不足但 DLC 组件齐全时弹出“检测到当前硬件配置可能不足以
  运行真实任务（如显存 4GB）……”确认框，按钮为“强行继续 / 取消”，默认取消；
- **组件检查**：量化缺少 `llama-quantize.exe`、重型训练缺少
  `python_env / trainer_worker.py` 时明确弹窗报错，不默默回退 Mock；
- **真实量化**：命令 `llama-quantize.exe input.gguf output.gguf Q4_K_M`，
  `subprocess.Popen` 实时回显 stdout/stderr、支持中止、校验输出文件；
- **真实后端范围**：量化与指令/LoRA 重型 DLC 已接通；蒸馏/剪枝/全量/向量
  微调缺乏真实适配器时，会在强制模式下明确报错，不生成 Mock 产物。

![设置页强制真实开关](docs/v2_settings_force_real.png)

![强制真实模式横幅](docs/v2_force_real_banner.png)

![低配强制真实量化日志](docs/v2_real_quantize_force_logs.png)

## V2.1.0 正式版

本版本在上一正式版基础上完善真实量化与 DLC 状态展示：

- **真实 llama-quantize**：`llama-quantize.exe input.gguf output.gguf Q4_K_M`，
  Popen 实时日志、可中止、输出大小与 GGUF 文件头校验；
- **DLC 组件清单**：读取 manifest 的 version / components，在实验室显示
  DLC 版本、组件列表与支持功能；
- **量化后刷新**：成功后自动刷新本地模型库与对话/工具集模型下拉框；
- **双引擎**：本地 GGUF（llama.cpp）+ 云端 OpenAI 兼容 API；
- **六大实验室**：量化、蒸馏、剪枝、全量微调、向量微调、指令微调；
- **DLC 扩展**：量化引擎 / 重型训练引擎离线导入，worker 多路径兼容；
- **热插拔状态管理**：真实引擎卸载、路径失效自检、重新导入；
- **后台扫描**：进入实验室模块不再卡住 UI，顶部显示扫描进度；
- **绿色免安装**：默认本地推理，数据不出机；云端 API 仅在用户主动配置后使用。

### 真实 llama-quantize（V2.1.0）

命令格式：

```text
llama-quantize.exe input.gguf output.gguf Q4_K_M
```

- 从 DLC 根目录、`bin/`、`llama.cpp/`、`tools/`、`runtime/` 等位置
  自动解析 exe；
- `subprocess.Popen` 合并 stdout/stderr，逐行写入实验室终端；
- 读线程 + 队列实现随时中止；
- 返回码非 0 时输出真实错误尾部；
- 成功后再校验输出文件存在、≥ 1 KB 且以 `GGUF` 开头；
- 成功后提示并刷新本地模型库、对话与工具集模型下拉框；
- 硬件达标且 DLC 已挂载但缺少 `llama-quantize.exe` 时明确报错，不伪造成功。

![真实量化日志输出](docs/v2_real_quantize_logs.png)

### 量化页输入目录与下拉菜单（2026-12-15 修订）

- 量化页新增 **输入目录**，选择后只扫描该文件夹，不再遍历整个 `D:\`；
- 本地模型选择由表格改为 **下拉菜单**，显示相对路径、格式与大小；
- 输入目录写入 `quantizer_input_dir`，下次打开自动恢复；
- 扫描器校验 GGUF / Safetensors / PyTorch 文件头，并跳过
  `ggml-vocab-*.gguf`，过滤 SketchUp、Steam 等普通 `.bin` 误报；
- 这也解释了旧页面“发现 299 个模型”的假象：当时 `manual_scan_dirs`
  包含 `D:\`，旧扫描器只按后缀收集文件。

![量化页输入目录与模型下拉菜单](docs/v2_quantizer_input_dropdown.png)

### 模型库 / 对话 / 工具集扫描统一修正（2026-12-15 修订）

- 新增 [src/core/model_files.py](src/core/model_files.py)：GGUF 魔数、Safetensors 头、
  PyTorch zip/pickle、词表/投影器辅助文件识别全部收口；
- 本地模型库只收有效 GGUF，过滤 `ggml-vocab-*.gguf` 与 `mmproj-*.gguf`；默认目录、
  手动目录和磁盘根目录防护统一在 `LocalModelManager` 中处理；
- 旧配置里的 `D:\` 手动扫描目录会在模型库启动时自动移除；只改
  `manual_scan_dirs` 配置，不删除磁盘文件；
- 对话体验与工具集继续复用 `LocalModelManager.scan_all()`，因此模型下拉框自动
  获得同样的过滤和根目录保护；
- 扫描流程仍是后台 QThread，界面显示进度层，切换页面不阻塞。

### DLC 组件清单

`runtime_manifest.json` 的 `version` / `type` / `components` 会显示在实验室顶部：

```text
📦 已安装 DLC  v2.3.1
类型：全能 DLC（All-in-One：训练 + 量化）
组件：llama-quantize.exe、llama.cpp、python_env、heavy_worker.py、heavy_task.py、torch、transformers、peft、bitsandbytes、cuda、sentence-transformers
支持：真实 GGUF 量化、重型训练 Python 环境、真实训练工作单元、训练任务公共调度层、PyTorch、Transformers、LoRA/微调、向量微调...
```

![DLC 组件清单](docs/v2_dlc_components.png)

### 真实引擎 DLC（Real Engine DLC）

由于 PyTorch、CUDA、llama.cpp 等真实引擎体积可达数 GB，FMzoz 采用
DLC 扩展包独立分发：

- 主程序保持约 75 MiB 的绿色便携包，不内置 PyTorch / CUDA / transformers；
- 重型依赖以独立压缩包分发：

```text
FMzoz_DLC_AllInOne_win64.zip
```

- V2.3.1 推荐一个全能 DLC，同时内置量化与五类真实训练；旧的重型训练 DLC 与
  量化 DLC 两个独立包可由它取代；
- 在实验室选择解压后的 `FMzoz_DLC_AllInOne_V2.3.1` 文件夹即可导入；
- 导入状态写入 `%LOCALAPPDATA%\fmzoz\configs\real_runtime.json`；
- 支持 `FMZOZ_RUNTIME_STATE` 重定向状态文件；
- `runtime_manifest.json` 必须存在，用 `type` / `capabilities` 识别全能 DLC；
- 核心组件至少包含 `llama-quantize.exe`、`python_runtime/` 或
  `python_env/` 之一；全能 DLC 还需 `heavy_worker.py` 与 `heavy_task.py`；
- 校验失败会显示 `[DEBUG]` 路径，便于定位缺失文件；
- 记录路径被移动或删除时，自动标记 `path_missing` 并提示重新导入。

![导入真实引擎 DLC](docs/v1_runtime_import.png)

![真实引擎就绪状态](docs/v1_runtime_ready.png)

### 重型 / 全能训练引擎 DLC

DLC 根目录包含 `python_env/` 与 `heavy_worker.py`（或
`python_env/heavy_worker.py`，旧名 `trainer_worker.py` 仍兼容）时，判定为
**重型训练 DLC**。V2.3.1 的全能 DLC 还同时包含 `heavy_task.py` 与
`llama-quantize.exe`，manifest 使用 `type: "all_in_one"` 或
`capabilities` 同时含 `quantize` / `train`。
`RuntimeManager.check_heavy_env()` 用子进程执行：

```text
python_env\python.exe -c
"import torch; import transformers; print(torch.cuda.is_available())"
```

- 结果写入 `real_runtime.json`：
  `heavy_training / heavy_verified / cuda_available / heavy_message`；
- 硬件达标且环境通过时显示：
  - 全能 DLC：**“🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”**；
  - 纯重型 DLC：**“🟢 重型训练引擎就绪，硬件已达标，可执行蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”**；
- 指令微调页在重型 DLC 就绪时，由 `HeavyTrainingRunner` 用
  `subprocess.Popen` 调用 DLC Python + `heavy_worker.py`；
- stdout/stderr 逐行实时回显到实验室终端，并强制 UTF-8；
- 全能 DLC 缺 `llama-quantize.exe`、`python_env/python.exe`、
  `heavy_worker.py` 或 `heavy_task.py` 任一组件时，导入直接报
  “全能 DLC 缺少核心组件：…”，不回退 Mock；
- 构建方法见 [docs/Heavy_DLC_Guide.md](docs/Heavy_DLC_Guide.md) 与
  [docs/DLC_GUIDE.md](docs/DLC_GUIDE.md)。

### 引擎卸载与路径自检

- 已安装引擎右侧显示 **“⏏️ 卸载引擎”**；
- 二次确认后调用 `unload_engine()`，只解除挂载，不删除 DLC 文件；
- 状态写成 `not_installed`，绿色横幅消失，导入按钮恢复；
- 启动 / 进入实验室自动自检，路径失效时显示黄色：
  **“⚠️ 检测到之前的真实引擎路径已失效，已自动为您卸载。请重新导入 DLC。”**

![卸载引擎按钮](docs/v1_runtime_unload.png)

![卸载二次确认](docs/v1_runtime_unload_confirm.png)

### 实验室模型扫描进度

蒸馏/剪枝/全量微调/向量微调/指令微调页面不再同步扫描模型库。
`_LabScanWorker(QThread)` 在后台调用 `scan_all()` 与 `scan_models()`，
页面立即切换，顶部显示：

```text
正在扫描本地模型，请稍候…
[==== 不定进度条 ====]
```

扫描完成后统一填充五组模型下拉框；关闭窗口时等待扫描线程结束。

![实验室模型扫描进度](docs/v1_lab_model_scan.png)

### DLC 制作规范

完整规范见 [docs/DLC_GUIDE.md](docs/DLC_GUIDE.md)，包含：

- DLC 命名：`FMzoz_DLC_AllInOne_win64.zip`（推荐全能包）、
  `FMzoz_vX.X.X_win64_engine_DLC_Test.zip`（联调包）；
- 标准目录树、manifest 必填字段与 `type` / `capabilities` 全能标记；
- `llama-quantize.exe` / `python_runtime/` / `python_env/` /
  `heavy_worker.py` / `heavy_task.py` 组件；
- 全能 DLC 缺组件时的中文错误与 `[DEBUG]` 排查；
- PowerShell 打包、SHA256、分卷与许可证注意事项。

Mock DLC 生成：

```powershell
.\.venv\Scripts\python.exe scripts\make_dlc_test_pack.py
```

默认生成：

```text
dist\FMzoz_v2.3.2_win64_engine_DLC_Test.zip
SHA256: F2008FDE0C487A451F26654B764795C311308D26C0B5591B0D5DC309AFAE275E
```

测试包只用于验证导入流程，不能执行真实量化或训练。

## 环境搭建（venv，推荐）

> GitHub 仓库已在 `.gitignore` 中排除 `vendor/`。克隆后请按上面的
> “开发与运行”安装官方预编译 wheel；只有本地维护者目录里存在 `vendor/` 时，
> 才能直接使用 `pip install -r requirements.txt`。

```powershell
cd FMzoz
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` 中的 `llama-cpp-python` 会优先使用 `vendor/` 内自带的官方**预编译 CPU wheel**，
不会触发 CMake / Visual Studio 编译，也不依赖 GitHub 连通性；GitHub 慢时可参考
[`docs/LOCAL_INFERENCE.md`](docs/LOCAL_INFERENCE.md) 的镜像命令。
如果需要 NVIDIA GPU 加速，换装官方 CUDA wheel 即可，软件无需改代码。

PowerShell 若提示"禁止运行脚本"，临时放开策略后再激活：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

不想激活时，也可以直接调用虚拟环境里的解释器：

```powershell
.\.venv\Scripts\python.exe main.py
```

## 运行

**日常启动：直接双击 `FMzoz.vbs`。** `wscript.exe` 是 GUI 程序，配合 `pythonw.exe`，
**全程没有黑色命令窗口**，最适合给新手用。

| 场景 | 双击 | 说明 |
| --- | --- | --- |
| 日常打开 | `FMzoz.vbs` | 无黑框，直接出界面 |
| 首次安装 / 修依赖 | `run.bat` | 会短暂出现命令行窗口，用于创建 venv、安装依赖 |
| 启动报错排查 | `debug.bat` | 保留控制台并打印完整错误 |
| 直接跑 main.py | `main.py` | 会有黑框（系统 Python 控制台）；缺 PySide6 时自动切到 .venv |

命令行等价做法：

```powershell
cd D:\FMzoz
.\run.bat
# 或直接用虚拟环境解释器
.\.venv\Scripts\python.exe main.py
```

启动后窗口标题为 `FMzoz - 本地AI模型部署工具`，先显示扫描加载态，约 0.3 秒后
回填真实硬件信息与推荐列表。

### 启动失败怎么排查

1. 用 `debug.bat` 启动：保留控制台并打印完整报错。
2. 运行环境自检：

   ```powershell
   .\.venv\Scripts\python.exe main.py --doctor
   ```

3. 查看日志：`%LOCALAPPDATA%\fmzoz\logs\fmzoz.log`（未捕获异常都会写入）。
4. 常见原因：
   - 用错解释器 → 必须用 `.venv\Scripts\python.exe`（`.vbs` / `run.bat` 已处理）。
   - 依赖缺失 → `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`。
   - Qt 运行库损坏 → 重装 `PySide6-Essentials`。

## 测试

```powershell
pip install pytest
python -m pytest tests -q
```

查看本机真实存储规划 / 硬件信息（`-s` 才会显示 print 输出）：

```powershell
python -m pytest tests/test_storage.py -q -s
python -m pytest tests/test_hardware.py -q -s
python -m pytest tests/test_recommender.py -q -s
python -m pytest tests/test_downloader.py -q
python -m pytest tests/test_remote_search.py -q
python -m pytest tests/test_ui_remote.py -q
python -m pytest tests/test_network_doctor.py -q
python -m pytest tests/test_engine.py -q
python -m pytest tests/test_library.py -q
python -m pytest tests/test_ui_library.py -q
python -m pytest tests/test_ui_search.py -q
python -m pytest tests/test_ui_chat.py -q
python -m pytest tests/test_config.py -q
python -m pytest tests/test_ui_settings.py -q
python -m pytest tests/test_smoke.py -q
```

当前共 **571 个测试**（`pytest tests -q`）：新增紧急制动默认开启/持久化、Mock 子进程持续输出不误杀、静默超时终端警告与温和终止、关闭制动不自动中断、四类训练与指令 Job 的紧急制动错误、量化器真实模式、设置页即时生效、UI 状态恢复、低配确认框制动提示；以及全能 DLC 类型识别、type/capabilities 两种标记、缺组件拒绝、量化真实模式路径、UI 全能横幅与组件显示、导入全能 DLC 后的指令/LoRA 真实链路；以及全网 API 解析、HF cursor 分页、
ModelScope page_number 分页、20+5 增量 Feed、滚动触底与防抖、加载失败重试、
断网/超时/异常 JSON/空仓库、HF 文件树、ModelScope SDK 文件树、GGUF 分片分组、
多版本选择框、显式文件名下载、长名称省略号、网络自检端点选择/代理端口/配置修复、
加载前 CPU/GPU 内存显存估算、警告弹窗“继续加载/退出加载”、慢速磁盘扫描不阻塞切页、
对话页/模型库中央扫描与加载进度层、模型库导入/删除后的异步刷新、简短回答提示与 token 上限、
像素图标 PNG→ICO 全尺寸转换、桌面快捷方式目标/图标/幂等/失败静默、中箭弹窗文案与完整
traceback 日志、首次启动提示只显示一次、VC++ 运行库缺失检测、数字签名提示、
C 盘低焦虑文案、远程 14B 超限拦截、动态 `所需内存 + 2GB` 预警、虚拟显卡识别与横幅、
智能匹配 30 条结果与“推荐/适配”标记，以及搜索过滤/刷新动画、手动目录、卡片内进度、
技术标签映射/组合搜索、文档翻译、SSE 云端对话、服务商预设、
实验室六模块（量化/蒸馏/剪枝/全量/向量/指令）、DLC 导入/组件清单/
重型环境探针/Popen 日志/worker 多路径/卸载与路径自检、后台模型扫描，
V2.1.0 真实 llama-quantize 批处理流式日志/错误码/取消/输出大小与 GGUF 校验、
量化后自动刷新本地模型库、量化页输入目录/模型下拉框/拒绝磁盘根目录、
GGUF/Safetensors/PyTorch 文件头过滤与 vocab GGUF 排除、模型库自动清理旧根目录配置、
模型库/对话/工具集过滤损坏 GGUF 与 mmproj 投影器；V2.1.1 强制真实模式设置持久化、
能力门控绕过、低配确认框取消/继续、缺少量化/重型 DLC 组件弹窗、真实量化 UI 路径；
V2.2.0 真实 LoRA 脚本字段容错/.txt/.jsonl 解析、`--help`、缺依赖中文错误、
Popen 流式 loss 日志、无输出时中止进程、失败退出码、缺少 python_env/
heavy_worker.py/DLC、adapter 文件校验、低配强制模式 UI 确认与终端日志；
V2.3.0 蒸馏/剪枝/全量微调/向量微调四个 `heavy_worker.py` 任务分支与参数透传、
Popen 流式日志、取消、失败中文错误、缺少 DLC/python_env/worker 不回退 Mock、
四页真实 UI 集成测试、四个任务缺失依赖中文错误、UI 低配确认复用、
蒸馏三策略与 NaN 防护、剪枝真实稀疏度、向量数据自动构造与两种损失、
全量 bf16/fp16 选择、真实 DLC 端到端四条真实训练链路，
其余底层测试保持全绿。
原有硬件、推荐、下载、存储、模型库、对话与合规测试保持全绿。
`tmp_path` 由 `tests/conftest.py` 放到项目内，避免受限 Windows 临时目录导致误报。

打包版推理链路自检（不启动 GUI，结果写入
`%LOCALAPPDATA%\fmzoz\logs\engine-smoke.json`）：

```powershell
.\dist\FMzoz\FMzoz.exe --engine-smoke "D:\models\qwen2.5-1.5b-instruct-q4_k_m.gguf"
```

许可证合规检查（CI 必跑）：

```powershell
python -m pytest tests/test_license_policy.py -q
```

（pytest 暂未写入 requirements.txt，属于开发期可选依赖。）

## 分发与兼容性

当前已提供 `build.py`（PyInstaller `--onedir`）生成免安装版，终端用户无需 Python。
正式对外发布前还建议：

1. **固定依赖版本**：运行时用 `requirements.txt`，打包用 `requirements-build.txt`；
   重要发布可再生成 `pip freeze > requirements.lock`。
2. **最低系统要求**：Windows 10/11 64 位（Qt 6 不支持 Win7/8），写进安装包说明。
3. **干净环境验证**：在没装过 Python 的 Windows Sandbox / Hyper-V / VMware 里跑打包版，
   这是"大部分电脑能运行"的唯一可靠验证。
4. **测试矩阵**：
   - 显卡：NVIDIA / AMD / 仅核显 / 无独显（应自动降级为 CPU 兜底）
   - 内存：8 GB / 16 GB；磁盘：只有 C 盘、C 盘空间不足（应触发 AppData 回退警告）
   - 路径：中文用户名、带空格路径；权限：普通用户（不要求管理员）
   - 屏幕缩放：100% / 125% / 150%
   - 网络：首次启动离线、镜像不可达
5. **代码签名**：商业分发建议购买 Authenticode 证书并签名，
   否则 SmartScreen 会拦截"未知发布者"，也更容易被安全软件误报。
6. **许可证合规**：打包时排除 GPL-only Qt 模块与 `PySide6.QtDesigner`，
   随包附 LGPLv3 文本（详见 THIRD_PARTY_NOTICES.md）。
7. **错误可见**：保留 `%LOCALAPPDATA%\fmzoz\logs\fmzoz.log` 与启动失败弹窗，方便用户反馈。

## 后续计划

1. 干净虚拟机测试打包产物（Windows Sandbox），覆盖 100% / 125% / 150% 缩放。
2. 校准 tok/s 与体积估算（实测后更新推荐数据）。
3. 可选：提供 CUDA / Vulkan 的一键安装脚本（当前默认 CPU wheel，GPU 用户手动换装）。
4. 商业发布前做 Authenticode 代码签名。

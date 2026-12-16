# FMzoz - 本地AI模型部署工具 用户使用手册（V2.3.2）

> 软件全称：**FMzoz - 本地AI模型部署工具**

> 适合第一次接触本地 AI 的用户。照着做即可，不需要懂编程，也不需要懂显卡参数。
>
> 当前版本：**V2.3.2（正式版）**
>
> 下载页同目录的 `FMzoz_v2.3.2_win64_green.zip.sha256` 可用于校验压缩包完整性。

## 0. 绿色版怎么打开

1. 把 `FMzoz_v2.3.2_win64_green.zip` **完整解压**到一个文件夹，例如
   `D:\FMzoz`。
2. **不要直接在压缩包里双击运行**，否则 `_internal` 运行库不完整。
3. 双击根目录的 **【点击这里启动】FMzoz_Setup.exe**。它会检查解压是否完整，
   自动创建桌面图标并启动 `FMzoz.exe`；下次直接点桌面图标即可。
4. 第一次启动可能需要 1–3 秒；Windows 若弹出 SmartScreen，点
   “更多信息 → 仍要运行”（仅当你从可信来源获得压缩包时）。
5. 启动器会在桌面**静默创建**快捷方式 **FMzoz - 本地AI模型部署工具**，指向当前 exe，
   并带像素风图标。如果桌面没有出现，通常是公司电脑禁止写桌面；可以直接从
   解压目录双击 `FMzoz.exe`，不影响使用。
6. 首次启动时，推荐页顶部会出现一次欢迎提示，说明软件完全本地运行、
   下载慢可去“设置”切换下载源；点“知道了”或“去设置”后不再显示。
7. 如果系统缺少 VC++ 运行库，会弹窗提示安装；也可以点“仍然启动”强行进入，
   但本地 AI 推理可能失败。

绿色版不需要安装 Python，也不会写入注册表；配置和日志在
`%LOCALAPPDATA%\fmzoz`。

### 0.1 V2.3.2 新功能速览

- **实验室紧急卡死制动（默认开启）**：真实量化/训练子进程超过 120 秒没有任何
  stdout/stderr 输出时，软件会打印警告并自动安全中断，防止电脑假死；设置页
  “实验室设置”内可以关闭。默认开启，保存后立即生效。
- **持续有日志不会误杀**：只按“静默时长”判断，不按总运行时长；持续输出进度
  的长任务会继续运行。
- **低配确认联动**：强制真实模式下的“强行继续 / 取消”确认框新增
  “已开启紧急制动，若任务卡死将自动中断；可在设置中关闭。”
- **手动中止继续保留**：任何真实任务仍可随时点击“中止”立即结束子进程。
- **一个 All-in-One 全能 DLC**：把原来的重型训练 DLC 和量化 DLC 合并为一个目录。
  导入一次即可同时使用真实 GGUF 量化 + 指令/LoRA、蒸馏、剪枝、全量微调、
  向量微调五类训练，不再需要在两个 DLC 间切换。
- **全能 DLC 识别**：通过 manifest 的 `type: "all_in_one"` 与
  `capabilities: ["quantize", "train", ...]` 识别；缺少量化工具、训练 Python、
  worker 或 `heavy_task.py` 任一组件时，导入会明确报错，不回退 Mock。
- **UI 组件清单**：导入成功后显示
  `类型：全能 DLC（All-in-One：训练 + 量化）`、完整组件列表（包括
  `llama-quantize.exe`、`python_env`、`heavy_worker.py`、`heavy_task.py`），
  以及“全能 DLC 就绪”横幅。
- **全能 DLC 打包**：文件名为 `FMzoz_DLC_AllInOne_win64.zip`，解压后导入
  `FMzoz_DLC_AllInOne_V2.3.1` 目录；它体积较大，不随主程序绿色包分发，需用户
  自行下载导入。
- **四类训练真实后端（V2.3.0 延续）**：蒸馏、剪枝、全量微调、向量微调不再只有
  Mock。导入包含 `python_env` 与 `heavy_worker.py` 的重型训练 DLC 后，软件会
  调用 DLC 内的 Python 执行真实训练；不满足条件时仍然保持 Mock 演示。
- **真实蒸馏**：教师/学生 HuggingFace 模型 + 数据集 + 策略（标准 KD / 特征对齐 /
  注意力迁移）。终端逐行显示
  `[distill] epoch=... step=... loss=... kd=... ce=... aux=... lr=...`。
- **真实剪枝**：对模型全部线性层执行 `torch.nn.utils.prune`，支持 L1 / Magnitude /
  Random，日志显示剪除参数数量、线性层参数总数与实际稀疏度；完成后建议继续微调。
- **真实全量微调**：全部参数参与 `transformers.Trainer`，CUDA 支持时自动选择
  fp16/bf16；显存不足会给出中文 OOM 建议。
- **真实向量微调**：使用 `sentence-transformers`，可自动从带分数样本选择
  CosineSimilarityLoss，或从正样本对/三元组/纯文本选择
  MultipleNegativesRankingLoss；输出包含 `modules.json` 的可加载模型目录。
- **统一子进程与中止**：四类任务都通过 `heavy_worker.py` 子进程执行，Popen 流式
  日志、可中止，结束校验输出文件；缺少 DLC/python_env/worker/依赖时明确中文报错，
  不会静默回退 Mock 或伪造成功。
- **四页参数补齐**：蒸馏（教师/学生/数据集/输出/策略）、剪枝（模型/方法/稀疏度/
  输出）、全量微调（模型/数据集/输出/学习率/轮数）、向量微调（基础模型/语料/
  输出/Batch Size/轮数）；真实模型均需选择 HuggingFace 或 SentenceTransformer
  目录。
- **低配确认复用**：强制真实模式下硬件不足时统一弹出“检测到当前硬件配置可能
  不足以运行真实任务（如显存 4GB）……是否强行继续？”按钮为
  **强行继续 / 取消**，默认取消。
- **DLC 依赖**：`torch 2.5.1+cu121`、`transformers 4.57.6`、`peft 0.22.0`、
  `datasets 4.0.0`、`accelerate 1.10.1`、`bitsandbytes 0.50.0`、
  `sentence-transformers 5.7.0`（含 scipy、scikit-learn）；
  `neural-compressor` 为剪枝可选依赖，缺少时只提示而不算失败。
  `transformers 5.x` 需要 `torch>=2.6`，不要与 2.5.1 混用。

### 0.2 之前版本已具备

- **实验室强制真实模式**：设置页新增“关闭实验室模拟（强制真实模式）”开关。
  勾选并保存后，低配机器也会尝试真实任务；硬件不足时先弹“强行继续 / 取消”
  确认框，缺少 DLC 组件时明确报错，不再自动退回 Mock。
- **真实 llama-quantize**：DLC 提供 `llama-quantize.exe` 后，按
  `llama-quantize.exe input.gguf output.gguf Q4_K_M` 执行，Popen 实时日志、
  支持中止，并校验输出文件大小与 GGUF 文件头。
- **DLC 组件清单**：实验室顶部显示当前 DLC 版本、组件列表和支持功能。
- **量化后刷新**：真实量化成功后自动刷新本地模型库与模型下拉框。
- **量化输入目录与模型下拉**：只扫描用户选择的输入目录，模型改为下拉选择；
  扫描器按文件头过滤普通 `.bin` 与 `ggml-vocab`，避免“299 个假模型”。
- **模型库 / 对话 / 工具集扫描统一**：只收通过 GGUF 魔数校验的文件，过滤词表与
  mmproj 投影器；不能导入磁盘根目录，旧配置里的 `D:\` 会自动清理。
- **双引擎**：对话页与工具集可切换“本地 GGUF / 云端 API”。本地推理走
  llama.cpp，云端走 OpenAI 兼容 SSE；API Key 只保存在本机。
- **六大实验室**：模型量化、蒸馏、剪枝、全量微调、向量微调、指令微调六个
  模块，配置、终端、进度、输出目录全流程打通。
- **DLC 扩展机制**：量化引擎与重型训练引擎以离线 DLC 导入，主程序保持轻量；
  支持 `python_env/`、`trainer_worker.py` / `heavy_worker.py` 多路径。
- **热插拔状态管理**：真实引擎可一键卸载；DLC 路径被移动/删除时自动降级并
  显示黄色提示，重新导入即可恢复。
- **后台模型扫描**：进入实验室模块时显示扫描进度条，不再出现“点了没反应”的
  假死。
- **绿色免安装**：解压即用，不写注册表；本地模式数据不出机。

  ![实验室入口](v1_lab_entry.png)

  ![云端服务商预设](v1_cloud_provider_preset.png)

  ![真实引擎 DLC](v1_runtime_import.png)

  ![实验室扫描进度](v1_lab_model_scan.png)

  ![DLC 组件清单](v2_dlc_components.png)

  ![真实量化日志](v2_real_quantize_logs.png)

  ![设置页强制真实开关](v2_settings_force_real.png)

  ![强制真实模式横幅](v2_force_real_banner.png)

  ![低配强制真实量化日志](v2_real_quantize_force_logs.png)

  ![低配真实指令微调确认框](v2_instruction_force_confirm.png)

  ![真实指令微调终端日志](v2_instruction_real_logs.png)

---

## 1. 第一次打开：先看硬件，再选模型

![首次打开](v1_home.png)

首次启动还会在顶部显示一次欢迎提示：

![首次启动欢迎提示](v1_welcome.png)

启动后软件会自动检测：

- **处理器 / 内存**：左侧“硬件诊断”；
- **显卡 / 显存**：有 NVIDIA 显卡时会显示 CUDA 可用；
- **存储位置**：右下角状态栏，以及左侧“存储”区域。

右侧“模型推荐”会给出 3 类卡片：

| 标识 | 含义 | 怎么选 |
| --- | --- | --- |
| **推荐项**（蓝色边框） | 综合能力与速度最平衡 | 大多数电脑直接选它 |
| **流畅退路**（绿色边框） | 更小、更快，能力弱一些 | 追求速度、内存/显存紧张时选它 |
| **备选** | 代码、推理、英文等专项 | 有明确用途再选 |

每张卡片上的数字：

- **所需显存 / 所需内存**：运行它大约要占用的资源；
- **预估速度**：tok/s（每秒生成多少字/词），只是经验值；
- **模型体积**：下载要占的磁盘空间；
- **许可**：下载前会再次弹窗确认。

**完全不懂时：先选“流畅退路”的 1.5B Q4_K_M。** 它下载小、CPU 也能跑，
适合先体验整个流程；觉得不够聪明，再下载推荐项。

> 例：4 GB 显存的 RTX 3050 Ti 会推荐 7B Q4_K_M（部分层放显卡），
> 同时给出 1.5B 作为流畅退路。

### 1.1 搜索更多模型

默认只显示 5 个“最合适”的推荐。搜索框右侧有两个模式：

**本地推荐**：在软件内置的 30 个模型里实时过滤。

![搜索 Code](v1_search.png)

- 输入 `Qwen`、`Code`、`Llama`、`Gemma`、`中文写作`、`推理` 等；
- 多个词用空格分隔，例如 `qwen 7b`；
- 结果按“越适合当前电脑越靠前”排序，不合适的模型会标注显存/内存不足；
- 清空搜索框立即回到智能推荐。

**全网搜索**：实时查询 Hugging Face 与 ModelScope，能搜到软件发布后新出的模型。

![全网搜索](v1_remote_search.png)

1. 把下拉框切到 **全网搜索**；
2. 输入关键词，例如 `Qwen3`、`DeepSeek`、`Llama`、`Gemma`；
3. 输入关键词时**不会自动联网**；点搜索框右侧的 **「搜索」** 按钮，或按 **回车**，
   才会开始搜索。这样可以避免刚按第一个键就搜出一堆无关结果；
4. 首次加载 20 条，搜索期间显示居中的“正在连接全球模型库...”转圈：

   ![连接全球模型库](v1_remote_loading.png)

5. 结果卡片会标注 **来自 HuggingFace** 或 **来自 ModelScope**，并显示下载量；
6. **滚动到列表底部**会自动加载接下来的 5 条；底部会出现
   “正在加载更多...”的转圈，加载期间不会重复请求：

   ![加载更多](v1_remote_load_more.png)

7. 如果这次加载失败，已有列表不会消失，底部会显示
   **“加载失败，点击重试”**；点它只重新拉取这一页；
8. 模型名太长时会自动显示省略号，鼠标悬停可看完整名称；
9. 一个网站连不上时，另一个网站的结果仍会显示；两个都连不上会提示
   **“网络请求失败，请稍后再试”**。

**技术标签筛选（V2.1.0）**：搜索框下方有一排可多选的标签胶囊：

`蒸馏`、`量化`、`剪枝`、`全量微调`、`LoRA微调`、`指令微调`

- 点一下变蓝即选中，再点取消；可以同时选多个；
- 选中后点 **「搜索」** 或按回车，软件会把标签转成英文关键词，与你的搜索词组合；
  例如选“蒸馏”后搜 `Qwen`，实际请求会带上 `Qwen distill`；
- 切到 **全网智能匹配** 时同样可以带标签，点 **「重新匹配」** 生效；
- 不选任何标签时，就是原来的普通搜索；
- 搜索结果卡片会在模型名下方用灰色小字显示识别到的中文标签，例如
  `[蒸馏] [量化] [LoRA微调]`。

![技术标签搜索](v1_tech_tags_search.png)

![结果卡片技术标签](v1_tech_tags_result.png)

> 全网搜索只列出带 GGUF 的仓库。下载量越高通常越热门，但不代表一定适合你的电脑；
> 下载后可以在“对话体验”里实际试跑。

### 1.2 刷新硬件与推荐

点右上角 **刷新**：会重新扫描硬件、存储和模型推荐。扫描时按钮显示“扫描中…”并出现转圈，
搜索框暂时不可用，完成后恢复。换了显卡驱动、插拔外接显卡或改过存储路径后可以点一下。

---

## 2. 下载模型：先选下载源

### 2.1 国内用户推荐

点击顶部 **设置**，找到“下载源”：



| 下载源 | 适合谁 | 说明 |
| --- | --- | --- |
| **国内加速（hf-mirror.com）** | 大多数国内用户 | 默认选项，Hugging Face 的国内镜像，模型最全 |
| **ModelScope（魔搭社区）** | 国内网络、魔搭仓库模型 | 阿里魔搭源，国内速度通常较快 |
| **官方源（huggingface.co）** | 海外网络 / 需要最新仓库 | 国内可能很慢或连不上 |

选好后点 **保存设置**，不需要重启。之后新发起的下载会使用新源；
已经在下载的任务建议先取消再重新开始。

> 下载不动时，第一件事就是在这里切换 **ModelScope** 或 **hf-mirror**，
> 再点一次下载。两个源都失败，再检查网络/磁盘/代理。

### 2.2 下载流程

1. 在推荐卡片点 **下载**；
2. 第一次会询问保存位置：建议选 **D 盘或其它非系统盘**，
   不要放在 C 盘（模型很大）；
3. 阅读模型许可，点 **我已阅读并同意**；
4. 状态栏显示百分比与 MB/s，按钮会变成 **取消**；
5. 中断/断网后重新点下载，会提示“继续断点续传”，不会从头开始。

![卡片内下载进度](v1_download_progress.png)

下载时卡片内会出现大号进度条，显示 **百分比、速度、已下载/总大小**；
其他卡片的下载按钮会变暗，避免误点。完成后进度条变绿，并提示
“下载完成，正在刷新库…”，随后模型出现在本地模型库和对话下拉框里。

模型下载完成后会自动出现在 **本地模型库**，也会出现在 **对话体验** 的下拉框里。

> **从全网搜索下载时**：软件会先读取仓库的文件列表，再决定下载哪个 `.gguf`。
> 如果仓库同时提供 Q4、Q5、Q8、FP16 等多个版本，会弹出选择框：

![选择 GGUF 版本](v1_remote_gguf_select.png)

> 选择后只下载你选中的版本；分片文件会自动合并成一个选项，不会漏下半个模型。

### 2.3 导入电脑里已有的模型

如果你以前下载过 `.gguf` 文件，不需要重新下载：



1. 进入 **本地模型库**，点右上角 **导入本地模型**；
2. 选择存放 GGUF 的文件夹（会自动扫描所有子目录）；
3. 软件只记录路径，**不会移动/复制/删除你的原文件**；
4. 路径会保存到配置里，下次打开仍然存在；
5. 这些模型也会出现在“对话体验”的下拉框中。

扫描在后台进行，切到模型库后会看到中央进度条：

![模型库扫描进度](v1_library_scanning.png)

- 扫描期间可以切走，不会冻结界面；
- 默认模型目录和所有手动导入目录都会扫描；
- **不能导入磁盘根目录**（如 `D:\`）；旧配置里若曾保存过根目录，启动时会自动
  从 `manual_scan_dirs` 移除，只改配置，不删除磁盘文件；
- 只有通过 `GGUF` 魔数校验的 `.gguf` 才会出现在模型库；损坏文件、
  `ggml-vocab-*.gguf` 词表和多模态投影器 `mmproj-*.gguf` 不会显示；
- 导入、删除、点 **刷新** 后都会自动后台重扫。

如果扫描不到，确认文件后缀是 `.gguf`，而不是 `.part` 或压缩包。

### 2.4 下载源怎么选（一句话版）

- 不知道选什么：**国内加速（hf-mirror.com）**；
- 魔搭上有的模型：**ModelScope（魔搭社区）**；
- 人在海外或镜像缺文件：**官方源**。

---

## 3. 对话体验与工具集

### 3.1 加载模型

进入顶部 **对话体验**：

![对话界面](v1_persona.png)

1. 在顶部下拉框选择刚下载的模型（会显示名称、量化、大小）；
2. 点 **加载模型**；
3. 软件会先做一次**加载前资源检查**（见 3.1.1）；
4. 等待转圈，状态会显示
   **“正在将模型加载到显卡/内存...”**；
5. 加载完成后底下输入框可用，输入问题，点 **发送** 或按 Enter。

加载中的样子：

![模型加载中](v1_chat_scanning.png)

- Enter 发送；Shift+Enter 换行；
- 生成中可点 **停止**；
- AI 回答支持 Markdown（列表、加粗、代码块等）；
- 回答默认**简短**：先给结论、通常不超过 3 句话或 5 个要点；只有你明确说
  “详细说明 / 展开 / 写长文”时才会长篇输出；
- 对话只保留最近若干轮，太长会自动截断，避免撑爆上下文；
- 点 **卸载** 可释放显存/内存，换另一个模型。

### 3.1 选择角色人设

“加载模型”旁边的 **人设** 下拉框提供：

| 选项 | 效果 |
| --- | --- |
| 默认 | 通用本地对话角色，回答简短 |
| 医生 | 全科医生口吻，专业但通俗，直接给建议 |
| 消防员 | 干练、果断，侧重安全与自救逃生 |
| 律师 | 严谨分析法律问题，只给方向，不给绝对结论 |
| 自定义角色 | 自己输入系统提示词，保存到本机配置 |

- 切换后顶部标题会变成 `👨‍⚕️ 医生咨询中...`、`🧑‍🚒 消防员咨询中...`、
  `⚖️ 法律顾问咨询中...` 等；
- 选择“自定义角色”会弹出中文输入框，点“保存”后生效；
- 角色提示词会以 `[系统指令]...[/系统指令]` 注入到每轮对话最前面；
- 切换人设不会清空当前对话，下一轮回答开始使用新角色。

![角色人设选择](v1_persona.png)

![自定义角色弹窗](v1_custom_persona.png)

### 3.1.1 加载前检查：先判断“跑不跑得动”

点 **加载模型** 后，软件会读取 GGUF 文件头和当前可用内存/显存，
先估算一次运行需要多少资源，再决定是否真的加载：

![加载前资源警告](v1_load_fit_warning.png)

- **可以运行**：直接加载，不打扰你；
- **接近本机极限**：弹出提醒，可以选 **继续加载** 或 **退出加载**；
- **可能无法运行**：同样弹出提醒，并说明是内存还是显存不够；
- 点 **继续加载**：按原样尝试，后果自负；
- 点 **退出加载**：不加载、不占内存，停在对话页。

判定会同时看两边：

| 资源 | 怎么算 |
| --- | --- |
| 内存 | 模型文件大小 + KV cache/运行时开销 + 0.5 GB 进程缓冲 |
| 显存 | 按实际分到显卡的层数拆分权重和 KV cache + 0.25 GB 计算缓冲 |

> 绿色版自带的是 **CPU-only** 推理引擎，即使左侧显示“CUDA 可用”，
> 模型也会全部放在内存里。换装 CUDA wheel 后，检查才会按显存计算。

例如 16 GB 内存、当前可用约 8.6 GB 的机器：

- `DeepSeek-7B-Original` 的 F16 文件约 14.19 GB，预计需要 15.2 GB 内存，
  会提示 **可能无法运行**；
- 同名 Q4 文件约 4.36 GB，预计需要 5.4 GB 内存，会直接正常加载。

> 估算偏保守，不是精确测量；驱动、其他程序占用、mmap 行为都会影响结果。
> 所以“接近极限”仍然允许你继续，只是提前把风险说清楚。

### 3.1.2 本地知识库（RAG）

1. 在“对话体验”点 **📁 本地知识库**；
2. 在 10 个槽位里选择资料文件夹，点 **保存**；
3. 软件会在后台扫描文本并显示“已加载 N 个知识库 · M 个片段”；
4. 正常提问即可。命中知识库时，模型会收到：

```text
请基于以下本地知识库内容回答用户的问题。如果知识库中没有答案，请如实说明。
[知识库内容]：……
[用户问题]：……
```

- 目前只支持 `.txt` / `.md` / `.pdf`；图片、视频、表格不会读取；
- 最多 10 个文件夹，路径保存在本机 `settings.json`；
- 文本只在本机读取和检索，不上传；不建向量库，不额外占显存；
- 没有命中时按普通对话处理；
- 生成完成后状态栏会显示“已参考知识库 N 个片段”。

![本地知识库弹窗](v1_knowledge_dialog.png)

![知识库对话注入](v1_knowledge_chat.png)

### 3.1.3 切换页面不再卡死

以前从推荐页 / 模型库切到 **对话体验** 时，软件会在界面线程里递归扫描模型目录；
模型目录很大、放在机械盘或网络盘时，界面会像“卡死”一样。

现在模型扫描放到后台线程，切页后立即显示中央进度条：

![后台扫描模型](v1_chat_scanning.png)

- 扫描期间可以切走，不会阻塞界面；
- 页面上会显示半透明遮罩 + 转圈 + 进度条，底部状态栏同步显示“正在扫描本地模型…”；
- 扫描完成后自动刷新模型下拉框，不需要再点刷新；
- 再次切回对话页时直接复用缓存，不会重复扫描；下载完成、导入/删除模型或修改模型目录后会自动失效并重扫；
- 加载模型时也复用同一个中央进度层，避免大模型初始化时看起来没反应。

模型库现在拒绝把整个磁盘作为扫描目录，并且只对通过 `GGUF` 魔数校验、非词表 /
非投影器的文件建模；对话体验和工具集复用同一套过滤，不会再出现把 SketchUp、Steam
等普通文件或成百上千个杂项当模型的情况。验证记录见实验室章节与第 4.4 节。
### 3.2 CPU 和 GPU 的差距

软件会根据显卡自动决定把多少层放进显卡，你不需要手动填参数。
但**用 CPU 还是 GPU，取决于安装的是哪种推理 wheel**，不是界面里某个开关。

| 运行方式 | 7B Q4 大致速度 | 优点 | 缺点 |
| --- | --- | --- | --- |
| **CPU（默认绿色版）** | 约 4–10 tok/s | 任何电脑都能跑、最稳、安装包小 | 慢，风扇可能很响 |
| **GPU 4 GB（如 RTX 3050 Ti）** | 约 12–20 tok/s | 明显更快，可部分层上显卡 | 需要换 CUDA/Vulkan wheel，显存小只能放部分层 |
| **GPU 16 GB** | 约 30–50 tok/s | 全部层上显卡，最快 | 安装包/驱动要求更高 |

> 表中是经验范围，实际受 CPU、内存、驱动、上下文长度和后台程序影响。
> 1.5B 小模型在 CPU 上也能达到几十 tok/s，日常问答够用。

### 3.3 怎么从 CPU 切换到 GPU

**绿色版默认使用 CPU wheel，软件内没有“一键 GPU”开关。**
要使用显卡，请用源码版换装对应 wheel（需要先按 README 安装 Python 环境）：

```powershell
# 1) 先卸载 CPU 版
.\.venv\Scripts\python.exe -m pip uninstall -y llama-cpp-python

# 2) NVIDIA 显卡：安装 CUDA 版（示例，需匹配驱动/CUDA）
.\.venv\Scripts\python.exe -m pip install ^
  "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu130/llama_cpp_python-0.3.37-py3-none-win_amd64.whl"

# 3) 重新启动软件
```

装好后重新加载模型，状态会从 `CPU · ...` 变成
`GPU · 20/32 层 · 上下文 4096 ...` 这样的形式。

- 4 GB 显存：通常放 20 层左右，剩余层在 CPU；
- 16 GB 显存：模型能放下时显示“全部层”；
- 如果加载失败/爆显存：换回 CPU wheel，或换更小的量化（Q3_K_M）。

> 不会换 wheel 的用户，建议先用 CPU 版；强行折腾 GPU 的收益通常不如
> “换一个更小的模型”明显。

### 3.4 工具集：文档翻译

顶部导航 **工具集** 位于“对话体验”和“设置”之间。

1. 在上方模型下拉框选择本地 GGUF，点 **加载模型**（与对话页共享同一个引擎，避免重复占内存）；
2. 点工具卡片上的 **📄 文档翻译**，展开翻译面板；
3. 点击/双击虚线框选择 `.txt` / `.md`，或直接把文件拖进虚线框；
4. 点 **开始翻译**，软件会按 1000 字符分段调用本地模型，并显示进度；
5. 完成后弹出“另存为”，默认文件名为 `<原名>_translated.txt`。

![工具集工作台](v1_tools_workbench.png)

![文档翻译拖拽区](v1_translation_dropzone.png)

- 文件优先按 UTF-8 读取，兼容 GB18030 / UTF-16 BOM；
- 只支持纯文本 `.txt`、`.md`；拖入 `.pdf`、`.docx`、`.exe` 等会提示先转成 txt；
- 没有加载模型时，点击翻译或拖入文件都会提示
  **“请先在上方加载一个模型再使用工具”**。

### 3.5 云端 API（可选）

除了本地 GGUF，也可以接入 OpenAI 兼容的云端大模型。

1. 打开 **设置 → 云端算力配置**；
2. 在 **服务提供商** 下拉框中选择厂商：
   - DeepSeek；
   - 智谱 AI (GLM)；
   - 月之暗面 (Kimi)；
   - MiniMax；
   - 阿里云百炼 (通义千问)；
   - 火山引擎 (字节豆包)；
   - 百度千帆 (文心一言)；
   - 自定义 1 ~ 自定义 5。
3. 选择预设厂商后，**API Base URL 会自动填好并锁定为只读**；
   如果使用自建网关或其它服务商，选择“自定义 1”~“自定义 5”，
   输入框会清空并变为可编辑；
4. 点下拉框下方的“获取 API Key 请前往对应厂商的开发者控制台”提示，
   可直接打开预设厂商的控制台；
5. 填写 **API Key**，点“显示/隐藏”可以检查是否粘贴正确；
6. 点 **测试连通性并拉取模型列表**；
7. 在“云端模型”下拉框选择模型，点 **保存设置**；
8. 回到 **对话体验** 或 **工具集**，把“引擎”切到 **云端 API**。

![服务商预设自动填充](v1_cloud_provider_preset.png)

![自定义槽位可编辑](v1_cloud_provider_custom.png)

- 5 个自定义槽位会分别记住自己填写的 Base URL，切换槽位或重启软件后
  都会自动恢复；配置文件中的 `provider` 字段记录当前选择；
- 预设厂商的地址是只读的；如果地址不对，请选择自定义槽位，不要直接修改；
- 自定义槽位为空时，软件不会偷偷连接 DeepSeek，需要先填写有效地址；
- 云端对话使用 SSE 流式返回，气泡会逐段出现；生成中可以点 **停止**；
- 云端翻译复用工具集的分段逻辑，不需要先加载本地模型；
- API Key 只保存在本机 `settings.json` 中，落盘时做 Base64 混淆，
  不会写入日志，也不会拼到 URL 里；
- 401 会提示“API Key 无效或没有权限”，超时会提示检查网络，错误信息不包含 Key。

![云端对话](v1_cloud_chat.png)

### 3.6 实验室（Lab / 实验性）

> ⚠️ **实验性功能：量化极其消耗 CPU 资源，且极易崩溃。请确保有足够的硬盘空间。**

实验室是给愿意折腾的用户准备的极客模块。没有真实 DLC 时，量化器使用
**Mock（模拟）**验证 UI、扫描、进度、日志和文件落盘；DLC 就绪且硬件允许时，
按 **真实 llama-quantize** 执行（见 3.18）。

实验室顶部会根据当前硬件动态显示能力模式：

- 低配（显存不足 8 GB 或内存不足 32 GB）：黄字
  **“实验室功能已进入【演示模拟模式】”**，只执行 Mock；
- 中配（8 GB 显存 + 32 GB 内存起）：LoRA、向量微调等部分接口可用；
- 高配（24 GB 显存 + 64 GB 内存起）：解锁真实量化、全量微调、剪枝和蒸馏框架。
即使界面显示真实模式，真实量化仍需要导入提供 llama-quantize.exe 的 DLC；
缺失时软件会明确报错，不会把模拟结果伪装成真实量化。

1. 点击顶部导航右侧的 **🧪 实验室**；
2. 点击 **⚗️ 模型量化器**；
3. 在 **输入目录** 选择包含模型权重的文件夹，点击 **扫描目录**（不会自动扫描整个磁盘）；
4. 在 **本地模型** 下拉菜单中选择一个有效权重，选择目标格式与输出目录；
5. 点击 **🚀 开始量化**，观察进度条和绿色滚动日志；
6. Mock 模式生成约 64 KB 占位文件；真实模式生成 GGUF 并校验落盘。

![实验室入口](v1_lab_entry.png)

![量化器输入目录与模型下拉菜单](v2_quantizer_input_dropdown.png)

![模拟量化滚动日志](v1_lab_running.png)

- **只扫描输入目录**，不再把默认模型目录与 `manual_scan_dirs` 合并扫整个磁盘；
  磁盘根目录会被拒绝，避免把 SketchUp、Steam 等普通 `.bin` 当成模型；
- 扫描会校验文件头：GGUF 需 `GGUF` 魔数，Safetensors 需合法头部，
  PyTorch 权重需合法 zip/pickle 结构；`ggml-vocab-*.gguf` 测试文件会忽略；
- 模型下拉框显示相对输入目录的文件名、格式与大小，不显示无意义的巨大列表；
- 模拟耗时约 10 秒，使用后台线程，界面不会卡死；可点 **中止**；
- Mock 输出带 `FMZOZ_SIMULATED_QUANTIZATION` 标记，**不是可加载的真实 GGUF 模型**；
- 真实模式、DLC 组件清单与 GGUF 校验见 3.18。

### 3.7 模型蒸馏（Model Distillation）

1. 点击 **🧪 实验室 → ⚗️ 模型蒸馏**；
2. 选择 **教师模型**（建议 7B+）与 **学生模型**（建议 0.5B/1.5B）；
3. 选择包含 `.jsonl` 或 `.txt` 的训练数据集文件夹；
4. 选择输出目录；
5. 选择蒸馏策略：**标准 KD / 特征对齐 / 注意力迁移**；
6. 点击黄色 **⚗️ 开始蒸馏**。

![模型蒸馏配置](v1_distill_config.png)

- 教师模型参数必须大于学生模型；顺序选反时会出现红字：
  **“⚠️ 教师模型参数应大于学生模型，请重新选择。”**；
- 数据集目录里没有 `.jsonl` / `.txt` 时也会红字拦截；
- 低配机器会执行 12 秒 Mock：终端滚动输出
  `Loading dataset...`、`CUDA Out of Memory detected`、
  `Epoch 1/3 | Loss: ... | Acc: ... | LR: ...`，最后生成 48 KB 占位
  `.gguf` 文件；
- 占位文件带 `FMZOZ_SIMULATED_DISTILLATION` 标记，**不是可对话模型**；
- 真实模式（重型 DLC 就绪并满足条件，或强制真实）：
  - 教师、学生必须是 HuggingFace 模型目录（包含 `config.json` 与权重文件），
    且教师参数量必须大于学生、两者词表大小一致；
  - 终端显示 `[distill] epoch=... step=... loss=... kd=... ce=... aux=... lr=...`，
    标准 KD 使用 KL + 交叉熵；特征对齐额外做隐藏层投影 MSE；注意力迁移使用
    eager 注意力并做注意力图 MSE；
  - 结束后保存学生模型、tokenizer 与 `config.json` 到输出目录；
  - 缺少 DLC、`python_env\python.exe`、`heavy_worker.py`、torch/transformers/
    datasets 等依赖时明确中文报错，不会伪造成功。

![真实蒸馏终端](v230_distill_real_logs.png)

![参数防呆](v1_distill_guard.png)

![蒸馏终端日志](v1_distill_running.png)

### 3.8 模型剪枝（Model Pruning）

1. 点击 **🧪 实验室 → ✂️ 模型剪枝**；
2. 选择待剪枝模型（GGUF / Safetensors）；
3. 选择剪枝策略：**L1 Norm / Magnitude / Random**；
4. 拖动目标稀疏度滑块，范围 0%–90%，默认 50%；
5. 选择输出目录；
6. 点击 **✂️ 开始剪枝**。

![模型剪枝配置](v1_prune_config.png)

- 超过 80% 时显示黄色警告：
  **“⚠️ 超过 80% 的稀疏度可能会导致模型完全失去回答能力（变成智障）。建议配合后续微调使用。”**
- Mock 模式约 12 秒，终端依次输出：
  - `Analyzing weight distribution of 291 layers...`
  - `Applying L1 Norm pruning with 50% sparsity...`
  - `Removed 1,245,678,912 parameters.`
  - `Accuracy degradation may occur...`
- 完成后生成 48 KB 占位文件：
  `<模型名>-sparsity-50.gguf`；
- 占位文件带 `FMZOZ_SIMULATED_PRUNING` 标记，**不是可加载模型**；
- 真实模式（重型 DLC 就绪并满足条件，或强制真实）：
  - 待剪枝模型必须是 HuggingFace 模型目录；
  - 使用 `torch.nn.utils.prune` 对全部 `torch.nn.Linear` 剪枝，L1 Norm /
    Magnitude 映射到 `l1_unstructured`，Random 映射到 `random_unstructured`；
  - 终端显示线性层数量、总参数、剪除参数数、实际稀疏度，并提示“剪枝后模型
    精度可能下降，建议继续微调”；
  - `neural-compressor` 是可选依赖；缺少时日志会说明当前使用 PyTorch 剪枝
    后端，不视为失败；
  - 结束时保存剪枝后的模型目录与 tokenizer。

![真实剪枝终端](v230_prune_real_logs.png)

![高稀疏度警告](v1_prune_warning.png)

![剪枝终端日志](v1_prune_running.png)

### 3.9 全量微调（Full Fine-tuning）

1. 点击 **🧪 实验室 → 🧠 全量微调**；
2. 选择 **基础模型**（GGUF / Safetensors / bin / pth / ckpt）；
3. 选择包含 `.jsonl` 或 `.txt` 的 **训练数据集** 文件夹；
4. 选择 **输出目录**；
5. 设置 **学习率**（默认 `2e-5`）与 **训练轮数**（默认 3）；
6. 点击紫色 **🔥 开始全量微调**。

![全量微调配置与红色警告](v1_full_ft_config.png)

- 开始按钮上方始终显示红色警告：
  **“⚠️ 全量微调会更新模型所有参数，通常需要 80GB 以上显存。普通电脑强行运行会导致内存溢出或死机。”**
- 点击开始后，终端第一行固定为 `正在检测硬件能力...`；
  本机 RTX 3050 Ti 4GB 会打印
  `[WARN] VRAM insufficient, entering MOCK mode.` 并进入模拟训练；
- Mock 模式约 14 秒，滚动输出：
  - `Initializing full parameter updates for 7B model...`
  - `Full fine-tuning requires ~56GB VRAM for weights + gradients + optimizer states.`
  - `Epoch 1/3 | Loss: 1.245 | LR: 2e-5`
  - `Simulating highly intensive matrix multiplications...`
- 完成后生成 64 KB 占位文件：
  `<模型名>-full-ft.gguf`，带 `FMZOZ_SIMULATED_FULL_FINETUNE` 标记，
  **不是可加载模型**；
- 日志最后一行固定为：
  `[INFO] Full fine-tuning simulated successfully. Real training requires cloud A100/H100 clusters.`
- 真实模式（重型 DLC 就绪并满足条件，或强制真实）：
  - 基础模型必须是 HuggingFace 模型目录，数据集需含 `.jsonl` / `.txt`；
  - 全部参数 `requires_grad=True`，由 `transformers.Trainer` 训练；CUDA 可用时
    自动选择 fp16/bf16；
  - 终端每步显示 `[full] step=... epoch=... loss=... lr=...`；
  - 显存不足会输出“显存不足（CUDA out of memory）”并建议降低 batch、
    改用 LoRA/QLoRA 或更小模型；
  - 结束后保存完整模型与 tokenizer 到输出目录。

![真实全量微调终端](v230_full_real_logs.png)

![全量微调 Mock 训练终端](v1_full_ft_running.png)

### 3.10 向量微调（Embedding Fine-tuning）

1. 点击 **🧪 实验室 → 📐 向量微调**；
2. 选择 **基础 Embedding 模型**（如 BGE-M3 / bge-large-zh）；
3. 选择 **语料库文件夹**（包含 `.jsonl` 或 `.txt`）；
4. 选择 **输出目录**；
5. 设置 **Batch Size**（4 / 8 / 16 / 32，默认 8）与 **训练轮数**（默认 3）；
6. 点击亮青色 **📐 开始向量微调**。

![向量微调配置与绿色引导](v1_embedding_config.png)

- 界面顶部绿色提示：
  **“💡 向量微调不会改变模型的对话能力，而是让模型在本地知识库检索时更精准。”**
- 低配机器执行约 12 秒 Mock：终端滚动输出
  - `Loading embedding model: bge-m3...`
  - `Constructing triplet dataset from .jsonl/.txt...`
  - `Epoch 1/3 | Cosine Loss: 0.124`
  - `Computing Cosine Similarity Loss with in-batch negatives...`
  - `Saving fine-tuned embedding to ...`
- 完成后生成 64 KB 占位文件：
  `<模型名>-custom-embedding.bin`，带
  `FMZOZ_SIMULATED_EMBEDDING` 标记，**不是可加载的向量模型**；
- 日志最后一行固定为：
  `[INFO] Embedding fine-tuning completed. You can use this in the Local Knowledge Base.`
- 真实模式（重型 DLC 就绪并满足条件，或强制真实）：
  - 基础 Embedding 模型可以是 SentenceTransformer 目录，也可以是带
    `config.json` 与权重的普通 HuggingFace 目录（自动做 mean pooling）；
  - 语料支持显式正样本对、三元组、带 `score` 的 pair（自动用
    CosineSimilarityLoss）以及纯文本（自动构建正样本对/三元组，用
    MultipleNegativesRankingLoss）；
  - 终端显示 `[embedding] step=... epoch=... loss=... lr=...`；
  - 结束后保存 `modules.json`、`config_sentence_transformers.json` 与权重；
  - 缺少 `sentence-transformers` 时会精确报“请安装 sentence-transformers”。

![真实向量微调终端](v230_embedding_real_logs.png)

![向量微调 Cosine Loss 终端](v1_embedding_running.png)

### 3.11 指令微调（Instruction Fine-tuning）

1. 点击 **🧪 实验室 → 📝 指令微调**；
2. 选择 **基础模型**：Mock 可使用扫描到的权重文件；真实 LoRA 请先点击
   **选择目录…**，选择包含 `config.json` 与权重文件的 HuggingFace 模型目录；
3. 选择包含 `.jsonl` / `.txt` 的 **指令数据集** 文件夹；
4. 选择 **输出目录**；
5. 设置 **LoRA Rank**（8 / 16 / 32 / 64，默认 16）、
   **学习率**（1e-4 / 2e-5，默认 1e-4）与 **训练轮数**（默认 3）；
   低显存环境可勾选 **4-bit QLoRA（低显存可选）**（需要 CUDA 与 bitsandbytes）；
6. 点击橙色 **📝 开始指令微调**；
7. 开启强制真实模式且硬件不足时，先在“强行继续 / 取消”确认框中选择。

![指令微调配置与橙色引导](v1_instruction_config.png)

- 界面顶部橙色提示：
  **“💡 指令微调能让模型听懂你的指令。推荐使用 LoRA 模式，仅需 8GB 显存即可尝试。”**
- **Mock 模式**（未开启强制真实、低配或重型 DLC 未就绪）：执行约 13 秒
  Mock，终端滚动输出：
  - `Formatting instruction dataset into prompt-completion pairs...`
  - `Injecting LoRA adapters with rank=16...`
  - `Trainable params: 21.5M || All params: 7.6B || Trainable%: 0.28%`
  - `Epoch 1/3 | CrossEntropy Loss: 0.825 | LR: 1e-4`
  - `Saving instruction-tuned model to ...`
  - 完成后生成 64 KB 占位文件：
    `<模型名>-instruct-lora-r<rank>.gguf`，带
    `FMZOZ_SIMULATED_INSTRUCTION_FINETUNE` 标记，**不是可加载模型**。
- **真实 LoRA 模式**（重型训练 DLC 就绪且硬件达标，或开启强制真实模式并确认）：
  - 主程序调用 `DLC\python_env\python.exe DLC\heavy_worker.py --task instruction`
    并传入 `--model_path / --dataset_dir / --output_dir / --lora_rank /
    --epochs / --learning_rate / --batch_size / --max_length`；
  - 终端第一行显示 **“正在启动真实指令微调（LoRA）…”**，随后逐行输出
    `[heavy][train] step=N/M epoch=... loss=... lr=...`；
  - 训练使用 `transformers.Trainer` + `peft.LoraConfig` +
    `get_peft_model`；CUDA 使用 fp16，无 GPU 时自动走 CPU/fp32；
  - 数据集支持 `.jsonl` / `.json` / `.txt`，`.jsonl` 容错识别
    `instruction/input/output`、`prompt/completion`、`messages` 等字段；
  - 点击 **中止** 会终止训练子进程（含 Windows 进程树）；
  - 完成后保存 `adapter_config.json`、`adapter_model.safetensors` 与
    tokenizer 文件，并提示 **“✅ 指令微调完成！已保存至：…”**。
- **错误提示**：缺少 `python_env\python.exe`、`heavy_worker.py`、重型训练 DLC
  或 adapter 文件时，界面会显示明确中文原因，不会用 Mock 结果冒充成功。
- 本机实测：Qwen2-1.5B + LoRA rank 8 + 4-bit QLoRA + 22 条样本 + 1 epoch，
  约 14 秒完成训练，生成约 35.3 MiB 的 `adapter_model.safetensors`。

![低配真实指令微调确认框](v2_instruction_force_confirm.png)

![真实指令微调终端日志](v2_instruction_real_logs.png)

![指令微调 CrossEntropy 终端](v1_instruction_running.png)

### 3.12 实验室六模块总览

实验室首页最终包含六个按钮：

| 颜色 | 模块 |
| --- | --- |
| 绿 | ⚗️ 模型量化器 |
| 黄 | ⚗️ 模型蒸馏 |
| 红 | ✂️ 模型剪枝 |
| 紫 | 🧠 全量微调 |
| 青 | 📐 向量微调 |
| 橙 | 📝 指令微调 |

底部展示：

> FMzoz Lab：大模型全生命周期管理，从下载到微调，一站式闭环。

![实验室六按钮首页](v1_lab_entry.png)

### 3.13 真实引擎 DLC（Real Engine DLC）

> 由于真实的 AI 训练/量化引擎（PyTorch、CUDA、llama.cpp 等）体积高达数 GB，
> 我们采用 DLC（扩展包）模式独立分发。

主程序不内置 PyTorch、transformers、peft、bitsandbytes 与 llama.cpp
工具链。V2.3.1 推荐使用**全能 DLC**（同时提供真实量化与五类真实训练）：

```text
FMzoz_DLC_AllInOne_win64.zip
```

解压后得到 `FMzoz_DLC_AllInOne_V2.3.1` 目录。使用步骤：

1. 单独下载并**完整解压** `FMzoz_DLC_AllInOne_win64.zip`；
2. 进入 **🧪 实验室**；
3. 在黄字警告右侧点击 **「📂 导入真实引擎 (DLC)」**；
4. 选择解压后的 **`FMzoz_DLC_AllInOne_V2.3.1`** 文件夹；
5. 界面短暂显示“正在校验引擎完整性...”；
6. 成功后，顶部横幅变为：
   **“🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”**，
   并显示完整组件列表。

![导入真实引擎 DLC](v1_runtime_import.png)

全能 DLC 文件夹内同时包含：

- 量化：`llama-quantize.exe` 及全部 `ggml*.dll` / `llama*.dll` 等依赖；
- 训练：`python_env/`、`heavy_worker.py`、`heavy_task.py`；
- 合法的 `runtime_manifest.json`。

状态文件记录所选文件夹的**绝对路径**：

```text
%LOCALAPPDATA%\fmzoz\configs\real_runtime.json
```

状态说明：

| 硬件 | 真实引擎 DLC | 横幅 |
| --- | --- | --- |
| 不达标 | 任意 | 黄色演示模拟模式 |
| 达标 | 未导入 | ⚠️ 检测到您的硬件可以运行真实任务，请先下载安装引擎包 |
| 达标 | 路径已失效 | ⚠️ 原引擎路径已被删除，状态已重置为未安装 |
| 达标 | 已就绪（纯量化 DLC） | 🟢 真实引擎已就绪，将执行真实任务 |
| 达标 | 已就绪（全能 DLC） | 🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练 |

![真实引擎就绪状态](v1_runtime_ready.png)

- 如果直接选择 `C:\` 这类盘符根目录，会提示
  **“请选择解压后的引擎包文件夹”**；
- 如果全能 DLC 缺任一组件，会弹窗：
  **“全能 DLC 缺少核心组件：llama-quantize.exe / python_env/python.exe / heavy_worker.py / heavy_task.py”**；
- 普通 DLC 文件夹缺少核心组件时，会弹窗通用导入失败提示；
- 如果记录的引擎路径后来被删除，软件会自动清空状态并降级为“未导入”；
- 界面下方固定提示：
  **“💡 为什么需要导入？为了保持主程序轻量，重型训练引擎（约数 GB）以 DLC 形式独立提供。”**
- DLC 就绪后，量化器会选择 F16 GGUF，调用 DLC 内的
  `llama-quantize.exe`，并把 stdout/stderr 逐行实时写入终端；
- V2.3.1 的全能 DLC 同时提供真实 GGUF 量化、指令/LoRA、蒸馏、剪枝、
  全量微调与向量微调；缺少 DLC 组件或任务依赖时会明确中文报错，不会回退 Mock；
- 全能 DLC 体积较大，不随主程序绿色包分发；用户需自行下载、
  完整解压后导入 `FMzoz_DLC_AllInOne_V2.3.1` 目录。

![蒸馏缺少重型 DLC 错误提示](v230_distill_error.png)

### 3.14 制作自己的 DLC

完整规范见项目内 **`docs/DLC_GUIDE.md`**。要点：

```text
FMzozEngineDLC/
├─ runtime_manifest.json
├─ llama-quantize.exe
├─ python_runtime/
│  └─ python.exe
└─ README_DLC.txt
```

- 必须包含 `llama-quantize.exe` 或 `python_runtime/`；
- 必须包含 `runtime_manifest.json`，其中 `version` 与
  `components` 不能为空；
- V2.3.1 推荐全能 DLC：`type: "all_in_one"`、`capabilities` 同时含
  `quantize` 和 `train`，并同时放置量化工具、`python_env/`、
  `heavy_worker.py`、`heavy_task.py`；详细结构见 `DLC_GUIDE.md` 和
  `Heavy_DLC_Guide.md`；
- 打包含义顶层文件夹，用户解压后选择该文件夹导入；
- 发布时建议附 SHA256，注意 PyTorch / CUDA / llama.cpp 的许可证。

联调测试包可直接生成：

```powershell
.\.venv\Scripts\python.exe scripts\make_dlc_test_pack.py
```

输出：

```text
dist\FMzoz_v2.3.2_win64_engine_DLC_Test.zip
```

该测试包内是假的 `llama-quantize.exe` 与假 `python_runtime/`，
只用于验证“导入成功 → 绿字状态”，不能执行真实量化或训练。

### 3.15 全能 / 重型训练引擎 DLC

全能 DLC 根目录同时包含：

```text
python_env/
heavy_worker.py
heavy_task.py
llama-quantize.exe
```

FMzoz 会根据 manifest 识别全能 DLC，并同时启用真实量化与五类真实训练。
如果只有 `python_env/` + `heavy_worker.py`，则识别为纯重型训练 DLC。
也兼容旧名 `trainer_worker.py` 以及：

```text
python_env/heavy_worker.py
python_env/trainer_worker.py
heavy_worker.py
trainer_worker.py
```

如果普通重型 DLC 的 worker 完全缺失，主程序会自动复制一份 `heavy_worker.py`
到 DLC 根目录；全能 DLC 缺 worker 或 `heavy_task.py` 会在导入时明确报错。

V2.3.1 的重型训练任务依赖：

- 指令/LoRA、蒸馏、全量微调：torch、transformers、peft、datasets、accelerate；
- 剪枝：torch、transformers；可选 `neural-compressor`；
- 向量微调：torch、transformers、datasets、accelerate、sentence-transformers
  （自动带 scipy、scikit-learn）。

导入时会执行：

```powershell
DLC\python_env\python.exe -c
"import torch; import transformers; print(torch.cuda.is_available())"
```

- 输出 `True`：torch/transformers/CUDA 可用；
- 输出 `False`：环境可用但 CUDA 不可用；
- 报错：全能 DLC 显示“全能 DLC 环境校验失败”，普通重型 DLC 显示
  “重型训练环境校验失败”。

硬件达标且环境通过时，顶部显示：

- 全能 DLC：
  **“🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”**
- 纯重型 DLC：
  **“🟢 重型训练引擎就绪，硬件已达标，可执行蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”**

导入按钮旁会提示：

> 请确保你下载的 DLC 包含对应的重型引擎（量化版仅几 MB，训练版约数 GB）

重型 DLC 构建方法（嵌入版 Python、pip、CUDA wheel、peft、
`heavy_worker.py`、打包命名）见
[Heavy_DLC_Guide.md](Heavy_DLC_Guide.md)。

> 3050Ti 4GB 属于低配，导入成功也不会显示顶部绿色“重型训练引擎就绪”；
> 只会显示导入成功的按钮/状态，顶部仍是演示模式。

### 3.16 卸载真实引擎与路径自检

已安装引擎时，导入按钮右侧会出现：

**「⏏️ 卸载引擎」**

点击后弹出二次确认：

> 确定要卸载当前的真实引擎吗？卸载后，实验室功能将恢复为演示模拟模式。（您的 DLC 文件不会被删除）

- 点 **Yes**：只解除软件的挂载状态；
  - `real_runtime.json` 写成 `not_installed`；
  - 不删除 DLC 文件夹；
  - 导入按钮恢复，绿色横幅消失；
- 点 **No**：保持现状。

![卸载引擎按钮](v1_runtime_unload.png)

![卸载二次确认](v1_runtime_unload_confirm.png)

每次启动或进入实验室，软件都会自检记录路径：

- 如果 DLC 文件夹被移动/删除，自动标记 `path_missing`；
- 顶部显示黄色：
  **“⚠️ 检测到之前的真实引擎路径已失效，已自动为您卸载。请重新导入 DLC。”**
- 该提示会保持到重新导入，不会刷新一次就消失。

### 3.17 实验室模型扫描进度

进入以下页面时，模型库扫描会在后台进行：

- 模型蒸馏
- 模型剪枝
- 全量微调
- 向量微调
- 指令微调

页面顶部显示：

> 正在扫描本地模型，请稍候…

并出现一条不定进度条。此时页面仍可正常显示，不再是“点了没反应”的假死状态。扫描完成后，模型下拉框会自动填充。

![实验室模型扫描进度](v1_lab_model_scan.png)

扫描期间重复切换模块不会重复开线程；扫描结束后进度条自动隐藏。

### 3.18 真实量化与 DLC 组件清单

当 DLC 包含 `llama-quantize.exe` 时，量化页会使用真实模式。命令固定为：

```text
llama-quantize.exe input.gguf output.gguf Q4_K_M
```

- 支持从 DLC 根目录、`bin/`、`llama.cpp/`、`tools/`、`runtime/` 解析 exe；
- stdout/stderr 合并后逐行显示在实验室终端；
- 可随时中止，进程会被终止；
- 返回码非 0 时报告真实错误；
- 成功后校验输出文件存在、大小合理且以 `GGUF` 开头；
- 成功后自动刷新本地模型库与对话/工具集模型列表；
- 量化页先选择 **输入目录**，再点击 **扫描目录**；有效权重进入
  **本地模型** 下拉框。输入目录会记住到下一次打开；
- 扫描只遍历该输入目录，并按 GGUF / Safetensors / PyTorch 文件头过滤，
  普通 `.bin`、损坏文件和 `ggml-vocab-*.gguf` 不会出现在模型列表。

如果硬件达标、DLC 已挂载但缺少 `llama-quantize.exe`，界面会明确报错，
不会用 Mock 伪造成功。

实验室顶部会显示当前 DLC：

```text
📦 已安装 DLC  v2.1.0
组件：llama.cpp、python_runtime、torch、transformers、peft、bitsandbytes、cuda
支持：真实 GGUF 量化、Python 转换/训练环境、PyTorch、Transformers、LoRA/微调...
```

![DLC 组件清单](v2_dlc_components.png)

![真实量化日志](v2_real_quantize_logs.png)

### 3.19 强制真实模式（V2.1.1）

默认情况下，低配机器会自动使用 Mock 演示。若你确认要尝试真实任务：

1. 打开 **设置 → 实验室设置**；
2. 勾选 **关闭实验室模拟（强制真实模式）**；
3. 点击 **保存设置**，无需重启，实验室横幅会立即变成：
   **“⚠️ 已开启强制真实模式：实验室将尝试真实执行，低配电脑可能失败，请谨慎使用。”**
4. 进入实验室，选择模型与输出目录，点击开始。

行为说明：

- 硬件不足（例如 4 GB 显存）且所需 DLC 组件齐全时，开始前会弹出确认框：
  **“检测到当前硬件配置可能不足以运行真实任务（如显存 4GB），继续可能导致卡顿、失败或内存溢出。是否强行继续？”**
  按钮为 **强行继续 / 取消**，默认按钮是“取消”；
- 缺少 `llama-quantize.exe` 时会弹出错误：
  **“缺少 llama-quantize.exe，请导入对应 DLC 后再试。”**，不会自动回 Mock；
- 缺少重型训练 DLC（`python_env / heavy_worker.py`，兼容 `trainer_worker.py`）时
  会弹出相应的组件缺失错误；
- 硬件达标时不弹确认框，直接按真实模式执行。

当前真实后端接通情况（V2.3.2）：全能 DLC 同时提供量化 `llama-quantize.exe`；
指令/LoRA、蒸馏、剪枝、全量微调、向量微调均使用重型训练 DLC 的
`python_env\python.exe` 执行 `heavy_worker.py`。真实的 transformers + peft +
datasets 训练、教师-学生蒸馏、`torch.nn.utils.prune` 剪枝、
`transformers.Trainer` 全量微调、`sentence-transformers` 向量微调均已接通。
缺少组件或任务依赖时，强制模式会明确中文报错，绝不会悄悄退回 Mock。
重型 DLC 的依赖版本组合与训练步骤见 3.11、3.15 和
`docs/Heavy_DLC_Guide.md`。

![设置页强制真实开关](v2_settings_force_real.png)

![强制真实模式横幅](v2_force_real_banner.png)

![低配强制真实量化日志](v2_real_quantize_force_logs.png)

### 3.20 实验室紧急卡死制动（V2.3.2）

**默认开启**。真实量化或训练子进程在 120 秒内没有任何 stdout/stderr 输出时，
软件认为它可能卡死，会自动安全中断，避免界面或电脑失去响应。

设置位置：

1. 打开 **设置 → 实验室设置**；
2. 找到 **“实验室紧急卡死制动（推荐开启）”**，默认已勾选；
3. 关闭它会立即生效，但下一次真实任务将不再自动中断；适合配置充足但担心
   偶发卡顿导致任务被误中断的用户；
4. 点击 **保存设置** 后无需重启，后续实验室任务使用新设置。

触发时的终端提示：

```text
检测到任务超过 120 秒无输出，正在尝试安全中断…
```

随后会先 `terminate()` 子进程，等待数秒；仍存活则强制结束进程树，并清理
监测线程与输出读取线程。任务结果会标记失败：

```text
任务因疑似卡死已被紧急制动中断：检测到任务超过 120 秒无输出
```

- 只有“静默”才触发；持续输出步数/日志的长任务不会因总时长被误杀；
- 关闭制动后不会创建监测线程，终端只提示：
  `紧急制动已关闭，任务将等待至自行结束或手动中止`；
- 原有“中止”按钮始终可用，可手动立即终止子进程；
- 制动触发后按钮会恢复可点击，worker 会被清理，不会残留僵尸线程。

![设置页紧急卡死制动开关](v232_settings_emergency_brake.png)

![紧急制动终端提示](v232_emergency_brake_logs.png)

---

## 4. 常见问题（FAQ）

### 4.1 杀毒软件/Windows Defender 报毒怎么办？

由于个人开发者未购买商业数字签名证书，Windows Defender / 360 可能误报。
请添加信任，或点击“更多信息 → 仍要运行”；只从可信来源获取压缩包。

这是 PyInstaller 打包程序和 `llama.dll` 常见的**误报**，不是病毒。

1. 只从你信任的来源获取 zip，不要用来路不明的“破解版”；
2. 在杀毒软件里把 **整个 FMzoz 文件夹**加入信任/排除；
3. 不要长期关闭杀毒软件；
4. 如果文件已被隔离，先恢复文件，再重新解压；
5. 仍不放心：把 `FMzoz.exe` 上传到
   [VirusTotal](https://www.virustotal.com/) 查看多引擎结果，或提交给杀毒厂商误报分析。

### 4.2 提示缺少 VC++ 运行库 / `DLL load failed`

说明 Windows 缺少 Microsoft Visual C++ 运行库，或 `llama.dll` 被拦截。
现在软件会在启动时主动检测并提示；可以点“仍然启动”强行进入，但 AI 推理可能失败。

1. 安装 **Microsoft Visual C++ 2015-2022 Redistributable (x64)**：
   <https://aka.ms/vs/17/release/vc_redist.x64.exe>
2. 安装后重启电脑；
3. 确认解压完整（`_internal\llama_cpp\lib\llama.dll` 存在）；
4. 检查杀毒软件是否隔离了 DLL。

### 4.3 模型下载不动 / 一直 0%

按顺序试：

1. **设置 → 下载源**：切到 **ModelScope（魔搭社区）** 或
   **国内加速（hf-mirror.com）**，保存后重新下载；
2. 检查磁盘剩余空间（7B 模型约 4–5 GB，14B 约 9 GB）；
3. 取消后重新点下载，软件会从 `.part` 断点续传；
4. 关闭代理/VPN 再试，或反过来开启代理；
5. 多次失败且文件损坏：删除该目录下的 `.part` 文件再重新下载；
6. 公司网络/校园网可能拦截模型站点，换手机热点测试。

### 4.4 模型列表是空的

- 确认下载已完成（不是 `.part`）；
- 点 **本地模型库 → 刷新**；
- 点 **导入本地模型**，选择你存放 GGUF 的文件夹；
- 检查 **设置 → 模型存储路径** 是否指向模型所在目录；
- 模型库、对话体验、工具集共用同一套有效 GGUF 过滤；刷新模型库或重新导入具体
  模型文件夹后，对话和工具集的下拉框会自动同步。

### 4.5 模型加载失败 / 显存不足

- 如果加载前弹出 **“这个模型很可能跑不动”**，优先点 **退出加载**，
  换 Q4_K_M / Q3_K_M 等更小的量化；点 **继续加载** 仍可能卡死；
- 换更小的量化：Q4_K_M → Q3_K_M → Q2_K；
- 关闭游戏、浏览器硬件加速、录屏等占显存程序；
- 确认模型文件完整（重新下载）；
- 绿色版默认 CPU，速度慢但不容易爆显存；GPU 版才需要关注显存。

### 4.6 回答乱码 / 不按对话格式

- 确认下载的是 **Instruct / Chat** 模型，而不是 base 模型；
- 有些模型没有 chat template，软件会退化为朴素格式，效果会差一些；
- 换 Qwen2.5-Instruct 系列通常最稳。

### 4.7 双击没反应 / 一闪而过

1. 确认是**解压后**运行，不是压缩包内；
2. 用 `debug.bat`（源码版）或查看日志：
   `%LOCALAPPDATA%\fmzoz\logs\fmzoz.log`；
3. 安装 VC++ 运行库；
4. 路径尽量短，避免 OneDrive 占位文件/超长中文路径；
5. 仍然失败：把日志最后 50 行发给维护者。

### 4.8 怎么彻底重置软件？

关闭 FMzoz，删除：

```text
%LOCALAPPDATA%\fmzoz
```

这会清除设置和日志，但**不会删除模型文件**。模型在设置里显示的模型目录
（例如 `D:\FMzoz_Models`），需要的话手动删除。

### 4.9 全网搜索失败 / 一直转圈

1. 先确认电脑能打开 `https://hf-mirror.com` 和 `https://modelscope.cn`；
2. 检查代理/VPN；公司网络可能拦截 Hugging Face；
3. 换一个更短的关键词，例如从 `Qwen3 8B GGUF` 改成 `qwen`；
4. 提示 **“网络请求失败，请稍后再试”** 时，等几十秒再按回车重试；
5. 加载更多失败时，点列表底部的 **“加载失败，点击重试”**，不会丢掉已经加载的模型；
6. 如果反复提示 HuggingFace 失败，源码版可双击项目里的
   `scripts\fix_network.bat`，它会自动测试镜像/官方站/魔搭并选择可用端点；
   也可以在命令行运行：

   ```powershell
   .\.venv\Scripts\python.exe scripts\network_doctor.py --fix
   ```

   脚本会保留你的模型目录与导入目录，只调整下载源；修复后重启 FMzoz。
7. 只想用内置模型时，把下拉框切回 **本地推荐** 即可，不需要联网。

### 4.10 关闭时提示“模型正在加载/生成”

这是保护机制：加载/生成线程还没结束，强制关闭可能导致崩溃。
等几秒再关，或先点 **停止** 再关闭。

### 4.11 桌面没有 FMzoz 快捷方式

- 打包版首次启动会在后台静默创建 `FMzoz - 本地AI模型部署工具.lnk`；
- 公司电脑可能禁止写桌面，创建失败不会报错，也不影响软件使用；
- 可以手动右键 `FMzoz.exe` → **发送到 → 桌面快捷方式**；
- 如果快捷方式图标是空白的，右键快捷方式 → 属性 → **更改图标**，
  选择 `FMzoz.exe` 即可。

### 4.12 出现“发生了一点小意外”怎么办？

这是未捕获异常的兜底弹窗，说明软件某处出了问题，但日志已经保存好了：

![中箭异常弹窗](v1_crash_dialog.png)

1. 点 **《按钮》** 会自动打开
   `%LOCALAPPDATA%\fmzoz\logs\fmzoz.log`；
2. 把日志最后 50 行复制发给开发者；
3. 点 **《退出》** 优雅退出；
4. 重新启动软件；如果同一操作反复触发，请附上操作步骤。

---

## 5. 数据与隐私

- 默认“本地 GGUF”模式下，对话、模型加载、推理全部在本机完成，**不会上传聊天内容**；
- 只有“全网搜索”“下载模型”“检查更新/访问模型仓库”会联网；全网搜索只发送关键词；
- 如果主动切换到 **云端 API**，当前对话消息（含系统提示）会发送到您填写的云端服务商；
  这是云端推理的必要条件，请先阅读对应服务商的隐私政策；
- 云端 API Key 保存在本机 `settings.json`（Base64 混淆），不会写入日志；
- 配置文件：`%LOCALAPPDATA%\fmzoz\configs\settings.json`；
- 日志：`%LOCALAPPDATA%\fmzoz\logs\fmzoz.log`；
- 模型权重不随软件分发，模型许可证由模型作者决定，下载前请阅读并在弹窗中确认。

---

## 6. 系统要求

- Windows 10 / 11 **64 位**（不支持 32 位、ARM64 绿色版）；
- 建议 8 GB 以上内存；
- 至少 5–10 GB 空闲磁盘（取决于模型）；
- 可选：NVIDIA 显卡 + 较新驱动（GPU 加速需要另装 CUDA/Vulkan wheel）；
- 绿色版无需 Python；源码版需要 Python 3.10+。

---

## 7. 获取帮助

反馈问题时请附上：

1. FMzoz 版本（关于页显示 **V2.3.2**）；
2. Windows 版本、CPU、显卡、内存；
3. 操作步骤和完整报错截图；
4. `%LOCALAPPDATA%\fmzoz\logs\fmzoz.log` 的最后 50 行。

> 本手册对应 V2.3.2。后续版本界面若有调整，以软件内实际界面为准。

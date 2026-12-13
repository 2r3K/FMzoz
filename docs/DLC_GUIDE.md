# FMzoz 真实引擎 DLC 制作规范

> 适用版本：FMzoz V2.0.0  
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
FMzoz_v2.0.0_win64_engine_DLC.zip
FMzoz_v2.0.0_win64_engine_DLC_Test.zip
```

`_Test` 后缀仅用于 UI 联调，不能用于真实生产。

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
│  └─ python.exe
├─ trainer_worker.py            # 重型训练工作单元（与 python_env 配套）
├─ runtime/                     # 可选：嵌套结构，也支持
│  ├─ runtime_manifest.json
│  └─ llama-quantize.exe
└─ README_DLC.txt               # 建议
```

用户导入时选择的是 **`FMzozEngineDLC` 这一层文件夹**，不是压缩包本身，
也不是盘符根目录。

## 4. 必须包含的组件

### 4.1 核心组件（至少一个）

- `llama-quantize.exe`：真实 GGUF 量化；
- `python_runtime/`：轻量转换运行时；
- `python_env/` + `trainer_worker.py`：重型训练 DLC。

如果只做量化，可以只放 `llama-quantize.exe`；如果只做训练，可以只放
`python_env/` 与 `trainer_worker.py`。两者都有时，功能最完整。

重型训练 DLC 的构建（嵌入版 Python、pip、torch/CUDA、peft）见
[Heavy_DLC_Guide.md](Heavy_DLC_Guide.md)。

### 4.2 `runtime_manifest.json`（必须）

DLC 根目录（或 `runtime/` 子目录）必须包含
`runtime_manifest.json`。

最小示例：

```json
{
  "name": "FMzoz Real Engine DLC",
  "version": "2.0.0",
  "components": [
    "llama.cpp",
    "llama-quantize",
    "python_runtime",
    "torch",
    "transformers",
    "peft",
    "bitsandbytes"
  ]
}
```

字段说明：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `name` | 否 | 显示名称，默认 `FMzoz Real Engine DLC` |
| `version` | **是** | DLC 版本号，不能为空 |
| `components` | **是** | 非空字符串数组，列出实际组件 |
| `description` | 否 | 备注 |

校验规则：

- 缺少 `runtime_manifest.json`：拒绝导入；
- JSON 损坏：拒绝导入；
- 缺少 `version`：拒绝导入；
- 缺少 `components` 或数组为空：拒绝导入；
- 选择盘符根目录（如 `C:\`）：拒绝并提示
  “请选择解压后的引擎包文件夹”。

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
  -DestinationPath "D:\DLC_Build\FMzoz_v2.0.0_win64_engine_DLC.zip" `
  -CompressionLevel Optimal
```

注意：

- 压缩包内保留 `FMzozEngineDLC` 顶层文件夹；
- 不要额外套两层相同目录；
- 不要在压缩包里直接运行任何东西；
- 用户需要先完整解压，再在实验室选择文件夹。

### 5.3 大小与分卷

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
dist\FMzoz_v2.0.0_win64_engine_DLC_Test.zip
```

测试包包含：

- 假 `llama-quantize.exe`（占位字节，不可执行）；
- 假 `python_runtime/python.exe`；
- 合法 `runtime_manifest.json`；
- `README_DLC_TEST.txt`。

它只用于验证“导入成功 / 绿字状态”，**不能执行真实量化或训练**。

## 7. 导入步骤

1. 解压 `FMzoz_vX.X.X_win64_engine_DLC.zip`；
2. 打开 FMzoz → 实验室；
3. 点击 **📂 导入真实引擎 (DLC)**；
4. 选择解压后的 `FMzozEngineDLC` 文件夹；
5. 等待“正在校验引擎完整性...”；
6. 成功后横幅变为绿色：
   **“🟢 真实引擎已就绪，将执行真实任务”**。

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

V2.0.0 已接通 DLC 导入与真实 GGUF 量化。

蒸馏、剪枝、全量微调、向量微调、指令微调仍为 Mock/接口骨架；
后续 DLC 可提供 Python 训练适配器，再逐步切换为真实训练。
在适配器完成前，实验室不会把 Mock 结果伪装成真实训练成功。

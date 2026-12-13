# 第三方组件与许可证声明（Third-Party Notices）

- 审计日期：2026-12-07（R-1 处置完成）
- 审计环境：Windows 11 / Python 3.12.10 / 项目 `.venv`
- 适用产品：FMzoz（闭源商业销售）
- 本文件是许可证审查的唯一事实来源：**新增依赖必须先登记于此，才能合入代码**。

> 本文件为工程合规记录，不构成法律意见。重大商业发布前建议由法务复核。

## 0. 变更记录

| 日期 | 变更 |
| --- | --- |
| 2026-12-07 | 引入 `huggingface_hub 2.6.0`（Apache-2.0）实现下载模块；审计其全部传递依赖，均为宽松许可，无 GPL/AGPL/SSPL。 |
| 2026-12-07 | 下载链路与断点续传 UI 完成；新增 PyInstaller 打包流程（GPLv2 + 官方例外，仅构建期/引导器），产物排除 QtDesigner、QtNetwork 等未使用模块。 |
| 2026-12-07 | 引入 `modelscope 1.40.3` 与 `requests 2.34.2`（均 Apache-2.0）实现魔搭下载源；`certifi`（MPL-2.0）为传输证书依赖，按文件级使用。 |
| 2026-12-07 | 引入 `llama-cpp-python 0.3.38`（MIT）与 `llama.cpp`（MIT）实现本地 GGUF 推理；预编译 Windows CPU wheel，不要求 CMake/VS。新增 `numpy` / `diskcache` / `jinja2` / `MarkupSafe` 四个宽松许可传递依赖。 |

## 1. 运行时依赖（当前状态）

| 包 | 版本 | 许可证（元数据） | 用途 | 商用结论 |
| --- | --- | --- | --- | --- |
| PySide6-Essentials | 6.12.1 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | GUI（QtCore / QtGui / QtWidgets） | 可用（走 LGPLv3 + 义务） |
| shiboken6 | 6.12.1 | LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only | PySide6 绑定层 | 可用（LGPLv3 + 义务） |
| psutil | 7.2.2 | BSD-3-Clause | 系统信息 | 可用 |
| huggingface_hub | 2.6.0 | Apache-2.0 | 模型下载（list_repo_files / hf_hub_download） | 可用 |
| modelscope | 1.40.3 | Apache-2.0 | 魔搭仓库文件列表与元数据 | 可用 |
| modelscope-hub | 0.7.3 | Apache-2.0 | 魔搭 SDK 的传输/仓库层 | 可用 |
| requests | 2.34.2 | Apache-2.0 | 魔搭公开直链下载（Range 续传） | 可用 |
| urllib3 | 2.8.0 | MIT | requests 传输层 | 可用 |
| certifi | 2026.11.20 | MPL-2.0 | TLS 根证书（文件级使用） | 可用 |
| cryptography | 51.0.1 | Apache-2.0 OR BSD-3-Clause | modelscope-hub 依赖 | 可用 |
| cffi | 2.1.1 | MIT-0 | cryptography 依赖 | 可用 |
| pycparser | 3.12 | BSD-3-Clause | cffi 依赖 | 可用 |
| charset-normalizer | 3.5.3 | MIT | requests 依赖 | 可用 |
| httpx2 / httpcore2 | 2.18.0 | BSD-3-Clause | hub 的 HTTP 传输层 | 可用 |
| h11 | 0.16.0 | MIT | HTTP/1.1 解析 | 可用 |
| anyio | 4.16.0 | MIT | 异步 I/O | 可用 |
| click | 8.5.1 | BSD-3-Clause | hub CLI 依赖（未直接调用） | 可用 |
| truststore | 0.10.5 | MIT | TLS 证书信任 | 可用 |
| hf-xet | 1.8.0 | Apache-2.0 | Xet 传输后端 | 可用 |
| fsspec | 2026.9.0 | BSD-3-Clause | 文件系统抽象 | 可用 |
| filelock | 4.3.3 | MIT | 缓存锁 | 可用 |
| PyYAML | 6.0.4 | MIT | hub 配置解析 | 可用 |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | 进度条基类（本模块注入子类） | 可用（文件级 copyleft） |
| typing_extensions | 4.16.0 | PSF-2.0 | 类型兼容层 | 可用 |
| idna | 3.21 | BSD-3-Clause | 域名编码 | 可用 |
| llama-cpp-python | 0.3.38 | MIT | 本地 GGUF 推理的 Python 绑定 | 可用 |
| llama.cpp（wheel 内 DLL） | 随 0.3.38 | MIT | GGUF 加载 / token 生成 / 后端 | 可用 |
| numpy | 2.5.5 | BSD-3-Clause | llama_cpp 的数组与采样 | 可用 |
| diskcache | 5.6.3 | Apache-2.0 | llama_cpp 的 prompt cache | 可用 |
| jinja2 | 3.1.6 | BSD-3-Clause | 模型 chat template 渲染 | 可用 |
| MarkupSafe | 3.0.4 | BSD-3-Clause | jinja2 依赖 | 可用 |
| pypdf | 7.3.1 | BSD-3-Clause | 本地知识库 PDF 文本提取（纯 Python） | 可用 |

### 已移除组件（禁止再安装 / 禁止打包）

| 包 | 移除原因 |
| --- | --- |
| PySide6（元包） | 通过依赖聚合拉入 Addons，间接引入 GPLv3-only 模块 |
| PySide6-Addons | 含 Qt Charts、Qt Data Visualization、Qt Graphs、Qt Quick 3D、Qt HTTP Server、Qt Network Authorization、Qt Canvas Painter、Qt Virtual Keyboard 等 GPLv3-only 模块 |
| PySide6-WebEngine | 本产品不使用（约 132 MB），LGPLv3 但无必要 |
| PySide6-Pdf | 本产品不使用 |

## 2. 开发期依赖（不随产品分发）

| 包 | 版本 | 许可证 | 用途 |
| --- | --- | --- | --- |
| pytest | 9.2.0 | MIT | 测试运行器 |
| pluggy / iniconfig | 1.7.0 / 2.3.1 | MIT | pytest 依赖 |
| Pygments | 2.21.0 | BSD-2-Clause | pytest 输出着色 |
| colorama | 0.4.6 | BSD | Windows 终端着色 |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause | 版本处理 |
| pip | 26.3 | MIT | 包管理器 |
| PyInstaller | 6.22.3 | GPL-2.0-or-later WITH bootloader-exception | 打包工具；引导器嵌入 exe，官方例外允许闭源分发 |
| pyinstaller-hooks-contrib | 2026.10 | Apache-2.0 / GPL-2.0（构建期） | PyInstaller 钩子，不随产物分发 |
| pefile | 2024.8.26 | MIT | 读取 PE 资源（构建期） |
| altgraph | 0.17.5 | MIT | 依赖图（构建期） |
| pywin32-ctypes | 0.2.3 | BSD-3-Clause | Windows API 绑定（构建期） |

## 3. PySide6 专项审计（关键风险）

### 3.1 已核实的事实

1. `pip install PySide6` 会安装 5 个 wheel：`PySide6`、`PySide6_Essentials`、`PySide6_Addons`、
   `PySide6_WebEngine`、`PySide6_Pdf`。元包本身不含代码，只是依赖聚合。
2. 这些 wheel 的 `METADATA` 都写 `License-Expression: LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`，
   这是 **PySide6 绑定层**的许可；**Qt 内部各模块另有自己的许可**，wheel 元数据无法反映。
3. Qt 官方许可页（https://doc.qt.io/qt-6/licensing.html）明确列出**仅 GPLv3 可用**的模块：
   Qt Canvas Painter、Qt CoAP、Qt Graphs、Qt GRPC、Qt HTTP Server、Qt Lottie Animation、Qt MQTT、
   Qt Network Authorization、Qt Qml Compiler、Qt Quick 3D、Qt Quick 3D Physics、Qt Quick Timeline、
   Qt Virtual Keyboard、Qt Wayland Compositor。
4. Qt Charts 与 Qt Data Visualization 的官方文档同样写明：仅商业许可 + GPLv3（无 LGPL 选项），
   两者自 Qt 6.10 起已废弃，由 Qt Graphs 取代（Qt Graphs 也在 GPLv3 名单内）。
5. 本项目源码只 import `PySide6.QtCore` 与 `PySide6.QtWidgets`（LGPLv3），未接触任何 GPLv3 模块。

### 3.2 风险与处置

- **R-1（P0）— 已关闭（2026-12-07）**：`requirements.txt` 已由 `PySide6` 改为 `PySide6-Essentials`；
  Addons / WebEngine / Pdf 已从 venv 卸载；安装目录内已无 `Qt6Charts.dll`、`Qt6DataVisualization*.dll`、
  `Qt6Graphs*.dll`、`Qt6Quick3D*.dll`、`Qt6VirtualKeyboard*.dll` 等文件。
  新增了两道自动防线：
  - `tests/test_license_policy.py::test_requirements_do_not_use_pyside6_meta_package`
  - `tests/test_license_policy.py::test_installed_pyside6_has_no_gpl_only_modules`
- **R-2（P1）— LGPLv3 义务落地**：随包附 LGPLv3 全文、本声明与 Qt 版权信息；Qt DLL 保持独立可替换；
  不改动 Qt / PySide6 / shiboken6 源码；"关于"页提供许可查看入口。
- **R-3（P2）— 若将来需要图表 / 3D / 虚拟键盘**：只能购买 Qt 商业许可，
  或改用 MIT / Apache 许可的替代方案（如 Dear PyGui、WebView + 前端框架）。
- **R-4（P2）— QtDesigner**：`PySide6-Essentials` 仍自带 `QtDesigner.pyd`（Qt Designer 属 Qt 工具，
  GPLv3 + Qt GPL Exception 1.0）。本产品不使用，`build.py` 已用
  `--exclude-module PySide6.QtDesigner` 排除，并在打包结束时自动检查产物内不存在该文件。

### 3.3 LGPLv3 合规要点（给发布流程）

- 动态链接（Python 扩展模块 / 独立 DLL），不做静态链接。
- 不修改 LGPL 库源码；若必须修改，修改部分需以 LGPLv3 开源。
- 提供"可替换"能力：Qt 运行时以独立 DLL 目录随包分发，用户可自行替换。
- 保留版权声明、LGPLv3 许可证文本，并在"关于"页提供查看入口。
- 不用 Qt 商标暗示背书。

## 4. 下载模块依赖（已引入并审计）

`huggingface_hub 2.6.0` 及其传递依赖，2026-12-07 复核：

| 包 | 版本 | 许可证 | 备注 |
| --- | --- | --- | --- |
| huggingface_hub | 2.6.0 | Apache-2.0 | list_repo_files / hf_hub_download |
| httpx2 / httpcore2 | 2.18.0 | BSD-3-Clause | hub 2.x 的 HTTP 传输层 |
| h11 | 0.16.0 | MIT | HTTP/1.1 解析 |
| anyio | 4.16.0 | MIT | 异步 I/O |
| click | 8.5.1 | BSD-3-Clause | hub CLI |
| truststore | 0.10.5 | MIT | TLS 信任 |
| hf-xet | 1.8.0 | Apache-2.0 | Xet 传输后端 |
| fsspec | 2026.9.0 | BSD-3-Clause | 文件系统抽象 |
| filelock | 4.3.3 | MIT | 缓存锁 |
| PyYAML | 6.0.4 | MIT | 配置解析 |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | 进度条，本模块注入子类 |
| typing_extensions | 4.16.0 | PSF-2.0 | 类型兼容 |
| idna | 3.21 | BSD-3-Clause | 域名编码 |

结论：全部为 Apache-2.0 / MIT / BSD / MPL-2.0（文件级）/ PSF，**无 GPL / AGPL / SSPL**。
若升级 hub 引入新传递依赖，必须重新跑 `pytest tests/test_license_policy.py` 并更新本表。

## 5. 本地推理模块依赖（2026-12-07 引入）

| 包 | 版本 | 许可证 | 用途 |
| --- | --- | --- | --- |
| llama-cpp-python | 0.3.38 | MIT | `LocalEngine` 的 `Llama` / `create_chat_completion` |
| llama.cpp | 随 wheel | MIT | 原生 `llama.dll` / `ggml*.dll` |
| numpy | 2.5.5 | BSD-3-Clause | llama_cpp 的数组、采样 |
| diskcache | 5.6.3 | Apache-2.0 | prompt cache |
| jinja2 | 3.1.6 | BSD-3-Clause | chat template |
| MarkupSafe | 3.0.4 | BSD-3-Clause | jinja2 依赖 |
| typing_extensions | 4.16.0 | PSF-2.0 | 类型兼容 |

- 默认分发的 wheel 是官方 **CPU-only** 构建（`llama_cpp_python-0.3.38-py3-none-win_amd64.whl`）。
- 用户可自行换装官方 CUDA / Vulkan wheel；它们仍是 MIT，但体积更大，需匹配驱动。
- `llama.cpp` 的 DLL 以独立文件形式随包分发，未修改源码，可替换。
- 模型权重不随包分发；GGUF 的许可证由模型作者决定，见第 6 节。

## 6. 模型权重与内容责任

- 仓库与安装包内禁止出现任何权重文件（`.gguf`、`.safetensors`、`.ckpt`、`.pt`、`.pth`、
  `.onnx`、`.h5`、`.bin` 等），由 `tests/test_license_policy.py` 强制拦截。
- 模型由用户经 `huggingface_hub` / `modelscope` 自行下载，其许可证（Llama Community License、Gemma Terms、
  Apache-2.0 等）由用户确认并承担义务；软件只提供元数据、传输与本地推理能力。
- 软件不对模型生成内容的合法性、准确性、版权合规性作任何保证；
  建议在安装包与"关于"页放置免责声明。
- 下载前应展示模型许可证摘要并要求用户显式同意（已实现：`requires_agreement` + UI 弹窗）。

## 7. 发布前检查清单

```powershell
# 1) 依赖只应有 Essentials（不得出现 PySide6 / Addons / WebEngine / Pdf）
.\.venv\Scripts\python.exe -m pip list --format=freeze

# 2) 安装目录不得残留 GPLv3-only 模块
Get-ChildItem .\.venv\Lib\site-packages\PySide6 |
  Where-Object { $_.Name -match 'Charts|DataVisualization|Graphs|Quick3D|VirtualKeyboard|HttpServer|NetworkAuth|CanvasPainter' }

# 3) 合规测试必须全绿
.\.venv\Scripts\python.exe -m pytest tests\test_license_policy.py -q

# 4) 打包产物不得含 QtDesigner / GPLv3-only Qt 模块（build.py 会自动检查并打印）
Get-ChildItem .\dist\FMzoz\_internal\PySide6 |
  Where-Object { $_.Name -match 'QtDesigner|Charts|DataVisualization|Graphs|Quick3D|VirtualKeyboard|HttpServer|NetworkAuth|CanvasPainter' }
```

## 8. 审计命令

```powershell
# 已安装分发的许可证元数据
python -c "import importlib.metadata as m; [print(d.metadata['Name'], d.version, '|', d.metadata.get('License-Expression') or d.metadata.get('License')) for d in m.distributions()]"

# wheel 实际内容（确认是否夹带 GPL 模块）
python -c "import zipfile,glob; [print(p, [n for n in zipfile.ZipFile(p).namelist() if 'Qt6Charts' in n or 'Qt6Quick3D' in n][:3]) for p in glob.glob('*.whl')]"
```
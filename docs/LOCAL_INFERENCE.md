# 本地推理方案评估与安装（Windows）

本文记录 FMzoz 为什么选 `llama-cpp-python`、预编译 wheel 怎么装、自动参数怎么算，
以及 Windows 上最常见的报错。对应实现：[`src/core/engine.py`](../src/core/engine.py)、
[`src/ui/widgets/chat_panel.py`](../src/ui/widgets/chat_panel.py)。

## 1. 结论

**首选：`llama-cpp-python 0.3.38` 官方预编译 CPU wheel（约 9.3 MB，MIT）。**

- 这是 llama.cpp 的 Python 绑定，直接读取 `.gguf`，无 PyTorch、无 transformers；
- 官方 wheel 是 `py3-none-win_amd64`，**不需要 CMake / Visual Studio / 编译**；
- 依赖只有 `numpy`、`diskcache`、`jinja2`、`typing-extensions`，都较小；
- 默认 CPU wheel 不包含 CUDA 后端，`llama_supports_gpu_offload()` 返回 False，
  本软件会明确显示“CPU 模式”，不会谎报 GPU 加速；
- 需要 GPU 时，换装官方 CUDA / Vulkan wheel 即可，**上层代码不用改**。

PyPI 上的 `llama-cpp-python` 只有源码包（sdist，约 79 MB），直接
`pip install llama-cpp-python` 会调用 CMake + MSVC 编译，这是 Windows 新手最常见的失败点。
所以 `requirements.txt` 使用固定版本的预编译 wheel 直链，而不是裸包名。

## 2. 方案对比

| 方案 | 体积 | 是否要编译 | GPU | 结论 |
| --- | --- | --- | --- | --- |
| **llama-cpp-python CPU wheel** | 9.3 MB | 否 | CPU | **默认，最稳、最轻** |
| llama-cpp-python CUDA wheel | 249–687 MB | 否 | NVIDIA CUDA | 可选，速度最好；体积大，需匹配驱动/CUDA |
| llama-cpp-python Vulkan wheel | 43 MB | 否 | NVIDIA/AMD/Intel | 可选，跨厂商；Vulkan 驱动需正常 |
| `ctransformers` | — | 部分 | 有限 | **淘汰**：长期不更新，Python 3.12 无可靠 wheel |
| `llama.cpp` 服务端二进制 | ~30 MB | 否 | 全后端 | 性能好，但要做进程守护/端口/退出清理，复杂度高 |
| Transformers + PyTorch | GB 级 | 否 | 有 | **不适合**：不是 GGUF，安装体积巨大 |
| Ollama | 外部安装 | 否 | 有 | 需要用户额外装软件，不适合内置体验 |

`llama-cpp-python` 是 MIT，llama.cpp 也是 MIT，符合本项目的许可证红线。
CUDA / Vulkan wheel 只是同一包的不同后端构建，不改变许可证。

## 3. 安装

### 3.1 默认 CPU 版（推荐）

项目 `vendor/` 目录已自带官方预编译 CPU wheel。在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` 中对应两行是：

```text
--find-links vendor
llama-cpp-python==0.3.38 ; sys_platform == "win32" and platform_machine == "AMD64"
numpy>=1.26
diskcache>=5.6
jinja2>=3.1
typing-extensions>=4.5
```

pip 会优先使用 `vendor/llama_cpp_python-0.3.38-py3-none-win_amd64.whl`，
**不会**去 PyPI 拉源码包，也不需要 CMake / Visual Studio。

wheel 的 SHA256 为
`8c6a06b7128cd9dff06e9c3d918e6a7a7f95b39554a1bec12e84537df9a4bdf4`。
如果要从网络重新下载（例如换了架构），可用同版本官方 GitHub 链接：

```powershell
.\.venv\Scripts\python.exe -m pip install ^
  "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl"
```

GitHub 慢时可用镜像（内容一致）：

```powershell
.\.venv\Scripts\python.exe -m pip install ^
  "https://hf-mirror.com/datasets/AIencoder/llama-cpp-wheels/resolve/main/windows/x86_64/cpu/0.3.38/llama_cpp_python-0.3.38-py3-none-win_amd64.whl"
```

安装后自检：

```powershell
.\.venv\Scripts\python.exe main.py --doctor
# 应看到 llama-cpp-python: 0.3.38
.\.venv\Scripts\python.exe -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"
# CPU wheel 输出 False
```

> `run.bat` 会检查 `PySide6, llama_cpp, numpy, diskcache, jinja2`，缺任何一个都会重新
> `pip install -r requirements.txt`，老用户升级后也能自动补齐。

### 3.2 可选：NVIDIA CUDA 版

确认已安装 NVIDIA 驱动；CUDA wheel 体积大，且要与驱动/CUDA 运行库匹配。
先卸载 CPU 版，再装 CUDA 版（示例，具体版本以官方 Release 为准）：

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y llama-cpp-python
.\.venv\Scripts\python.exe -m pip install ^
  "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu130/llama_cpp_python-0.3.37-py3-none-win_amd64.whl"
```

如果启动时提示缺少 `cudart64_*.dll` / `cublas64_*.dll`，安装对应版本的
**CUDA Runtime**（不是完整 CUDA Toolkit 也可以，视 wheel 而定）。
装好后 `llama_supports_gpu_offload()` 返回 True，软件会自动按显存分配层数。

### 3.3 可选：Vulkan 版（AMD / Intel / NVIDIA）

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y llama-cpp-python
.\.venv\Scripts\python.exe -m pip install ^
  "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38-vulkan/llama_cpp_python-0.3.38-py3-none-win_amd64.whl"
```

Vulkan 版约 43 MB，跨厂商，但依赖显卡驱动里的 Vulkan 运行时；老驱动可能加载失败。

## 4. 自动参数（小白不用懂）

`LocalEngine.load()` 会读 `HardwareInfo` 和 GGUF 元数据（`block_count` / `context_length`），
然后计算：

| 参数 | 规则 |
| --- | --- |
| `n_gpu_layers` | 显存足够（模型大小 ≤ 显存 × 70%）时 `-1`（全部层）；否则按 `block_count × 显存 × 70% ÷ 模型大小` 取整 |
| `n_ctx` | 默认 4096；可用内存 < 6 GB 或大模型 + 内存 < 12 GB 时 2048；不超过模型声明的上下文 |
| `n_threads` | 物理核心数；没有物理核心信息时取逻辑核心一半；上限 32 |
| `n_batch` | 512 |

例子：

- 4 GB 显存 + 4.4 GB 的 7B Q4（32 层）→ 约 **20 层**放显卡，其余 CPU；
- 16 GB 显存 + 4.4 GB 模型 → `-1`，**32 层全部**放显卡；
- 无 CUDA / CPU-only wheel → `n_gpu_layers=0`，纯 CPU，状态栏会写“CPU 模式”。

加载前会在后台线程解析 GGUF 头，**不会把整个权重读进内存**；只读元数据，通常毫秒级。

## 5. Windows 常见报错

1. **`DLL load failed while importing llama_cpp`**
   - 缺 **Microsoft Visual C++ 2015-2022 Redistributable (x64)**；
   - 或杀毒软件隔离了 `llama.dll` / `ggml.dll`；
   - 或 wheel 与 Python 架构不匹配（必须 64 位 Python）。
2. **`Illegal instruction` / 进程直接退出**
   - 预编译 CPU wheel 默认使用 AVX2；2013 年以前的 CPU 可能不支持。
     这类机器只能源码编译关闭 AVX，或换机器。
3. **GPU 版加载失败 / 显存不足**
   - 其他程序占用了显存；本软件已预留 30%，但仍可能不够；
   - 降低上下文、换更小量化，或换 CPU 版；
   - 笔记本双显卡要确认 llama.cpp 选中了独显。
4. **CPU wheel 显示“CPU 模式”**
   - 这是正确行为，不是 bug；CPU wheel 本来就没有 CUDA 后端。
5. **模型能加载但回答乱码 / 不遵循对话格式**
   - 模型可能是 base 而非 instruct，或 GGUF 的 chat template 缺失；
   - 本软件会检测 `tokenizer.chat_template`，缺失时退化为朴素的
     `user: ... / assistant:` 格式；建议下载带 `-Instruct` / `-Chat` 的模型。
6. **路径问题**
   - 已实测中文 + 空格路径可加载；仍建议避免超长路径 / OneDrive 按需下载占位文件。
   - 模型下载不完整（`.part` 未完成）会报 GGUF 损坏，重新下载即可。
7. **关闭窗口时正在加载**
   - 加载线程无法安全强杀；软件会等待最多 4 秒，未结束则阻止关闭并提示。
     生成中的关闭会先请求停止，再卸载模型。

## 6. 线程模型

- 加载：`_ChatLoadWorker(QThread)` → `LocalEngine.load()`；
- 推理：`_ChatGenerateWorker(QThread)` → `LocalEngine.generate()` 逐块 `chunk` 信号；
- UI 主线程只做控件更新，绝不直接调用 `Llama()` 或 `generate()`；
- `LocalEngine` 内部用锁串行化 load/unload/generate，避免两个线程同时碰 llama.cpp 对象；
- 停止按钮设置取消事件，当前 token 返回后立即停止；llama.cpp 本身不支持异步中断。

## 7. 许可证

| 组件 | 许可证 |
| --- | --- |
| llama-cpp-python | MIT |
| llama.cpp（wheel 内 DLL） | MIT |
| numpy | BSD-3-Clause |
| diskcache | Apache-2.0 |
| jinja2 | BSD-3-Clause |
| MarkupSafe | BSD-3-Clause |
| typing-extensions | PSF-2.0 |

模型权重不随软件分发，模型自身的许可证由用户确认。

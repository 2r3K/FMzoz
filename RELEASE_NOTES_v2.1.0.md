# FMzoz V2.1.0 — 真实 llama-quantize 与 DLC 组件清单

> **FMzoz - 本地AI模型部署工具**
>
> Windows 10/11 x64 · 绿色免安装 · Apache License 2.0

V2.1.0 把量化器从“演示模式”接到 DLC 内的真实 llama.cpp 工具链，并把
DLC manifest 的版本与组件清单直接展示在实验室里。

## 中文更新

### 真实 llama-quantize

```text
llama-quantize.exe input.gguf output.gguf Q4_K_M
```

- 自动从 DLC 根目录、`bin/`、`llama.cpp/`、`tools/`、`runtime/` 解析 exe；
- `subprocess.Popen` 合并 stdout/stderr，实时写入实验室终端；
- 读线程 + 队列支持随时中止，进程会被终止；
- 返回码非 0 时报告真实错误；
- 成功后校验输出存在、≥ 1 KB 且以 `GGUF` 开头；
- 成功后自动刷新本地模型库、对话和工具集模型下拉框；
- 硬件允许真实量化但 DLC 缺少 `llama-quantize.exe` 时明确报错，不伪造成功。

![真实量化日志](docs/v2_real_quantize_logs.png)

### DLC 组件清单

导入时读取 `runtime_manifest.json` 的 `version` 与 `components`，实验室顶部显示：

```text
📦 已安装 DLC  v2.1.0
组件：llama.cpp、python_runtime、torch、transformers、peft、bitsandbytes、cuda
支持：真实 GGUF 量化、Python 转换/训练环境、PyTorch、Transformers、LoRA/微调、4-bit/8-bit 量化、CUDA 加速
```

![DLC 组件清单](docs/v2_dlc_components.png)

### 测试与下载

```text
477 passed, 2 warnings
FMzoz_v2.1.0_win64_green.zip
Size: 75.97 MiB (79,657,144 bytes)
SHA256: 5125197DEDA79DAF12892B3DBDE1B6EF8FF87B96298BB19409F05DCD4ECB63B3
```

Mock DLC 测试包：

```text
FMzoz_v2.1.0_win64_engine_DLC_Test.zip
SHA256: 922217DB6134D577103F2BCCFECA5E4B2E50A51542E8FE12E9CC23EBE909E71D
```

## English

### Real llama-quantize

- Resolves `llama-quantize.exe` from the DLC root, `bin/`, `llama.cpp/`,
  `tools/`, or `runtime/`;
- Runs `llama-quantize.exe input.gguf output.gguf Q4_K_M`;
- Streams merged stdout/stderr line by line with `subprocess.Popen`;
- Cancellation terminates the process;
- Non-zero exit codes surface the real error;
- Output must exist, be at least 1 KB, and start with the `GGUF` magic;
- A successful run refreshes the local model library and model dropdowns;
- Missing `llama-quantize.exe` is an explicit error, never a fake success.

### DLC component list

The Lab header now shows the DLC version and manifest components, with
human-readable capability labels for `llama.cpp`, `python_runtime`, `torch`,
`transformers`, `peft`, `bitsandbytes`, and `cuda`.

### Download

```text
FMzoz_v2.1.0_win64_green.zip
Size: 75.97 MiB (79,657,144 bytes)
SHA256: 5125197DEDA79DAF12892B3DBDE1B6EF8FF87B96298BB19409F05DCD4ECB63B3
Tests: 477 passed
```

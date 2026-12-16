# FMzoz V2.1.1 — 强制真实模式（关闭实验室 Mock）

> **FMzoz - 本地AI模型部署工具**
>
> Windows 10/11 x64 · 绿色免安装 · Apache License 2.0

V2.1.1 在设置页增加“关闭实验室模拟（强制真实模式）”。低配机器（例如 4 GB
显存）在导入真实 DLC 后，可以跳过硬件门控尝试真实量化；低配执行前会弹出
“强行继续 / 取消”确认，缺少 DLC 组件时明确报错，不再默默退回 Mock。

## 中文更新

### 设置开关

- 设置 → 实验室设置 → **关闭实验室模拟（强制真实模式）**，默认不勾选；
- 配置项为 `lab_force_real`，写入 `%LOCALAPPDATA%\fmzoz\configs\settings.json`；
- 保存后立即同步到实验室，无需重启。

![设置页强制真实开关](docs/v2_settings_force_real.png)

### 强制模式行为

- 顶部黄字横幅：
  “⚠️ 已开启强制真实模式：实验室将尝试真实执行，低配电脑可能失败，请谨慎使用。”；
- 硬件不足但 DLC 组件齐全时，弹出：
  “检测到当前硬件配置可能不足以运行真实任务（如显存 4GB），继续可能导致卡顿、
  失败或内存溢出。是否强行继续？”按钮为 **强行继续 / 取消**，默认取消；
- 缺少 `llama-quantize.exe` 时：
  “缺少 llama-quantize.exe，请导入对应 DLC 后再试。”；
- 缺少重型训练 DLC（`python_env` / `trainer_worker.py`）时弹出组件缺失错误；
- `CapabilityManager(force_real=True)` 跳过 TIER_LOW 等硬件门控，同时保留
  `hardware_can_run()` 供低配确认判断。

![强制真实模式横幅](docs/v2_force_real_banner.png)

### 真实量化

- 命令：
  `llama-quantize.exe input.gguf output.gguf Q4_K_M`；
- `subprocess.Popen` 合并 stdout/stderr，逐行实时写入实验室终端；
- 支持中止，结束后校验退出码、输出文件存在、≥ 1 KB 且以 `GGUF` 开头；
- 失败时在终端与界面明确提示（非零退出码、缺 DLL、输入格式不对等）；
- 实测：Qwen2-F16 2.88 GB → Q4_K_M 940.37 MB，耗时约 21 秒，
  关闭/低配模式下仍成功落盘。

![低配强制真实量化日志](docs/v2_real_quantize_force_logs.png)

### 真实后端说明

当前已接通：真实 GGUF 量化（DLC `llama-quantize.exe`）、指令/LoRA 微调
（重型训练 DLC `python_env / trainer_worker.py`）。蒸馏、剪枝、全量微调、
向量微调仍缺真实训练适配器；强制模式下会明确报错，不生成 Mock 产物。
本次实测环境的重型 DLC `torch 2.5.1+cu121 / transformers 5.27.1` 存在
PyTorch 版本不兼容，真实训练前需要修复该依赖组合；它不影响真实量化。

### 测试与下载

```text
495 passed, 2 warnings
FMzoz_v2.1.1_win64_green.zip
Size: 76.48 MiB (80,195,301 bytes)
SHA256: CCD00989FEBFDF2ED917AE7C24E7C3A99A0CAD7FF16DC3AF385DC7C1B1347613
```

Mock DLC 测试包：

```text
FMzoz_v2.1.1_win64_engine_DLC_Test.zip
SHA256: B677E729620B2FC4885426AC70074991BC8A2217E641F6FE712E47FF56DB645A
```

## English

### Forced real mode

- Settings → Lab Settings → **Disable Lab simulation (force real mode)**,
  unchecked by default;
- Persisted as `lab_force_real`, applied immediately after saving;
- A warning banner is shown whenever forced mode is active;
- Low-memory / low-VRAM machines get a confirmation dialog with
  **Force continue / Cancel** before execution;
- Missing `llama-quantize.exe` or heavy-training DLC components produce an
  explicit Chinese error dialog instead of silently falling back to Mock;
- `CapabilityManager(force_real=True)` bypasses hardware gates while retaining
  `hardware_can_run()` for the low-spec confirmation check.

### Real quantization

- Runs `llama-quantize.exe input.gguf output.gguf Q4_K_M` via
  `subprocess.Popen` with merged stdout/stderr, cancellation, exit-code checks,
  output size checks, and a GGUF magic check;
- Quantization and instruction/LoRA (heavy DLC) have real backends; distillation,
  pruning, full fine-tuning, and vector fine-tuning still need their real training
  adapters and fail clearly when forced, without returning Mock results;
- Actual test: Qwen2-F16 2.88 GB → Q4_K_M 940.37 MB in about 21 seconds.

### Download

```text
FMzoz_v2.1.1_win64_green.zip
Size: 76.48 MiB (80,195,301 bytes)
SHA256: CCD00989FEBFDF2ED917AE7C24E7C3A99A0CAD7FF16DC3AF385DC7C1B1347613
Tests: 495 passed
```

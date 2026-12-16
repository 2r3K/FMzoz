# FMzoz V2.3.1 Release Notes

## 中文

### 版本主题：一个全能 DLC 同时提供量化与五类真实训练

V2.3.1 将原来的“重型训练 DLC（`FMzoz_DLC_Heavy_green`）+ 量化 DLC
（`FMzoz_DLC_Quantize`）”合并为一个 **All-in-One 全能 DLC**，解决主程序一次只能
挂载一个 DLC、量化与训练无法同时真实执行的问题。

### 新增

- **全能 DLC 目录**：`FMzoz_DLC_AllInOne_V2.3.1`
  - 以 V2.3.0 重型训练 DLC 为基底，保留 `python_env/` 与全部训练依赖；
  - 合并 `llama-quantize.exe`、`ggml*.dll`、`llama*.dll`、`libomp.dll`、
    `mtmd.dll`；
  - 根目录补齐当前版本 `heavy_worker.py` 与 `heavy_task.py`；
  - `python_env/heavy_worker.py` 与源码保持同一 SHA256。
- **manifest**：
  - `version: "2.3.1"`；
  - `type: "all_in_one"`；
  - `capabilities: ["quantize", "train", "instruction", "distill", "prune", "full_finetune", "embedding"]`；
  - `components` 同时列出量化、训练、worker、task、torch、transformers、
    peft、datasets、accelerate、bitsandbytes、cuda、sentence-transformers。
- **RuntimeManager**：
  - `RuntimeStatus` 新增 `dlc_type`、`capabilities`、`all_in_one`；
  - 通过 `type: all_in_one`（兼容 `all-in-one` / `allinone`）或
    `capabilities` 同时含 `quantize` 与 `train` 识别全能 DLC；
  - 识别后强制校验 `llama-quantize.exe`、`python_env/python.exe`、
    `heavy_worker.py`、`heavy_task.py`；
  - 缺任一项返回“全能 DLC 缺少核心组件：…”，不静默回退 Mock；
  - 状态文件记录 `type` / `capabilities` / `all_in_one`。
- **UI**：
  - 导入后显示“类型：全能 DLC（All-in-One：训练 + 量化）”；
  - 显示完整组件清单：`llama-quantize.exe`、`llama.cpp`、`python_env`、
    `heavy_worker.py`、`heavy_task.py`、`torch`、`transformers` 等；
  - 显示“🟢 全能 DLC 就绪：量化 + 蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”；
  - 模式徽章显示 `ALL-IN-ONE · TIER ...`；
  - 缺组件时弹出具体缺项错误，而不是泛化导入失败。
- **量化路径**：量化器从已导入全能 DLC 自动解析根目录的
  `llama-quantize.exe`，兼容既有根目录 / `bin/` / `llama.cpp/` 搜索路径。
- **训练路径**：五类训练继续通过
  `python_env\python.exe heavy_worker.py --task ...` 执行，参数、流式日志、
  取消与产物校验不变。
- **文档**：`docs/DLC_GUIDE.md`、`docs/Heavy_DLC_Guide.md`、`docs/User_Guide.md`、
  `docs/Lab_Architecture.md` 与 `README.md` 已更新为全能 DLC 单包模式。

### 验证

- 全量测试：**556 passed, 2 warnings**。
- 实际导入全能 DLC：
  - `all_in_one = true`，`heavy_training = true`，`heavy_verified = true`，
    `cuda_available = true`；
  - `llama_quantize` 解析到
    `FMzoz_DLC_AllInOne_V2.3.1\llama-quantize.exe`；
  - v2.3.1 全能 DLC 的 `python_env\python.exe` 校验 torch / transformers / CUDA
    通过。
- 真实量化：用全能 DLC 根目录的 `llama-quantize.exe` 对
  `qwen2-f16.gguf` 执行 `Q4_K_M`，输出 986,046,048 字节、文件头 `GGUF`，
  耗时约 24 秒。
- 真实指令/LoRA：用全能 DLC 的 `python_env\python.exe heavy_worker.py
  --task instruction` 训练小型测试模型，7 个 Trainer step 正常完成，输出
  `adapter_config.json`、`adapter_model.safetensors`、tokenizer。
- 新增测试：
  - `test_runtime_manager.py`：全能识别、type/capabilities 两种标记、
    缺 `llama-quantize.exe` / `python_env` / `heavy_worker.py` /
    `heavy_task.py` 拒绝、量化器真实模式路径；
  - `test_ui_runtime.py`：全能横幅、组件显示、缺组件具体错误；
  - `test_instruction_lora_real.py`：导入全能 DLC 后，不显式传 DLC 路径，
    指令/LoRA 真实任务解析并使用该 DLC。
- 打包版 `--engine-smoke` 通过。

### 目录结构与体积（解压后）

```text
FMzoz_DLC_AllInOne_V2.3.1/
├─ runtime_manifest.json
├─ llama-quantize.exe
├─ ggml.dll
├─ ggml-base.dll
├─ ggml-cpu-*.dll
├─ ggml-rpc.dll
├─ llama.dll
├─ llama-*-impl.dll
├─ llama-common.dll
├─ libomp.dll
├─ mtmd.dll
├─ heavy_worker.py
├─ heavy_task.py
├─ README_DLC.txt
└─ python_env/
   ├─ python.exe
   ├─ heavy_worker.py
   └─ Lib/site-packages/
      ├─ torch/
      ├─ transformers/
      ├─ peft/
      ├─ datasets/
      ├─ accelerate/
      ├─ bitsandbytes/
      ├─ sentence_transformers/
      ├─ scipy/
      └─ scikit-learn/
```

- 文件数：**41,573**；
- 解压大小：**5,619,396,288 字节（5.23 GiB / 5,359.07 MiB）**；
- ZIP：`FMzoz_DLC_AllInOne_win64.zip`；
- ZIP 大小：`2,811,178,375 bytes (2,680.95 MiB / 2.62 GiB)`；
- ZIP SHA256：`3ED0638125F740EEB642A47009850F401841E8911F46D0E334E4618CDF6E154A`。

### 交付物

- 主程序：`dist/FMzoz_v2.3.1_win64_green.zip`
  - 大小：`81,966,873 bytes (78.17 MiB)`
  - SHA256：`47B9DEB0E01BEC4D54F0F7AB8396E49B54CCC455F032DD25F6250AFE80725BC9`
- 全能 DLC：`FMzoz_DLC/FMzoz_DLC_AllInOne_win64.zip`
  - 大小：`2,811,178,375 bytes (2,680.95 MiB / 2.62 GiB)`
  - SHA256：`3ED0638125F740EEB642A47009850F401841E8911F46D0E334E4618CDF6E154A`
- Mock DLC 测试包：`dist/FMzoz_v2.3.1_win64_engine_DLC_Test.zip`
  - 大小：1,304 字节
  - SHA256：`C22F1AD55FC7AA5BA14C7F63D5C94457DD4AF7445FC85E35C70BA41646B8D600`
- 全能 DLC 源目录：`FMzoz_DLC/FMzoz_DLC_AllInOne_V2.3.1/`
  - 不随主程序分发，需自行复制或下载 ZIP 后解压导入。
- 旧的两个独立 DLC 目录仍保留用于归档/兼容；V2.3.1 推荐只导入全能 DLC。
- 旧的 `FMzoz_DLC_Heavy_green.zip` 没有更新到 V2.3.1，不作为本版交付物。

### 升级提示

1. 用 V2.3.1 主程序打开实验室。
2. 解压 `FMzoz_DLC_AllInOne_win64.zip`，导入
   `FMzoz_DLC_AllInOne_V2.3.1` 目录。
3. 成功横幅应显示全能 DLC 就绪；组件列表应包含
   `llama-quantize.exe`、`python_env`、`heavy_worker.py`、`heavy_task.py`。
4. 如果此前导入的是纯量化或纯训练 DLC，请改选全能 DLC；不需要先卸载旧 DLC，
   但一次只能挂载一个，导入全能 DLC 会替换当前挂载。
5. 旧的重型训练 DLC / 量化 DLC 不再需要同时保留。
6. 请使用已更新的全能 DLC 压缩包，不要使用 12/12 的旧重型 zip。

---

## English

### Theme: One All-in-One DLC for quantization and all five real training tasks

V2.3.1 merges the former heavy training DLC (`FMzoz_DLC_Heavy_green`) and the
quantization DLC (`FMzoz_DLC_Quantize`) into a single **All-in-One DLC**, because
the main application mounts only one DLC at a time and therefore could not run
real quantization and real training simultaneously.

### Added

- **All-in-One directory**: `FMzoz_DLC_AllInOne_V2.3.1`
  - Based on the V2.3.0 heavy training DLC, retaining `python_env/` and every
    training dependency;
  - Includes `llama-quantize.exe`, all `ggml*.dll` / `llama*.dll`,
    `libomp.dll`, and `mtmd.dll`;
  - Includes current `heavy_worker.py` (root and `python_env/`) and
    `heavy_task.py`;
  - `python_env/heavy_worker.py` has the same SHA256 as the source.
- **Manifest**:
  - `version: "2.3.1"`;
  - `type: "all_in_one"`;
  - `capabilities: ["quantize", "train", "instruction", "distill", "prune", "full_finetune", "embedding"]`;
  - `components` lists quantization, training, worker, task, torch, transformers,
    peft, datasets, accelerate, bitsandbytes, cuda, and sentence-transformers.
- **RuntimeManager**:
  - `RuntimeStatus` gains `dlc_type`, `capabilities`, and `all_in_one`;
  - Detects the All-in-One DLC from `type: all_in_one` (or `all-in-one` /
    `allinone`) or from `capabilities` containing both `quantize` and `train`;
  - Requires `llama-quantize.exe`, `python_env/python.exe`, `heavy_worker.py`,
    and `heavy_task.py`; any missing component produces
    “全能 DLC 缺少核心组件：…” and never falls back to Mock;
  - Persists `type`, `capabilities`, and `all_in_one` in the runtime state.
- **UI**:
  - Shows “类型：全能 DLC（All-in-One：训练 + 量化）” and the full component list;
  - Shows the All-in-One ready banner and an `ALL-IN-ONE · TIER ...` badge;
  - Shows the concrete missing-component error when a required component is absent.
- **Quantization**: the quantizer automatically resolves `llama-quantize.exe`
  from the imported All-in-One DLC, including existing root / `bin/` /
  `llama.cpp/` search paths.
- **Training**: all five training tasks continue to run through
  `python_env\python.exe heavy_worker.py --task ...` with the same streaming,
  cancellation, and artifact validation.
- **Docs**: `docs/DLC_GUIDE.md`, `docs/Heavy_DLC_Guide.md`, `docs/User_Guide.md`,
  `docs/Lab_Architecture.md`, and `README.md` describe the single All-in-One DLC.

### Validation

- Full test suite: **556 passed, 2 warnings**.
- Actual All-in-One import:
  - `all_in_one = true`, `heavy_training = true`, `heavy_verified = true`,
    `cuda_available = true`;
  - `llama_quantize` resolves to
    `FMzoz_DLC_AllInOne_V2.3.1\llama-quantize.exe`;
  - torch / transformers / CUDA check through
    `python_env\python.exe` passes.
- Real quantization: `llama-quantize.exe` from the All-in-One DLC converted
  `qwen2-f16.gguf` to `Q4_K_M` (986,046,048 bytes, `GGUF` header, about 24 s).
- Real instruction LoRA: the All-in-One `python_env` and `heavy_worker.py`
  completed 7 Trainer steps on a small test model and wrote
  `adapter_config.json`, `adapter_model.safetensors`, and tokenizer files.
- New tests cover All-in-One detection (type and capabilities), rejection of each
  missing component, quantizer real-mode path resolution, UI banner/component
  display, and instruction LoRA resolving an imported All-in-One DLC without an
  explicit path.
- Packaged `--engine-smoke` passed.

### Extracted structure and size

- Files: **41,573**;
- Uncompressed size: **5,619,396,288 bytes (5.23 GiB / 5,359.07 MiB)**;
- ZIP: `FMzoz_DLC_AllInOne_win64.zip`
  - Size: `2,811,178,375 bytes (2,680.95 MiB / 2.62 GiB)`
  - SHA256: `3ED0638125F740EEB642A47009850F401841E8911F46D0E334E4618CDF6E154A`.

### Deliverables

- App: `dist/FMzoz_v2.3.1_win64_green.zip`
  - Size: `81,966,873 bytes (78.17 MiB)`
  - SHA256: `47B9DEB0E01BEC4D54F0F7AB8396E49B54CCC455F032DD25F6250AFE80725BC9`
- All-in-One DLC: `FMzoz_DLC/FMzoz_DLC_AllInOne_win64.zip`
  - Size: `2,811,178,375 bytes (2,680.95 MiB / 2.62 GiB)`
  - SHA256: `3ED0638125F740EEB642A47009850F401841E8911F46D0E334E4618CDF6E154A`
- Mock DLC test pack: `dist/FMzoz_v2.3.1_win64_engine_DLC_Test.zip`
  - Size: 1,304 bytes
  - SHA256: `C22F1AD55FC7AA5BA14C7F63D5C94457DD4AF7445FC85E35C70BA41646B8D600`.

### Upgrade notes

1. Open the Lab in the V2.3.1 app.
2. Extract `FMzoz_DLC_AllInOne_win64.zip` and import the
   `FMzoz_DLC_AllInOne_V2.3.1` folder.
3. The banner should show the All-in-One ready state; the component list should
   include `llama-quantize.exe`, `python_env`, `heavy_worker.py`, and
   `heavy_task.py`.
4. If a pure quantization or pure training DLC was previously imported, import the
   All-in-One DLC instead. Only one DLC is mounted at a time; importing the
   All-in-One DLC replaces the previous mount.
5. The old independent DLCs are no longer required.
6. Use the updated All-in-One zip, not the stale Dec. 12 heavy zip.

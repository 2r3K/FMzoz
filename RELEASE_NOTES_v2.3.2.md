# FMzoz V2.3.2 Release Notes

## 中文

### 版本主题：实验室紧急卡死制动

V2.3.2 为实验室真实任务增加“紧急卡死制动”：真实量化或训练子进程超过
120 秒没有任何 stdout/stderr 输出时，在终端警告并自动安全中断，防止电脑
因任务卡死而失去响应。该功能默认开启，并可在设置页关闭。

### 新增

- **配置项**：`AppConfig.lab_emergency_brake: bool = True`，持久化到
  `settings.json`；旧配置缺少该字段时默认开启，坏值也回退为开启。
- **设置页 UI**：在“实验室设置”区块新增
  **“实验室紧急卡死制动（推荐开启）”** 复选框与说明：
  > 开启后，实验室真实任务若长时间无输出或卡死，将自动强行中断，防止电脑假死。关闭后适合配置充足但担心偶发卡顿导致任务被误中断的用户。
- **保存即时生效**：主窗口收到设置保存信号后立即调用
  `LabPanel.set_emergency_brake()`，并同步到 `QuantizerEngine`；无需重启，
  后续真实任务使用新开关。
- **统一静默监测**：
  - 新增 `src/core/stall_watchdog.py`，后台 daemon 线程监测进程与最后输出时间；
  - 训练通过 `HeavyTrainingRunner` / `heavy_task.py` 使用该监测；
  - 量化通过 `QuantizerEngine._run_streaming()` 使用同一监测；
  - 只按“静默”判断：持续输出日志的长任务不会因总时长被误杀；
- **触发处理**：
  - 终端输出：
    `检测到任务超过 120 秒无输出，正在尝试安全中断…`；
  - 先 `terminate()`，等待数秒；仍存活则 `kill()` / 结束进程树；
  - 终止后 join 监测线程与输出读取线程、关闭管道；
  - Job 异常保留精确文案：
    `任务因疑似卡死已被紧急制动中断：检测到任务超过 120 秒无输出`；
  - UI 失败标签显示该文案，QThread 返回后按钮恢复、worker 清空；
- **关闭制动**：不创建监测线程，终端提示
  `紧急制动已关闭，任务将等待至自行结束或手动中止`；
- **低配强制真实联动**：保留“强行继续 / 取消”确认框；制动开启时追加
  “已开启紧急制动，若任务卡死将自动中断；可在设置中关闭。”；
- **手动中止**：原有“中止”按钮保持不变，可随时直接终止子进程；
- **文档**：README、User Guide、Lab Architecture 与 DLC Guide 已更新。

### 验证

- 全量测试：**571 passed, 2 warnings**。
- 新增测试覆盖：
  - `lab_emergency_brake` 默认开启、持久化、坏值回退；
  - 重型训练 Mock 子进程持续输出不误杀；
  - 静默超过阈值触发警告、`terminate`/`kill` 与错误；
  - 关闭制动时不自动中断且输出提示；
  - 四个训练 Job（蒸馏、剪枝、全量微调、向量微调）的紧急制动错误；
  - 指令/LoRA Job 的紧急制动错误；
  - 量化器 Mock 子进程持续输出、静默、关闭三种情况；
  - 设置页保存、外部恢复与 `LabPanel` / `QuantizerEngine` 即时生效；
  - UI 在制动后显示失败、保留警告日志、恢复按钮、无残留监测线程；
  - 低配确认框在制动开启时显示提示、关闭时不显示；
- 真实与 Mock 子进程的手动中止路径继续通过原有测试。

### 截图

![设置页紧急卡死制动开关](docs/v232_settings_emergency_brake.png)

![紧急制动终端提示](docs/v232_emergency_brake_logs.png)

### 交付物

- 主程序：`dist/FMzoz_v2.3.2_win64_green.zip`
  - 大小：`82,248,799 bytes (78.44 MiB)`
  - SHA256：`B30A2F87656B33B0C22D64B5A97CDBABB0F182E92E13081343830892E5E4EC82`
- Mock DLC 测试包：`dist/FMzoz_v2.3.2_win64_engine_DLC_Test.zip`
  - 大小：1,303 字节
  - SHA256：`F2008FDE0C487A451F26654B764795C311308D26C0B5591B0D5DC309AFAE275E`
- 全能 DLC 与 V2.3.1 相同，无需重新下载：
  `FMzoz_DLC/FMzoz_DLC_AllInOne_win64.zip`；
  V2.3.2 主程序可直接导入该目录。

### 升级提示

1. 用 V2.3.2 主程序替换旧版；旧版设置会自动迁移，`lab_emergency_brake`
   缺失时默认开启。
2. 如需关闭自动中断：设置 → 实验室设置 → 取消勾选
   “实验室紧急卡死制动（推荐开启）”→ 保存。
3. 若任务被制动中断，请在终端查看最后日志；确认不是配置不足或依赖问题后
   重新启动任务，并确保模型、数据集、DLC 与输出目录正确。
4. 手动“中止”按钮始终可用。

---

## English

### Theme: Lab emergency stall brake

V2.3.2 adds an emergency stall brake to real laboratory tasks: when a real
quantization or training child process produces no stdout/stderr for 120 seconds,
FMzoz prints a warning and safely terminates it, preventing a frozen task from
making the machine unresponsive. The feature is on by default and can be disabled
in Settings.

### Added

- **Config**: `AppConfig.lab_emergency_brake: bool = True`, persisted to
  `settings.json`; old configs default to on, and invalid values fall back to on.
- **Settings UI**: a new
  **“实验室紧急卡死制动（推荐开启）”** checkbox with the full warning text under
  the Lab settings section.
- **Immediate apply**: saving settings calls
  `LabPanel.set_emergency_brake()` from the main window and syncs
  `QuantizerEngine`; no restart is required for subsequent real tasks.
- **Unified stall watchdog**:
  - New `src/core/stall_watchdog.py` with a background daemon thread that tracks
    the process and its last output time;
  - Training uses it through `HeavyTrainingRunner` / `heavy_task.py`;
  - Quantization uses the same watchdog in
    `QuantizerEngine._run_streaming()`;
  - Only silence is measured: a task that keeps printing logs is never killed
    merely for running a long time.
- **Trigger handling**:
  - Terminal warning:
    `检测到任务超过 120 秒无输出，正在尝试安全中断…`;
  - `terminate()` first; after a wait, `kill()` / end the process tree if still
    alive;
  - Joins the watchdog and output-reader threads and closes pipes;
  - The job error keeps the exact message:
    `任务因疑似卡死已被紧急制动中断：检测到任务超过 120 秒无输出`;
  - The UI failure label shows this message; after the QThread returns, buttons
    are restored and the worker is cleared.
- **Brake disabled**: no watchdog is created; the terminal prints
  `紧急制动已关闭，任务将等待至自行结束或手动中止`.
- **Low-spec force-real link**: the existing “强行继续 / 取消” dialog is kept; when
  the brake is on it also shows
  “已开启紧急制动，若任务卡死将自动中断；可在设置中关闭。”
- **Manual stop**: the existing “中止” button still terminates the child process
  immediately.
- **Docs**: README, User Guide, Lab Architecture, and DLC Guide updated.

### Validation

- Full test suite: **571 passed, 2 warnings**.
- New tests cover:
  - `lab_emergency_brake` default on, persistence, and invalid-value fallback;
  - Continuous-output mock training child is not interrupted;
  - Silent child triggers the warning, terminate/kill, and accurate error;
  - Brake disabled does not auto-interrupt and prints the notice;
  - Emergency brake errors for all four training Jobs (distill, prune, full
    fine-tuning, embedding) and the instruction/LoRA Job;
  - Mock quantization child under continuous output, silence, and disabled brake;
  - Settings save, restore, and immediate effect on `LabPanel` and
    `QuantizerEngine`;
  - UI shows failure, keeps warning log, restores buttons, and leaves no watchdog
    thread after a brake interrupt;
  - Low-spec confirmation dialog shows the brake hint when on and hides it when
    off;
- Existing manual-cancel tests for real and mock subprocesses continue to pass.

### Screenshots

![Settings emergency brake switch](docs/v232_settings_emergency_brake.png)

![Emergency brake terminal warning](docs/v232_emergency_brake_logs.png)

### Deliverables

- App: `dist/FMzoz_v2.3.2_win64_green.zip`
  - Size: `82,248,799 bytes (78.44 MiB)`
  - SHA256: `B30A2F87656B33B0C22D64B5A97CDBABB0F182E92E13081343830892E5E4EC82`
- Mock DLC test pack: `dist/FMzoz_v2.3.2_win64_engine_DLC_Test.zip`
  - Size: 1,303 bytes
  - SHA256: `F2008FDE0C487A451F26654B764795C311308D26C0B5591B0D5DC309AFAE275E`
- The All-in-One DLC is unchanged from V2.3.1:
  `FMzoz_DLC/FMzoz_DLC_AllInOne_win64.zip`; the V2.3.2 app can import it directly.

### Upgrade notes

1. Replace the old app with V2.3.2. Existing settings migrate automatically; a
   missing `lab_emergency_brake` defaults to on.
2. To disable automatic interruption: Settings → Lab → uncheck
   “实验室紧急卡死制动（推荐开启）” → Save.
3. If a task is interrupted by the brake, inspect the final terminal log, verify
   the model/dataset/DLC/output configuration, then start the task again.
4. The manual “中止” button remains available at all times.

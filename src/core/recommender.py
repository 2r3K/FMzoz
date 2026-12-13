r"""模型推荐引擎（纯逻辑层，不 import 任何 GUI 代码）。

输入 :class:`HardwareInfo`，输出按「首选 / 流畅退路 / 备选」分层的
:class:`ModelRecommendation` 列表。

选型规则
--------
1. **红线**：``vram_total_gb < 3`` 或 ``ram_total_gb < 8`` → 极小模型
   （1.5B Q4_K_M 首选 + 0.5B Q4_K_M 退路）。
2. **主力**：以 **总显存**（不是可用显存，避免误杀）分档：

   ==========  ==========================================
   总显存       首选
   ==========  ==========================================
   < 3 GB      1.5B Q4_K_M（红线降级）
   3 – 4 GB    3B Q4_K_M（全显存）
   4 – 6 GB    7B Q4_K_M（混合推理，速度适中）
   6 – 8 GB    7B Q4_K_M（全显存）
   8 – 12 GB   7B Q5_K_M（全显存）
   >= 12 GB    14B Q4_K_M（全显存）
   ==========  ==========================================

3. **流畅退路**：固定 1.5B Q4_K_M，极速运行但能力较弱，与首选在 UI 上并列展示。

估算口径
--------
- 显存/内存需求 = 权重文件大小 + KV cache 与运行时开销
  （约 ``0.4 GB + 0.08 × 参数量``，按 4K 上下文估算）。
- ``est_ram_gb`` 是"需要加载到系统内存"的量，混合推理时 CPU 侧会占用这么多。
- tok/s 为经验范围，实际受上下文长度、驱动版本、后台占用影响，仅作量级参考。
- 模型许可证随推荐结果返回（``model_license`` / ``requires_agreement``），
  下载前须向用户展示并要求确认（见 THIRD_PARTY_NOTICES.md 的模型许可隔离）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .hardware import HardwareInfo

__all__ = [
    "FIT_CPU",
    "FIT_FULL",
    "FIT_MIXED",
    "FIT_REMOTE",
    "FIT_TOO_BIG",
    "ModelRecommendation",
    "ModelRecommender",
    "RecommendationPlan",
    "ROLE_ALTERNATIVE",
    "ROLE_FALLBACK",
    "ROLE_RECOMMENDED",
    "ROLE_MATCH",
    "ROLE_REMOTE",
    "ROLE_SEARCH",
]

# ---------- 角色 ----------
ROLE_RECOMMENDED = "recommended"
ROLE_FALLBACK = "fallback"
ROLE_ALTERNATIVE = "alternative"
ROLE_SEARCH = "search"
ROLE_REMOTE = "remote"
ROLE_MATCH = "match"

_ROLE_LABELS = {
    ROLE_RECOMMENDED: "推荐项",
    ROLE_FALLBACK: "流畅退路",
    ROLE_ALTERNATIVE: "备选",
    ROLE_SEARCH: "搜索结果",
    ROLE_REMOTE: "全网发现",
    ROLE_MATCH: "适配",
}

# ---------- 适配程度 ----------
FIT_FULL = "full"        # 全部权重进显存
FIT_MIXED = "mixed"      # 显存 + 内存混合推理
FIT_CPU = "cpu"          # 仅在 CPU 上跑
FIT_TOO_BIG = "too_big"  # 显存和内存都放不下
FIT_REMOTE = "remote"    # 远程结果，下载时再解析文件

_FIT_LABELS = {
    FIT_FULL: "全显存运行，速度较快",
    FIT_MIXED: "混合推理，速度适中（部分层在 CPU）",
    FIT_CPU: "仅 CPU 推理，速度较慢",
    FIT_TOO_BIG: "显存与内存均不足以运行",
    FIT_REMOTE: "远程仓库，点击下载时自动解析 GGUF",
}

# ---------- 档位 ----------
_TIER_LABELS = {
    "tiny": "极小模型档（显存 < 3 GB 或内存 < 8 GB）",
    "cpu": "无独立显卡 · CPU 极速档",
    "minimum": "入门档（3–4 GB 显存）",
    "low": "主流入门档（4–6 GB 显存，混合推理）",
    "mid": "中端档（6–8 GB 显存，全显存）",
    "mid_high": "中高端档（8–12 GB 显存）",
    "high": "高端档（≥ 12 GB 显存）",
}

_TIER_PRIMARY = {
    "minimum": "qwen2.5-3b-q4",
    "low": "qwen2.5-7b-q4",
    "mid": "qwen2.5-7b-q4",
    "mid_high": "qwen2.5-7b-q5",
    "high": "qwen2.5-14b-q4",
}

# 备选模型的人工优先级（保证场景多样：代码 / 轻量 / 推理 / 英文）
_ALT_PRIORITY = (
    "qwen2.5-coder-7b-q4",
    "qwen2.5-3b-q4",
    "deepseek-r1-7b-q4",
    "llama-3.2-3b-q4",
    "gemma-2-2b-q4",
    "phi-3.5-mini-q4",
    "mistral-7b-q4",
    "llama-3.1-8b-q4",
    "qwen2.5-7b-q5",
)

# 仅入门档使用：显存太小，备选只考虑能全显存运行的模型
_ALT_PRIORITY_MINIMUM = (
    "llama-3.2-3b-q4",
    "gemma-2-2b-q4",
    "phi-3.5-mini-q4",
    "qwen2.5-3b-q4",
)


@dataclass(frozen=True)
class _ModelSpec:
    """内置模型库条目（私有）。"""

    key: str
    model_name: str
    params_b: float
    repo_id: str
    quant: str
    size_gb: float
    use_cases: tuple[str, ...]
    description: str
    model_license: str
    requires_agreement: bool = False
    modelscope_repo_id: str = ""

    @property
    def kv_gb(self) -> float:
        """KV cache + 运行时约开销（按 4K 上下文估算）。"""
        return round(0.4 + self.params_b * 0.08, 2)

    @property
    def full_need_gb(self) -> float:
        return round(self.size_gb + self.kv_gb, 2)

    @property
    def ram_need_gb(self) -> float:
        return round(self.size_gb + self.kv_gb + 0.5, 2)


# 内置模型库（30 个常见开源模型的 GGUF 版本；默认推荐只展示最适合的 5 个，
# 搜索栏可以检索完整目录）
_MODEL_DB: tuple[_ModelSpec, ...] = (
    _ModelSpec(        key="qwen2.5-0.5b-q4",
        model_name="Qwen2.5-0.5B-Instruct",
        params_b=0.5,
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=0.40,
        use_cases=("简单问答", "草稿生成"),
        description="超小模型，可在极低配置设备上运行",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-1.5b-q4",
        model_name="Qwen2.5-1.5B-Instruct",
        params_b=1.5,
        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=1.02,
        use_cases=("日常问答", "文本润色", "轻量代码"),
        description="轻量通用模型，响应快、开销低",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-3b-q4",
        model_name="Qwen2.5-3B-Instruct",
        params_b=3.0,
        repo_id="Qwen/Qwen2.5-3B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=1.93,
        use_cases=("日常对话", "写作辅助", "简单代码"),
        description="小尺寸通用模型，质量与速度平衡",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-7b-q4",
        model_name="Qwen2.5-7B-Instruct",
        params_b=7.0,
        repo_id="Qwen/Qwen2.5-7B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=4.68,
        use_cases=("日常对话", "中文写作", "代码补全"),
        description="通用能力均衡，适合日常对话与轻量编程",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-7b-q5",
        model_name="Qwen2.5-7B-Instruct",
        params_b=7.0,
        repo_id="Qwen/Qwen2.5-7B-Instruct-GGUF",
        quant="Q5_K_M",
        size_gb=5.44,
        use_cases=("日常对话", "中文写作", "代码补全"),
        description="7B 高精度量化版，质量优于 Q4",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-14b-q4",
        model_name="Qwen2.5-14B-Instruct",
        params_b=14.0,
        repo_id="Qwen/Qwen2.5-14B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=8.99,
        use_cases=("复杂对话", "长文写作", "代码理解"),
        description="大模型量化版，复杂任务与长文能力更强",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-coder-7b-q4",
        model_name="Qwen2.5-Coder-7B-Instruct",
        params_b=7.0,
        repo_id="Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=4.68,
        use_cases=("代码生成", "代码补全", "代码解释"),
        description="代码专用模型，补全与解释能力强",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="llama-3.2-1b-q4",
        model_name="Llama-3.2-1B-Instruct",
        params_b=1.0,
        repo_id="bartowski/Llama-3.2-1B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=0.81,
        use_cases=("英文问答", "轻量对话"),
        description="Meta 轻量英文模型，速度极快",
        model_license="Llama 3.2 Community License",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="llama-3.2-3b-q4",
        model_name="Llama-3.2-3B-Instruct",
        params_b=3.0,
        repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=2.02,
        use_cases=("英文对话", "内容摘要"),
        description="Meta 小模型，英文对话质量不错",
        model_license="Llama 3.2 Community License",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="llama-3.1-8b-q4",
        model_name="Llama-3.1-8B-Instruct",
        params_b=8.0,
        repo_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=4.92,
        use_cases=("英文对话", "通用推理"),
        description="Meta 8B 通用模型，英文能力均衡",
        model_license="Llama 3.1 Community License",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="gemma-2-2b-q4",
        model_name="Gemma-2-2B-IT",
        params_b=2.0,
        repo_id="bartowski/gemma-2-2b-it-GGUF",
        quant="Q4_K_M",
        size_gb=1.71,
        use_cases=("英文对话", "内容创作"),
        description="Google 小模型，英文写作自然",
        model_license="Gemma Terms of Use",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="gemma-2-9b-q4",
        model_name="Gemma-2-9B-IT",
        params_b=9.0,
        repo_id="bartowski/gemma-2-9b-it-GGUF",
        quant="Q4_K_M",
        size_gb=5.76,
        use_cases=("英文对话", "长文写作"),
        description="Google 9B 模型，英文长文能力强",
        model_license="Gemma Terms of Use",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="phi-3.5-mini-q4",
        model_name="Phi-3.5-mini-instruct",
        params_b=3.8,
        repo_id="bartowski/Phi-3.5-mini-instruct-GGUF",
        quant="Q4_K_M",
        size_gb=2.39,
        use_cases=("英文问答", "逻辑推理", "代码片段"),
        description="微软小模型，推理与代码表现突出",
        model_license="MIT",
    ),
    _ModelSpec(
        key="mistral-7b-q4",
        model_name="Mistral-7B-Instruct-v0.3",
        params_b=7.0,
        repo_id="bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        quant="Q4_K_M",
        size_gb=4.37,
        use_cases=("英文对话", "工具调用"),
        description="Mistral 7B，工具调用与英文对话",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="deepseek-r1-7b-q4",
        model_name="DeepSeek-R1-Distill-Qwen-7B",
        params_b=7.0,
        repo_id="bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
        quant="Q4_K_M",
        size_gb=4.68,
        use_cases=("数学推理", "代码推理"),
        description="推理蒸馏模型，数学与代码推理较强",
        model_license="MIT",
    ),
    # ---------- 以下为 V2.0.0 扩展目录：更多尺寸 / 量化 / 场景 ----------
    _ModelSpec(
        key="qwen2.5-coder-1.5b-q4",
        model_name="Qwen2.5-Coder-1.5B-Instruct",
        params_b=1.5,
        repo_id="Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=1.02,
        use_cases=("代码补全", "轻量编程", "日常问答"),
        description="轻量代码模型，低配电脑也能快速补全",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-coder-3b-q4",
        model_name="Qwen2.5-Coder-3B-Instruct",
        params_b=3.0,
        repo_id="Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=1.93,
        use_cases=("代码生成", "代码解释", "单元测试"),
        description="小尺寸代码模型，速度与代码质量平衡",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-coder-14b-q4",
        model_name="Qwen2.5-Coder-14B-Instruct",
        params_b=14.0,
        repo_id="Qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=8.99,
        use_cases=("复杂代码", "项目重构", "代码审查"),
        description="大尺寸代码模型，适合复杂工程与重构",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="qwen2.5-32b-q4",
        model_name="Qwen2.5-32B-Instruct",
        params_b=32.0,
        repo_id="Qwen/Qwen2.5-32B-Instruct-GGUF",
        quant="Q4_K_M",
        size_gb=19.90,
        use_cases=("复杂推理", "长文写作", "高质量中文"),
        description="32B 旗舰级中文模型，需要较大显存/内存",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="llama-3.1-8b-q5",
        model_name="Llama-3.1-8B-Instruct",
        params_b=8.0,
        repo_id="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        quant="Q5_K_M",
        size_gb=5.73,
        use_cases=("英文对话", "通用推理", "内容摘要"),
        description="Meta 8B 高精度量化版，英文质量更好",
        model_license="Llama 3.1 Community License",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="llama-3.2-3b-q5",
        model_name="Llama-3.2-3B-Instruct",
        params_b=3.0,
        repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
        quant="Q5_K_M",
        size_gb=2.32,
        use_cases=("英文对话", "内容摘要", "轻量推理"),
        description="Meta 3B 高精度量化版，小显存也能全量运行",
        model_license="Llama 3.2 Community License",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="gemma-2-9b-q5",
        model_name="Gemma-2-9B-IT",
        params_b=9.0,
        repo_id="bartowski/gemma-2-9b-it-GGUF",
        quant="Q5_K_M",
        size_gb=6.84,
        use_cases=("英文对话", "长文写作", "知识问答"),
        description="Google 9B 高精度版，英文写作质量更高",
        model_license="Gemma Terms of Use",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="phi-3.5-mini-q5",
        model_name="Phi-3.5-mini-instruct",
        params_b=3.8,
        repo_id="bartowski/Phi-3.5-mini-instruct-GGUF",
        quant="Q5_K_M",
        size_gb=2.77,
        use_cases=("逻辑推理", "英文问答", "代码片段"),
        description="微软小模型高精度版，推理表现更稳",
        model_license="MIT",
    ),
    _ModelSpec(
        key="mistral-7b-q5",
        model_name="Mistral-7B-Instruct-v0.3",
        params_b=7.0,
        repo_id="bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        quant="Q5_K_M",
        size_gb=5.08,
        use_cases=("英文对话", "工具调用", "结构化输出"),
        description="Mistral 7B 高精度版，工具调用更稳定",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="mistral-nemo-12b-q4",
        model_name="Mistral-Nemo-Instruct-2407",
        params_b=12.0,
        repo_id="bartowski/Mistral-Nemo-Instruct-2407-GGUF",
        quant="Q4_K_M",
        size_gb=7.07,
        use_cases=("多语言", "长上下文", "英文写作"),
        description="Mistral Nemo 12B，多语言与长上下文能力较强",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="deepseek-r1-1.5b-q4",
        model_name="DeepSeek-R1-Distill-Qwen-1.5B",
        params_b=1.5,
        repo_id="bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
        quant="Q4_K_M",
        size_gb=1.02,
        use_cases=("数学入门", "简单推理", "日常问答"),
        description="超轻推理模型，低配电脑也能体验思维链",
        model_license="MIT",
    ),
    _ModelSpec(
        key="deepseek-r1-14b-q4",
        model_name="DeepSeek-R1-Distill-Qwen-14B",
        params_b=14.0,
        repo_id="bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        quant="Q4_K_M",
        size_gb=8.99,
        use_cases=("数学推理", "复杂代码", "逻辑分析"),
        description="14B 推理蒸馏版，复杂推理能力更强",
        model_license="MIT",
    ),
    _ModelSpec(
        key="codegemma-7b-q4",
        model_name="CodeGemma-7B-IT",
        params_b=7.0,
        repo_id="bartowski/codegemma-7b-it-GGUF",
        quant="Q4_K_M",
        size_gb=4.68,
        use_cases=("代码补全", "代码生成", "英文编程"),
        description="Google 代码模型，补全与英文代码能力好",
        model_license="Gemma Terms of Use",
        requires_agreement=True,
    ),
    _ModelSpec(
        key="codeqwen-1.5-7b-q4",
        model_name="CodeQwen1.5-7B-Chat",
        params_b=7.0,
        repo_id="bartowski/CodeQwen1.5-7B-Chat-GGUF",
        quant="Q4_K_M",
        size_gb=4.37,
        use_cases=("代码补全", "多语言编程", "代码解释"),
        description="通义代码模型，支持多种编程语言与长代码",
        model_license="Apache-2.0",
    ),
    _ModelSpec(
        key="yi-1.5-6b-q4",
        model_name="Yi-1.5-6B-Chat",
        params_b=6.0,
        repo_id="bartowski/Yi-1.5-6B-Chat-GGUF",
        quant="Q4_K_M",
        size_gb=3.80,
        use_cases=("中文对话", "英文对话", "内容创作"),
        description="零一万物 6B 模型，中英文对话均衡",
        model_license="Apache-2.0",
    ),
)

_SPEC_BY_KEY: dict[str, _ModelSpec] = {spec.key: spec for spec in _MODEL_DB}

# ModelScope（魔搭）仓库 ID：Qwen 官方仓库在魔搭使用小写 org；bartowski 镜像同名。
# 已通过 modelscope HubApi.get_model_files() 逐个确认仓库存在。
_MODELSCOPE_REPO_IDS = {
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF": "qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF": "qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "Qwen/Qwen2.5-3B-Instruct-GGUF": "qwen/Qwen2.5-3B-Instruct-GGUF",
    "Qwen/Qwen2.5-7B-Instruct-GGUF": "qwen/Qwen2.5-7B-Instruct-GGUF",
    "Qwen/Qwen2.5-14B-Instruct-GGUF": "qwen/Qwen2.5-14B-Instruct-GGUF",
    "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF": "qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
    "bartowski/Llama-3.2-1B-Instruct-GGUF": "bartowski/Llama-3.2-1B-Instruct-GGUF",
    "bartowski/Llama-3.2-3B-Instruct-GGUF": "bartowski/Llama-3.2-3B-Instruct-GGUF",
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    "bartowski/gemma-2-2b-it-GGUF": "bartowski/gemma-2-2b-it-GGUF",
    "bartowski/gemma-2-9b-it-GGUF": "bartowski/gemma-2-9b-it-GGUF",
    "bartowski/Phi-3.5-mini-instruct-GGUF": "bartowski/Phi-3.5-mini-instruct-GGUF",
    "bartowski/Mistral-7B-Instruct-v0.3-GGUF": "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
    "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF": "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF": "qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
    "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF": "qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
    "Qwen/Qwen2.5-Coder-14B-Instruct-GGUF": "qwen/Qwen2.5-Coder-14B-Instruct-GGUF",
    "Qwen/Qwen2.5-32B-Instruct-GGUF": "qwen/Qwen2.5-32B-Instruct-GGUF",
    "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF": "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
    "bartowski/Llama-3.2-3B-Instruct-GGUF": "bartowski/Llama-3.2-3B-Instruct-GGUF",
    "bartowski/gemma-2-9b-it-GGUF": "bartowski/gemma-2-9b-it-GGUF",
    "bartowski/Phi-3.5-mini-instruct-GGUF": "bartowski/Phi-3.5-mini-instruct-GGUF",
    "bartowski/Mistral-Nemo-Instruct-2407-GGUF": "bartowski/Mistral-Nemo-Instruct-2407-GGUF",
    "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF": "bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
    "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF": "bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF",
    "bartowski/codegemma-7b-it-GGUF": "bartowski/codegemma-7b-it-GGUF",
    "bartowski/CodeQwen1.5-7B-Chat-GGUF": "bartowski/CodeQwen1.5-7B-Chat-GGUF",
    "bartowski/Yi-1.5-6B-Chat-GGUF": "bartowski/Yi-1.5-6B-Chat-GGUF",
}
_MODEL_DB = tuple(
    replace(
        spec,
        modelscope_repo_id=_MODELSCOPE_REPO_IDS.get(spec.repo_id, spec.repo_id),
    )
    for spec in _MODEL_DB
)
_SPEC_BY_KEY = {spec.key: spec for spec in _MODEL_DB}


@dataclass(frozen=True)
class ModelRecommendation:
    """一条推荐结果，UI 可直接渲染。"""

    model_name: str
    repo_id: str
    quant: str
    size_gb: float
    est_vram_gb: float
    est_ram_gb: float
    use_cases: tuple[str, ...]
    notes: str
    fit: str
    role: str
    est_tok_s: tuple[int, int]
    model_license: str
    params_b: float
    requires_agreement: bool = False
    modelscope_repo_id: str = ""
    # 全网搜索结果专用；本地推荐保持 source="local"。
    source: str = "local"
    source_label: str = ""
    downloads: int = 0
    last_modified: str = ""
    tags: tuple[str, ...] = ()
    # 全网搜索识别出的技术标签（distill / quantized / lora 等 key），
    # UI 用 TECH_TAG_LABELS 映射成中文胶囊文案。
    tech_tags: tuple[str, ...] = ()

    @property
    def is_remote(self) -> bool:
        return self.source not in {"", "local"}

    @property
    def role_label(self) -> str:
        return _ROLE_LABELS.get(self.role, self.role)

    @property
    def fit_label(self) -> str:
        return _FIT_LABELS.get(self.fit, self.fit)

    @property
    def tok_s_text(self) -> str:
        low, high = self.est_tok_s
        if low <= 0 and high <= 0:
            return "待评估"
        return f"{low}-{high} tok/s"

    def to_dict(self) -> dict[str, object]:
        return {
            "model_name": self.model_name,
            "repo_id": self.repo_id,
            "quant": self.quant,
            "size_gb": self.size_gb,
            "est_vram_gb": self.est_vram_gb,
            "est_ram_gb": self.est_ram_gb,
            "use_cases": list(self.use_cases),
            "notes": self.notes,
            "fit": self.fit,
            "role": self.role,
            "est_tok_s": list(self.est_tok_s),
            "model_license": self.model_license,
            "params_b": self.params_b,
            "requires_agreement": self.requires_agreement,
            "modelscope_repo_id": self.modelscope_repo_id,
            "source": self.source,
            "source_label": self.source_label,
            "downloads": self.downloads,
            "last_modified": self.last_modified,
            "tags": list(self.tags),
            "tech_tags": list(self.tech_tags),
        }


@dataclass(frozen=True)
class RecommendationPlan:
    """一次完整推荐：首选 + 流畅退路 + 备选，附带整体说明与警告。"""

    items: tuple[ModelRecommendation, ...]
    summary: str
    warnings: tuple[str, ...]
    tier: str

    @property
    def primary(self) -> ModelRecommendation:
        for rec in self.items:
            if rec.role == ROLE_RECOMMENDED:
                return rec
        raise LookupError("推荐计划缺少首选模型")

    @property
    def fallback(self) -> ModelRecommendation:
        for rec in self.items:
            if rec.role == ROLE_FALLBACK:
                return rec
        raise LookupError("推荐计划缺少流畅退路")

    @property
    def alternatives(self) -> tuple[ModelRecommendation, ...]:
        return tuple(rec for rec in self.items if rec.role == ROLE_ALTERNATIVE)


# ---------- tok/s 经验估算 ----------
_FULL_TOK_S = {
    0.5: (120, 200),
    1.5: (60, 100),
    2.0: (50, 90),
    3.0: (35, 55),
    3.8: (30, 50),
    7.0: (22, 35),
    8.0: (20, 32),
    9.0: (18, 28),
    14.0: (11, 18),
}
_MIXED_TOK_S = {
    0.5: (80, 140),
    1.5: (40, 70),
    2.0: (35, 60),
    3.0: (20, 35),
    3.8: (18, 30),
    7.0: (8, 14),
    8.0: (7, 13),
    9.0: (6, 12),
    14.0: (4, 8),
}
_CPU_TOK_S = {
    0.5: (15, 25),
    1.5: (8, 14),
    2.0: (7, 12),
    3.0: (5, 9),
    3.8: (4, 8),
    7.0: (3, 5),
    8.0: (3, 4),
    9.0: (2, 4),
    14.0: (1, 3),
}


def _speed_bucket(params_b: float) -> float:
    if params_b <= 0.75:
        return 0.5
    if params_b <= 1.75:
        return 1.5
    if params_b <= 2.5:
        return 2.0
    if params_b <= 3.4:
        return 3.0
    if params_b <= 5.0:
        return 3.8
    if params_b <= 7.5:
        return 7.0
    if params_b <= 8.5:
        return 8.0
    if params_b <= 10.0:
        return 9.0
    return 14.0


class ModelRecommender:
    """按硬件配置推荐可运行的本地模型。"""

    def __init__(
        self,
        *,
        min_vram_gb: float = 3.0,
        min_ram_gb: float = 8.0,
        min_partial_vram_gb: float = 2.0,
    ) -> None:
        self.min_vram_gb = float(min_vram_gb)
        self.min_ram_gb = float(min_ram_gb)
        self.min_partial_vram_gb = float(min_partial_vram_gb)

    @property
    def catalog(self) -> tuple[_ModelSpec, ...]:
        """内置模型库（只读）。"""
        return _MODEL_DB

    # ---------- 对外入口 ----------

    def recommend(self, hardware: HardwareInfo) -> list[ModelRecommendation]:
        """返回推荐列表：首选、流畅退路，其后为备选。"""
        return list(self.plan(hardware).items)

    def search(
        self,
        query: str,
        hardware: HardwareInfo | None = None,
    ) -> list[ModelRecommendation]:
        """在完整目录中按关键字搜索，并按本机适配度排序。

        关键字会匹配模型名、仓库、量化、场景和描述；多个关键字用空格分隔，
        必须全部命中（例如 ``qwen 7b``）。空关键字返回空列表，由 UI 恢复
        “智能推荐”视图。
        """
        terms = [term.lower() for term in (query or "").split() if term]
        if not terms:
            return []

        info = hardware or HardwareInfo()
        vram = max(0.0, float(info.vram_total_gb))
        ram = max(0.0, float(info.ram_total_gb))
        rank = {FIT_FULL: 0, FIT_MIXED: 1, FIT_CPU: 2, FIT_TOO_BIG: 3}
        results: list[ModelRecommendation] = []
        for spec in _MODEL_DB:
            haystack = " ".join(
                (
                    spec.model_name,
                    spec.repo_id,
                    spec.quant,
                    spec.key,
                    spec.description,
                    " ".join(spec.use_cases),
                )
            ).lower()
            if not all(term in haystack for term in terms):
                continue
            fit = self._assess(spec, vram, ram)
            results.append(self._make(spec, ROLE_SEARCH, fit))

        results.sort(
            key=lambda item: (
                rank.get(item.fit, 9),
                item.params_b,
                item.model_name.lower(),
            )
        )
        return results

    def plan(self, hardware: HardwareInfo) -> RecommendationPlan:
        """返回完整推荐计划（含汇总说明与警告）。"""
        vram = max(0.0, float(hardware.vram_total_gb))
        ram = max(0.0, float(hardware.ram_total_gb))

        if getattr(hardware, "is_integrated_or_virtual", False):
            return self._build_plan(
                hardware,
                tier="cpu",
                primary_key="qwen2.5-1.5b-q4",
                fallback_key="qwen2.5-0.5b-q4",
            )

        if vram < self.min_vram_gb or ram < self.min_ram_gb:
            return self._build_plan(
                hardware,
                tier="tiny",
                primary_key="qwen2.5-1.5b-q4",
                fallback_key="qwen2.5-0.5b-q4",
            )

        tier = self._tier_for(vram)
        return self._build_plan(
            hardware,
            tier=tier,
            primary_key=_TIER_PRIMARY[tier],
            fallback_key="qwen2.5-1.5b-q4",
        )

    # ---------- 内部逻辑 ----------

    @staticmethod
    def _tier_for(vram: float) -> str:
        if vram >= 12.0:
            return "high"
        if vram >= 8.0:
            return "mid_high"
        if vram >= 6.0:
            return "mid"
        if vram >= 4.0:
            return "low"
        return "minimum"

    @staticmethod
    def _spec(key: str) -> _ModelSpec:
        try:
            return _SPEC_BY_KEY[key]
        except KeyError as exc:  # 内置库缺条目属于编码错误
            raise KeyError(f"模型库中不存在 key: {key}") from exc

    def _assess(self, spec: _ModelSpec, vram: float, ram: float) -> str:
        """判断该模型在这台机器上能跑到什么程度。"""
        if vram >= spec.full_need_gb:
            return FIT_FULL
        if vram >= self.min_partial_vram_gb and ram >= spec.ram_need_gb:
            return FIT_MIXED
        if ram >= spec.ram_need_gb:
            return FIT_CPU
        return FIT_TOO_BIG

    @staticmethod
    def _estimate_tok_s(params_b: float, fit: str) -> tuple[int, int]:
        bucket = _speed_bucket(params_b)
        if fit == FIT_FULL:
            return _FULL_TOK_S.get(bucket, (20, 30))
        if fit == FIT_MIXED:
            return _MIXED_TOK_S.get(bucket, (5, 10))
        if fit == FIT_CPU:
            return _CPU_TOK_S.get(bucket, (2, 4))
        return (0, 0)

    def _make(
        self,
        spec: _ModelSpec,
        role: str,
        fit: str,
        note_override: str | None = None,
    ) -> ModelRecommendation:
        notes = f"{note_override or spec.description}；{_FIT_LABELS[fit]}"
        return ModelRecommendation(
            model_name=spec.model_name,
            repo_id=spec.repo_id,
            quant=spec.quant,
            size_gb=spec.size_gb,
            est_vram_gb=spec.full_need_gb,
            est_ram_gb=spec.ram_need_gb,
            use_cases=spec.use_cases,
            notes=notes,
            fit=fit,
            role=role,
            est_tok_s=self._estimate_tok_s(spec.params_b, fit),
            model_license=spec.model_license,
            params_b=spec.params_b,
            requires_agreement=spec.requires_agreement,
            modelscope_repo_id=spec.modelscope_repo_id,
        )

    def _build_plan(
        self,
        hardware: HardwareInfo,
        *,
        tier: str,
        primary_key: str,
        fallback_key: str,
    ) -> RecommendationPlan:
        vram = max(0.0, float(hardware.vram_total_gb))
        ram = max(0.0, float(hardware.ram_total_gb))

        primary_spec = self._spec(primary_key)
        fallback_spec = self._spec(fallback_key)

        primary_note = (
            "无独立显卡，已切换 CPU 极速模式，优先 1.5B 小模型"
            if tier == "cpu"
            else (
                "显存或内存不足，已降级到极小模型"
                if tier == "tiny"
                else None
            )
        )
        fallback_note = (
            "CPU 极速运行，体积小、响应快，但能力有限"
            if tier == "cpu"
            else (
                "极速运行，适合硬件，但能力很弱，仅适合简单问答"
                if tier == "tiny"
                else "极速运行，适合硬件，但能力较弱，适合快速问答或草稿"
            )
        )

        primary = self._make(
            primary_spec,
            ROLE_RECOMMENDED,
            self._assess(primary_spec, vram, ram),
            note_override=primary_note,
        )
        fallback = self._make(
            fallback_spec,
            ROLE_FALLBACK,
            self._assess(fallback_spec, vram, ram),
            note_override=fallback_note,
        )

        alternatives: list[ModelRecommendation] = []
        if tier not in {"tiny", "cpu"}:
            priority = _ALT_PRIORITY_MINIMUM if tier == "minimum" else _ALT_PRIORITY
            seen = {primary_spec.key, fallback_spec.key}
            for key in priority:
                if key in seen:
                    continue
                spec = self._spec(key)
                fit = self._assess(spec, vram, ram)
                if fit == FIT_TOO_BIG:
                    continue
                if tier == "minimum" and fit != FIT_FULL:
                    continue
                alternatives.append(self._make(spec, ROLE_ALTERNATIVE, fit))
                seen.add(key)
                if len(alternatives) >= 3:
                    break

        warnings = self._warnings(hardware, tier, primary)
        summary = self._summary(hardware, tier, primary)
        return RecommendationPlan(
            items=(primary, fallback, *alternatives),
            summary=summary,
            warnings=warnings,
            tier=tier,
        )

    def _summary(
        self,
        hardware: HardwareInfo,
        tier: str,
        primary: ModelRecommendation,
    ) -> str:
        return (
            f"显卡总显存 {hardware.vram_total_gb:.2f} GB、内存 {hardware.ram_total_gb:.2f} GB"
            f" → {_TIER_LABELS[tier]}：主推 {primary.model_name} ({primary.quant})，"
            f"{primary.fit_label}"
        )

    def _warnings(
        self,
        hardware: HardwareInfo,
        tier: str,
        primary: ModelRecommendation,
    ) -> tuple[str, ...]:
        vram = float(hardware.vram_total_gb)
        ram = float(hardware.ram_total_gb)
        messages: list[str] = []

        if getattr(hardware, "is_integrated_or_virtual", False):
            messages.append(
                "无独立显卡，已切换 CPU 极速模式，优先推荐 1.5B/0.5B 小模型。"
            )
        if vram < self.min_vram_gb:
            messages.append(
                f"显存只有 {vram:.1f} GB（低于 {self.min_vram_gb:g} GB 红线），已降级为极小模型。"
            )
        if ram < self.min_ram_gb:
            messages.append(
                f"系统内存只有 {ram:.1f} GB（低于 {self.min_ram_gb:g} GB 红线），建议关闭其他应用。"
            )
        if not hardware.has_cuda:
            messages.append(
                "未检测到 CUDA：GGUF 模型仍可在 CPU 上运行，但 tok/s 会明显下降。"
            )
        if tier != "tiny" and primary.fit == FIT_MIXED:
            messages.append(
                "显存不足以完整容纳首选模型，将自动混合推理（部分层在 CPU）。"
            )
        return tuple(messages)
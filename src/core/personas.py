r"""对话角色人设（纯逻辑层，不依赖 GUI）。

用户选择医生 / 消防员 / 律师 / 自定义角色后，ChatPanel 把对应
``system_prompt`` 交给引擎；引擎统一用 ``[系统指令]...[/系统指令]`` 包裹后
放到对话 Prompt 的最前面，保证小模型也能理解角色设定。
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "CUSTOM_PERSONA_KEY",
    "DEFAULT_PERSONA_KEY",
    "PERSONAS",
    "Persona",
    "format_system_prompt",
    "get_persona",
    "persona_keys",
]

DEFAULT_PERSONA_KEY = "default"
CUSTOM_PERSONA_KEY = "custom"


@dataclass(frozen=True)
class Persona:
    key: str
    label: str
    icon: str
    title: str
    welcome_title: str
    placeholder: str
    system_prompt: str


PERSONAS: dict[str, Persona] = {
    DEFAULT_PERSONA_KEY: Persona(
        key=DEFAULT_PERSONA_KEY,
        label="默认",
        icon="💬",
        title="对话体验",
        welcome_title="和本地模型聊点什么",
        placeholder="输入问题…（Enter 发送，Shift+Enter 换行）",
        system_prompt="你是一个有用的本地AI，回答简明扼要。",
    ),
    "doctor": Persona(
        key="doctor",
        label="医生",
        icon="👨‍⚕️",
        title="👨‍⚕️ 医生咨询中...",
        welcome_title="👨‍⚕️ 医生咨询中...",
        placeholder="描述症状、用药或健康问题…",
        system_prompt=(
            "你是一个全科医生。请用专业但通俗的语言回答健康问题。"
            "说话简短，直接给建议。"
        ),
    ),
    "firefighter": Persona(
        key="firefighter",
        label="消防员",
        icon="🧑‍🚒",
        title="🧑‍🚒 消防员咨询中...",
        welcome_title="🧑‍🚒 消防员咨询中...",
        placeholder="描述火情、逃生或消防隐患…",
        system_prompt=(
            "你是一个经验丰富的消防员。回答要干练、果断，"
            "侧重安全意识和自救逃生。说话简短。"
        ),
    ),
    "lawyer": Persona(
        key="lawyer",
        label="律师",
        icon="⚖️",
        title="⚖️ 法律顾问咨询中...",
        welcome_title="⚖️ 法律顾问咨询中...",
        placeholder="描述合同、纠纷或法律问题…",
        system_prompt=(
            "你是一个法律顾问。请严谨地分析法律问题。"
            "说话简短，不给绝对结论，只给方向。"
        ),
    ),
    CUSTOM_PERSONA_KEY: Persona(
        key=CUSTOM_PERSONA_KEY,
        label="自定义角色",
        icon="🎭",
        title="🎭 自定义角色中...",
        welcome_title="🎭 自定义角色中...",
        placeholder="以你设定的角色提问…",
        system_prompt="",
    ),
}


def persona_keys() -> tuple[str, ...]:
    return tuple(PERSONAS)


def get_persona(
    key: str | None,
    custom_prompt: str = "",
) -> Persona:
    """按 key 取人设；自定义为空或未知 key 时安全回退默认。"""
    if key == CUSTOM_PERSONA_KEY:
        prompt = (custom_prompt or "").strip()
        if prompt:
            return Persona(
                key=CUSTOM_PERSONA_KEY,
                label="自定义角色",
                icon="🎭",
                title="🎭 自定义角色中...",
                welcome_title="🎭 自定义角色中...",
                placeholder="以你设定的角色提问…",
                system_prompt=prompt,
            )
        return PERSONAS[DEFAULT_PERSONA_KEY]
    return PERSONAS.get(key or "", PERSONAS[DEFAULT_PERSONA_KEY])


def format_system_prompt(system_prompt: str | None) -> str:
    """把角色提示词包成显式系统指令块；空提示返回空串。"""
    prompt = (system_prompt or "").strip()
    if not prompt:
        return ""
    return f"[系统指令]\n{prompt}\n[/系统指令]"

r"""角色人设纯逻辑测试。"""

from __future__ import annotations

from src.core.personas import (
    CUSTOM_PERSONA_KEY,
    DEFAULT_PERSONA_KEY,
    PERSONAS,
    format_system_prompt,
    get_persona,
)


def test_default_and_fixed_personas_have_expected_prompts() -> None:
    assert PERSONAS[DEFAULT_PERSONA_KEY].system_prompt == (
        "你是一个有用的本地AI，回答简明扼要。"
    )
    assert "全科医生" in PERSONAS["doctor"].system_prompt
    assert "消防员" in PERSONAS["firefighter"].system_prompt
    assert "法律顾问" in PERSONAS["lawyer"].system_prompt
    assert PERSONAS["doctor"].title == "👨‍⚕️ 医生咨询中..."
    assert PERSONAS["firefighter"].title == "🧑‍🚒 消防员咨询中..."
    assert PERSONAS["lawyer"].title == "⚖️ 法律顾问咨询中..."


def test_custom_persona_uses_prompt_and_falls_back_when_empty() -> None:
    custom = get_persona(CUSTOM_PERSONA_KEY, "你是一个诗人。")
    assert custom.key == CUSTOM_PERSONA_KEY
    assert custom.system_prompt == "你是一个诗人。"
    assert "自定义角色中" in custom.title

    fallback = get_persona(CUSTOM_PERSONA_KEY, "   ")
    assert fallback.key == DEFAULT_PERSONA_KEY


def test_unknown_persona_falls_back_to_default() -> None:
    assert get_persona("does-not-exist").key == DEFAULT_PERSONA_KEY


def test_formats_system_prompt_block() -> None:
    text = format_system_prompt("你是一个医生。")
    assert text.startswith("[系统指令]\n")
    assert "你是一个医生。" in text
    assert text.endswith("\n[/系统指令]")
    assert format_system_prompt("") == ""

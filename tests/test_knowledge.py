r"""本地知识库读取、切片与检索测试。"""

from __future__ import annotations

from pathlib import Path

from src.core.knowledge import (
    MAX_FOLDERS,
    LocalKnowledgeBase,
    build_rag_prompt,
)


def _write(root: Path, name: str, text: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_load_chunks_and_search_txt(tmp_path: Path) -> None:
    folder = tmp_path / "docs"
    folder.mkdir()
    _write(
        folder,
        "safety.md",
        "火灾发生时保持冷静，先判断逃生通道。"
        "如果烟雾很大，弯腰低姿前进，不要乘坐电梯。"
        "到达安全区域后立即拨打 119。",
    )
    _write(
        folder,
        "health.txt",
        "失眠可以先固定起床时间，睡前一小时不看手机。"
        "如果持续两周以上，建议到睡眠门诊评估。",
    )
    _write(folder, "ignore.png", "not text")

    kb = LocalKnowledgeBase([str(folder)], chunk_size=20)
    result = kb.load()

    assert result.files == 2
    assert result.chunks >= 4
    assert result.skipped_files == 1
    assert kb.enabled is True
    assert all(len(chunk.text) <= 20 for chunk in kb.chunks)

    health = kb.search("失眠怎么办")
    assert "失眠" in health
    assert "health.txt" in health

    fire = kb.search("火灾 逃生")
    assert "火灾" in fire
    assert "safety.md" in fire
    assert kb.search("完全不存在的关键词") == ""


def test_missing_folder_is_reported(tmp_path: Path) -> None:
    kb = LocalKnowledgeBase([str(tmp_path / "missing")])
    result = kb.load()
    assert result.chunks == 0
    assert result.errors


def test_max_ten_folders_and_dedup(tmp_path: Path) -> None:
    dirs = []
    for index in range(12):
        folder = tmp_path / f"d{index}"
        folder.mkdir()
        dirs.append(str(folder))

    kb = LocalKnowledgeBase(dirs)
    assert len(kb.folders) == MAX_FOLDERS == 10

    ok, message = kb.add_folder(str(tmp_path / "extra" / "missing"))
    assert ok is False
    assert "最多" in message or "不存在" in message


def test_build_rag_prompt_contains_context_and_question() -> None:
    prompt = build_rag_prompt("怎么逃生？", "【片段 1】弯腰低姿前进")
    assert prompt.startswith("请基于以下本地知识库内容回答用户的问题")
    assert "[知识库内容]： " in prompt or "[知识库内容]：" in prompt
    assert "【片段 1】弯腰低姿前进" in prompt
    assert "[用户问题]：怎么逃生？" in prompt
    assert build_rag_prompt("x", "") == ""

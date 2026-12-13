r"""推荐引擎测试。

用本机真实 HardwareInfo 打印推荐列表（-s 才会显示 print 输出）::

    python -m pytest tests/test_recommender.py -q -s
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import src.core.recommender as rec
from src.core.hardware import HardwareInfo, HardwareScanner
from src.core.recommender import (
    ModelRecommendation,
    ModelRecommender,
    RecommendationPlan,
)


def _hw(vram: float = 4.0, ram: float = 16.0, cuda: bool = True) -> HardwareInfo:
    """构造固定硬件信息；可用显存故意置 0，证明推荐只看总显存。"""
    return HardwareInfo(
        cpu_name="Intel Core i5-11400H",
        ram_total_gb=ram,
        ram_available_gb=round(ram * 0.4, 2),
        gpu_name="NVIDIA GeForce RTX 3050 Ti Laptop GPU" if cuda else "",
        vram_total_gb=vram,
        vram_available_gb=0.0,
        has_cuda=cuda,
    )


def _print_plan(info: HardwareInfo, plan: RecommendationPlan) -> None:
    print("\n" + "=" * 74)
    print("FMzoz 模型推荐 —— 本机真实配置")
    print("=" * 74)
    print(
        f"硬件: {info.gpu_name or '(无独显)'} | "
        f"显存 {info.vram_total_gb:.2f} GB | 内存 {info.ram_total_gb:.2f} GB"
    )
    print(f"档位: {plan.tier}")
    print(f"总述: {plan.summary}")
    for warning in plan.warnings:
        print(f"警告: {warning}")
    print("-" * 74)
    for item in plan.items:
        print(f"[{item.role_label}] {item.model_name} ({item.quant})")
        print(f"    仓库     : {item.repo_id}")
        print(
            f"    预估占用 : 显存 {item.est_vram_gb:.2f} GB / 内存 {item.est_ram_gb:.2f} GB"
        )
        print(f"    预估速度 : {item.tok_s_text} | {item.fit_label}")
        print(f"    适用场景 : {' / '.join(item.use_cases)}")
        agreement = "（下载前需用户确认）" if item.requires_agreement else ""
        print(f"    模型许可 : {item.model_license}{agreement}")
        print(f"    说明     : {item.notes}")
        print()
    print("=" * 74)


def test_integrated_gpu_prefers_tiny_cpu_models() -> None:
    info = HardwareInfo(
        cpu_name="i5",
        ram_total_gb=16.0,
        ram_available_gb=8.0,
        gpu_name="Intel UHD Graphics",
        vram_total_gb=0.0,
        vram_available_gb=0.0,
        has_cuda=False,
        gpu_vendor="Intel",
        is_integrated_or_virtual=True,
    )

    plan = ModelRecommender().plan(info)

    assert plan.tier == "cpu"
    assert plan.primary.model_name.startswith("Qwen2.5-1.5B")
    assert plan.fallback.model_name.startswith("Qwen2.5-0.5B")
    assert "CPU" in plan.primary.notes
    assert any("无独立显卡" in warning for warning in plan.warnings)


def test_print_actual_recommendation() -> None:
    """用本机真实扫描结果打印推荐，并校验结构自洽。"""
    info = HardwareScanner().scan()
    plan = ModelRecommender().plan(info)
    _print_plan(info, plan)

    assert plan.items, "推荐列表不能为空"
    assert plan.primary.role == "recommended"
    assert plan.fallback.role == "fallback"
    assert plan.primary is plan.items[0]
    assert all(item.repo_id and item.quant for item in plan.items)
    assert plan.summary


def test_laptop_4gb_plan_matches_spec() -> None:
    """4 GB 显存 / 16 GB 内存：首选 7B Q4（混合推理），退路 1.5B Q4。"""
    plan = ModelRecommender().plan(_hw(4.0, 16.0))

    assert plan.tier == "low"
    assert "7B" in plan.primary.model_name
    assert plan.primary.quant == "Q4_K_M"
    assert plan.primary.fit == "mixed"
    assert "混合推理" in plan.primary.notes

    assert "1.5B" in plan.fallback.model_name
    assert plan.fallback.quant == "Q4_K_M"
    assert "极速运行" in plan.fallback.notes

    roles = [item.role for item in plan.items]
    assert roles.count("recommended") == 1
    assert roles.count("fallback") == 1
    assert roles.index("recommended") < roles.index("fallback")


@pytest.mark.parametrize(
    ("vram", "ram"),
    [(2.0, 16.0), (0.0, 16.0), (8.0, 6.0), (2.9, 16.0)],
)
def test_red_line_uses_tiny_models(vram: float, ram: float) -> None:
    plan = ModelRecommender().plan(_hw(vram, ram))

    assert plan.tier == "tiny"
    assert "1.5B" in plan.primary.model_name
    assert "0.5B" in plan.fallback.model_name
    assert plan.warnings, "红线档必须给出警告"
    assert any("红线" in warning for warning in plan.warnings)


@pytest.mark.parametrize(
    ("vram", "tier", "quant", "name_hint", "fit_contains"),
    [
        (3.5, "minimum", "Q4_K_M", "3B", "全显存"),
        (4.0, "low", "Q4_K_M", "7B", "混合推理"),
        (6.5, "mid", "Q4_K_M", "7B", "全显存"),
        (8.0, "mid_high", "Q5_K_M", "7B", "全显存"),
        (12.0, "high", "Q4_K_M", "14B", "全显存"),
        (16.0, "high", "Q4_K_M", "14B", "全显存"),
    ],
)
def test_vram_tiers(
    vram: float,
    tier: str,
    quant: str,
    name_hint: str,
    fit_contains: str,
) -> None:
    plan = ModelRecommender().plan(_hw(vram, 32.0))

    assert plan.tier == tier
    assert plan.primary.quant == quant
    assert name_hint in plan.primary.model_name
    assert fit_contains in plan.primary.fit_label


def test_uses_total_vram_not_available() -> None:
    """可用显存为 0 但总显存 4 GB 时，仍应推荐 7B，而不是误判成极小模型。"""
    info = _hw(4.0, 16.0)
    assert info.vram_available_gb == 0.0

    plan = ModelRecommender().plan(info)
    assert "7B" in plan.primary.model_name
    assert plan.tier == "low"


def test_recommend_returns_plain_list() -> None:
    recs = ModelRecommender().recommend(_hw(4.0, 16.0))

    assert isinstance(recs, list)
    assert len(recs) >= 2
    assert all(isinstance(item, ModelRecommendation) for item in recs)
    assert recs[0].role == "recommended"
    assert recs[1].role == "fallback"


def test_plan_items_are_distinct() -> None:
    plan = ModelRecommender().plan(_hw(4.0, 16.0))
    keys = {(item.repo_id, item.quant) for item in plan.items}
    assert len(keys) == len(plan.items), "推荐列表中出现重复模型"
    assert 1 <= len(plan.alternatives) <= 3


def test_estimate_fields_are_consistent() -> None:
    for hw in (_hw(4.0, 16.0), _hw(8.0, 32.0), _hw(2.0, 8.0)):
        for item in ModelRecommender().recommend(hw):
            assert item.est_vram_gb >= item.size_gb
            assert item.est_ram_gb >= item.size_gb
            low, high = item.est_tok_s
            assert 0 < low <= high
            assert item.use_cases
            assert item.model_license


def test_model_database_is_reasonable() -> None:
    specs = rec._MODEL_DB

    assert 20 <= len(specs) <= 40, "V2.0.0 模型库应包含 20-40 个条目"
    assert len({spec.key for spec in specs}) == len(specs), "模型 key 重复"

    for spec in specs:
        assert spec.repo_id.count("/") == 1, f"仓库 ID 格式错误: {spec.repo_id}"
        assert spec.quant
        assert spec.size_gb > 0
        assert spec.model_license
        assert spec.use_cases
        assert spec.params_b > 0


def test_no_cuda_is_warned() -> None:
    plan = ModelRecommender().plan(_hw(4.0, 16.0, cuda=False))
    assert any("CUDA" in warning for warning in plan.warnings)


def test_recommender_module_has_no_gui_dependency() -> None:
    source = Path(rec.__file__).read_text(encoding="utf-8")
    for banned in ("PySide6", "QApplication", "QMessageBox", "QFileDialog"):
        assert banned not in source, f"recommender.py 不应依赖 GUI: {banned}"


def test_import_does_not_pull_qt() -> None:
    code = (
        "import sys; import src.core.recommender; "
        "assert 'PySide6' not in sys.modules, 'recommender 不应导入 PySide6'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_modelscope_repo_ids_are_populated() -> None:
    specs = rec._MODEL_DB
    assert all(spec.modelscope_repo_id for spec in specs)
    assert all(
        spec.modelscope_repo_id.count("/") == 1 for spec in specs
    )

    qwen_7b = next(
        spec for spec in specs if spec.key == "qwen2.5-7b-q4"
    )
    assert qwen_7b.modelscope_repo_id == (
        "qwen/Qwen2.5-7B-Instruct-GGUF"
    )

    plan = ModelRecommender().plan(_hw(4.0, 16.0))
    assert all(item.modelscope_repo_id for item in plan.items)
    assert plan.primary.to_dict()["modelscope_repo_id"].startswith("qwen/")


def test_search_filters_full_catalog_and_marks_role() -> None:
    recommender = ModelRecommender()
    results = recommender.search("qwen", _hw(4.0, 16.0))

    assert len(results) >= 8
    assert all("qwen" in item.model_name.lower() for item in results)
    assert all(item.role == "search" for item in results)
    assert all(item.role_label == "搜索结果" for item in results)


def test_search_matches_code_scene_and_multiple_terms() -> None:
    recommender = ModelRecommender()
    code_results = recommender.search("Code", _hw(4.0, 16.0))
    names = {item.model_name.lower() for item in code_results}
    assert any("coder" in name for name in names)
    assert any("codegemma" in name for name in names)
    assert any("codeqwen" in name for name in names)

    multi = recommender.search("qwen 7b", _hw(4.0, 16.0))
    assert multi
    assert all("qwen" in item.model_name.lower() for item in multi)
    assert all("7b" in item.model_name.lower() for item in multi)


def test_search_orders_by_hardware_fit_and_can_be_empty() -> None:
    recommender = ModelRecommender()
    results = recommender.search("qwen", _hw(4.0, 16.0))
    rank = {"full": 0, "mixed": 1, "cpu": 2, "too_big": 3}
    scores = [rank[item.fit] for item in results]
    assert scores == sorted(scores)

    assert recommender.search("no-such-model-xyz", _hw(4.0, 16.0)) == []
    assert recommender.search("   ", _hw(4.0, 16.0)) == []


def test_default_plan_still_prefers_five_items() -> None:
    plan = ModelRecommender().plan(_hw(4.0, 16.0))
    assert len(plan.items) == 5
    assert len(ModelRecommender().catalog) == 30
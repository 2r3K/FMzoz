r"""生成软著申请材料：源码文档与软件说明书。

用法（项目根目录）::

    .venv\Scripts\python.exe scripts\make_copyright_docs.py

输出：
- docs/source_code.docx        前 30 页 + 后 30 页，40 行/页
- docs/source_code_full.docx   应用源码完整版，50 行/页
- docs/Software_Manual.docx    软件说明书（含 UI 截图）

说明：源码文档与软件说明书对应当前产品 V2.3.0。
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

SOURCE_VERSION = "V2.3.0"
PRODUCT_VERSION = "V2.3.0"
SOURCE_TITLE = f"软件全称：FMzoz - 本地AI模型部署工具，版本号：{SOURCE_VERSION}"
PRODUCT_TITLE = f"FMzoz - 本地AI模型部署工具 · 软件说明书 · {PRODUCT_VERSION}"
LINES_PER_PAGE = 50
SUBMIT_PAGES = 30


# ---------------------------------------------------------------------------
# 通用 OOXML 小工具
# ---------------------------------------------------------------------------


def _set_east_asia(run, font_name: str) -> None:
    run.font.name = font_name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), font_name)


def _style_font(style, name: str, size: float, *, bold: bool | None = None) -> None:
    style.font.name = name
    style.font.size = Pt(size)
    if bold is not None:
        style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.rFonts
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)


def _add_page_field(paragraph) -> None:
    """插入 Word PAGE 域，显示当前页码。"""
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(separate)
    run._r.append(text)
    run._r.append(end)


def _header_footer(
    section,
    *,
    header_text: str,
    footer_prefix: str = "第 ",
    footer_suffix: str = " 页",
    different_first_page: bool = False,
) -> None:
    section.different_first_page_header_footer = different_first_page

    for part, text, align in (
        (section.header, header_text, WD_ALIGN_PARAGRAPH.CENTER),
        (section.footer, footer_prefix, WD_ALIGN_PARAGRAPH.CENTER),
    ):
        paragraph = part.paragraphs[0]
        paragraph.alignment = align
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        if text == footer_prefix:
            run = paragraph.add_run(text)
            _set_east_asia(run, "Microsoft YaHei")
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor(0x77, 0x81, 0x8F)
            _add_page_field(paragraph)
            tail = paragraph.add_run(footer_suffix)
            _set_east_asia(tail, "Microsoft YaHei")
            tail.font.size = Pt(8)
            tail.font.color.rgb = RGBColor(0x77, 0x81, 0x8F)
        else:
            run = paragraph.add_run(text)
            _set_east_asia(run, "Microsoft YaHei")
            run.font.size = Pt(8)
            run.font.color.rgb = RGBColor(0x77, 0x81, 0x8F)
            # 页眉下边框
            ppr = paragraph._p.get_or_add_pPr()
            pbdr = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            bottom.set(qn("w:val"), "single")
            bottom.set(qn("w:sz"), "4")
            bottom.set(qn("w:space"), "2")
            bottom.set(qn("w:color"), "B8C4D6")
            pbdr.append(bottom)
            ppr.append(pbdr)


def _set_cell_shading(cell, hex_fill: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), hex_fill)
    shading.set(qn("w:val"), "clear")
    tcpr.append(shading)


def _add_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(8)
    run = paragraph.add_run(text)
    _set_east_asia(run, "Microsoft YaHei")
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x6D, 0x76, 0x86)


def _add_picture(
    document: Document, path: Path, caption: str, width_cm: float = 15.4
) -> None:
    if not path.is_file():
        raise SystemExit(f"缺少截图：{path}")
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    _add_caption(document, caption)


# ---------------------------------------------------------------------------
# 源码提取与源码文档
# ---------------------------------------------------------------------------


def _app_source_files() -> list[Path]:
    files = [ROOT / "main.py"]
    files.extend(sorted((ROOT / "src").rglob("*.py")))
    return [path for path in files if path.is_file()]


def _all_source_files() -> list[Path]:
    ignored = {
        ".venv",
        "build",
        "dist",
        "__pycache__",
        "vendor",
        ".pytest_cache",
        "FMzoz_DLC",
        "python_env",
    }
    result: list[Path] = []
    for path in ROOT.rglob("*.py"):
        parts = set(path.parts)
        if parts & ignored:
            continue
        if any(part.startswith("pytest-cache-files-") for part in path.parts):
            continue
        result.append(path)
    # 让提交版的前 30 页从应用入口开始，测试/构建脚本放在最后。
    order = {
        "main.py": 0,
        "build.py": 3,
    }

    def sort_key(path: Path) -> tuple[int, str]:
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith("src/"):
            group = 1
        elif relative.startswith("scripts/"):
            group = 2
        elif relative.startswith("tests/"):
            group = 4
        else:
            group = order.get(relative, 5)
        return group, relative.lower()

    return sorted(result, key=sort_key)


def _source_lines(files: list[Path], *, markers: bool = True) -> list[str]:
    lines: list[str] = []
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        if markers:
            lines.append(f"# ===== File: {relative} =====")
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            lines.append(f"# [读取失败] {relative}: {exc}")
            continue
        for raw in text.splitlines():
            line = raw.replace("\t", "    ").rstrip()
            if not line:
                continue
            lines.append(line)
    return lines


def _pages(lines: list[str]) -> list[list[str]]:
    return [
        lines[index : index + LINES_PER_PAGE]
        for index in range(0, len(lines), LINES_PER_PAGE)
    ]


def _submission_lines(lines: list[str]) -> tuple[list[str], int, int]:
    pages = _pages(lines)
    total_pages = len(pages)
    if total_pages <= SUBMIT_PAGES * 2:
        selected = pages
    else:
        selected = pages[:SUBMIT_PAGES] + pages[-SUBMIT_PAGES:]
    flat = [line for page in selected for line in page]
    return flat, total_pages, len(selected)


def _build_source_docx(
    lines: list[str],
    target: Path,
    *,
    header_text: str,
    title: str,
) -> None:
    document = Document()
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(1.9)
    section.bottom_margin = Cm(1.6)
    section.left_margin = Cm(1.6)
    section.right_margin = Cm(1.6)
    section.header_distance = Cm(0.7)
    section.footer_distance = Cm(0.7)

    normal = document.styles["Normal"]
    _style_font(normal, "Consolas", 7.5)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing = Pt(13.5)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY

    _header_footer(section, header_text=header_text)

    for index, line in enumerate(lines):
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(0)
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.line_spacing = Pt(13.5)
        paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        paragraph.paragraph_format.keep_together = False
        paragraph.paragraph_format.keep_with_next = False
        paragraph.paragraph_format.widow_control = False
        if index and index % LINES_PER_PAGE == 0:
            paragraph.paragraph_format.page_break_before = True
        run = paragraph.add_run(line)
        _set_east_asia(run, "Microsoft YaHei")
        run.font.size = Pt(7.5)

    document.core_properties.title = title
    document.core_properties.subject = "软件著作权申请材料"
    document.core_properties.author = "FMzoz"
    document.save(target)


# ---------------------------------------------------------------------------
# 软件说明书
# ---------------------------------------------------------------------------


def _body(
    document: Document,
    text: str,
    *,
    size: float = 10.5,
    bold: bool = False,
    color: tuple[int, int, int] | None = None,
    space_after: float = 6,
) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = 1.35
    run = paragraph.add_run(text)
    _set_east_asia(run, "Microsoft YaHei")
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def _bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(3)
    paragraph.paragraph_format.line_spacing = 1.25
    run = paragraph.add_run(text)
    _set_east_asia(run, "Microsoft YaHei")
    run.font.size = Pt(10.5)


def _heading(document: Document, text: str, level: int = 1) -> None:
    paragraph = document.add_paragraph()
    if level == 1:
        paragraph.paragraph_format.space_before = Pt(14)
        paragraph.paragraph_format.space_after = Pt(8)
        run = paragraph.add_run(text)
        _set_east_asia(run, "Microsoft YaHei")
        run.font.size = Pt(18)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x1F, 0x3F, 0x6B)
        # 标题下细线
        ppr = paragraph._p.get_or_add_pPr()
        pbdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "8")
        bottom.set(qn("w:space"), "3")
        bottom.set(qn("w:color"), "3B82F6")
        pbdr.append(bottom)
        ppr.append(pbdr)
    else:
        paragraph.paragraph_format.space_before = Pt(10)
        paragraph.paragraph_format.space_after = Pt(5)
        run = paragraph.add_run(text)
        _set_east_asia(run, "Microsoft YaHei")
        run.font.size = Pt(13)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x2F, 0x5D, 0xA8)
    paragraph.paragraph_format.keep_with_next = True


def _table(
    document: Document,
    rows: list[tuple[str, str]],
    *,
    widths: tuple[float, float] = (4.0, 11.8),
) -> None:
    table = document.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    header = table.rows[0].cells
    for cell, text in zip(header, ("项目", "说明")):
        _set_cell_shading(cell, "1F3F6B")
        cell.text = ""
        paragraph = cell.paragraphs[0]
        run = paragraph.add_run(text)
        _set_east_asia(run, "Microsoft YaHei")
        run.font.size = Pt(10)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    for index, (key, value) in enumerate(rows):
        cells = table.add_row().cells
        for cell, text in zip(cells, (key, value)):
            if index % 2 == 0:
                _set_cell_shading(cell, "EEF4FB")
            cell.text = ""
            paragraph = cell.paragraphs[0]
            run = paragraph.add_run(text)
            _set_east_asia(run, "Microsoft YaHei")
            run.font.size = Pt(10)
    for row in table.rows:
        row.cells[0].width = Cm(widths[0])
        row.cells[1].width = Cm(widths[1])


def _build_manual(target: Path) -> None:
    document = Document()
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.2)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.4)
    section.right_margin = Cm(2.4)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)
    _header_footer(
        section,
        header_text=PRODUCT_TITLE,
        different_first_page=True,
    )

    normal = document.styles["Normal"]
    _style_font(normal, "Microsoft YaHei", 10.5)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.35

    # 封面
    document.add_paragraph()
    icon = document.add_paragraph()
    icon.alignment = WD_ALIGN_PARAGRAPH.CENTER
    icon.add_run().add_picture(str(DOCS / "v1_icon.png"), width=Cm(5.2))
    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(24)
    run = title.add_run("FMzoz - 本地AI模型部署工具")
    _set_east_asia(run, "Microsoft YaHei")
    run.font.size = Pt(28)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1F, 0x3F, 0x6B)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("软件说明书")
    _set_east_asia(run, "Microsoft YaHei")
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(0x3B, 0x82, 0xF6)

    version = document.add_paragraph()
    version.alignment = WD_ALIGN_PARAGRAPH.CENTER
    version.paragraph_format.space_before = Pt(30)
    run = version.add_run(f"版本号：{PRODUCT_VERSION}")
    _set_east_asia(run, "Microsoft YaHei")
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(0x55, 0x60, 0x70)

    date_paragraph = document.add_paragraph()
    date_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = date_paragraph.add_run(f"{date.today():%Y年%m月}")
    _set_east_asia(run, "Microsoft YaHei")
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x77, 0x81, 0x8F)
    document.add_page_break()

    # 目录
    _heading(document, "目 录")
    for item in (
        "1  软件简介",
        "2  运行环境",
        "3  核心功能说明",
        "4  操作指南",
        "5  常见问题与注意事项",
        "6  技术架构与目录说明",
        "7  版权与免责声明",
    ):
        _body(document, item, size=11, space_after=4)
    document.add_page_break()

    # 1 软件简介
    _heading(document, "1  软件简介")
    _body(
        document,
        "FMzoz - 本地AI模型部署工具是一款面向普通用户的 Windows 桌面工具，"
        "用于检测本机硬件、推荐适合的 GGUF 模型、下载或导入模型，"
        "并在本机完成对话推理。软件不提供联网生成式 AI 服务，"
        "聊天内容、模型文件和推理过程均不离开本机。",
    )
    _body(
        document,
        "软件针对“第一次接触本地大模型”的用户做了大量防呆设计："
        "自动读取 CPU、内存、显卡与显存；根据硬件与模型大小给出推荐等级；"
        "下载与加载前先检查资源；模型过大时弹出风险提示；"
        "切换页面时后台扫描模型目录，避免界面卡死；"
        "出现未捕获异常时显示友好的“中箭”弹窗并保留完整日志。",
    )
    _heading(document, "1.1  目标用户", level=2)
    _bullet(document, "希望在本地运行大模型、但不想配置 Python / CUDA 环境的普通用户。")
    _bullet(document, "需要离线使用、对聊天内容隐私敏感的用户。")
    _bullet(document, "需要快速判断“这台电脑能跑多大模型”的用户。")
    _heading(document, "1.2  主要特性", level=2)
    _bullet(document, "硬件检测与模型推荐：CPU、内存、NVIDIA 显卡/显存、存储路径。")
    _bullet(document, "本地模型库：扫描、导入、打开目录、安全删除 GGUF。")
    _bullet(document, "全网搜索：HuggingFace / ModelScope 实时搜索，支持多 GGUF 版本选择。")
    _bullet(document, "技术标签：蒸馏 / 量化 / 剪枝 / 全量微调 / LoRA微调 / 指令微调，多选组合搜索。")
    _bullet(document, "本地对话：加载 GGUF 后流式生成，支持 Markdown、停止与简短回答。")
    _bullet(document, "加载前资源预检：内存/显存不足时“继续加载 / 退出加载”。")
    _bullet(document, "一键解压启动器：自动创建桌面图标并启动主程序。")
    _bullet(document, "角色人设：默认 / 医生 / 消防员 / 律师 / 自定义，提示词注入对话。")
    _bullet(document, "本地知识库：最多 10 个文件夹，支持 txt/md/pdf 的切片与关键字检索。")
    _bullet(document, "功能工作台：工具集精简加载模型，提供 TXT/MD 文档分段翻译与另存为。")
    _bullet(document, "云端算力：OpenAI 兼容 API，设置页拉取模型，对话页 SSE 流式输出。")
    _bullet(document, "商业级兜底：像素图标、桌面快捷方式、全局异常弹窗与完整日志。")

    # 2 运行环境
    document.add_page_break()
    _heading(document, "2  运行环境")
    _heading(document, "2.1  硬件与系统要求", level=2)
    _table(
        document,
        [
            ("操作系统", "Windows 10 / 11 64 位（不支持 32 位、ARM64 绿色版）"),
            ("CPU", "x86-64，建议 4 核以上；预编译 CPU wheel 使用 AVX2"),
            ("内存", "建议 8 GB 以上；7B 模型建议 16 GB"),
            ("显卡", "可选 NVIDIA 显卡；需要另装 CUDA/Vulkan wheel 才能 GPU 加速"),
            ("磁盘", "至少 5–10 GB 空闲空间，模型越多需求越大"),
            ("运行库", "Microsoft Visual C++ 2015-2022 Redistributable (x64)"),
            ("显示", "建议 1280×720 以上；窗口默认 1180×760，小屏自动收缩"),
        ],
    )
    _body(
        document,
        "绿色版不需要安装 Python，解压后直接运行 FMzoz.exe。"
        "首次启动会在桌面静默创建“FMzoz - 本地AI模型部署工具”快捷方式；"
        "公司电脑若禁止写桌面，创建失败不会影响使用。",
        space_after=8,
    )
    _heading(document, "2.2  数据与目录", level=2)
    _body(
        document,
        "配置、日志保存在 %LOCALAPPDATA%\\fmzoz；模型默认保存在软件推荐的非系统盘目录，"
        "也可在“设置”中修改。卸载软件不会删除模型文件。",
    )

    # 3 核心功能
    document.add_page_break()
    _heading(document, "3  核心功能说明")
    _heading(document, "3.1  硬件检测与模型推荐", level=2)
    _body(
        document,
        "启动后左侧显示 CPU、内存、显卡与存储信息；右侧按“全显存 / 混合 / CPU / 放不下”"
        "给出推荐、流畅退路和备选模型。每张卡片显示量化、大小、预计显存/内存与许可证。",
    )
    _add_picture(document, DOCS / "v1_home.png", "图 1  首次打开：硬件检测与模型推荐")

    _heading(document, "3.2  全网搜索与模型下载", level=2)
    _body(
        document,
        "搜索框支持本地推荐过滤与全网搜索。全网模式会并发查询 HuggingFace 与 ModelScope，"
        "首次加载 20 条，滚动到底部继续加载；搜索框右侧的“搜索”按钮或回车才会发起请求，"
        "输入过程中不联网。下载支持断点续传、取消、继续和打开文件夹。"
        "V2.1.0 在搜索框下方增加“蒸馏 / 量化 / 剪枝 / 全量微调 / LoRA微调 / 指令微调”"
        "多选标签胶囊：选中后会把 distill、GGUF、pruned、finetune、lora、instruct 等"
        "英文关键词与用户输入组合成查询参数；结果卡片名称下方用灰色小字显示识别到的中文标签。",
    )
    _add_picture(document, DOCS / "v1_tech_tags_search.png", "图 2  全网搜索与技术标签筛选")

    _heading(document, "3.3  本地模型库", level=2)
    _body(
        document,
        "模型库扫描默认目录与手动导入目录，支持打开文件夹和安全删除。"
        "扫描在后台线程执行，切页时不会冻结界面；导入、删除和刷新后会自动后台重扫。",
    )
    _add_picture(document, DOCS / "v1_library_scanning.png", "图 3  模型库后台扫描进度")

    _heading(document, "3.4  本地对话与加载前预检", level=2)
    _body(
        document,
        "选择 GGUF 后可加载到本地引擎并对话。回答默认简短：先给结论，通常不超过 3 句话。"
        "加载前会比较模型大小、可用内存/显存与推理后端能力；资源不足时弹出"
        "“继续加载 / 退出加载”，避免用户点下按钮后直接卡死。",
    )
    _add_picture(document, DOCS / "v1_chat_scanning.png", "图 4  对话页后台扫描模型")
    _add_picture(
        document,
        DOCS / "v1_load_fit_warning.png",
        "图 5  加载前资源不足提示",
        width_cm=12.0,
    )

    _heading(document, "3.5  异常兜底与日志", level=2)
    _body(
        document,
        "软件替换了全局 sys.excepthook。未捕获异常会把完整 traceback 写入日志，"
        "并弹出“发生了一点小意外”的“中箭”弹窗；《按钮》打开日志，《退出》优雅退出。",
    )
    _add_picture(
        document,
        DOCS / "v1_crash_dialog.png",
        "图 6  未捕获异常“中箭”弹窗",
        width_cm=12.0,
    )

    _heading(document, "3.6  工具集与文档翻译", level=2)
    _body(
        document,
        "顶部导航“工具集”提供精简模型加载区和工具卡片。文档翻译支持点击、双击或拖拽 "
        ".txt / .md 文件；软件优先按 UTF-8 读取，兼容 GB18030 与 UTF-16 BOM，"
        "按每段不超过 1000 字符切分，逐段交给当前模型翻译；界面显示进度，"
        "完成后弹出“另存为”，默认保存为“原名_translated.txt”。"
        "未加载模型、文件格式不支持或文件为空时都会给出明确提示。",
    )
    _add_picture(document, DOCS / "v1_tools_workbench.png", "图 7  工具集工作台")
    _add_picture(
        document,
        DOCS / "v1_translation_dropzone.png",
        "图 8  文档翻译拖拽区",
        width_cm=14.0,
    )

    _heading(document, "3.7  图标与桌面快捷方式", level=2)
    _body(
        document,
        "软件使用用户绘制的像素风图标，并生成 16–256 像素多尺寸 ICO，"
        "用于主窗口、任务栏、exe 与桌面快捷方式。打包版首次启动会在后台静默创建桌面快捷方式。",
    )
    _add_picture(document, DOCS / "v1_icon.png", "图 9  像素风应用图标", width_cm=5.0)

    _heading(document, "3.8  云端算力（OpenAI 兼容）", level=2)
    _body(
        document,
        "设置页新增云端算力配置：API Base URL、API Key、测试连通性并拉取模型列表。"
        "API Key 落盘时做 Base64 混淆，不写入日志，也不拼到 URL 中。"
        "对话页与工具集的“引擎”下拉框可在“本地 GGUF / 云端 API”之间切换；"
        "云端对话通过 POST /chat/completions 的 SSE 流式返回，逐段更新气泡，"
        "支持中途停止。401、超时、网络错误都会转换为中文提示，错误信息不包含 Key。",
    )
    _body(
        document,
        "V2.1.0 在 Base URL 上方增加“服务提供商”下拉框，内置 DeepSeek、"
        "智谱 AI、月之暗面、MiniMax、阿里云百炼、火山引擎、百度千帆 7 家"
        "OpenAI 兼容厂商，以及自定义 1 至自定义 5 共 5 个槽位。选择预设厂商时"
        "自动填入固定 Base URL 并锁定为只读；选择自定义槽位时输入框清空并可编辑，"
        "各槽位地址分别保存，重启后自动恢复。下拉框下方提供对应厂商控制台链接。",
    )
    _add_picture(
        document,
        DOCS / "v1_cloud_provider_preset.png",
        "图 10  服务商预设自动填充并锁定",
    )
    _add_picture(
        document,
        DOCS / "v1_cloud_provider_custom.png",
        "图 11  自定义槽位清空并可编辑",
    )
    _add_picture(document, DOCS / "v1_cloud_chat.png", "图 12  对话页云端 API 模式")

    _heading(document, "3.9  实验室（Lab / 模拟量化）", level=2)
    _body(
        document,
        "顶部导航在“设置”右侧新增“🧪 实验室”。实验室首页为黑色极客面板，"
        "提供“⚗️ 模型量化器”入口，并在顶部固定显示黄色警告：实验性功能"
        "极其消耗 CPU、极易崩溃，请确保有足够硬盘空间。量化器不自动扫描，"
        "用户点击“扫描本地 FP16/BF16 模型”后，软件递归扫描默认模型目录和"
        "手动导入目录，识别 safetensors、pth、pt、bin、ckpt 等非 GGUF 文件。"
        "选中模型后可选择 Q4_K_M、Q5_K_M、Q6_K、Q8_0 和输出目录，点击"
        "“🚀 开始量化”启动后台 QThread 任务。",
    )
    _body(
        document,
        "V2.1.0 同时引入 CapabilityManager 硬件能力分级：低配（显存不足 8 GB "
        "或内存不足 32 GB）锁定为演示模拟模式，顶部显示黄色提示；中配"
        "（8 GB 显存 + 32 GB 内存起）开放 LoRA/向量微调接口；高配"
        "（24 GB 显存 + 64 GB 内存起）解锁真实量化、全量微调、剪枝和蒸馏框架。"
        "低配机器点击量化时，日志会明确记录“已静默降级为模拟模式”，"
        "不会伪造真实执行结果。真实量化接口已预留 llama-quantize subprocess，"
        "但当前安装包不携带 C++ 工具链。",
        color=(0x8A, 0x4B, 0x12),
    )
    _body(
        document,
        "模拟任务约 10 秒完成，进度条从 0% 走到 100%，绿色滚动日志依次输出"
        "加载权重、计算缩放因子、矩阵压缩、写 GGUF 文件头等阶段；用户可中止。"
        "完成后在输出目录真实生成 64 KB 占位文件“模型名-格式.gguf”，"
        "文件带 GGUF 魔数与 FMZOZ_SIMULATED_QUANTIZATION 标记。"
        "技术透明度：量化功能目前为架构验证与 UI 模拟。底层真实 C++ "
        "llama-quantize 集成将在未来的版本中通过打包二进制文件实现。",
        color=(0x8A, 0x4B, 0x12),
        bold=True,
    )
    _add_picture(document, DOCS / "v1_lab_entry.png", "图 14  实验室入口")
    _add_picture(
        document,
        DOCS / "v1_lab_quantizer.png",
        "图 15  量化器扫描、模型选择与输出设置",
    )
    _add_picture(
        document,
        DOCS / "v1_lab_running.png",
        "图 16  模拟量化滚动日志",
    )

    _heading(document, "3.10  模型蒸馏（Model Distillation）", level=2)
    _body(
        document,
        "V2.1.0 在实验室入口新增“⚗️ 模型蒸馏”。蒸馏页提供教师模型、"
        "学生模型、训练数据集目录和输出目录四个选择槽位，并提供标准 KD、"
        "特征对齐、注意力迁移三种策略。教师模型参数量必须大于学生模型，"
        "否则显示红字“教师模型参数应大于学生模型，请重新选择。”并禁用"
        "开始按钮；数据集目录中没有 .jsonl/.txt 时同样拦截。",
    )
    _body(
        document,
        "低配机器进入 Mock 模式，约 12 秒内滚动输出数据集加载、教师/学生"
        "初始化、CUDA OOM 降级、Epoch 1/3 到 3/3 的 Loss/Acc/LR 日志，"
        "最终写出 48 KB 占位文件“学生模型-distilled-策略.gguf”，"
        "文件带 GGUF 魔数与 FMZOZ_SIMULATED_DISTILLATION 标记。"
        "高配机器的真实模式预留 Hugging Face transformers + Trainer / "
        "DeepSpeed / peft 接口；当前明确抛 NotImplementedError，不伪造训练成功。",
        color=(0x8A, 0x4B, 0x12),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v1_distill_config.png",
        "图 17  模型蒸馏四槽位配置",
    )
    _add_picture(
        document,
        DOCS / "v1_distill_guard.png",
        "图 18  教师/学生参数防呆",
    )
    _add_picture(
        document,
        DOCS / "v1_distill_running.png",
        "图 19  蒸馏终端滚动日志",
    )

    _heading(document, "3.11  模型剪枝（Model Pruning）", level=2)
    _body(
        document,
        "V2.1.0 在实验室入口新增“✂️ 模型剪枝”。页面提供待剪枝模型、"
        "剪枝策略（L1 Norm / Magnitude / Random）、0%-90% 稀疏度滑块"
        "（默认 50%）与输出目录。稀疏度超过 80% 时显示黄色警告："
        "超过 80% 的稀疏度可能导致模型完全失去回答能力，建议配合后续微调。",
    )
    _body(
        document,
        "低配机器进入 Mock 模式，约 12 秒按“分析权重分布 → 计算重要性 → "
        "剪除连接 → 重新打包”输出日志，包括 291 层分析、被移除参数数量与"
        "精度下降警告，最后生成 48 KB 占位文件“模型名-sparsity-50.gguf”，"
        "带 GGUF 魔数与 FMZOZ_SIMULATED_PRUNING 标记。高配机器预留 "
        "Neural Compressor / torch.nn.utils.prune 接口，当前明确抛 "
        "NotImplementedError，不伪造剪枝结果。",
        color=(0x8A, 0x4B, 0x12),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v1_prune_config.png",
        "图 21  模型剪枝策略与稀疏度滑块",
    )
    _add_picture(
        document,
        DOCS / "v1_prune_warning.png",
        "图 22  超过 80% 稀疏度黄色警告",
    )
    _add_picture(
        document,
        DOCS / "v1_prune_running.png",
        "图 23  剪枝终端滚动日志",
    )

    _heading(document, "3.12  全量微调（Full Fine-tuning）", level=2)
    _body(
        document,
        "V2.1.0 在实验室入口新增“🧠 全量微调”。页面提供基础模型、"
        "训练数据集目录、输出目录、学习率下拉框（默认 2e-5）和训练轮数"
        "（默认 3）。开始按钮上方固定显示红色警告：全量微调会更新模型"
        "所有参数，通常需要 80GB 以上显存，普通电脑强行运行会导致内存"
        "溢出或死机。",
    )
    _body(
        document,
        "低配机器进入 Mock 模式。终端第一行固定为“正在检测硬件能力...”，"
        "随后根据显卡显存打印 VRAM insufficient, entering MOCK mode。"
        "约 14 秒内滚动输出全参数初始化、56GB 显存警告、Epoch 1/3 到"
        " 3/3 的 Loss/LR、高强度矩阵乘法警告，最后生成 64 KB 占位文件"
        "“模型名-full-ft.gguf”，带 GGUF 魔数与"
        "FMZOZ_SIMULATED_FULL_FINETUNE 标记。高配真实模式预留 "
        "transformers.Trainer + DeepSpeed/FSDP，并明确要求处理 fp16/bf16 "
        "混合精度；当前明确抛 NotImplementedError，不伪造训练成功。",
        color=(0x8A, 0x4B, 0x12),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v1_full_ft_config.png",
        "图 24  全量微调配置与红色显存警告",
    )
    _add_picture(
        document,
        DOCS / "v1_full_ft_running.png",
        "图 25  全量微调 Mock 训练终端",
    )

    _heading(document, "3.13  向量微调（Embedding Fine-tuning）", level=2)
    _body(
        document,
        "V2.1.0 在实验室入口新增“📐 向量微调”。页面提供基础 Embedding 模型、"
        "语料库文件夹、输出目录、Batch Size（4/8/16/32，默认 8）和训练轮数"
        "（默认 3）。界面顶部用绿色文字提示：向量微调不会改变模型的对话能力，"
        "而是让模型在本地知识库检索时更精准。",
    )
    _body(
        document,
        "低配机器进入 Mock 模式，约 12 秒模拟文本抽取、三元组/正负样本构建、"
        "Cosine Similarity Loss 与检索评估；终端输出 Epoch 1/3 到 3/3 的"
        " Cosine Loss，并生成 64 KB 占位文件“模型名-custom-embedding.bin”，"
        "带 FMZOZ_SIMULATED_EMBEDDING 标记。中高配真实模式预留 "
        "sentence-transformers 的 SentenceTransformer + "
        "MultipleNegativesRankingLoss/CosineSimilarityLoss，当前明确抛 "
        "NotImplementedError，不伪造训练成功。",
        color=(0x0B, 0x6B, 0x5F),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v1_embedding_config.png",
        "图 26  向量微调配置与绿色知识库引导",
    )
    _add_picture(
        document,
        DOCS / "v1_embedding_running.png",
        "图 27  向量微调 Cosine Loss 训练终端",
    )

    _heading(document, "3.14  指令微调（Instruction Fine-tuning）", level=2)
    _body(
        document,
        "V2.1.0 在实验室入口新增“📝 指令微调”。页面提供基础模型、指令数据集"
        "文件夹、输出目录、LoRA Rank（8/16/32/64，默认 16）、学习率"
        "（1e-4 / 2e-5，默认 1e-4）和训练轮数（默认 3）。界面顶部橙色提示："
        "指令微调能让模型听懂指令，推荐使用 LoRA 模式，仅需 8GB 显存即可尝试。",
    )
    _body(
        document,
        "低配机器进入 Mock 模式，约 13 秒模拟指令格式化、LoRA 适配器注入、"
        "可训练参数统计与 CrossEntropy Loss；终端输出 Trainable params: "
        "21.5M / All params: 7.6B / Trainable%: 0.28，以及 Epoch 1/3 到"
        " 3/3 的 CrossEntropy Loss，最后生成 64 KB 占位文件"
        "“模型名-instruct-lora-r16.gguf”，带 FMZOZ_SIMULATED_INSTRUCTION_"
        "FINETUNE 标记。V2.2.0 起真实模式改为选择 HuggingFace 模型目录，"
        "由重型训练 DLC 的 heavy_worker.py 使用 transformers + peft + "
        "datasets 执行真实 LoRA 训练，支持 4-bit QLoRA、真实 step/epoch/loss "
        "日志、中止与 adapter 校验；详见 3.22。",
        color=(0xB4, 0x53, 0x09),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v1_instruction_config.png",
        "图 28  指令微调 LoRA 配置与橙色引导",
    )
    _add_picture(
        document,
        DOCS / "v1_instruction_running.png",
        "图 29  指令微调 CrossEntropy 训练终端",
    )
    _add_picture(
        document,
        DOCS / "v1_lab_entry.png",
        "图 30  实验室六按钮首页与全生命周期闭环标语",
    )

    _heading(document, "3.15  真实引擎 DLC（Real Engine DLC）", level=2)
    _body(
        document,
        "由于真实的 AI 训练/量化引擎（PyTorch、CUDA、llama.cpp 等）体积"
        "高达数 GB，V2.1.0 采用 DLC（扩展包）模式独立分发，预留命名规范"
        "FMzoz_vX.X.X_win64_engine_DLC.zip。主程序不内置这些重型依赖。",
    )
    _body(
        document,
        "用户解压 DLC 后，在实验室点击“📂 导入真实引擎 (DLC)”选择文件夹。"
        "程序校验 llama-quantize.exe 或 python_runtime/，并强制要求合法的"
        " runtime_manifest.json（version 非空、components 非空），随后把"
        "绝对路径写入 configs/real_runtime.json。若选择盘符根目录，提示"
        "“请选择解压后的引擎包文件夹”；若组件或清单缺失，弹窗提示导入失败；"
        "若记录路径后来被删除，自动清空状态并降级为未导入。硬件达标且 DLC "
        "就绪时显示绿色“真实引擎已就绪，将执行真实任务”。",
        color=(0x1F, 0x5F, 0x8B),
        bold=True,
    )
    _body(
        document,
        "DLC 就绪后，量化器会调用 DLC 内的 llama-quantize.exe，并通过 Popen "
        "逐行实时回显真实工具输出。V2.3.0 已接通真实 GGUF 量化与指令/LoRA、"
        "蒸馏、剪枝、全量微调、向量微调五类重型训练；缺少组件或依赖时"
        "会明确中文报错而不是伪装成功。",
    )
    _add_picture(
        document,
        DOCS / "v1_runtime_import.png",
        "图 31  实验室真实引擎 DLC 导入按钮",
    )
    _add_picture(
        document,
        DOCS / "v1_runtime_ready.png",
        "图 32  真实引擎 DLC 就绪状态",
    )

    _heading(document, "3.16  DLC 制作规范（V2.1.0）", level=2)
    _body(
        document,
        "完整规范见 docs/DLC_GUIDE.md。DLC 命名规范为 "
        "FMzoz_vX.X.X_win64_engine_DLC.zip；解压后的文件夹必须包含 "
        "runtime_manifest.json（version 非空、components 非空），并至少"
        "包含 llama-quantize.exe 或 python_runtime/ 之一。文档给出标准目录树、"
        "PowerShell 打包命令、SHA256、许可证与失败排查表。",
    )
    _body(
        document,
        "仓库提供 scripts/make_dlc_test_pack.py，默认生成 "
        "dist/FMzoz_v2.3.0_win64_engine_DLC_Test.zip。测试包含假 "
        "llama-quantize.exe、假 python_runtime 与合法清单，只用于验证导入"
        "绿字状态，不能执行真实量化或训练。",
    )

    _heading(document, "3.17  重型训练引擎 DLC（V2.3.0）", level=2)
    _body(
        document,
        "DLC 根目录同时包含 python_env/ 与 heavy_worker.py（旧名"
        " trainer_worker.py 兼容）时，判定为重型训练 DLC。兼容 "
        "python_env/heavy_worker.py、python_env/trainer_worker.py、根目录 "
        "heavy_worker.py 等位置；worker 完全缺失时自动从主程序复制"
        " heavy_worker.py。RuntimeManager 调用 python_env/python.exe -c "
        "\"import torch; import transformers; print(torch.cuda.is_available())\""
        " 验证环境，并把 heavy_training / heavy_verified / cuda_available "
        "写入 real_runtime.json。硬件达标且环境通过时显示“重型训练引擎"
        "就绪，硬件已达标，可执行蒸馏 / 剪枝 / 全量 / 向量 / 指令训练”。",
    )
    _body(
        document,
        "主进程通过 HeavyTrainingRunner 使用 subprocess.Popen 调用 DLC 的 "
        "python_env/python.exe 与 heavy_worker.py，逐行抓取 stdout/stderr "
        "并实时写入实验室终端。V2.3.0 的 heavy_worker.py 以 --task 分支实现 "
        "instruction/lora、distill、prune、full_finetune、embedding 五类"
        "真实任务，使用 transformers、peft、datasets 与 sentence-transformers，"
        "并支持流式日志、取消与产物校验。完整构建方法"
        "见 docs/Heavy_DLC_Guide.md：嵌入版 Python、._pth、pip、CUDA wheel、"
        "依赖安装、打包与排错。",
        color=(0x1F, 0x5F, 0x8B),
        bold=True,
    )

    _heading(document, "3.18  引擎卸载与路径自检（V2.1.0）", level=2)
    _body(
        document,
        "RuntimeManager.unload_engine() 只解除挂载：清除内存状态，把"
        " real_runtime.json 写成 not_installed，不删除用户的 DLC 文件。"
        "界面在已安装时显示“⏏️ 卸载引擎”，二次确认后绿色横幅消失、"
        "导入按钮恢复、硬件不达标时回到黄色演示模式。",
    )
    _body(
        document,
        "每次启动或进入实验室都会重新校验记录路径。若 DLC 文件夹被移动或"
        "删除，状态写成 path_missing，顶部显示黄色“检测到之前的真实引擎"
        "路径已失效，已自动为您卸载。请重新导入 DLC。”该提示会持续到重新"
        "导入，不会因再次刷新而消失。",
        color=(0x8A, 0x4B, 0x12),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v1_runtime_unload.png",
        "图 33  卸载真实引擎按钮",
    )
    _add_picture(
        document,
        DOCS / "v1_runtime_unload_confirm.png",
        "图 34  卸载二次确认弹窗",
    )

    _heading(document, "3.19  实验室模型扫描进度（V2.1.0）", level=2)
    _body(
        document,
        "进入蒸馏、剪枝、全量微调、向量微调或指令微调页面时，"
        "LibraryManager.scan_all() 与 QuantizerEngine.scan_models() 改由"
        "后台 _LabScanWorker(QThread) 执行。页面立即切换，顶部显示"
        "“正在扫描本地模型，请稍候…”和不定进度条；扫描完成后统一填充"
        "五组模型下拉框。重复切换页面复用当前扫描，关闭窗口时等待线程"
        "结束，避免 QThread 残留。",
        color=(0x1F, 0x5F, 0x8B),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v1_lab_model_scan.png",
        "图 35  实验室模型扫描进度条",
    )

    _heading(document, "3.20  真实量化与 DLC 组件清单（V2.1.0）", level=2)
    _body(
        document,
        "真实量化命令为 llama-quantize.exe input.gguf output.gguf Q4_K_M。"
        "DLC 目录中的根目录、bin/、llama.cpp/、tools/、runtime/ 等位置都可"
        "自动解析工具；quantizer 使用读线程与队列通过 subprocess.Popen 逐行"
        "读取 stdout/stderr，支持中止，并在返回码成功后校验输出文件存在、"
        "不小于 1 KB 且以 GGUF 开头。成功后主窗口刷新本地模型库与对话/工具集"
        "模型列表；缺少 llama-quantize.exe 时明确报错，不伪造成功。",
    )
    _body(
        document,
        "runtime_manifest.json 的 version 与 components 会在实验室顶部显示，"
        "并把 llama.cpp / python_runtime / torch / transformers / peft / "
        "bitsandbytes / cuda / sentence-transformers / neural-compressor "
        "等组件映射为中文能力说明。",
        color=(0x1F, 0x5F, 0x8B),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v2_dlc_components.png",
        "图 36  DLC 版本与组件清单",
    )
    _add_picture(
        document,
        DOCS / "v2_real_quantize_logs.png",
        "图 37  真实 llama-quantize 日志输出",
    )

    _heading(document, "3.21  强制真实模式（V2.1.1）", level=2)
    _body(
        document,
        "V2.1.1 在设置页新增“实验室设置”卡片，提供“关闭实验室模拟（强制真实模式）”"
        "复选框，默认不勾选。勾选后保存会写入 settings.json 的 lab_force_real，"
        "并立即通知实验室面板，无需重启。强制模式开启后，实验室顶部显示黄色"
        "“已开启强制真实模式”横幅，低配硬件不再自动进入 Mock。",
    )
    _body(
        document,
        "执行前先检查所需 DLC 组件：量化需要 llama-quantize.exe，重型训练需要"
        "python_env 与 heavy_worker.py（兼容 trainer_worker.py）。组件缺失时弹出明确中文错误；组件齐全"
        "但硬件不足时弹出“强行继续 / 取消”确认框，默认取消。确认后量化通过"
        "DLC 内 llama-quantize.exe 真实执行，并用 Popen 实时回显 stdout/stderr；"
        "可用“中止”终止进程，结束后校验输出存在、大小和 GGUF 文件头。",
        color=(0x1F, 0x5F, 0x8B),
        bold=True,
    )
    _add_picture(
        document,
        DOCS / "v2_settings_force_real.png",
        "图 38  设置页的强制真实模式开关",
    )
    _add_picture(
        document,
        DOCS / "v2_force_real_banner.png",
        "图 39  强制真实模式黄色横幅",
    )
    _add_picture(
        document,
        DOCS / "v2_real_quantize_force_logs.png",
        "图 40  低配强制真实模式下的真实量化日志",
    )

    _heading(document, "3.22  真实 LoRA 指令微调（V2.2.0）", level=2)
    _body(
        document,
        "V2.2.0 将指令微调从 Mock 骨架推进到真实执行链路。"
        "heavy_worker.py 使用 AutoModelForCausalLM.from_pretrained 加载基础模型，"
        "CUDA 使用 fp16 与 device_map=auto，无 GPU 时改用 CPU/fp32；"
        "可选 --load_in_4bit 通过 BitsAndBytesConfig 启用 4-bit QLoRA。"
        "脚本递归读取目录内 .jsonl/.json/.txt 数据，容错识别 "
        "instruction/input/output、prompt/completion、context/response、"
        "messages 等常见字段，并使用 transformers.Trainer + "
        "peft.LoraConfig/get_peft_model 执行训练。",
    )
    _body(
        document,
        "主程序 InstructionFineTuningJob 在强制真实模式或硬件达标且重型 DLC "
        "就绪时，调用 python_env\\python.exe heavy_worker.py，传入 --task "
        "instruction、--model_path、--dataset_dir、--output_dir、--lora_rank、"
        "--epochs、--learning_rate、--batch_size、--max_length，可选 "
        "--load_in_4bit。HeavyTrainingRunner 使用 subprocess.Popen 合并 "
        "stdout/stderr，由独立线程逐行读取；主线程检测取消事件，Windows 上"
        "可终止进程树。训练输出 [heavy][train] step=N/M epoch=... loss=... "
        "lr=...，终端第一行显示“正在启动真实指令微调（LoRA）…”。",
        color=(0x1F, 0x5F, 0x8B),
        bold=True,
    )
    _body(
        document,
        "训练结束校验退出码与输出目录中的 adapter_config.json、"
        "adapter_model.safetensors（或 adapter_model.bin），并拒绝旧文件未"
        "更新的情况。成功提示“指令微调完成”，失败显示明确中文原因；"
        "缺少重型训练 DLC、python_env\\python.exe、heavy_worker.py 或 adapter "
        "文件时不会静默回退 Mock。低配强制模式仍先弹“强行继续 / 取消”确认框。"
        "本机实测 Windows + RTX 3050 Ti 4GB + Qwen2-1.5B + 4-bit QLoRA + "
        "LoRA rank 8 + 22 条样本 + 1 epoch，约 14 秒生成约 35.3 MB 的 "
        "adapter_model.safetensors。",
    )
    _add_picture(
        document,
        DOCS / "v2_instruction_force_confirm.png",
        "图 41  低配真实指令微调的强行继续/取消确认框",
    )
    _add_picture(
        document,
        DOCS / "v2_instruction_real_logs.png",
        "图 42  真实 LoRA 指令微调终端日志",
    )

    _heading(document, "3.23  四类真实训练任务（V2.3.0）", level=2)
    _body(
        document,
        "V2.3.0 将蒸馏、剪枝、全量微调、向量微调从 Mock 骨架推进到真实执行链路。"
        "四个 Job 的 Real 分支通过 src/core/heavy_task.py 公共层解析重型 DLC，"
        "调用 python_env/python.exe heavy_worker.py，使用 subprocess.Popen "
        "流式读取 stdout/stderr，支持中止，并在结束后校验输出文件存在、非空"
        "且为本次新写入；缺少 DLC、python_env、heavy_worker.py、依赖或产物时"
        "输出中文错误，绝不回退 Mock。",
    )
    _body(
        document,
        "蒸馏任务加载教师/学生 Transformers 模型，在 torch.no_grad() 下生成"
        "教师软标签，学生用 KL 散度 + 交叉熵训练；支持 standard_kd、"
        "feature_alignment（隐藏层投影 MSE）与 attention_transfer（eager "
        "注意力图 MSE），并校验教师参数量大于学生、词表一致。剪枝任务对全部"
        "torch.nn.Linear 使用 torch.nn.utils.prune，输出剪除参数数量与实际"
        "稀疏度，保存模型并建议继续微调；neural-compressor 为可选依赖，"
        "缺少时只记录提示。全量微调将全部参数设为可训练并由 "
        "transformers.Trainer 训练，CUDA 可用时自动选择 fp16/bf16；OOM 时"
        "输出中文建议。向量微调使用 sentence-transformers 训练正样本对/三元组，"
        "根据数据自动选择 MultipleNegativesRankingLoss 或 CosineSimilarityLoss，"
        "保存包含 modules.json 的可加载目录；缺少 sentence-transformers 时"
        "精确输出“请安装 sentence-transformers”。",
        color=(0x1F, 0x5F, 0x8B),
        bold=True,
    )
    _body(
        document,
        "UI 为四个页面补齐参数与“选择目录…”按钮；非强制模式下硬件不足或重型"
        "DLC 未就绪时保持 Mock，强制真实但缺少组件时明确弹窗报错；低配强制"
        "真实继续复用“强行继续 / 取消”确认框，默认取消。四个页面的真实终端"
        "日志以及缺少重型 DLC 时的错误提示如下图所示。本机以极小型本地模型"
        "验证了四条真实链路，全部测试共 546 个通过。",
    )
    _add_picture(
        document,
        DOCS / "v230_distill_force_confirm.png",
        "图 43  蒸馏低配强制真实确认框（强行继续 / 取消）",
    )
    _add_picture(
        document,
        DOCS / "v230_distill_real_logs.png",
        "图 44  真实蒸馏终端日志（feature_alignment）",
    )
    _add_picture(
        document,
        DOCS / "v230_prune_real_logs.png",
        "图 45  真实剪枝终端日志与实际稀疏度",
    )
    _add_picture(
        document,
        DOCS / "v230_full_real_logs.png",
        "图 46  真实全量微调终端日志",
    )
    _add_picture(
        document,
        DOCS / "v230_embedding_real_logs.png",
        "图 47  真实向量微调终端日志",
    )
    _add_picture(
        document,
        DOCS / "v230_distill_error.png",
        "图 48  蒸馏缺少重型训练 DLC 的错误提示",
    )
    _add_picture(
        document,
        DOCS / "v230_prune_error.png",
        "图 49  剪枝缺少重型训练 DLC 的错误提示",
    )
    _add_picture(
        document,
        DOCS / "v230_full_error.png",
        "图 50  全量微调缺少重型训练 DLC 的错误提示",
    )
    _add_picture(
        document,
        DOCS / "v230_embedding_error.png",
        "图 51  向量微调缺少重型训练 DLC 的错误提示",
    )

    # 4 操作指南
    document.add_page_break()
    _heading(document, "4  操作指南")
    _heading(document, "4.1  解压与首次启动", level=2)
    for text in (
        "把 FMzoz_v2.3.0_win64_green.zip 完整解压到一个文件夹，不要直接在压缩包里双击。",
        "双击根目录的【点击这里启动】FMzoz_Setup.exe。Windows SmartScreen 提示时，点“更多信息 → 仍要运行”。",
        "首次启动会在桌面创建“FMzoz - 本地AI模型部署工具”快捷方式；之后可从桌面启动。",
        "如果系统缺少 VC++ 运行库，会提示安装；可以点“仍然启动”强行进入，但 AI 推理可能失败。",
    ):
        _bullet(document, text)
    _add_picture(
        document,
        DOCS / "v1_welcome.png",
        "图 52  首次启动欢迎提示（只显示一次）",
        width_cm=15.0,
    )

    _heading(document, "4.2  下载或导入模型", level=2)
    for text in (
        "在“硬件与推荐”页选一张推荐卡片，点“下载”；下载源可在“设置”切换。",
        "已有 GGUF 时，进入“本地模型库 → 导入本地模型”，选择模型文件夹。",
        "导入只记录路径，不会移动、复制或删除原文件。",
        "下载完成后模型会自动出现在模型库和对话下拉框。",
    ):
        _bullet(document, text)

    _heading(document, "4.3  加载并对话", level=2)
    for text in (
        "进入“对话体验”，选择模型，点“加载模型”。",
        "如果弹出资源风险提示，资源紧张时建议点“退出加载”，换 Q4/Q3 等更小量化。",
        "加载完成后输入问题，按 Enter 发送；Shift+Enter 换行；生成中可点“停止”。",
        "回答默认简短；需要详细说明时，在问题里明确写“请详细展开”。",
    ):
        _bullet(document, text)

    _heading(document, "4.4  使用文档翻译", level=2)
    for text in (
        "进入“工具集”，在上方选择并加载一个 GGUF 模型。",
        "点开“📄 文档翻译”，点击/双击拖拽区选择 .txt 或 .md，或直接把文件拖进去。",
        "点“开始翻译”，软件按 1000 字符分段处理并显示进度；完成后选择保存位置。",
        "目前只支持纯文本；PDF、DOCX、EXE 等会被拦截并提示先转换为 txt。",
    ):
        _bullet(document, text)

    _heading(document, "4.5  设置与维护", level=2)
    for text in (
        "“设置”可修改模型存储路径和下载源；修改后立即生效，无需重启。",
        "“本地模型库”支持打开模型所在文件夹和删除模型；删除前会二次确认。",
        "全部数据在 %LOCALAPPDATA%\\fmzoz；删除该目录可重置设置与日志，不会删除模型。",
    ):
        _bullet(document, text)

    _heading(document, "4.6  配置云端 API", level=2)
    for text in (
        "打开“设置 → 云端算力配置”，填写 API Base URL 与 API Key。",
        "点“测试连通性并拉取模型列表”，选择模型后点“保存设置”。",
        "对话页/工具集把“引擎”切到“云端 API”，即可使用；无需加载本地模型。",
        "云端模式会把对话消息发送给对应服务商；API Key 仅保存在本机配置中。",
    ):
        _bullet(document, text)

    # 5 常见问题
    document.add_page_break()
    _heading(document, "5  常见问题与注意事项")
    _heading(document, "5.1  Windows Defender / 360 拦截", level=2)
    _body(
        document,
        "由于个人开发者未购买商业数字签名证书，Windows Defender 或 360 可能误报。"
        "请添加信任，或点击“更多信息 → 仍要运行”。请只从可信来源获取压缩包。",
    )
    _heading(document, "5.2  缺少 VC++ 运行库", level=2)
    _body(
        document,
        "如果启动提示缺少微软运行库，请安装 Microsoft Visual C++ 2015-2022 Redistributable (x64)。"
        "安装后重新启动软件；仍可点“仍然启动”强行进入，但本地 AI 可能加载失败。",
    )
    _heading(document, "5.3  模型加载失败 / 显存不足", level=2)
    _body(
        document,
        "优先换更小的量化（Q4_K_M → Q3_K_M → Q2_K），关闭游戏、浏览器硬件加速和录屏程序。"
        "加载前预检提示“可能无法运行”时，不建议强行加载。",
    )
    _heading(document, "5.4  下载慢 / 搜索失败", level=2)
    _body(
        document,
        "在“设置”切换下载源；全网搜索失败时检查网络/代理，换更短关键词，"
        "或使用源码版 scripts\\fix_network.bat 自动测试镜像并修复端点。",
    )

    # 6 技术架构
    document.add_page_break()
    _heading(document, "6  技术架构与目录说明")
    _table(
        document,
        [
            ("界面层", "PySide6 / Qt Widgets，深色 QSS 主题，QThread 异步扫描与推理"),
            ("业务层", "硬件检测、模型推荐、下载器、模型库、加载前预检、配置管理"),
            ("推理层", "llama-cpp-python 加载 GGUF，支持 CPU / CUDA / Vulkan"),
            ("网络层", "httpx / huggingface_hub / ModelScope OpenAPI"),
            ("打包", "PyInstaller onedir + windowed，绿色免安装 zip"),
            ("文档", "README、User Guide、软著源码文档、软件说明书"),
        ],
    )
    _heading(document, "6.1  目录结构", level=2)
    for text in (
        "src/core：硬件、推荐、下载、模型库、配置、推理、预检。",
        "src/ui：主窗口、对话页、模型库页、设置页、异常弹窗。",
        "scripts：网络自检、图标转换、软著材料生成。",
        "tests：546 个自动化测试，覆盖核心逻辑与 UI 状态。",
    ):
        _bullet(document, text)

    # 7 版权
    _heading(document, "7  版权与免责声明")
    _body(
        document,
        "FMzoz 源代码采用 Apache License 2.0；第三方组件许可证见 THIRD_PARTY_NOTICES.md。"
        "模型版权归原作者所有，生成内容由模型产生，请自行判断其准确性。"
        "本工具默认提供本地模型下载、硬件检测与本地推理；用户也可自行配置"
        "OpenAI 兼容的云端 API，云端模式下聊天内容会发送到对应服务商。"
        "模型文件在本地处理，模型版权归原作者所有。",
    )
    _body(
        document,
        "由于个人开发者未购买商业数字签名证书，安装时若被 Windows Defender / 360 拦截，"
        "请添加信任或点击“仍要运行”。",
        color=(0x8A, 0x4B, 0x12),
        bold=True,
    )

    document.core_properties.title = f"FMzoz - 本地AI模型部署工具 软件说明书 {PRODUCT_VERSION}"
    document.core_properties.subject = "软件著作权申请材料"
    document.core_properties.author = "FMzoz"
    document.save(target)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)

    app_files = _app_source_files()
    app_lines = _source_lines(app_files)
    all_files = _all_source_files()
    all_lines = _source_lines(all_files)
    submit_all, total_all_pages, selected_all_pages = _submission_lines(all_lines)
    source_doc = DOCS / "source_code.docx"
    _build_source_docx(
        submit_all,
        source_doc,
        header_text=SOURCE_TITLE,
        title=f"FMzoz - 本地AI模型部署工具 {SOURCE_VERSION} 源程序（前30页+后30页）",
    )
    print(
        f"source_code.docx: {len(all_files)} 文件, {len(all_lines)} 行, "
        f"完整 {total_all_pages} 页, 提交 {selected_all_pages} 页"
    )

    submit_app, total_app_pages, selected_app_pages = _submission_lines(app_lines)
    app_doc = DOCS / "source_code_app.docx"
    _build_source_docx(
        submit_app,
        app_doc,
        header_text=SOURCE_TITLE,
        title=f"FMzoz - 本地AI模型部署工具 {SOURCE_VERSION} 应用源程序（前30页+后30页）",
    )
    print(
        f"source_code_app.docx: {len(app_files)} 文件, {len(app_lines)} 行, "
        f"完整 {total_app_pages} 页, 提交 {selected_app_pages} 页"
    )

    full_doc = DOCS / "source_code_full.docx"
    _build_source_docx(
        all_lines,
        full_doc,
        header_text=SOURCE_TITLE,
        title=f"FMzoz - 本地AI模型部署工具 {SOURCE_VERSION} 完整源程序",
    )
    print(f"source_code_full.docx: {len(all_lines)} 行, {len(_pages(all_lines))} 页")

    manual_doc = DOCS / "Software_Manual.docx"
    _build_manual(manual_doc)
    print(f"Software_Manual.docx: {manual_doc.stat().st_size} 字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""生成软著申请材料：源码文档与软件说明书。

用法（项目根目录）::

    .venv\Scripts\python.exe scripts\make_copyright_docs.py

输出：
- docs/source_code.docx        前 30 页 + 后 30 页，40 行/页
- docs/source_code_full.docx   应用源码完整版，50 行/页
- docs/Software_Manual.docx    软件说明书（含 UI 截图）

说明：源码文档页眉按用户要求固定为 V1.0.0；软件说明书对应当前产品 V1.0.1。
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

SOURCE_VERSION = "V1.0.0"
PRODUCT_VERSION = "V1.0.1"
SOURCE_TITLE = f"软件全称：FMzoz 本地AI模型助手，版本号：{SOURCE_VERSION}"
PRODUCT_TITLE = f"FMzoz 本地AI模型助手 · 软件说明书 · {PRODUCT_VERSION}"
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
    ignored = {".venv", "build", "dist", "__pycache__", "vendor", ".pytest_cache"}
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
    run = title.add_run("FMzoz 本地AI模型助手")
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
        "FMzoz 本地AI模型助手是一款面向普通用户的 Windows 桌面工具，"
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
    _bullet(document, "本地对话：加载 GGUF 后流式生成，支持 Markdown、停止与简短回答。")
    _bullet(document, "加载前资源预检：内存/显存不足时“继续加载 / 退出加载”。")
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
        "首次启动会在桌面静默创建“FMzoz - 本地AI助手”快捷方式；"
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
        "输入过程中不联网。下载支持断点续传、取消、继续和打开文件夹。",
    )
    _add_picture(document, DOCS / "v1_remote_search.png", "图 2  全网实时搜索")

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

    _heading(document, "3.6  图标与桌面快捷方式", level=2)
    _body(
        document,
        "软件使用用户绘制的像素风图标，并生成 16–256 像素多尺寸 ICO，"
        "用于主窗口、任务栏、exe 与桌面快捷方式。打包版首次启动会在后台静默创建桌面快捷方式。",
    )
    _add_picture(document, DOCS / "v1_icon.png", "图 7  像素风应用图标", width_cm=5.0)

    # 4 操作指南
    document.add_page_break()
    _heading(document, "4  操作指南")
    _heading(document, "4.1  解压与首次启动", level=2)
    for text in (
        "把 FMzoz_v1.0.1_win64_green.zip 完整解压到一个文件夹，不要直接在压缩包里双击。",
        "双击根目录的 FMzoz.exe。Windows SmartScreen 提示时，点“更多信息 → 仍要运行”。",
        "首次启动会在桌面创建“FMzoz - 本地AI助手”快捷方式；之后可从桌面启动。",
        "如果系统缺少 VC++ 运行库，会提示安装；可以点“仍然启动”强行进入，但 AI 推理可能失败。",
    ):
        _bullet(document, text)
    _add_picture(
        document,
        DOCS / "v1_welcome.png",
        "图 8  首次启动欢迎提示（只显示一次）",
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

    _heading(document, "4.4  设置与维护", level=2)
    for text in (
        "“设置”可修改模型存储路径和下载源；修改后立即生效，无需重启。",
        "“本地模型库”支持打开模型所在文件夹和删除模型；删除前会二次确认。",
        "全部数据在 %LOCALAPPDATA%\\fmzoz；删除该目录可重置设置与日志，不会删除模型。",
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
        "tests：276 个自动化测试，覆盖核心逻辑与 UI 状态。",
    ):
        _bullet(document, text)

    # 7 版权
    _heading(document, "7  版权与免责声明")
    _body(
        document,
        "FMzoz 源代码采用 Apache License 2.0；第三方组件许可证见 THIRD_PARTY_NOTICES.md。"
        "模型版权归原作者所有，生成内容由模型产生，请自行判断其准确性。"
        "本工具不提供任何联网生成式 AI 服务，聊天内容与模型文件均在本机处理。",
    )
    _body(
        document,
        "由于个人开发者未购买商业数字签名证书，安装时若被 Windows Defender / 360 拦截，"
        "请添加信任或点击“仍要运行”。",
        color=(0x8A, 0x4B, 0x12),
        bold=True,
    )

    document.core_properties.title = f"FMzoz 本地AI模型助手 软件说明书 {PRODUCT_VERSION}"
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
        title=f"FMzoz 本地AI模型助手 {SOURCE_VERSION} 源程序（前30页+后30页）",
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
        title=f"FMzoz 本地AI模型助手 {SOURCE_VERSION} 应用源程序（前30页+后30页）",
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
        title=f"FMzoz 本地AI模型助手 {SOURCE_VERSION} 完整源程序",
    )
    print(f"source_code_full.docx: {len(all_lines)} 行, {len(_pages(all_lines))} 页")

    manual_doc = DOCS / "Software_Manual.docx"
    _build_manual(manual_doc)
    print(f"Software_Manual.docx: {manual_doc.stat().st_size} 字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

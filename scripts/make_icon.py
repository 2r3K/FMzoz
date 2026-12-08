r"""把 assets/icon.png 转成多尺寸 assets/icon.ico。

用法（项目根目录）::

    .venv\Scripts\python.exe scripts\make_icon.py

只依赖 PySide6，不需要 Pillow。构建脚本检测到 icon.png 比 icon.ico 新时
也会自动执行同样的转换。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from build import ICON, ICON_SIZES, PNG_ICON, generate_icon_from_png  # noqa: E402


def main() -> int:
    if not PNG_ICON.is_file():
        print(f"找不到源图：{PNG_ICON}", file=sys.stderr)
        print("请先把像素风图标放到 assets/icon.png", file=sys.stderr)
        return 2
    generate_icon_from_png(PNG_ICON, ICON)
    print(f"已生成：{ICON}")
    print(f"源图：{PNG_ICON}（{PNG_ICON.stat().st_size} 字节）")
    print(f"尺寸：{', '.join(str(size) for size in ICON_SIZES)}")
    print(f"输出：{ICON.stat().st_size} 字节")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

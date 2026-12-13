"""PyInstaller 入口：极简解压启动器。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.setup_launcher import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())

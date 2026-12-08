r"""左侧硬件诊断面板（展示真实扫描结果，支持加载态与错误态）。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ...core.hardware import HardwareInfo
from ...core.storage import StorageDecision

__all__ = ["HardwarePanel"]


class HardwarePanel(QFrame):
    """展示 CPU / 内存 / 显卡 / 显存（以及模型存储目录）。"""

    def __init__(
        self,
        hardware: HardwareInfo | None = None,
        storage: StorageDecision | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._hardware = hardware
        self._storage = storage
        self.setObjectName("sidePanel")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(320)

        self._root = QVBoxLayout(self)
        self._root.setContentsMargins(0, 0, 0, 0)
        self._content: QWidget | None = None
        self._rebuild()

    # ---------- 对外 ----------

    def set_hardware(self, hardware: HardwareInfo | None) -> None:
        self._hardware = hardware
        self._rebuild()

    def set_storage(self, storage: StorageDecision | None) -> None:
        self._storage = storage
        self._rebuild()

    # ---------- 构建 ----------

    def _rebuild(self) -> None:
        if self._content is not None:
            self._root.removeWidget(self._content)
            self._content.deleteLater()
            self._content = None

        content = QWidget(self)
        self._content = content
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 20, 20, 18)
        layout.setSpacing(10)

        title = QLabel("硬件诊断")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        hint = QLabel("本机配置 · 实时检测" if self._hardware is not None else "正在扫描本机配置…")
        hint.setObjectName("panelHint")
        layout.addWidget(hint)

        layout.addSpacing(6)
        layout.addWidget(self._divider())

        if self._hardware is None:
            loading = QLabel("正在扫描硬件…")
            loading.setObjectName("hwSub")
            layout.addWidget(loading)
            layout.addStretch(1)
            self._root.addWidget(content)
            return

        hardware = self._hardware
        self._add_section(layout, "处理器")
        self._add_value(layout, hardware.cpu_name or "未知设备")
        self._add_sub(
            layout,
            f"{hardware.cpu_physical_cores} 物理核心 / "
            f"{hardware.cpu_logical_cores} 逻辑线程"
            if hardware.cpu_logical_cores
            else "核心数未知",
        )

        layout.addWidget(self._divider())
        self._add_section(layout, "内存")
        self._add_kv(layout, "总容量", self._gb(hardware.ram_total_gb))
        self._add_kv(layout, "当前可用", self._gb(hardware.ram_available_gb))

        layout.addWidget(self._divider())
        self._add_section(layout, "显卡")
        self._add_value(layout, hardware.gpu_name or "未知设备")
        self._add_kv(layout, "显存总容量", self._gb(hardware.vram_total_gb))
        self._add_kv(layout, "当前可用", self._gb(hardware.vram_available_gb))

        badge_text = "CUDA 可用" if hardware.has_cuda else "无 CUDA · 可 CPU 运行"
        badge = QLabel(badge_text)
        badge.setObjectName("badge")
        layout.addWidget(badge, 0, Qt.AlignmentFlag.AlignLeft)

        if self._storage is not None:
            layout.addWidget(self._divider())
            self._add_section(layout, "存储")
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            key = QLabel("模型目录")
            key.setObjectName("hwKey")
            row.addWidget(key)
            row.addStretch(1)
            state = QLabel(
                "待确认" if self._storage.needs_confirmation else
                ("回退" if self._storage.needs_warning else "就绪")
            )
            state.setObjectName("badge")
            row.addWidget(state)
            layout.addLayout(row)

            path = QLabel(str(self._storage.base_path))
            path.setObjectName("hwSub")
            path.setWordWrap(True)
            layout.addWidget(path)

        layout.addStretch(1)

        note = QLabel("数据来自 HardwareScanner / StorageManager")
        note.setObjectName("hwSub")
        note.setWordWrap(True)
        layout.addWidget(note)

        self._root.addWidget(content)

    # ---------- 小工具 ----------

    @staticmethod
    def _gb(value: float) -> str:
        return f"{value:.2f} GB" if value else "未知"

    @staticmethod
    def _divider() -> QFrame:
        line = QFrame()
        line.setObjectName("divider")
        line.setFrameShape(QFrame.Shape.NoFrame)
        line.setFixedHeight(1)
        return line

    @staticmethod
    def _add_section(layout: QVBoxLayout, text: str) -> None:
        label = QLabel(text)
        label.setObjectName("sectionTitle")
        layout.addWidget(label)

    @staticmethod
    def _add_value(layout: QVBoxLayout, text: str) -> None:
        label = QLabel(text)
        label.setObjectName("hwValue")
        label.setWordWrap(True)
        layout.addWidget(label)

    @staticmethod
    def _add_sub(layout: QVBoxLayout, text: str) -> None:
        label = QLabel(text)
        label.setObjectName("hwSub")
        label.setWordWrap(True)
        layout.addWidget(label)

    @staticmethod
    def _add_kv(layout: QVBoxLayout, key: str, value: str) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        key_label = QLabel(key)
        key_label.setObjectName("hwKey")
        value_label = QLabel(value)
        value_label.setObjectName("hwValue")
        row.addWidget(key_label)
        row.addStretch(1)
        row.addWidget(value_label)
        layout.addLayout(row)
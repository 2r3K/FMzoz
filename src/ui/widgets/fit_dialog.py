r"""加载前检查弹窗：资源不足时让用户选择继续或退出。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...core.fit_check import FitReport

__all__ = ["LoadFitDialog", "ask_load_anyway"]


def _format_gb(value: float) -> str:
    return f"{max(0.0, float(value)):.1f} GB"


class LoadFitDialog(QDialog):
    """在真正加载前提示资源风险，并给出“继续加载 / 退出加载”。"""

    def __init__(self, report: FitReport, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.report = report
        style = ""
        if parent is not None:
            # QSS 设在 QMainWindow 上，不会自动级联到独立顶层对话框。
            window = parent.window()
            style = (
                window.styleSheet()
                if window is not None and window.styleSheet()
                else parent.styleSheet()
            )
        if style:
            self.setStyleSheet(style)
        self.setWindowTitle("加载前检查")
        self.setModal(True)
        self.setMinimumWidth(540)
        self.setMaximumWidth(640)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        header = QHBoxLayout()
        header.setSpacing(12)
        icon = QLabel("!")
        icon.setObjectName("fitDialogIcon")
        icon.setProperty("status", report.status)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setFixedSize(42, 42)
        header.addWidget(icon, 0, Qt.AlignmentFlag.AlignTop)

        title_box = QVBoxLayout()
        title_box.setSpacing(4)
        title = QLabel(report.headline)
        title.setObjectName("fitDialogTitle")
        title.setWordWrap(True)
        title_box.addWidget(title)

        badge = QLabel(report.status_label)
        badge.setObjectName("fitDialogBadge")
        badge.setProperty("status", report.status)
        badge_row = QHBoxLayout()
        badge_row.setSpacing(8)
        badge_row.addWidget(badge, 0, Qt.AlignmentFlag.AlignLeft)
        summary = QLabel(
            f"{report.model_name} · {_format_gb(report.model_size_gb)} · {report.backend}"
        )
        summary.setObjectName("fitDialogSummary")
        summary.setWordWrap(True)
        badge_row.addWidget(summary, 1)
        title_box.addLayout(badge_row)
        header.addLayout(title_box, 1)
        layout.addLayout(header)

        reason = QLabel(report.reason)
        reason.setObjectName("fitDialogReason")
        reason.setWordWrap(True)
        reason.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(reason)

        metrics = QFrame(self)
        metrics.setObjectName("fitDialogMetrics")
        metrics_layout = QVBoxLayout(metrics)
        metrics_layout.setContentsMargins(14, 10, 14, 10)
        metrics_layout.setSpacing(7)
        self.metric_labels: dict[str, QLabel] = {}
        if report.vram_need_gb > 0 or report.backend == "GPU":
            self._add_metric(
                metrics_layout,
                "vram",
                "预计占用显存",
                f"{_format_gb(report.vram_need_gb)} / 可用 {_format_gb(report.vram_available_gb)}",
            )
        self._add_metric(
            metrics_layout,
            "ram",
            "预计占用内存",
            f"{_format_gb(report.ram_need_gb)} / 可用 {_format_gb(report.ram_available_gb)}",
        )
        layout.addWidget(metrics)

        if report.backend_note:
            note = QLabel(report.backend_note)
            note.setObjectName("fitDialogNote")
            note.setWordWrap(True)
            layout.addWidget(note)

        warning = QLabel(report.warning)
        warning.setObjectName("fitDialogWarning")
        warning.setWordWrap(True)
        layout.addWidget(warning)

        buffer_warning = QLabel(report.buffer_warning)
        buffer_warning.setObjectName("fitDialogBufferWarning")
        buffer_warning.setWordWrap(True)
        layout.addWidget(buffer_warning)

        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addStretch(1)
        self.exit_button = QPushButton("退出加载")
        self.exit_button.setObjectName("fitExitButton")
        self.exit_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.exit_button.setMinimumWidth(104)
        self.exit_button.setDefault(True)
        self.exit_button.clicked.connect(self.reject)
        buttons.addWidget(self.exit_button)

        self.continue_button = QPushButton("继续加载")
        self.continue_button.setObjectName("fitContinueButton")
        self.continue_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.continue_button.setMinimumWidth(104)
        self.continue_button.clicked.connect(self.accept)
        buttons.addWidget(self.continue_button)
        layout.addLayout(buttons)

        self.exit_button.setFocus()

    def _add_metric(
        self,
        layout: QVBoxLayout,
        key: str,
        label: str,
        value: str,
    ) -> None:
        row = QHBoxLayout()
        row.setSpacing(10)
        name = QLabel(label)
        name.setObjectName("fitMetricName")
        row.addWidget(name, 0)
        row.addStretch(1)
        number = QLabel(value)
        number.setObjectName("fitMetricValue")
        number.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        row.addWidget(number, 0)
        layout.addLayout(row)
        self.metric_labels[key] = number


def ask_load_anyway(parent: QWidget | None, report: FitReport) -> bool:
    """弹出检查框；用户点“继续加载”返回 True，其余情况返回 False。"""
    dialog = LoadFitDialog(report, parent)
    return dialog.exec() == QDialog.DialogCode.Accepted
